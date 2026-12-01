"""
llm.py - the one place where the project calls an LLM, and caches every answer.

Every LLM task (reading lab reports, reading prescriptions, finding changes, explaining
terms) works the same way:
    1. send some text plus instructions to a model,
    2. force the reply into a fixed shape (a Pydantic "schema"),
    3. save the answer to a JSON file, so the same document is never sent twice.

Two kinds of model are supported, and they can be swapped without changing anything else:
    make_openai_parser()   OpenAI's cloud models (needs the API key in .env)
    make_ollama_parser()   a model running on this computer through Ollama
                           (free, offline, and the data never leaves the machine)

Why cache? Each document only costs money once, re-running a script is instant, and the
results are reproducible: anyone can clone the repo and get the same scores without an
API key, because the saved answers are committed to GitHub.
"""

import json
import time
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel

from .config import CHAT_MODEL, get_api_key

# Schema = "any Pydantic class", e.g. ExtractedReport or LLMFindings
Schema = TypeVar("Schema", bound=BaseModel)

# A Parser is any function that takes text and returns (answer, token usage).
# The real ones call an LLM; tests pass in fake ones, so they never call a model.
Parser = Callable[[str], tuple[BaseModel, dict]]

# The model used when running locally through Ollama (Google's medical model).
# Download it once with:  ollama pull medgemma:4b
LOCAL_MODEL = "medgemma:4b"


# =============================================================================
# OPENAI (cloud)
# =============================================================================

def make_openai_parser(schema: type[Schema], instructions: str, model: str = CHAT_MODEL) -> Parser:
    """
    Create a function that asks an OpenAI model to reply in `schema`'s shape.

    Args:
        schema:       The Pydantic class the reply must fit, e.g. ExtractedReport.
        instructions: The system prompt explaining the task.
        model:        The OpenAI model name, e.g. "gpt-4o-mini".

    Returns:
        A function: text -> (schema object, {"input_tokens", "output_tokens", "seconds"})
    """
    from openai import OpenAI   # imported here so tests don't need the OpenAI package set up

    client = OpenAI(api_key=get_api_key())

    def parse(text: str) -> tuple[Schema, dict]:
        start = time.perf_counter()          # to measure how long the call takes
        # responses.parse sends our schema to OpenAI ("structured outputs"): the model
        # must reply with JSON that fits it, and the SDK turns it into a Python object
        response = client.responses.parse(
            model=model,
            instructions=instructions,     # the "system" instructions
            input=text,                    # the document or question
            text_format=schema,            # the shape the reply must have
            temperature=0,                 # least random (but, as we measured, not fully repeatable)
            # (If you switch to a "reasoning" model such as the o-series, remove temperature:
            #  those models don't accept it.)
        )
        usage = {"input_tokens": response.usage.input_tokens,
                 "output_tokens": response.usage.output_tokens,
                 "seconds": round(time.perf_counter() - start, 1)}
        return response.output_parsed, usage

    return parse


# =============================================================================
# OLLAMA (local)
# =============================================================================

class AnswerCutOff(ValueError):
    """
    The local model hit its answer length limit, so its answer is incomplete.

    Small models sometimes get stuck repeating themselves. This error carries the token
    usage, the time taken and the start of the answer, so the failure can be recorded
    and inspected instead of crashing the program.
    """
    def __init__(self, message: str, usage: dict):
        super().__init__(message)
        self.usage = usage


def make_ollama_parser(schema: type[Schema], instructions: str, model: str = LOCAL_MODEL,
                       context_tokens: int = 16384, max_answer_tokens: int = 4096) -> Parser:
    """
    Create a function that asks a model running locally in Ollama to reply in `schema`'s shape.

    Same idea as make_openai_parser(), but the model runs on your own computer: free,
    works offline, and the patient's data never leaves the machine. The Ollama app must
    be open (llama icon in the menu bar) and the model downloaded (ollama pull ...).

    Args:
        schema:            The Pydantic class the reply must fit, e.g. LLMFindings.
        instructions:      The system prompt explaining the task.
        model:             The Ollama model name, e.g. "medgemma:4b".
        context_tokens:    How much text the model can read at once ("context window").
                           Ollama's default is small (a few thousand tokens) and it silently
                           cuts off anything longer, so we set it explicitly.
        max_answer_tokens: The longest answer allowed. Small models sometimes repeat
                           themselves endlessly; this stops them. (gpt-4o-mini's answers
                           were about 450 tokens, so 4096 is generous.)

    Returns:
        A function: text -> (schema object, {"input_tokens", "output_tokens", "seconds"})

    Raises (from the returned function):
        ValueError:   the input didn't fit in the context window.
        AnswerCutOff: the answer hit max_answer_tokens and is incomplete.
    """
    from ollama import Client   # imported here so tests don't need Ollama installed

    client = Client()            # talks to the Ollama app at http://localhost:11434

    def parse(text: str) -> tuple[Schema, dict]:
        response = client.chat(
            model=model,
            messages=[{"role": "system", "content": instructions},
                      {"role": "user", "content": text}],
            # format = a JSON schema: Ollama forces the reply to match it, like
            # OpenAI's structured outputs (model_json_schema() turns the Pydantic
            # class into that schema)
            format=schema.model_json_schema(),
            options={"temperature": 0, "num_ctx": context_tokens,
                     "num_predict": max_answer_tokens},   # num_predict = answer length limit
        )
        usage = {"input_tokens": response.prompt_eval_count,
                 "output_tokens": response.eval_count,
                 "seconds": round(response.total_duration / 1e9, 1)}   # Ollama reports nanoseconds

        # If the prompt filled the whole context window, part of it was cut off and the
        # answer can't be trusted. Stop instead of scoring a half-read input.
        if response.prompt_eval_count and response.prompt_eval_count >= context_tokens:
            raise ValueError(f"Input too long for {model}: {response.prompt_eval_count} tokens "
                             f"filled the {context_tokens}-token context window")

        # done_reason "length" means it hit max_answer_tokens: the answer was cut off
        # mid-way (usually because the model got stuck repeating itself)
        if response.done_reason == "length":
            raise AnswerCutOff(
                f"{model} hit the {max_answer_tokens}-token answer limit; answer incomplete",
                {**usage, "answer_start": response.message.content[:1500]})

        # model_validate_json checks the reply against the schema and builds the object
        return schema.model_validate_json(response.message.content), usage

    return parse


# =============================================================================
# CACHE: save every answer so each document is only sent once
# =============================================================================

def cached_parse(doc_id: str, text: str, cache_dir: Path, schema: type[Schema],
                 make_parser: Callable[[], Parser], model: str = CHAT_MODEL) -> Schema:
    """
    Get the LLM's answer for one document, from the cache if it's there.

    Args:
        doc_id:      Name for the cache file, e.g. "P001-LAB-2025-01-02" -> P001-LAB-2025-01-02.json.
        text:        The text to send if the answer isn't cached.
        cache_dir:   Folder of saved answers.
        schema:      The Pydantic class of the answer, used to check saved answers.
        make_parser: A function that creates the parser. It's only called if the answer
                     isn't cached, so no API client (or key) is needed for cached answers.
        model:       Model name, stored in the cache file for reference.

    Returns:
        The answer, as a `schema` object.

    The cache file looks like:
        {"doc_id": ..., "model": ..., "usage": {"input_tokens": ..., ...}, "report": {...}}
    """
    cache_file = cache_dir / f"{doc_id}.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        # model_validate checks the saved JSON still fits the schema
        return schema.model_validate(saved["report"])

    answer, usage = make_parser()(text)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({
        "doc_id": doc_id,
        "model": model,
        "usage": usage,
        "report": answer.model_dump(),   # model_dump turns the object into a plain dict
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return answer