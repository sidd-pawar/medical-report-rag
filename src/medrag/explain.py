"""
explain.py - writes a plain-English explanation of each medical term in the glossary,
for patients, using an LLM.

The LLM explains each term from its own knowledge, in 2-4 easy sentences. Only the term's
name and category are sent. The app shows each explanation with "learn more" links to
healthdirect, MedlinePlus or the NHS (from glossary.py), so patients can read a trusted
source.

Every explanation is cached, like every other LLM answer in the project, so each term is
only sent once and the text stays the same.
"""

import re
from pathlib import Path

from pydantic import BaseModel, Field

from .config import CHAT_MODEL
from .glossary import GlossaryTerm
from .llm import Parser, cached_parse, make_openai_parser


# As in the other modules, this docstring and description are sent to the LLM.
class Explanation(BaseModel):
    """A plain-English explanation of one medical term."""
    explanation: str = Field(description="2 to 4 short sentences in plain English.")


INSTRUCTIONS = """You explain medical terms to patients who have no medical training.

Explain the term you are given in 2 to 4 short sentences of plain English:
- what it is, and
- why it is measured or used, or what it does.

Rules:
- Be accurate. If you are not sure about something, leave it out.
- Use everyday words. If you must use a medical word, explain it.
- Do not give advice (do not tell the reader to start, stop or change anything) and do not
  diagnose. The reader's doctor does that.
"""


def slug(term: str) -> str:
    """A file-name-safe version of a term: "Free T4" -> "free-t4"."""
    return re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")


def explain_term(term: GlossaryTerm, cache_dir: Path, model: str = CHAT_MODEL,
                 parser: Parser | None = None) -> str:
    """
    Get the plain-English explanation of one term (cached).

    Args:
        term:      The GlossaryTerm to explain (only its name and category are sent).
        cache_dir: Folder of saved answers, one JSON file per term.
        model:     The OpenAI model to use.
        parser:    A fake LLM for tests. None = OpenAI (only created if not cached).

    Returns:
        The explanation text.

    Example:
        explain_term(<eGFR term>, cache_dir)
        -> "eGFR is a number that shows how well your kidneys filter waste from your
            blood. ..."
    """
    prompt = f"Term: {term.term} (a {term.category})"
    answer = cached_parse(slug(term.term), prompt, cache_dir, Explanation,
                          make_parser=lambda: parser or make_openai_parser(Explanation, INSTRUCTIONS, model),
                          model=model)
    return answer.explanation