"""
rag.py - answers a patient's question from their own documents, with citations.

RAG = Retrieval-Augmented Generation:
    1. RETRIEVE   Hybrid search (meaning + keywords, the best setup in
                  eval/retrieval_report.md) finds the 5 most relevant chunks of this
                  patient's documents.
    2. GENERATE   The LLM gets the question and those chunks as numbered passages, and
                  must answer ONLY from them, citing a passage number after each fact,
                  e.g. "Your eGFR was 51 [2]."
    3. CHECK      Code checks the citations: every cited number must be a real passage,
                  and an answer that claims to have found something must cite something.

If the passages don't contain the answer, the LLM must say so ("answered": false) instead
of guessing. The LLM never sees anything except the retrieved passages, so it can't mix
in other patients' records or facts from its own memory.

Every answer is cached. The cache key covers everything that shapes the answer: the
question, the exact passages, the instructions and the model. Change any of them (for
example, improve the instructions) and the question is answered again; otherwise an old
answer written under different rules would be reused.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from .chunking import Chunk
from .config import CHAT_MODEL, EMBEDDING_MODEL
from .llm import Parser, cached_parse, make_openai_parser
from .retrieval import (BM25Index, Embedder, SearchResult, VectorIndex, embed_texts,
                        reciprocal_rank_fusion)

# =============================================================================
# 1. RETRIEVE
# =============================================================================

class HybridSearch:
    """
    Meaning-based and keyword search over the same chunks, merged with Reciprocal Rank
    Fusion (see retrieval.py).

    Example:
        search = HybridSearch(chunks, cache_file)
        for hit in search.search("Why did I see the doctor in January?", "P001", k=5):
            print(hit.chunk.chunk_id)
    """

    def __init__(self, chunks: list[Chunk], cache_file: Path, model: str = EMBEDDING_MODEL,
                 embedder: Embedder | None = None, candidates: int = 30):
        """
        Args:
            chunks:     The chunks to search (document-aware chunks work best).
            cache_file: The embeddings cache file.
            model:      The embedding model.
            embedder:   A fake embedder for tests. None = OpenAI.
            candidates: How many results each search contributes before merging.
        """
        self.cache_file, self.model, self.embedder, self.candidates = cache_file, model, embedder, candidates
        vectors = embed_texts([c.text for c in chunks], cache_file, model, embedder)
        self.vectors = VectorIndex(chunks, vectors)
        self.keywords = BM25Index(chunks)

    def search(self, question: str, patient_id: str, k: int = 5) -> list[SearchResult]:
        """The k best chunks of one patient's documents for a question, best first."""
        query = embed_texts([question], self.cache_file, self.model, self.embedder)[0]
        return reciprocal_rank_fusion([self.vectors.search(query, patient_id, self.candidates),
                                       self.keywords.search(question, patient_id, self.candidates)], k=k)


# =============================================================================
# 2. GENERATE
# =============================================================================
# As in the other modules, these docstrings and descriptions are sent to the LLM.

class RAGAnswer(BaseModel):
    """An answer to a patient's question, using only the numbered passages."""
    answered: bool = Field(description="True if the passages contain the answer. False if they don't.")
    answer: str = Field(description="1 to 4 short sentences of plain English. Put the passage number "
                                    "in square brackets after each fact, like [2]. If answered is "
                                    "false, say that the documents don't contain this information.")
    cited: list[int] = Field(description="The numbers of all passages cited in the answer.")


INSTRUCTIONS = """You answer a patient's questions about their own medical documents: lab
reports, prescriptions and notes from their doctor. You are given numbered passages from
those documents.

Rules:
- Use ONLY the passages. Do not add anything from your own knowledge.
- After each fact, cite the passage it came from, like [2].
- Copy numbers, units and dates exactly as they appear in the passages.
- If the patient asks whether they should start, stop or change a medicine or treatment, never
  answer yes or no: say that this is a decision for their doctor. You may add what the
  passages say about it (for example the current dose), with citations. Set answered to
  true if you shared anything from the passages.
- Otherwise, if the passages don't answer the question, set answered to false and say the
  documents don't contain that information. Never guess.
- Do not diagnose.
- Write in plain English for someone with no medical training. Speak to the patient as "you".
"""


def format_passages(results: list[SearchResult]) -> str:
    """
    Number the retrieved chunks for the prompt, e.g.
        [1] Clinic note from Riverbend Medical Clinic, 13 Jan 2025 - Plan
        The drop is likely related to dehydration. ...
    Each chunk's text already starts with a header saying what it is and when.
    """
    return "\n\n".join(f"[{n}] {r.chunk.text}" for n, r in enumerate(results, start=1))


@dataclass
class QAResult:
    """
    A question, its answer, and everything needed to show and check it.

    Fields:
        question, patient_id: What was asked, about whom.
        answer:     The LLM's RAGAnswer.
        passages:   The chunks the LLM was given, in order (passage 1 = passages[0]).
        sources:    The chunks it cited (shown to the user as references).
        problems:   Anything wrong with the citations, found by check_citations().
    """
    question: str
    patient_id: str
    answer: RAGAnswer
    passages: list[Chunk]
    sources: list[Chunk]
    problems: list[str]


def answer_question(question: str, patient_id: str, search: HybridSearch, cache_dir: Path,
                    k: int = 5, model: str = CHAT_MODEL, parser: Parser | None = None) -> QAResult:
    """
    Answer one question from one patient's documents.

    Args:
        question:   The patient's question.
        patient_id: Whose documents to use. Only their chunks are ever retrieved.
        search:     A HybridSearch over the chunks.
        cache_dir:  Folder of saved answers.
        k:          How many passages to give the LLM.
        model:      The OpenAI model.
        parser:     A fake LLM for tests. None = OpenAI (only created if not cached).

    Returns:
        A QAResult.
    """
    results = search.search(question, patient_id, k=k)
    passages = [r.chunk for r in results]
    prompt = f"QUESTION: {question}\n\nPASSAGES:\n\n{format_passages(results)}"

    # Cache key: everything that shapes the answer (see module docstring)
    fingerprint = "\n".join([patient_id, question, INSTRUCTIONS, model]
                            + [c.chunk_id for c in passages])
    key = f"{patient_id}-{hashlib.sha256(fingerprint.encode('utf-8')).hexdigest()[:16]}"
    answer = cached_parse(key, prompt, cache_dir, RAGAnswer,
                          make_parser=lambda: parser or make_openai_parser(RAGAnswer, INSTRUCTIONS, model),
                          model=model)

    problems = check_citations(answer, len(passages))
    sources = [passages[n - 1] for n in sorted(set(answer.cited)) if 1 <= n <= len(passages)]
    return QAResult(question, patient_id, answer, passages, sources, problems)


# =============================================================================
# 3. CHECK (in code)
# =============================================================================

def check_citations(answer: RAGAnswer, n_passages: int) -> list[str]:
    """
    Check that the answer's citations make sense.

    Args:
        answer:     The LLM's answer.
        n_passages: How many passages it was given.

    Returns:
        A list of problems (empty if none), e.g.
            "cites passage [7], but only 5 were given"
            "says it found the answer but cites nothing"
            "[3] appears in the text but isn't listed in cited"
    """
    problems = []
    in_text = {int(n) for n in re.findall(r"\[(\d+)\]", answer.answer)}
    for n in sorted(set(answer.cited) | in_text):
        if not 1 <= n <= n_passages:
            problems.append(f"cites passage [{n}], but only {n_passages} were given")
    for n in sorted(in_text - set(answer.cited)):
        problems.append(f"[{n}] appears in the text but isn't listed in cited")
    if answer.answered and not (answer.cited or in_text):
        problems.append("says it found the answer but cites nothing")
    return problems