"""
test_rag.py - checks question answering with citations, using a fake embedder and a fake
LLM (no OpenAI calls, no cost).
"""

import re

import pytest

from medrag.chunking import Chunk
from medrag.rag import HybridSearch, RAGAnswer, answer_question, check_citations, format_passages


def fake_embedder(texts):
    """Word counts over a small vocabulary (enough to make search behave sensibly)."""
    vocabulary = ["kidney", "egfr", "dehydration", "thyroid", "tsh", "statin", "metformin", "plan"]
    return [[len(re.findall(w, t.lower())) + 0.01 for w in vocabulary] for t in texts]


def chunk(doc_id, patient, text):
    return Chunk(f"{doc_id}#1", doc_id, patient, "clinic_note", doc_id[-10:], 1, "Plan", text)


CHUNKS = [
    chunk("P001-NOTE-2025-01-13", "P001",
          "Clinic note, 13 Jan 2025 - Plan\nThe kidney drop is likely related to dehydration."),
    chunk("P001-LAB-2025-01-02", "P001", "Lab report, 2 Jan 2025 - Kidney Function\neGFR: 51"),
    chunk("P001-RX-2023-07-25", "P001", "Prescription, 25 Jul 2023 - Medicines\nMetformin 500 mg"),
    chunk("P003-NOTE-2025-06-20", "P003", "Clinic note, 20 Jun 2025 - Plan\nTSH high; thyroid dose review."),
]


@pytest.fixture
def search(tmp_path):
    return HybridSearch(CHUNKS, tmp_path / "emb.npz", embedder=fake_embedder)


def fake_llm(answer: RAGAnswer, seen: list):
    """A fake LLM that records the prompt it was sent and returns a fixed answer."""
    def parse(prompt):
        seen.append(prompt)
        return answer, {"input_tokens": 300, "output_tokens": 40}
    return parse


# =============================================================================
# RETRIEVAL INSIDE RAG
# =============================================================================

def test_only_the_patients_own_chunks_reach_the_llm(search, tmp_path):
    seen = []
    result = answer_question("What about my thyroid TSH?", "P001", search, tmp_path,
                             parser=fake_llm(RAGAnswer(answered=False, answer="Not in your documents.",
                                                       cited=[]), seen))
    assert all(c.patient_id == "P001" for c in result.passages)
    assert "P003" not in seen[0] and "TSH high" not in seen[0]


def test_passages_are_numbered_in_the_prompt(search, tmp_path):
    seen = []
    answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path,
                    parser=fake_llm(RAGAnswer(answered=True, answer="Dehydration [1].", cited=[1]), seen))
    assert "[1] Clinic note" in seen[0] or "[1] Lab report" in seen[0]
    assert "QUESTION: Why did my kidney eGFR drop?" in seen[0]


def test_format_passages_numbers_from_one(search):
    text = format_passages(search.search("kidney", "P001", k=2))
    assert text.startswith("[1] ") and "\n\n[2] " in text


# =============================================================================
# ANSWERS AND CITATIONS
# =============================================================================

def test_cited_passages_become_the_sources(search, tmp_path):
    result = answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path,
                             parser=fake_llm(RAGAnswer(answered=True, answer="Likely dehydration [1].",
                                                       cited=[1]), []))
    assert result.problems == []
    assert result.sources == [result.passages[0]]


def test_each_question_is_answered_only_once(search, tmp_path):
    seen = []
    llm = fake_llm(RAGAnswer(answered=True, answer="Dehydration [1].", cited=[1]), seen)
    answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path, parser=llm)
    answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path, parser=llm)
    assert len(seen) == 1                                  # the second answer came from the cache


def test_changing_the_instructions_asks_again(search, tmp_path, monkeypatch):
    """An answer written under old instructions must not be reused under new ones."""
    import medrag.rag as rag
    seen = []
    llm = fake_llm(RAGAnswer(answered=True, answer="Dehydration [1].", cited=[1]), seen)
    answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path, parser=llm)
    monkeypatch.setattr(rag, "INSTRUCTIONS", rag.INSTRUCTIONS + "\n- A new rule.")
    answer_question("Why did my kidney eGFR drop?", "P001", search, tmp_path, parser=llm)
    assert len(seen) == 2


def test_citing_a_passage_that_does_not_exist_is_caught():
    answer = RAGAnswer(answered=True, answer="Your eGFR was 51 [7].", cited=[7])
    assert check_citations(answer, 5) == ["cites passage [7], but only 5 were given"]


def test_a_marker_missing_from_cited_is_caught():
    answer = RAGAnswer(answered=True, answer="eGFR 51 [2], dehydration [1].", cited=[1])
    assert check_citations(answer, 5) == ["[2] appears in the text but isn't listed in cited"]


def test_an_answer_without_citations_is_caught():
    answer = RAGAnswer(answered=True, answer="Your kidneys are fine.", cited=[])
    assert check_citations(answer, 5) == ["says it found the answer but cites nothing"]


def test_saying_i_dont_know_needs_no_citation():
    answer = RAGAnswer(answered=False, answer="Your documents don't contain this.", cited=[])
    assert check_citations(answer, 5) == []