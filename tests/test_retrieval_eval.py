"""
test_retrieval_eval.py - checks the retrieval test questions and the scoring, with fake
search functions (no embeddings, no cost).
"""

import csv

import pytest

from medrag.chunking import Chunk
from medrag.parsing import load_documents
from medrag.retrieval import SearchResult
from medrag.retrieval_eval import EvalQuestion, build_questions, rank_documents, score
from medrag.synthetic.generate import generate


@pytest.fixture(scope="module")
def questions(tmp_path_factory):
    """The questions built from a freshly generated synthetic dataset."""
    folder = tmp_path_factory.mktemp("synthetic")
    generate(folder, seed=42)

    def read(name):
        with (folder / "ground_truth" / f"{name}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    docs = load_documents(folder / "patients")
    medications, lab_results = read("medications"), read("lab_results")
    return build_questions(docs, medications, lab_results), docs, medications, lab_results


def hit(doc_id):
    """A search result pointing at one document (the chunk's details don't matter here)."""
    return SearchResult(Chunk(f"{doc_id}#1", doc_id, doc_id[:4], "lab_report", "2024-01-01", 1, "", ""), 0.5)


# =============================================================================
# THE QUESTIONS
# =============================================================================

def test_every_correct_document_exists_and_belongs_to_the_patient(questions):
    qs, docs, *_ = questions
    doc_ids = {d.doc_id for d in docs}
    for q in qs:
        assert q.relevant and q.relevant <= doc_ids
        assert all(d.startswith(q.patient_id) for d in q.relevant)


def test_every_lab_report_gets_one_question(questions):
    qs, docs, *_ = questions
    lab_reports = {d.doc_id for d in docs if d.doc_type == "lab_report"}
    asked = [next(iter(q.relevant)) for q in qs if q.kind == "lab_value"]
    assert sorted(asked) == sorted(lab_reports)


def test_every_clinic_note_gets_two_questions(questions):
    qs, docs, *_ = questions
    notes = [d for d in docs if d.doc_type == "clinic_note"]
    for kind in ("visit_reason", "plan"):
        assert len([q for q in qs if q.kind == kind]) == len(notes)


def test_questions_are_the_same_every_time(questions):
    """The lab questions pick results at random, but with a fixed seed."""
    qs, docs, medications, lab_results = questions
    assert build_questions(docs, medications, lab_results) == qs


def test_medicine_start_includes_the_prescription_and_same_day_note(questions):
    qs, *_ = questions
    start = next(q for q in qs if q.kind == "medicine_start" and "Metformin" in q.question)
    assert "P001-RX-2023-07-25" in start.relevant


# =============================================================================
# SCORING
# =============================================================================

def test_chunks_become_distinct_documents_in_order():
    ranked = rank_documents([hit("P001-A"), hit("P001-A"), hit("P001-B"), hit("P001-A"), hit("P001-C")])
    assert ranked == ["P001-A", "P001-B", "P001-C"]


def test_perfect_search_scores_one():
    qs = [EvalQuestion("P001", "q1", frozenset({"P001-A"}), "x"),
          EvalQuestion("P001", "q2", frozenset({"P001-B"}), "y")]
    s = score(qs, lambda question, patient: [hit("P001-A")] if question == "q1" else [hit("P001-B")])
    assert (s.recall_at_1, s.recall_at_5, s.mrr) == (1.0, 1.0, 1.0)
    assert s.misses == []


def test_second_place_halves_the_reciprocal_rank():
    qs = [EvalQuestion("P001", "q", frozenset({"P001-B"}), "x")]
    s = score(qs, lambda question, patient: [hit("P001-A"), hit("P001-A"), hit("P001-B")])
    # Two chunks from A count as one document, so B is the 2nd document
    assert (s.recall_at_1, s.recall_at_5, s.mrr) == (0.0, 1.0, 0.5)


def test_any_one_correct_document_counts():
    qs = [EvalQuestion("P001", "q", frozenset({"P001-RX", "P001-NOTE"}), "x")]
    s = score(qs, lambda question, patient: [hit("P001-NOTE")])
    assert s.recall_at_1 == 1.0


def test_not_found_in_top_five_is_a_miss():
    qs = [EvalQuestion("P001", "q", frozenset({"P001-Z"}), "x")]
    results = [hit(f"P001-{c}") for c in "ABCDEZ"]               # Z is 6th
    s = score(qs, lambda question, patient: results)
    assert s.recall_at_5 == 0.0 and s.mrr == pytest.approx(1 / 6)
    assert s.misses[0][1] == ["P001-A", "P001-B", "P001-C", "P001-D", "P001-E"]