"""
retrieval_eval.py - measures how well search finds the right documents.

The test questions are built from the documents and the answer key, not written by an
LLM, so for every question we know exactly which document(s) hold the answer:

    visit_reason   "Why did I see the doctor on 13 Jan 2025?"         -> that clinic note
    plan           "What did the doctor plan at my visit on 13 Jan 2025?" -> that clinic note
    lab_value      "What was my Potassium result on 1 Jul 2024?"       -> that lab report
    medicine_start "When did I start Atorvastatin?"                    -> the prescription that
                                                                          started it (and that
                                                                          day's clinic note)
    dose_change    "When was my Levothyroxine dose changed?"           -> the prescriptions with
                                                                          a change (and notes)
    medicine_stop  "When did I stop Atorvastatin?"                     -> the prescription where
                                                                          it disappears (and note)

A known limit: these questions reuse the documents' own words and date format, which
makes them easier than how real patients ask. Hand-written questions are scored
separately for that reason (see scripts/evaluate_retrieval.py).

Two scores:
    Recall@k   The share of questions where a correct document is in the top k results.
    MRR        Mean Reciprocal Rank: 1 / (position of the first correct document),
               averaged over questions. 1.0 = always first; 0.5 = typically second;
               0 if no correct document was found in the results.
Search returns chunks; several chunks can come from the same document, so results are
first turned into a list of distinct documents, best first.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Callable

from .parsing import ParsedDocument
from .retrieval import SearchResult
from .synthetic.catalog import TESTS


@dataclass(frozen=True)
class EvalQuestion:
    """
    One test question.

    Fields:
        patient_id: Whose documents are searched.
        question:   The question text.
        relevant:   The document IDs that answer it (any one of them counts as found).
        kind:       The question type, e.g. "plan" or "lab_value" (scores are also
                    reported per kind).
    """
    patient_id: str
    question: str
    relevant: frozenset[str]
    kind: str


def _nice_date(iso: str) -> str:
    """ "2025-01-13" -> "13 Jan 2025"."""
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%b %Y')}"


# =============================================================================
# BUILDING THE QUESTIONS
# =============================================================================

def build_questions(docs: list[ParsedDocument], medications: list[dict], lab_results: list[dict],
                    seed: int = 42) -> list[EvalQuestion]:
    """
    Build the test questions from the documents and the answer key.

    Args:
        docs:        All parsed documents (used for the clinic notes and to check that
                     every correct document really exists).
        medications: Rows of ground_truth/medications.csv.
        lab_results: Rows of ground_truth/lab_results.csv.
        seed:        Seed for picking one result per lab report, so the questions are
                     the same every time.

    Returns:
        The questions, in a fixed order.
    """
    doc_ids = {d.doc_id for d in docs}
    questions: list[EvalQuestion] = []

    def add(patient: str, text: str, relevant: set[str], kind: str) -> None:
        """Add a question, keeping only correct documents that actually exist."""
        relevant = {r for r in relevant if r in doc_ids}
        if relevant:
            questions.append(EvalQuestion(patient, text, frozenset(relevant), kind))

    def with_note(patient: str, day: str, doc_ids_on_day: set[str]) -> set[str]:
        """A prescription's document, plus the clinic note from the same day (if any),
        which usually explains the change."""
        return doc_ids_on_day | {f"{patient}-NOTE-{day}"}

    # ---- Clinic notes: why the visit happened, and what was planned
    for d in sorted((d for d in docs if d.doc_type == "clinic_note"), key=lambda d: d.doc_id):
        when = _nice_date(d.date)
        add(d.patient_id, f"Why did I see the doctor on {when}?", {d.doc_id}, "visit_reason")
        add(d.patient_id, f"What did the doctor plan at my visit on {when}?", {d.doc_id}, "plan")

    # ---- Lab reports: one result per report, picked at random (but repeatably)
    rng = random.Random(seed)
    by_report: dict[str, list[dict]] = defaultdict(list)
    for r in lab_results:
        by_report[r["doc_id"]].append(r)
    for doc_id in sorted(by_report):
        r = rng.choice(by_report[doc_id])
        test_name = TESTS[r["test_code"]].name
        add(r["patient_id"], f"What was my {test_name} result on {_nice_date(r['collected_date'])}?",
            {doc_id}, "lab_value")

    # ---- Medicines: start, dose changes and stop, from the medication courses
    courses: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for m in medications:
        courses[(m["patient_id"], m["drug"])].append(m)
    for (patient, drug), rows in sorted(courses.items()):
        rows.sort(key=lambda m: m["start_date"])
        start = rows[0]["start_date"]
        add(patient, f"When did I start {drug}?",
            with_note(patient, start, {f"{patient}-RX-{start}"}), "medicine_start")

        changes = [m["start_date"] for m in rows[1:]]          # each later course = a new dose
        if changes:
            relevant = set()
            for day in changes:
                relevant |= with_note(patient, day, {f"{patient}-RX-{day}"})
            add(patient, f"When was my {drug} dose changed?", relevant, "dose_change")

        end = rows[-1]["end_date"]
        if end:                                                 # the last course ended: stopped
            add(patient, f"When did I stop {drug}?",
                with_note(patient, end, {f"{patient}-RX-{end}"}), "medicine_stop")

    return questions


# =============================================================================
# SCORING
# =============================================================================

def rank_documents(results: list[SearchResult]) -> list[str]:
    """
    Turn ranked chunks into ranked distinct documents.

    Example:
        chunks from  NOTE-A, NOTE-A, LAB-B, NOTE-A, RX-C   ->   [NOTE-A, LAB-B, RX-C]
    """
    return list(dict.fromkeys(r.chunk.doc_id for r in results))


# A search function takes (question, patient_id) and returns ranked chunks
SearchFn = Callable[[str, str], list[SearchResult]]


@dataclass
class RetrievalScore:
    """
    How one search setup did on a set of questions.

    Fields:
        recall_at_1, recall_at_5: Share of questions with a correct document in the top 1 / 5.
        mrr:                      Mean Reciprocal Rank (see module docstring).
        by_kind:                  {kind: (recall@5, mrr, number of questions)}.
        misses:                   Questions with no correct document in the top 5,
                                  with the documents that came back instead.
    """
    recall_at_1: float
    recall_at_5: float
    mrr: float
    by_kind: dict[str, tuple[float, float, int]]
    misses: list[tuple[EvalQuestion, list[str]]]


def score(questions: list[EvalQuestion], search: SearchFn) -> RetrievalScore:
    """
    Run every question through a search function and score the results.

    Args:
        questions: The test questions.
        search:    The search setup to test.

    Returns:
        A RetrievalScore.
    """
    reciprocal_ranks, top1, top5 = [], [], []
    kinds: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    misses = []
    for q in questions:
        ranked = rank_documents(search(q.question, q.patient_id))
        # position (1, 2, 3...) of the first correct document, or None if not found
        position = next((i for i, doc_id in enumerate(ranked, start=1) if doc_id in q.relevant), None)
        rr = 1 / position if position else 0.0
        found = position is not None and position <= 5
        reciprocal_ranks.append(rr)
        top1.append(position == 1)
        top5.append(found)
        kinds[q.kind].append((found, rr))
        if not found:
            misses.append((q, ranked[:5]))

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    by_kind = {k: (mean([f for f, _ in v]), mean([rr for _, rr in v]), len(v))
               for k, v in sorted(kinds.items())}
    return RetrievalScore(mean(top1), mean(top5), mean(reciprocal_ranks), by_kind, misses)