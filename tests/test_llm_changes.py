"""
test_llm_changes.py - checks the LLM side of the change-detection experiment, using fake
LLMs: no OpenAI calls, no Ollama needed, no cost, runs in a second.

What's tested:
    - the prompt input: right patient only, both layouts, clinic notes optional
    - each answer is sent to the LLM only once (cache), and becomes Finding objects
    - check_numbers() catches wrong values, wrong previous values and wrong citations
    - consistency() counts alerts that appear in every run
    - a local model that gets cut off is recorded as a failure, not a crash
"""

import json
from types import SimpleNamespace

import pytest

from medrag.llm_changes import (MAIN_KINDS, LLMFinding, LLMFindings, build_patient_input,
                                check_numbers, consistency, detect_changes_llm)
from medrag.prescriptions import MedicationChange
from medrag.trends import Finding


# =============================================================================
# HELPERS
# =============================================================================

def rows(test_code, values, flags=None, patient="P1"):
    """
    Result rows for one test, one report a month apart, starting January 2024.

    Example:
        rows("EGFR", [67, 51]) -> eGFR 67 on P1-LAB-2024-01-01, then 51 on P1-LAB-2024-02-01
    """
    flags = flags or [""] * len(values)
    out = []
    for i, (v, f) in enumerate(zip(values, flags)):
        date = f"2024-{i + 1:02d}-01"
        out.append({"patient_id": patient, "test_code": test_code, "doc_id": f"{patient}-LAB-{date}",
                    "collected_date": date, "value_standard": v, "flag_computed": f})
    return out


def finding(test_code, date, value, previous=None, kind="sudden_change", patient="P1"):
    """A Finding as detect_changes_llm() would produce it."""
    return Finding(patient, test_code, f"{patient}-LAB-{date}", date, kind, value, previous, "text")


def fake_llm(answer: LLMFindings, calls: list):
    """A fake parser: records each call in `calls` and always returns `answer`."""
    def parse(text):
        calls.append(text)
        return answer, {"input_tokens": 100, "output_tokens": 20}
    return parse


# Shared example data: two patients, two tests, one medicine change each
HISTORY = rows("EGFR", [67, 51], ["", "L"]) + rows("K", [4.4, 5.8], ["", "H"]) \
    + rows("EGFR", [90, 88], patient="P2")
CHANGES = [MedicationChange("P1", "2024-01-15", "P1-RX-2024-01-15", "Perindopril", "started", "5 mg"),
           MedicationChange("P2", "2024-01-20", "P2-RX-2024-01-20", "Metformin", "started", "500 mg")]


# =============================================================================
# PROMPT INPUT
# =============================================================================

def test_input_contains_only_this_patients_data():
    text = build_patient_input("P1", HISTORY, CHANGES)
    assert "P1-LAB-2024-02-01" in text and "Perindopril" in text
    assert "P2-LAB" not in text and "Metformin" not in text      # never another patient's data


def test_both_layouts_hold_the_same_results():
    by_date = build_patient_input("P1", HISTORY, CHANGES, layout="by_date")
    by_test = build_patient_input("P1", HISTORY, CHANGES, layout="by_test")
    for text in (by_date, by_test):
        assert "51" in text and "5.8" in text                     # same values in both
    # by_date: one table sorted by date, so January's results come before February's
    assert by_date.index("2024-01-01") < by_date.index("2024-02-01")
    # by_test: one block per test, each with a heading
    assert "EGFR - eGFR" in by_test and "K - Potassium" in by_test
    assert by_test.index("EGFR - eGFR") < by_test.index("K - Potassium")


def test_clinic_notes_are_optional_and_filtered_by_patient():
    # SimpleNamespace makes a quick stand-in object with just the fields the code uses
    notes = [SimpleNamespace(patient_id="P1", doc_id="P1-NOTE-2024-02-10", date="2024-02-10",
                             text="eGFR has dropped."),
             SimpleNamespace(patient_id="P2", doc_id="P2-NOTE-2024-02-11", date="2024-02-11",
                             text="All stable.")]
    assert "CLINIC NOTES" not in build_patient_input("P1", HISTORY, CHANGES)
    with_notes = build_patient_input("P1", HISTORY, CHANGES, notes)
    assert "eGFR has dropped." in with_notes and "All stable." not in with_notes


# =============================================================================
# THE LLM CALL (fake LLM)
# =============================================================================

def test_each_patient_is_sent_to_the_llm_only_once(tmp_path):
    answer = LLMFindings(findings=[LLMFinding(doc_id="P1-LAB-2024-02-01", test_code="EGFR",
                                              kind="sudden_change", value=51, previous=67,
                                              detail="eGFR fell from 67 to 51.")])
    calls = []
    first = detect_changes_llm("P1", "table", tmp_path, run=1, parser=fake_llm(answer, calls))
    again = detect_changes_llm("P1", "table", tmp_path, run=1, parser=fake_llm(answer, calls))
    assert len(calls) == 1                                        # second time: from the cache
    assert first == again
    f = first[0]
    assert (f.test_code, f.rule, f.date, f.value) == ("EGFR", "sudden_change", "2024-02-01", 51)


def test_each_run_is_cached_separately(tmp_path):
    calls = []
    for run in (1, 2, 3):
        detect_changes_llm("P1", "table", tmp_path, run=run,
                           parser=fake_llm(LLMFindings(findings=[]), calls))
    assert len(calls) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["P1-run1.json", "P1-run2.json", "P1-run3.json"]


def test_worth_noting_is_not_a_main_kind():
    """worth_noting is listed separately, never scored against the rules."""
    assert "worth_noting" not in MAIN_KINDS
    assert MAIN_KINDS == {"out_of_range", "sudden_change", "after_medicine", "trend_reversal"}


# =============================================================================
# CHECKING THE LLM'S NUMBERS
# =============================================================================

def test_correct_numbers_pass():
    assert check_numbers([finding("EGFR", "2024-02-01", 51, previous=67)], HISTORY) == []
    assert check_numbers([finding("EGFR", "2024-02-01", 51.0)], HISTORY) == []   # 51.0 == 51


def test_wrong_value_is_caught():
    problems = check_numbers([finding("EGFR", "2024-02-01", 49, previous=67)], HISTORY)
    assert [p["problem"] for p in problems] == ["wrong_value"]


def test_wrong_previous_value_is_caught():
    problems = check_numbers([finding("EGFR", "2024-02-01", 51, previous=70)], HISTORY)
    assert [p["problem"] for p in problems] == ["wrong_previous"]


def test_citing_a_report_without_that_test_is_caught():
    """The real gpt-4o-mini mistake: a glucose finding on a report with no glucose result."""
    problems = check_numbers([finding("HBA1C", "2024-02-01", 7.4)], HISTORY)
    assert [p["problem"] for p in problems] == ["not_a_result"]


# =============================================================================
# CONSISTENCY
# =============================================================================

def test_consistency_counts_alerts_seen_in_every_run():
    a = finding("EGFR", "2024-02-01", 51)
    b = finding("K", "2024-02-01", 5.8)
    b_other_kind = finding("K", "2024-02-01", 5.8, kind="out_of_range")
    c = finding("EGFR", "2024-01-01", 67)
    # a: all 3 runs. b: all 3 runs (the kind doesn't matter). c: only run 1.
    assert consistency([[a, b, c], [a, b_other_kind], [b, a]]) == (2, 3)
    assert consistency([[a, b]] * 3) == (2, 2)                    # rules: always identical


# =============================================================================
# LOCAL MODEL (fake Ollama)
# =============================================================================

def test_cut_off_local_answer_is_recorded_as_failed(tmp_path, monkeypatch):
    """MedGemma's real failure: it hit the length limit. Record it; don't crash."""
    ollama = pytest.importorskip("ollama")       # skip this test if ollama isn't installed

    def fake_chat(self, **kwargs):
        """Stands in for Ollama: returns an answer that was cut off mid-way."""
        return ollama.ChatResponse(
            model="medgemma:4b", done=True, done_reason="length",      # "length" = cut off
            message=ollama.Message(role="assistant", content='{"findings": [{"doc_id": "P1-LA'),
            prompt_eval_count=3000, eval_count=4096, total_duration=190_000_000_000)

    # monkeypatch swaps the real Ollama call for fake_chat, only during this test
    monkeypatch.setattr(ollama.Client, "chat", fake_chat)
    findings = detect_changes_llm("P1", "table", tmp_path, model="medgemma:4b", backend="ollama")

    assert findings == []                                          # no findings, no crash
    usage = json.loads((tmp_path / "P1-run1.json").read_text())["usage"]
    assert "answer limit" in usage["failed"]
    assert usage["seconds"] == 190.0
    assert usage["answer_start"].startswith('{"findings"')        # saved for inspection