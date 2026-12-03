"""
test_chunking.py - checks both chunking methods on the full synthetic dataset.

The most important check: no information is lost. Every lab result in the answer key must
be findable in its own report's chunks, every medicine in its prescription's chunks, and
every clinic note must keep all three sections.
"""

import csv
import re
from datetime import date

import pytest

from medrag.chunking import (NOTE_SECTIONS, _lab_sections, _lines, _prescription_sections,
                             document_chunks, fixed_chunks)
from medrag.parsing import load_documents
from medrag.synthetic.generate import generate


# =============================================================================
# SHARED SET-UP
# =============================================================================

@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """The synthetic documents (parsed) and the answer key."""
    folder = tmp_path_factory.mktemp("synthetic")
    generate(folder, seed=42)

    def read(name):
        with (folder / "ground_truth" / f"{name}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    docs = load_documents(folder / "patients")
    return {"docs": docs, "results": read("lab_results"), "medications": read("medications"),
            "patients": read("patients")}


@pytest.fixture(scope="module")
def chunks_by_doc(data):
    """{doc_id: document-aware chunks}"""
    return {d.doc_id: document_chunks(d) for d in data["docs"]}


# =============================================================================
# DOCUMENT-AWARE CHUNKS
# =============================================================================

def test_every_lab_result_is_in_its_reports_chunks(data, chunks_by_doc):
    """Each result appears as "<name as printed>: <value>" in a chunk of its own report."""
    missing = []
    for r in data["results"]:
        text = "\n".join(c.text for c in chunks_by_doc[r["doc_id"]])
        match = re.search(re.escape(r["test_name_printed"]) + r": (-?[\d.]+)", text)
        if not match or float(match.group(1)) != float(r["value_printed"]):
            missing.append((r["doc_id"], r["test_name_printed"], r["value_printed"]))
    assert missing == []


def test_lab_reports_are_split_by_panel(chunks_by_doc):
    kestrel = chunks_by_doc["P001-LAB-2023-06-30"]
    assert [c.section for c in kestrel][:2] == ["Diabetes", "Kidney Function"]
    assert "eGFR: 74 mL/min/1.73m² (reference range > 60)" in kestrel[1].text


def test_bluegum_flags_are_read_from_the_result_cell(chunks_by_doc):
    """Bluegum prints the flag in the same cell as the value ("51 L")."""
    kidney = next(c for c in chunks_by_doc["P001-LAB-2025-01-02"] if c.section == "Kidney Function")
    assert "Estimated GFR: 51 mL/min/1.73m² (flagged low; reference range > 60)" in kidney.text


def test_every_medicine_is_in_its_prescriptions_chunks(data, chunks_by_doc):
    """Each prescription lists every medicine active on its date."""
    missing = []
    for d in [d for d in data["docs"] if d.doc_type == "prescription"]:
        medicines = next(c for c in chunks_by_doc[d.doc_id] if c.section == "Medicines").text
        for m in data["medications"]:
            active = (m["patient_id"] == d.patient_id and m["start_date"] <= d.date
                      and (m["end_date"] == "" or m["end_date"] > d.date))
            if active and f"{m['drug']} {m['strength']}" not in medicines:
                missing.append((d.doc_id, m["drug"]))
    assert missing == []


def test_clinic_notes_keep_all_three_sections(data, chunks_by_doc):
    notes = [d for d in data["docs"] if d.doc_type == "clinic_note"]
    assert notes, "expected clinic notes in the synthetic data"
    for d in notes:
        assert [c.section for c in chunks_by_doc[d.doc_id]] == list(NOTE_SECTIONS)


def test_chunks_start_with_a_header_saying_what_and_when(chunks_by_doc):
    first = chunks_by_doc["P001-LAB-2025-01-02"][0].text.splitlines()[0]
    assert first == "Lab report from Bluegum Diagnostics, 2 Jan 2025 - Diabetes"


def test_chunks_leave_out_the_patient_details_block(data, chunks_by_doc):
    """The name / ID / date-of-birth block isn't copied into document-aware chunks."""
    for p in data["patients"]:
        dob = date.fromisoformat(p["dob"]).strftime("%d/%m/%Y")
        for doc_id, chunks in chunks_by_doc.items():
            if doc_id.startswith(p["patient_id"]):
                assert not any(dob in c.text for c in chunks), doc_id


def test_chunk_ids_are_unique_and_carry_the_patient(data, chunks_by_doc):
    all_chunks = [c for chunks in chunks_by_doc.values() for c in chunks]
    assert len({c.chunk_id for c in all_chunks}) == len(all_chunks)
    assert all(c.chunk_id.startswith(c.patient_id) for c in all_chunks)


def test_unknown_document_type_is_kept_whole(data):
    from dataclasses import replace
    doc = replace(data["docs"][0], doc_type="letter")      # a type the chunker doesn't know
    chunks = document_chunks(doc)
    assert len(chunks) == 1 and chunks[0].section == ""


def test_both_pdf_text_formats_give_the_same_results():
    """pypdf 6 prints table cells one per line, pypdf 7 one row per line: same chunks."""
    cells = ["DIABETES", "Test", "Result", "Flag", "Units", "Reference range",
             "HbA1c", "8.9", "H", "%", "4.0 - 6.0", "Fasting Glucose", "10.1", "H", "mmol/L", "3.0 - 5.4"]
    rows = ["DIABETES", "Test Result Flag Units Reference range",
            "HbA1c 8.9 H % 4.0 - 6.0", "Fasting Glucose 10.1 H mmol/L 3.0 - 5.4"]
    assert _lab_sections(cells) == _lab_sections(rows) == [(
        "Diabetes", "HbA1c: 8.9 % (flagged high; reference range 4.0 - 6.0)\n"
                    "Fasting Glucose: 10.1 mmol/L (flagged high; reference range 3.0 - 5.4)")]

    rx_cells = ["Medicine", "Strength", "Directions", "Levothyroxine", "75 microgram",
                "1 tablet each morning", "Notes from prescriber", "Dose increased."]
    rx_rows = ["Medicine Strength Directions", "Levothyroxine 75 microgram 1 tablet each morning",
               "Notes from prescriber", "Dose increased."]
    assert _prescription_sections(rx_cells) == _prescription_sections(rx_rows) == [
        ("Medicines", "Levothyroxine 75 microgram: 1 tablet each morning"),
        ("Notes from prescriber", "Dose increased.")]


# =============================================================================
# FIXED-SIZE CHUNKS
# =============================================================================

def test_fixed_chunks_respect_the_size(data):
    for d in data["docs"]:
        for c in fixed_chunks(d, size=500, with_header=False):
            assert len(c.text) <= 500


def test_fixed_chunks_overlap_and_lose_no_words(data):
    doc = data["docs"][0]
    chunks = fixed_chunks(doc, size=200, overlap=50, with_header=False)
    assert len(chunks) > 1
    # neighbouring chunks share some text
    for a, b in zip(chunks, chunks[1:]):
        assert b.text.split()[0] in a.text
    # every word of the document (apart from the footer lines that are dropped) is kept
    words = {w for _, line in _lines(doc) for w in line.split()}
    covered = {w for c in chunks for w in c.text.split()}
    assert words <= covered