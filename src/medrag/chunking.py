"""
chunking.py - cuts documents into small passages ("chunks") for search.

Why chunk? When a patient asks a question, we want to find the one paragraph that answers
it, not a whole document. Smaller pieces make search more precise, and give the LLM less
irrelevant text to read.

Two methods, so we can measure which works better:

    fixed_chunks()     The usual baseline: cut the text every ~500 characters, with some
                       overlap so a sentence cut in half still appears whole in one chunk.
                       Knows nothing about the document's structure.

    document_chunks()  Cuts along each document's own structure:
                           lab report    one chunk per test panel (Diabetes, Kidney Function...)
                           prescription  the medicine list, and the prescriber's notes
                           clinic note   one chunk per section (Reason for visit, Findings, Plan)
                       Table rows are rebuilt into readable lines, e.g.
                           "eGFR: 51 mL/min/1.73m² (flagged low; reference range > 60)"
                       because PDF tables come out as scattered cells.

Every chunk can start with a short header saying what it is and when, e.g.
    "Lab report from Bluegum Diagnostics, 2 Jan 2025 - Kidney Function"
so that a passage still makes sense on its own and questions like "my kidney results in
January 2025" can match it. Document-aware chunks leave out the patient details block
(name, ID, date of birth); the patient is tracked in each chunk's metadata instead.
"""

import re
from dataclasses import dataclass
from datetime import date

from .parsing import ParsedDocument

# =============================================================================
# DATA SHAPE
# =============================================================================

@dataclass(frozen=True)
class Chunk:
    """
    One passage, ready to be searched.

    Fields:
        chunk_id:    Unique ID, e.g. "P001-LAB-2025-01-02#2" (document ID + chunk number).
        doc_id:      The document it came from (used for citations and evaluation).
        patient_id:  Whose document it is. Search is always filtered by this.
        doc_type:    "lab_report", "prescription" or "clinic_note".
        date:        The document's date, YYYY-MM-DD.
        page:        Page number in the PDF, for citations.
        section:     Which part of the document, e.g. "Kidney Function" or "Plan"
                     ("" for fixed-size chunks, which don't follow sections).
        text:        The text that is searched and shown to the LLM.
    """
    chunk_id: str
    doc_id: str
    patient_id: str
    doc_type: str
    date: str
    page: int
    section: str
    text: str


# Lines that appear on every page but carry no information
_NOISE = (re.compile(r"^SYNTHETIC DATA:"), re.compile(r"^Page \d+$"),
          re.compile(r"^H = above reference range"), re.compile(r"\(electronic signature\)$"))

DOC_LABELS = {"lab_report": "Lab report", "prescription": "Prescription", "clinic_note": "Clinic note"}


def _lines(doc: ParsedDocument) -> list[tuple[int, str]]:
    """Every meaningful line of a document, with its page number."""
    return [(page.page_number, line) for page in doc.pages for line in page.text.splitlines()
            if line.strip() and not any(p.search(line) for p in _NOISE)]


def _nice_date(iso: str) -> str:
    """ "2025-01-02" -> "2 Jan 2025" (how people write dates in questions)."""
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%b %Y')}"


def _header(doc: ParsedDocument, source: str, section: str = "") -> str:
    """A one-line description of a chunk, e.g. "Clinic note from Riverbend Medical Clinic,
    25 Jul 2023 - Plan"."""
    text = f"{DOC_LABELS.get(doc.doc_type, doc.doc_type)} from {source}, {_nice_date(doc.date)}"
    return f"{text} - {section}" if section else text


# =============================================================================
# METHOD 1: FIXED-SIZE CHUNKS (the baseline)
# =============================================================================

def fixed_chunks(doc: ParsedDocument, size: int = 500, overlap: int = 100,
                 with_header: bool = True) -> list[Chunk]:
    """
    Cut a document's text into pieces of about `size` characters.

    Args:
        doc:         A parsed document.
        size:        Target characters per chunk.
        overlap:     Characters repeated from the end of one chunk at the start of the
                     next, so text near a cut isn't split between two chunks.
        with_header: Start each chunk with a one-line description (see module docstring).

    Returns:
        The chunks, in reading order. Cuts are moved back to the nearest space, so words
        are never split.
    """
    lines = _lines(doc)
    text = " ".join(line for _, line in lines)
    header = _header(doc, _source(doc, [line for _, line in lines])) + "\n" if with_header else ""
    page = lines[0][0] if lines else 1

    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                         # move the cut back to a space
            space = text.rfind(" ", start, end)
            end = space if space > start else end
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        # Start the next piece `overlap` characters earlier, at the start of a word
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start)
        start = space + 1 if space != -1 and space < end else end
    return [Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.patient_id, doc.doc_type, doc.date,
                  page, "", header + piece)
            for i, piece in enumerate(pieces, start=1)]


# =============================================================================
# METHOD 2: DOCUMENT-AWARE CHUNKS
# =============================================================================

def document_chunks(doc: ParsedDocument, with_header: bool = True) -> list[Chunk]:
    """
    Cut a document along its own structure (see module docstring).

    Args:
        doc:         A parsed document.
        with_header: Start each chunk with a one-line description.

    Returns:
        The chunks, in reading order. If a document's structure isn't recognised, the
        whole document becomes one chunk, so no text is ever lost.
    """
    lines = _lines(doc)
    texts = [line for _, line in lines]
    page = lines[0][0] if lines else 1
    splitters = {"lab_report": _lab_sections, "prescription": _prescription_sections,
                 "clinic_note": _note_sections}
    sections = splitters[doc.doc_type](texts) if doc.doc_type in splitters else []
    if not sections:                                   # unknown layout: keep it whole
        sections = [("", "\n".join(texts))]

    source = _source(doc, texts)
    chunks = []
    for i, (section, body) in enumerate(sections, start=1):
        text = f"{_header(doc, source, section)}\n{body}" if with_header else body
        chunks.append(Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.patient_id, doc.doc_type,
                            doc.date, page, section, text))
    return chunks


def _source(doc: ParsedDocument, lines: list[str]) -> str:
    """The lab or clinic that issued the document (its first line, or the line after a
    "LABORATORY REPORT" title, cut at "|")."""
    if not lines:
        return "unknown source"
    first = lines[1] if lines[0] == "LABORATORY REPORT" and len(lines) > 1 else lines[0]
    return first.split("|")[0].strip()


# ---- Lab reports -------------------------------------------------------------

# How the results table comes out of the PDF depends on the pypdf version:
#   pypdf 6 and earlier: one cell per line     HbA1c / 8.9 / H / % / 4.0 - 6.0
#   pypdf 7:             one row per line      HbA1c 8.9 H % 4.0 - 6.0
# Both are handled, so chunking doesn't depend on which version is installed.

# Column titles of the two lab layouts (cell-per-line, then row-per-line); skipped
_TABLE_HEADINGS = {"Test", "Result", "Flag", "Units", "Reference range", "Analyte", "Ref. interval",
                   "Test Result Flag Units Reference range", "Analyte Result Units Ref. interval"}
# A result cell: a number, optionally followed by H or L ("54 H" on the Bluegum layout)
_VALUE = re.compile(r"^-?\d+(\.\d+)?( [HL])?$")
# A whole result row on one line: name, value, optional flag, unit, reference range
_ROW = re.compile(r"^(?P<name>.+?) (?P<value>-?\d+(?:\.\d+)?)(?: (?P<flag>[HL]))? (?P<unit>\S+) "
                  r"(?P<ref>(?:[<>] )?\d+(?:\.\d+)?(?: - \d+(?:\.\d+)?)?)$")
_FLAG_WORDS = {"H": "flagged high", "L": "flagged low"}


def _result_line(name: str, value: str, flag: str, unit: str, ref: str) -> str:
    """One readable result, e.g. "eGFR: 51 mL/min/1.73m² (flagged low; reference range > 60)"."""
    detail = f"{_FLAG_WORDS[flag]}; " if flag else ""
    return f"{name}: {value} {unit} ({detail}reference range {ref})"


def _lab_sections(lines: list[str]) -> list[tuple[str, str]]:
    """
    Rebuild a lab report's results table, one section per test panel.

    Cell-per-line example (Kestrel layout):
        DIABETES / Test / Result / Flag / Units / Reference range /
        HbA1c / 8.9 / H / % / 4.0 - 6.0 / ...
    Bluegum puts the flag in the value cell ("54 H") and the panel name after the column
    titles. A line followed by a number is a test name; a line that matches a whole row is
    a row; any other line inside the table is a panel name. The Bluegum "Comments" section
    only repeats the flags, so it's left out.

    Returns:
        [(panel name, result lines), ...], or [] if no table was found.
    """
    starts = [i for i, line in enumerate(lines) if line in _TABLE_HEADINGS]
    if not starts:
        return []
    # On the Kestrel layout the first panel name comes just before the first column titles
    i = starts[0] - 1 if lines[starts[0]].startswith("Test") else starts[0]

    panels: list[tuple[str, list[str]]] = []

    def add(row: str) -> None:
        """Add a result line to the current panel (or a "Results" panel if none yet)."""
        if not panels:
            panels.append(("Results", []))
        panels[-1][1].append(row)

    while i < len(lines):
        line = lines[i]
        if line == "Comments":
            break
        if line in _TABLE_HEADINGS:
            i += 1
        elif row := _ROW.match(line):                                   # row per line
            add(_result_line(row["name"], row["value"], row["flag"] or "", row["unit"], row["ref"]))
            i += 1
        elif i + 1 < len(lines) and _VALUE.match(lines[i + 1]):        # cell per line
            value, _, flag = lines[i + 1].partition(" ")
            j = i + 2
            if j < len(lines) and lines[j] in _FLAG_WORDS:             # Kestrel: flag in its own cell
                flag, j = lines[j], j + 1
            unit, ref = (lines[j], lines[j + 1]) if j + 1 < len(lines) else ("", "")
            add(_result_line(line, value, flag, unit, ref))
            i = j + 2
        else:                                                           # a panel name
            panels.append((line.title() if line.isupper() else line, []))
            i += 1
    return [(name, "\n".join(rows)) for name, rows in panels if rows]


# ---- Prescriptions -----------------------------------------------------------

# A whole medicine row on one line (pypdf 7): name, strength, directions
_MEDICINE_ROW = re.compile(r"^(?P<name>.+?) (?P<strength>\d+(?:\.\d+)? ?\S+) (?P<directions>.+)$")


def _prescription_sections(lines: list[str]) -> list[tuple[str, str]]:
    """
    Split a prescription into its medicine list and the prescriber's notes.

    Cell-per-line, the medicines table comes out after the "Directions" heading as
        Metformin / 500 mg / 1 tablet twice daily with meals / Perindopril / ...
    so every three lines make one medicine. Row-per-line, each line is one medicine.

    Returns:
        [("Medicines", ...), ("Notes from prescriber", ...)], or [] if not recognised.
    """
    if "Notes from prescriber" not in lines:
        return []
    notes_at = lines.index("Notes from prescriber")
    if "Directions" in lines:                                       # cell per line
        table = lines[lines.index("Directions") + 1: notes_at]
        medicines = [f"{table[k]} {table[k + 1]}: {table[k + 2]}" for k in range(0, len(table) - 2, 3)]
    elif "Medicine Strength Directions" in lines:                   # row per line
        table = lines[lines.index("Medicine Strength Directions") + 1: notes_at]
        medicines = []
        for line in table:
            m = _MEDICINE_ROW.match(line)
            medicines.append(f"{m['name']} {m['strength']}: {m['directions']}" if m else line)
    else:
        return []
    sections = [("Medicines", "\n".join(medicines))]
    notes = lines[notes_at + 1:]
    if notes:
        sections.append(("Notes from prescriber", " ".join(notes)))
    return sections


# ---- Clinic notes ------------------------------------------------------------

NOTE_SECTIONS = ("Reason for visit", "Findings", "Plan")


def _note_sections(lines: list[str]) -> list[tuple[str, str]]:
    """
    Split a clinic note into its sections: Reason for visit, Findings, Plan.

    Long sentences wrap onto several lines in the PDF, so a section's lines are joined
    back together with spaces.

    Returns:
        [(section name, text), ...], or [] if no section heading was found.
    """
    sections: list[tuple[str, list[str]]] = []
    for line in lines:
        if line in NOTE_SECTIONS:
            sections.append((line, []))
        elif sections:
            sections[-1][1].append(line)
    return [(name, " ".join(body)) for name, body in sections if body]