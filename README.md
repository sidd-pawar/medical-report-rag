# Medical Report RAG

**An LLM + RAG assistant that helps people with chronic conditions understand years of pathology reports, prescriptions and doctor's notes.**

Patients managing conditions like diabetes or thyroid disease collect dozens of reports from different labs. This project turns that pile of PDFs into something searchable, trackable and easy to discuss with a doctor, and measures how accurately the AI does it.

> **Not a diagnostic tool.** It explains what reports contain and highlights changes; it never diagnoses or gives medical advice.
> **All data is synthetic.** Every patient, doctor, lab and value is fictional.

---

## Key finding: should an LLM detect changes in medical results?

I tested whether an LLM could replace simple rules for spotting important changes (a result newly out of range, a sudden jump, a change after a new medicine, a trend reversing), using 15 changes deliberately built into the synthetic patients' histories.

| | Rules in code | gpt-4o-mini (best of 4 variants) | MedGemma 4B (local, medical model) |
|---|---|---|---|
| Built-in changes caught | **15 / 15** | 6 / 15 | 0 / 15 |
| Wrong numbers or wrong report cited | **0** | up to 4 per variant | no usable answers |
| Same alerts on every run (3 runs) | **always** | 48–80% | failed every time |
| Cost | $0 | under 1 US cent per run | $0 |
| Time per patient | instant | seconds | ~3.5 min, then cut off |

**What it showed:**

1. **The LLM was accurate but missed most changes.** It reported about 7 findings per patient and stopped, missing obvious ones such as a potassium of 5.8 (newly high, +29%) and LDL cholesterol falling 41% after a statin was started.
2. **Changing the table layout didn't help, and doctor's notes made it worse.** Grouping results by test instead of by date used 30% fewer tokens but caught the same 6/15. Adding clinic notes led to *fewer* findings.
3. **It cited the wrong report.** In all 3 runs it linked a glucose rise to a report that has no glucose result. Every LLM finding is now checked against the data in code ([`check_numbers()`](src/medrag/llm_changes.py)).
4. **Temperature 0 is not repeatable.** Only 13 of 27 alerts appeared in all 3 runs of the same prompt. A patient could open the app twice and see different warnings.
5. **The medical model knew medicine but couldn't do the task.** MedGemma 4B explained "low eGFR" correctly, but on this task it labelled *every* result "outside the normal range", including normal ones, until it hit the length limit: 0 of 18 usable answers. Medical knowledge didn't translate into reasoning over a table of numbers at this model size.

**Decision:** change detection stays in code, and the LLM is used for what it does well: explaining findings and answering questions. Full results: [`eval/change_detection_comparison.md`](eval/change_detection_comparison.md).

*Limits: 3 synthetic patients, 15 built-in changes, one prompt design. Larger models may do better; the experiment code makes that easy to test.*

---

## Results so far

### 1. Reading lab reports (LLM extraction)

`gpt-4o-mini` read all 32 synthetic lab reports from two labs with different layouts, test names and units, and was scored field by field against a known answer key.

| Check | Accuracy |
|---|---|
| Results found | **100%** (217 / 217) |
| Value, unit and reference range | **100%** |
| Mapped to a standard test code (e.g. "Estimated GFR" → eGFR) | **100%** |
| Converted to standard units (e.g. HbA1c 54 mmol/mol → 7.1%) | **100%** |
| High/low flag, as read by the LLM | 99.5% (216 / 217) |
| High/low flag, calculated in code (what users see) | **100%** |
| Results invented that aren't on the report | **0** |

Cost for all 32 reports: about **1 US cent**. Report: [`eval/extraction_report.md`](eval/extraction_report.md).

**The one mistake** set the project's design principle. The LLM marked a fasting glucose of **5.4** (normal range 3.0–5.4) as **low**: the value sits exactly on the limit, and on that lab's layout an empty flag cell disappears from the extracted text, so the model guessed. Deciding high/low is a calculation, so it moved into code ([`range_flag()`](src/medrag/extraction.py)), and the case is now a regression test.

> **The LLM reads, maps and explains. Python calculates.**

### 2. Reading prescriptions and building a medication timeline

The LLM lists the medicines on each of the 11 prescriptions; code compares consecutive prescriptions to work out what was started, stopped or changed in dose.

| Check | Result |
|---|---|
| Prescription dates | **100%** (11 / 11) |
| Medicines found | **100%** (21 / 21) |
| Strength and directions | **100%** |
| Medication courses rebuilt (drug, dose, start, end) | **100%** (12 / 12) |
| Medicines invented | **0** |

Report: [`eval/prescription_report.md`](eval/prescription_report.md).

### 3. Change detection (rules in code)

Four transparent rules with visible thresholds ([`trends.py`](src/medrag/trends.py)) catch **all 15** built-in changes on the exact report where they happen, with about 2 alerts per report. Each alert comes with a plain sentence, e.g. *"eGFR fell from 67 to 51 mL/min/1.73m² (−24%) since the previous test."* Alerts not linked to a built-in change are listed for human review rather than counted as errors; most are real (for example a high result on a patient's first test). Report: [`eval/change_detection_rules.md`](eval/change_detection_rules.md).

All values are compared in standard units, so a lab switching HbA1c from 7.1% to 54 mmol/mol isn't mistaken for a 660% jump.

---

## How it works

```
PDF reports ─► text (pypdf) ─► LLM structured extraction ─► results table ─► change detection ─► LLM explains
prescriptions ─────────────► LLM structured extraction ─► medication timeline ─┘   (rules in code)    (planned)
                   │
                   └─► chunks + embeddings ─► RAG: answers with citations                              (planned)
```

| Design decision | Why |
|---|---|
| **Structured outputs** with Pydantic schemas | The model must return JSON of a fixed shape; test codes come from a fixed list, so it can't invent one |
| **Calculations in code** (units, flags, timelines, change detection) | LLMs are unreliable at arithmetic and boundary judgements, and not repeatable even at temperature 0 |
| **LLM numbers checked in code** | Catches wrong values and wrong citations before a user sees them |
| **Every LLM answer cached** in [`data/llm_cache/`](data/llm_cache/) | Each document is sent once. Anyone can reproduce every score **without an API key** |
| **One swappable LLM function** | The same code runs OpenAI (cloud) or Ollama (local); tests use fake LLMs |
| **Synthetic data with an answer key** | Real medical records can't be shared, and an answer key makes the AI measurable |

---

## Synthetic dataset

Three fictional patients, each with a scripted multi-year story built on standard clinical practice, so the data is **clinically plausible** (it is not clinically validated):

| Patient | Conditions | Built-in story |
|---|---|---|
| P001 | Type 2 diabetes, early kidney disease | HbA1c improves, rises again, improves after a second medicine. Sudden kidney result drop after gastroenteritis. Changes labs, so HbA1c switches from % to mmol/mol |
| P002 | High blood pressure, high cholesterol | Statin dose increase raises liver and muscle enzymes; switching statin brings them back to normal |
| P003 | Underactive thyroid | TSH normalises over dose increases, then jumps a year later when a calcium supplement interferes with absorption |

**55 documents**: 32 lab reports, 11 prescriptions and 12 clinic notes. Two fictional labs print the same tests with different layouts, names and units, as real labs do.

The answer key in [`data/synthetic/ground_truth/`](data/synthetic/ground_truth/) lists every printed value, every medicine change, and the 15 built-in changes for change detection to find.

Automated tests enforce **medical consistency**: every medicine and lab test must belong to one of the patient's conditions, and every value must be physically possible.

---

## Run it yourself

Requires Python 3.10+.

```bash
git clone https://github.com/sidd-pawar/medical-report-rag.git
cd medical-report-rag
python3 -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python scripts/generate_data.py              # rebuild the synthetic PDFs and answer key
python scripts/extract_results.py            # all use the committed cache: no API key needed
python scripts/evaluate_extraction.py
python scripts/extract_prescriptions.py
python scripts/detect_changes.py
python scripts/detect_changes_llm.py         # rules vs LLM comparison table
pytest                                       # 68 tests, no API calls
```

To call OpenAI yourself instead of using the cache, copy `.env.example` to `.env`, add your key, and delete the matching folder in `data/llm_cache/`.

**Local model (optional):** install [Ollama](https://ollama.com), run `ollama pull medgemma:4b`, and the experiment script includes it automatically (`--skip-local` leaves it out). Everything runs on your machine; no data leaves it.

---

## Project structure

```
src/medrag/
  config.py           settings; reads the API key from .env
  parsing.py          PDF → text, keeping page numbers for citations
  llm.py              one place for LLM calls (OpenAI or local Ollama) and caching
  extraction.py       lab report extraction, unit conversion, flags
  prescriptions.py    prescription extraction and medication timeline
  trends.py           change detection rules
  llm_changes.py      LLM change detection experiment, number checking, consistency
  evaluation.py       scores everything against the answer key
  synthetic/          the synthetic data generator (patients, labs, PDF layouts)
scripts/              runnable steps
tests/                pytest suite (fake LLMs, no API calls)
data/synthetic/       generated PDFs and answer key
data/llm_cache/       saved LLM answers (makes results reproducible)
eval/                 evaluation reports
```

---

## Roadmap

- [x] Synthetic patients, reports, prescriptions and clinic notes with an answer key
- [x] PDF parsing with page tracking
- [x] LLM extraction of lab reports and prescriptions, evaluated
- [x] Change detection: rules vs gpt-4o-mini vs MedGemma 4B, evaluated
- [ ] Plain-language explanations of medical terms: MedGemma vs gpt-4o-mini, evaluated
- [ ] RAG over reports and notes: chunking, embeddings, hybrid search, reranking, cited answers, retrieval evaluation
- [ ] Ask agent with tool calling, memory and guardrails (prompt-injection and patient-isolation tests)
- [ ] MCP server exposing the patient-record tools
- [ ] One-page summary for doctor visits, with faithfulness checks
- [ ] FastAPI backend, Docker Compose (app + local model), CI with GitHub Actions
- [ ] Web app (HTML/CSS/JS), mobile-friendly, with a live demo
- [ ] Fine-tuning a small local model for extraction (LoRA)

---

## Author

**Siddhesh Pawar** · Master of Data Science, Monash University
[GitHub](https://github.com/sidd-pawar) · siddhesh.pawar.1397@gmail.com

## License

MIT