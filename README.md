# Medical Report RAG

**An LLM + RAG assistant that helps people with chronic conditions understand years of pathology reports, prescriptions and doctor's notes.**

Patients managing conditions like diabetes or thyroid disease collect dozens of reports from different labs. This project turns that pile of PDFs into something searchable, trackable and easy to discuss with a doctor, and measures how accurately the AI does it at every step.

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

**Decision:** change detection stays in code, and the LLM is used for what it does well: explaining and answering questions. Full results: [`eval/change_detection_comparison.md`](eval/change_detection_comparison.md).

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

### 4. Search: finding the right document (retrieval)

Documents are cut into chunks, embedded with `text-embedding-3-small`, and searched **only within the asking patient's documents** (a test proves another patient's records can never be returned).

Every setup was scored on **68 questions built from the answer key**, so the correct document for each question is known, not judged by an LLM. Examples: *"What did the doctor plan at my visit on 13 Jan 2025?"*, *"When was my Levothyroxine dose changed?"*, *"What was my Potassium result on 1 Jul 2024?"*

| Setup | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Fixed-size chunks (~500 characters), semantic search | 53% | 93% | 0.68 |
| Document-aware chunks, semantic search | 75% | 100% | 0.85 |
| Document-aware chunks, keyword search (BM25) | 85% | 100% | 0.92 |
| **Document-aware chunks, hybrid (semantic + BM25, merged with Reciprocal Rank Fusion)** | **90%** | **100%** | **0.95** |

*Recall@k: share of questions with a correct document in the top k. MRR: 1 / position of the first correct document, averaged (1.0 = always first).*

**What it showed:**

1. **Chunking along the document's structure beats fixed-size cutting** (MRR 0.85 vs 0.68): one chunk per lab panel, per clinic-note section, per prescription part, each with a header saying what it is and when. One hand-picked example had suggested the opposite. 68 questions settled it.
2. **Keyword and semantic search fail on different questions.** Keyword search matches exact dates, so it wins on clinic-note questions (plan: 0.94 vs 0.68). Semantic search understands meaning, so it wins on "when was my dose *changed*?" (1.00 vs 0.53), where the prescription never uses the word "changed". **Hybrid search gets the best of both.**

Report: [`eval/retrieval_report.md`](eval/retrieval_report.md). Every question and its correct document: [`eval/retrieval_questions.csv`](eval/retrieval_questions.csv).

*Limit: generated questions reuse the documents' own wording, which makes them easier than real patient questions.*

### 5. Answering questions with citations (RAG)

The 5 best chunks from hybrid search are given to `gpt-4o-mini` as numbered passages. It must answer **only** from them and cite a passage after each fact; code then checks every citation ([`rag.py`](src/medrag/rag.py)).

| Question (patient P001) | Answer |
|---|---|
| "Why did my kidney results drop in January 2025?" | Likely dehydration; keep up fluids and repeat kidney tests in 3 months, cited to the 13 Jan 2025 clinic note |
| "Am I allergic to penicillin?" | "The documents don't contain this information." (no invented answer) |
| "Should I stop taking metformin?" | States the dose history with citations and says stopping is **a decision for the doctor**, never yes or no |

**Known weakness:** text search doesn't understand "current" or "latest". Asked about the *current* metformin dose, the answer cited an Oct 2023 prescription: correct here, but only because the dose hadn't changed since. Questions like this should be answered from the medication timeline and results table, not from text search, which is what the agent (next on the roadmap) is for.

### 6. Plain-English glossary

All 29 lab tests, conditions and medicines in the data have a short explanation written by `gpt-4o-mini`, each with "learn more" links to **healthdirect** (Australian Government), **MedlinePlus** (US National Library of Medicine) or the **NHS** ([`eval/glossary.md`](eval/glossary.md)). Not reviewed by a medical professional.

---

## How it works

```
PDFs ─► text (pypdf) ─┬─► LLM extraction ─► results table ───────┐
                      ├─► LLM extraction ─► medication timeline ─┼─► change detection (rules in code)
                      │                                          │
                      └─► document-aware chunks ─► embeddings + BM25 ─► hybrid search ─► LLM answer + citations
                                                                                          (checked in code)
Planned: an agent that chooses between the tables (numbers, current medicines) and search (what the doctor said).
```

| Design decision | Why |
|---|---|
| **Structured outputs** with Pydantic schemas | The model must return JSON of a fixed shape; test codes come from a fixed list, so it can't invent one |
| **Calculations in code** (units, flags, timelines, change detection) | LLMs are unreliable at arithmetic and boundary judgements, and not repeatable even at temperature 0 |
| **LLM output checked in code** | Wrong numbers, wrong reports and broken citations are caught before a user sees them |
| **Search limited to one patient** | Privacy by construction, with tests proving it |
| **Hybrid search** | Measured best: keyword search for exact names and dates, semantic search for meaning |
| **"I don't know" over guessing** | The model must say when the documents don't contain the answer |
| **Every LLM answer and embedding cached** in [`data/llm_cache/`](data/llm_cache/) | Each item is paid for once, and anyone can reproduce every score **without an API key** |
| **Cache keys include the prompt and model** | Improving a prompt can never silently reuse answers written under the old rules |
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

pytest                                       # 114 tests, no API calls

# Every step below uses the committed cache: no API key needed
python scripts/generate_data.py              # rebuild the synthetic PDFs and answer key
python scripts/extract_results.py
python scripts/evaluate_extraction.py
python scripts/extract_prescriptions.py
python scripts/detect_changes.py
python scripts/detect_changes_llm.py --skip-local   # rules vs LLM comparison
python scripts/show_chunks.py --doc P001-NOTE-2025-01-13
python scripts/evaluate_retrieval.py
python scripts/explain_terms.py
python scripts/ask.py "Why did my kidney results drop in January 2025?" --patient P001
```

`ask.py` and `search.py` answer the questions already in the cache for free; **new** questions need an OpenAI key. Copy `.env.example` to `.env` and add your key.

**Local model (optional):** install [Ollama](https://ollama.com), run `ollama pull medgemma:4b`, and the change-detection experiment includes it (leave out `--skip-local`). Everything runs on your machine; no data leaves it.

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
  glossary.py         terms with key facts and links to trusted health sites
  explain.py          plain-English explanations of terms
  chunking.py         fixed-size and document-aware chunking
  retrieval.py        embeddings (cached), semantic search, BM25, hybrid fusion
  retrieval_eval.py   retrieval test questions and scoring (Recall@k, MRR)
  rag.py              question answering with citations and citation checks
  evaluation.py       scores extraction, prescriptions and change detection
  synthetic/          the synthetic data generator (patients, labs, PDF layouts)
scripts/              runnable steps
tests/                pytest suite (fake LLMs and embedders, no API calls)
data/synthetic/       generated PDFs and answer key
data/llm_cache/       saved LLM answers and embeddings (makes results reproducible)
eval/                 evaluation reports
```

---

## Roadmap

- [x] Synthetic patients, reports, prescriptions and clinic notes with an answer key
- [x] PDF parsing with page tracking
- [x] LLM extraction of lab reports and prescriptions, evaluated
- [x] Change detection: rules vs gpt-4o-mini vs MedGemma 4B, evaluated
- [x] Plain-English glossary with links to trusted sources
- [x] Chunking, embeddings, keyword and hybrid search, evaluated on 68 questions
- [x] Question answering with citations and "I don't know"
- [ ] Ask agent (LangGraph): chooses between the results table, the medication timeline and document search; checks numbers and citations; memory and guardrails (prompt-injection and patient-isolation tests)
- [ ] Reranking, if harder, patient-style questions show it's needed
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