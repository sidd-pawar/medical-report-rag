"""
detect_changes_llm.py - asks LLMs to find important changes for every patient, scores them
exactly like the rules, and writes a side-by-side comparison.

Variants (each run --runs times, to measure consistency):
    gpt-4o-mini (OpenAI, cloud):
        results            same data as the rules, in one table sorted by date
        notes              the same, plus the doctor's clinic notes
        results_by_test    identical data, grouped into one block per test
        notes_by_test      the same, plus the clinic notes
    medgemma:4b (Google's medical model, running locally in Ollama):
        results_by_test    as above
        notes_by_test      as above

Run from the project folder, after detect_changes.py:
    python scripts/detect_changes_llm.py --runs 1      # try it
    python scripts/detect_changes_llm.py               # full: 3 runs
    python scripts/detect_changes_llm.py --skip-local  # without MedGemma (no Ollama needed)

Every answer is cached in data/llm_cache/changes/, so re-running costs nothing. Writes:
    eval/change_detection_llm_<model>_<variant>.md   full report for each variant
    eval/change_detection_comparison.md              rules vs every LLM variant, one table
"""

import argparse
import csv
import json
from collections import Counter

from medrag.config import CHAT_MODEL, DATA_DIR, PROJECT_ROOT
from medrag.evaluation import changes_to_markdown, evaluate_changes
from medrag.llm import LOCAL_MODEL
from medrag.llm_changes import (MAIN_KINDS, build_patient_input, check_numbers, consistency,
                                detect_changes_llm)
from medrag.parsing import load_documents
from medrag.prescriptions import build_timeline, extract_prescription
from medrag.trends import build_histories, detect_changes

RESULTS_CSV = DATA_DIR / "processed" / "extracted_results.csv"
EVENTS_CSV = DATA_DIR / "synthetic" / "ground_truth" / "events.csv"
RX_CACHE = DATA_DIR / "llm_cache" / "prescriptions"
CHANGES_CACHE = DATA_DIR / "llm_cache" / "changes"
EVAL_DIR = PROJECT_ROOT / "eval"

# Prices in US dollars per million tokens (input, output). Check openai.com/api/pricing
# if you change model. Models not listed here run locally, so they cost $0.
PRICES = {"gpt-4o-mini": (0.15, 0.60)}


def read_csv(path):
    """Read a CSV file into a list of dicts, one per row."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe(model: str) -> str:
    """Model name usable in a folder/file name: "medgemma:4b" -> "medgemma-4b"."""
    return model.replace(":", "-").replace("/", "-")


# argparse reads options from the command line, e.g. --runs 1
parser = argparse.ArgumentParser(description="LLM change detection experiment")
parser.add_argument("--runs", type=int, default=3, help="how many times to run each variant")
parser.add_argument("--skip-local", action="store_true", help="leave out the local (Ollama) model")
args = parser.parse_args()

# ---- 1. Load the same inputs the rules used ----------------------------------

if not RESULTS_CSV.exists():
    raise SystemExit("No extracted results yet. Run: python scripts/extract_results.py")
results = read_csv(RESULTS_CSV)
events = read_csv(EVENTS_CSV)
histories = build_histories(results)

documents = load_documents(DATA_DIR / "synthetic" / "patients")
prescriptions = [d for d in documents if d.doc_type == "prescription"]
notes = [d for d in documents if d.doc_type == "clinic_note"]
_, medication_changes = build_timeline(
    [(d.patient_id, d.doc_id, extract_prescription(d, RX_CACHE)) for d in prescriptions])
patients = sorted({r["patient_id"] for r in results})

# The rules, for the comparison table (instant, no API)
rule_findings = detect_changes(results, medication_changes)
rule_report = evaluate_changes(events, rule_findings, histories)

# ---- 2. Run each LLM variant ----------------------------------------------------

# Each variant: (name, column heading, model, backend, clinic notes to include, layout)
# The cache folder is "<model>_<name>", e.g. gpt-4o-mini_results, so the gpt-4o-mini
# variants reuse the answers you already paid for.
variants = [
    ("results", "gpt-4o-mini, by date", CHAT_MODEL, "openai", None, "by_date"),
    ("notes", "gpt-4o-mini, by date + notes", CHAT_MODEL, "openai", notes, "by_date"),
    ("results_by_test", "gpt-4o-mini, by test", CHAT_MODEL, "openai", None, "by_test"),
    ("notes_by_test", "gpt-4o-mini, by test + notes", CHAT_MODEL, "openai", notes, "by_test"),
]
if not args.skip_local:
    variants += [
        ("results_by_test", "MedGemma 4B, by test", LOCAL_MODEL, "ollama", None, "by_test"),
        ("notes_by_test", "MedGemma 4B, by test + notes", LOCAL_MODEL, "ollama", notes, "by_test"),
    ]

summaries = []                                    # one dict of numbers per variant, in order

for name, heading, model, backend, variant_notes, layout in variants:
    cache_dir = CHANGES_CACHE / f"{safe(model)}_{name}"
    print(f"\n=== {heading} ({args.runs} run(s)) ===")

    runs = []                                     # one list of findings per run
    for run in range(1, args.runs + 1):
        findings = []
        for pid in patients:
            text = build_patient_input(pid, results, medication_changes, variant_notes, layout)
            findings += detect_changes_llm(pid, text, cache_dir, run=run, model=model, backend=backend)
        runs.append(findings)
        main = [f for f in findings if f.rule in MAIN_KINDS]
        r = evaluate_changes(events, main, histories)
        print(f"  run {run}: caught {r.caught_exact.correct}/{r.caught_exact.total}, "
              f"{r.alerts} alerts, {len(findings) - len(main)} worth_noting")

    # Score run 1 in full (the others are summarised by the consistency measure)
    first = runs[0]
    main = [f for f in first if f.rule in MAIN_KINDS]
    worth_noting = [f for f in first if f.rule not in MAIN_KINDS]
    report = evaluate_changes(events, main, histories)

    # Check every number the LLM quoted, in every run
    all_findings = [f for findings in runs for f in findings]
    problems = check_numbers(all_findings, results)
    same, total = consistency([[f for f in findings if f.rule in MAIN_KINDS] for findings in runs])

        # Tokens, cost, time and failures: add up the usage saved in this variant's cache files.
    # (Time is only recorded for the local model; OpenAI answers don't store it.)
    tokens_in = tokens_out = failed = 0
    seconds = None
    for path in cache_dir.glob("*-run*.json"):
        if int(path.stem.rsplit("run", 1)[1]) <= args.runs:     # "P001-run2" -> 2
            usage = json.loads(path.read_text(encoding="utf-8"))["usage"]
            tokens_in += usage["input_tokens"]
            tokens_out += usage["output_tokens"]
            if "seconds" in usage:
                seconds = (seconds or 0) + usage["seconds"]
            if "failed" in usage:                                # answer was cut off
                failed += 1
    price_in, price_out = PRICES.get(model, (0, 0))
    cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    calls = len(patients) * args.runs
    time_text = f"{seconds / calls:.0f} s per patient" if seconds is not None else "not recorded"

    print(f"  answers cut off (model looped): {failed} of {calls}")
    print(f"  numbers wrong or invented: {len(problems)} of {len(all_findings)} findings (all runs)")
    print(f"  consistency: {same}/{total} alerts in every run")
    print(f"  tokens: {tokens_in:,} in, {tokens_out:,} out (about ${cost:.3f}); time: {time_text}")

    # Full report for this variant
    md = changes_to_markdown(report, f"Change detection: {heading}, run 1",
                             Counter(f.rule for f in main))
    md += "\n## Numbers checked against the data (all runs)\n\n"
    if problems:
        md += "| Patient | Report | Test | Kind | Problem | LLM said | Actual |\n|---|---|---|---|---|---|---|\n"
        md += "".join(f"| {p['patient_id']} | {p['doc_id']} | {p['test_code']} | {p['kind']} | "
                      f"{p['problem']} | {p['quoted']} | {p['actual']} |\n" for p in problems)
    else:
        md += "Every value the LLM quoted matches the data.\n"
    md += f"\n## Consistency\n\n{same} of {total} alerts appeared in all {args.runs} run(s).\n"
    md += "\n## Worth noting (run 1, for a human to judge)\n\n"
    md += "".join(f"- {f.patient_id} {f.date} {f.test_code}: {f.detail}\n" for f in worth_noting) or "None.\n"
    md += "\n## Every finding (run 1)\n\n| Patient | Date | Test | Kind | LLM's explanation |\n|---|---|---|---|---|\n"
    md += "".join(f"| {f.patient_id} | {f.date} | {f.test_code} | {f.rule} | {f.detail} |\n" for f in first)
    (EVAL_DIR / f"change_detection_llm_{safe(model)}_{name}.md").write_text(md, encoding="utf-8")

    summaries.append({"heading": heading, "report": report, "problems": len(problems),
                      "checked": len(all_findings), "consistency": f"{same}/{total}",
                      "worth_noting": len(worth_noting), "cost": f"${cost:.3f}", "time": time_text,
                      "time": time_text, "failed": f"{failed} of {calls}"})

# ---- 3. The comparison table ----------------------------------------------------

def row(label, rules, *llm):
    """One Markdown table row: measure | rules | each LLM variant."""
    return f"| {label} | {rules} | " + " | ".join(str(x) for x in llm) + " |"


# Small helpers that format a ChangeReport's numbers for the table
s = summaries
caught = lambda r: f"{r.caught_exact.correct}/{r.caught_exact.total}"
near = lambda r: f"{r.caught_near.correct}/{r.caught_near.total}"
per_report = lambda r: f"{r.alerts} ({r.alerts / r.reports:.1f} per report)"

lines = [
    "# Change detection: rules vs LLMs", "",
    f"Scored against the {rule_report.caught_exact.total} changes built into the synthetic stories. "
    f"Temperature 0, {args.runs} run(s) per variant; scores are from run 1.", "",
    # Header row built from the variant headings, so adding a variant adds a column
    "| Measure | Rules (code) | " + " | ".join(x["heading"] for x in s) + " |",
    "|---|---|" + "---|" * len(s),
    row("Built-in changes caught (same report)", caught(rule_report), *(caught(x["report"]) for x in s)),
    row("Caught within one report", near(rule_report), *(near(x["report"]) for x in s)),
    row("Alerts raised", per_report(rule_report), *(per_report(x["report"]) for x in s)),
    row("Other alerts (need a human look)", len(rule_report.other_alerts),
        *(len(x["report"].other_alerts) for x in s)),
    row("Extra 'worth noting' observations", "not possible", *(x["worth_noting"] for x in s)),
    row("Wrong or invented numbers", "0 (by construction)",
        *(f"{x['problems']} of {x['checked']} findings" for x in s)),
    row("Same alerts every run", "always", *(x["consistency"] for x in s)),
    row("Cost", "$0", *(x["cost"] for x in s)),
    row("Time", "instant", *(x["time"] for x in s)),
    row("Answers cut off (model looped)", "never", *(x["failed"] for x in s)),
    "",
    "Details: `change_detection_rules.md` and `change_detection_llm_<model>_<variant>.md`.",
]
(EVAL_DIR / "change_detection_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n" + "\n".join(lines[4:16]))      # print just the table
print(f"\nReports saved in {EVAL_DIR}")