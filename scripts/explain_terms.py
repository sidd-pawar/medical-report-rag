"""
explain_terms.py - writes a plain-English explanation for every term in the glossary
(lab tests, conditions and medicines) and saves them for the app.

Run from the project folder:
    python scripts/explain_terms.py --limit 3      # try it on the first 3 terms
    python scripts/explain_terms.py                # all 29 terms

Every answer is cached in data/llm_cache/glossary/, so re-running costs nothing. Writes:
    data/glossary/glossary.json   every term: category, test code, explanation, learn-more links
    eval/glossary.md              the same, as a page that's easy to read through and review
"""

import argparse
import json

from medrag.config import CHAT_MODEL, DATA_DIR, PROJECT_ROOT
from medrag.explain import explain_term
from medrag.glossary import GLOSSARY

CACHE = DATA_DIR / "llm_cache" / "glossary"
OUT_JSON = DATA_DIR / "glossary" / "glossary.json"
OUT_MD = PROJECT_ROOT / "eval" / "glossary.md"

parser = argparse.ArgumentParser(description="Write plain-English explanations of medical terms")
parser.add_argument("--limit", type=int, help="only the first N terms")
args = parser.parse_args()

terms = GLOSSARY[: args.limit] if args.limit else GLOSSARY

entries = []
for term in terms:
    print(f"  {term.term}...", end=" ", flush=True)
    text = explain_term(term, CACHE)
    # dict.fromkeys keeps each link once, in order (some terms share a page)
    links = list(dict.fromkeys(f.source for f in term.facts))
    entries.append({"term": term.term, "category": term.category, "code": term.code,
                    "explanation": text, "learn_more": links})
    print("done")

# For the app
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")

# For people: one section per term, with its learn-more links
lines = ["# Glossary", "",
         f"Plain-English explanations written by {CHAT_MODEL}. Learn-more links go to "
         "healthdirect, MedlinePlus or the NHS. Not reviewed by a medical professional.", ""]
for e in entries:
    links = ", ".join(f"[{i}]({url})" for i, url in enumerate(e["learn_more"], start=1))
    lines += [f"### {e['term']}", "", e["explanation"], "", f"Learn more: {links}", ""]
OUT_MD.write_text("\n".join(lines), encoding="utf-8")

print(f"\nSaved {len(entries)} explanations to {OUT_JSON}")
print(f"Readable version: {OUT_MD}")