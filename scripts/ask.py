"""
ask.py - asks a question about one patient's documents and prints the answer with its sources.

Run from the project folder:
    python scripts/ask.py "Why did my kidney results drop in January 2025?" --patient P001
    python scripts/ask.py "Why was my statin changed?" --patient P002 --show-passages

Each new question costs a fraction of a cent (one embedding and one gpt-4o-mini call);
asking the same question again is free (cached in data/llm_cache/answers/).
"""

import argparse

from medrag.chunking import document_chunks
from medrag.config import DATA_DIR, EMBEDDING_MODEL
from medrag.parsing import load_documents
from medrag.rag import HybridSearch, answer_question

CACHE_FILE = DATA_DIR / "llm_cache" / "embeddings" / f"{EMBEDDING_MODEL}.npz"
ANSWER_CACHE = DATA_DIR / "llm_cache" / "answers"

parser = argparse.ArgumentParser(description="Ask a question about a patient's documents")
parser.add_argument("question", help="the question, in quotes")
parser.add_argument("--patient", required=True, help="patient ID, e.g. P001")
parser.add_argument("--show-passages", action="store_true", help="also print every passage the LLM was given")
args = parser.parse_args()

docs = load_documents(DATA_DIR / "synthetic" / "patients")
search = HybridSearch([c for d in docs for c in document_chunks(d)], CACHE_FILE)
result = answer_question(args.question, args.patient, search, ANSWER_CACHE)

print(f"\nQ: {args.question}\n")
print(f"A: {result.answer.answer}\n")
if result.sources:
    print("Sources:")
    for n in sorted(set(result.answer.cited)):
        if 1 <= n <= len(result.passages):
            c = result.passages[n - 1]
            # The first line of every chunk says what it is and when
            print(f"  [{n}] {c.text.splitlines()[0]}  ({c.doc_id}, page {c.page})")
if result.problems:
    print("\nCitation problems found by the checker:")
    for p in result.problems:
        print(f"  - {p}")
if args.show_passages:
    print("\nPassages given to the LLM:")
    for n, c in enumerate(result.passages, start=1):
        print(f"\n[{n}] {c.text}")
print()