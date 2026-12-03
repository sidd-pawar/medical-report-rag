"""
show_chunks.py - shows how the documents are cut into chunks, by both methods.

Run from the project folder:
    python scripts/show_chunks.py                          # summary for all documents
    python scripts/show_chunks.py --doc P001-LAB-2025-01-02  # every chunk of one document
"""

import argparse
from collections import Counter

from medrag.chunking import document_chunks, fixed_chunks
from medrag.config import DATA_DIR
from medrag.parsing import load_documents

parser = argparse.ArgumentParser(description="Show how documents are chunked")
parser.add_argument("--doc", help="a document ID, e.g. P001-NOTE-2023-07-25")
args = parser.parse_args()

docs = load_documents(DATA_DIR / "synthetic" / "patients")
methods = {"fixed-size": fixed_chunks, "document-aware": document_chunks}

if args.doc:
    doc = next((d for d in docs if d.doc_id == args.doc), None)
    if doc is None:
        raise SystemExit(f"No document {args.doc}. IDs look like P001-LAB-2025-01-02.")
    for name, method in methods.items():
        print(f"\n==================== {name} ====================")
        for c in method(doc):
            print(f"\n--- {c.chunk_id}  [{c.section or 'no section'}]  {len(c.text)} characters")
            print(c.text)
else:
    print(f"{len(docs)} documents\n")
    print(f"{'Method':<16} {'Chunks':>6} {'Avg chars':>10}   Chunks per document type")
    for name, method in methods.items():
        chunks = [c for d in docs for c in method(d)]
        by_type = Counter(c.doc_type for c in chunks)
        per_type = ", ".join(f"{t} {n}" for t, n in sorted(by_type.items()))
        average = sum(len(c.text) for c in chunks) / len(chunks)
        print(f"{name:<16} {len(chunks):>6} {average:>10.0f}   {per_type}")
    print("\nSee one document's chunks with:  python scripts/show_chunks.py --doc P001-LAB-2025-01-02")