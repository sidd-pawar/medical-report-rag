"""
search.py - asks a question of one patient's documents and shows the best-matching chunks.

Run from the project folder:
    python scripts/search.py "What did the doctor say about my kidneys?" --patient P001
    python scripts/search.py "When was the statin dose changed?" --patient P002 --chunks fixed

The first run embeds every chunk (both methods, a few hundred short texts: well under
1 US cent). After that the embeddings come from the cache, and only a new question is
sent to OpenAI.
"""

import argparse

from medrag.chunking import document_chunks, fixed_chunks
from medrag.config import DATA_DIR, EMBEDDING_MODEL
from medrag.parsing import load_documents
from medrag.retrieval import VectorIndex, embed_texts

CACHE_FILE = DATA_DIR / "llm_cache" / "embeddings" / f"{EMBEDDING_MODEL}.npz"

parser = argparse.ArgumentParser(description="Search one patient's documents")
parser.add_argument("question", help="the question, in quotes")
parser.add_argument("--patient", required=True, help="patient ID, e.g. P001")
parser.add_argument("--chunks", choices=["document", "fixed"], default="document",
                    help="which chunking method to search (default: document)")
parser.add_argument("-k", type=int, default=5, help="how many results to show")
args = parser.parse_args()

docs = load_documents(DATA_DIR / "synthetic" / "patients")
make_chunks = document_chunks if args.chunks == "document" else fixed_chunks
chunks = [c for d in docs for c in make_chunks(d)]

# Build the index (embeddings come from the cache after the first run)
index = VectorIndex(chunks, embed_texts([c.text for c in chunks], CACHE_FILE))
query = embed_texts([args.question], CACHE_FILE)[0]

print(f'\n"{args.question}"  (patient {args.patient}, {args.chunks} chunks)\n')
for rank, hit in enumerate(index.search(query, args.patient, k=args.k), start=1):
    c = hit.chunk
    print(f"{rank}. score {hit.score:.3f}   {c.chunk_id}   [{c.section or 'no section'}]")
    print("   " + c.text.replace("\n", "\n   "))
    print()