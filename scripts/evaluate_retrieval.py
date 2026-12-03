"""
evaluate_retrieval.py - scores every search setup on the same test questions.

Run from the project folder:
    python scripts/evaluate_retrieval.py

Setups compared (more are added as search improves):
    fixed chunks + semantic search
    document-aware chunks + semantic search
    document-aware chunks + keyword search (BM25)
    document-aware chunks + hybrid (semantic and keyword merged with Reciprocal Rank Fusion)

Questions:
    eval/retrieval_questions.csv          built from the answer key (written by this script,
                                          so you can read every question and its answer)
    eval/retrieval_questions_manual.csv   your own questions, in a patient's words
                                          (optional; scored separately)

The first run embeds the questions (a fraction of a cent); after that everything comes
from the cache. Writes eval/retrieval_report.md.
"""

import csv

from medrag.chunking import document_chunks, fixed_chunks
from medrag.config import DATA_DIR, EMBEDDING_MODEL, PROJECT_ROOT
from medrag.parsing import load_documents
from medrag.retrieval import BM25Index, VectorIndex, embed_texts, reciprocal_rank_fusion
from medrag.retrieval_eval import EvalQuestion, build_questions, score

GROUND_TRUTH = DATA_DIR / "synthetic" / "ground_truth"
CACHE_FILE = DATA_DIR / "llm_cache" / "embeddings" / f"{EMBEDDING_MODEL}.npz"
QUESTIONS_CSV = PROJECT_ROOT / "eval" / "retrieval_questions.csv"
MANUAL_CSV = PROJECT_ROOT / "eval" / "retrieval_questions_manual.csv"
REPORT_MD = PROJECT_ROOT / "eval" / "retrieval_report.md"
CHUNKS_PER_SEARCH = 30      # enough chunks to fill the top 5 with distinct documents


def read_csv(path):
    """Read a CSV file into a list of dicts, one per row."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---- 1. Questions ------------------------------------------------------------

docs = load_documents(DATA_DIR / "synthetic" / "patients")
questions = build_questions(docs, read_csv(GROUND_TRUTH / "medications.csv"),
                            read_csv(GROUND_TRUTH / "lab_results.csv"))

QUESTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
with QUESTIONS_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["patient_id", "kind", "question", "relevant_doc_ids"])
    for q in questions:
        writer.writerow([q.patient_id, q.kind, q.question, ";".join(sorted(q.relevant))])

# Your own questions (columns: patient_id, question, relevant_doc_ids separated by ";")
manual = []
if MANUAL_CSV.exists():
    manual = [EvalQuestion(r["patient_id"], r["question"],
                           frozenset(d.strip() for d in r["relevant_doc_ids"].split(";") if d.strip()),
                           "manual")
              for r in read_csv(MANUAL_CSV) if r["question"].strip()]

question_sets = {"From the answer key": questions}
if manual:
    question_sets["Written by hand"] = manual
print(f"{len(questions)} questions from the answer key, {len(manual)} written by hand")

# Embed every question once (cached), so each search setup reuses them
all_questions = [q.question for qs in question_sets.values() for q in qs]
question_vectors = dict(zip(all_questions, embed_texts(all_questions, CACHE_FILE)))


# ---- 2. Search setups --------------------------------------------------------

def chunks_for(make_chunks):
    """Every document's chunks, by one chunking method."""
    return [c for d in docs for c in make_chunks(d)]


def semantic_search(chunks):
    """A search function using meaning-based search."""
    index = VectorIndex(chunks, embed_texts([c.text for c in chunks], CACHE_FILE))
    return lambda question, patient: index.search(question_vectors[question], patient, k=CHUNKS_PER_SEARCH)


def keyword_search(chunks):
    """A search function using BM25 keyword search."""
    index = BM25Index(chunks)
    return lambda question, patient: index.search(question, patient, k=CHUNKS_PER_SEARCH)


def hybrid_search(chunks):
    """A search function that runs both searches and merges their rankings."""
    semantic, keyword = semantic_search(chunks), keyword_search(chunks)
    return lambda question, patient: reciprocal_rank_fusion(
        [semantic(question, patient), keyword(question, patient)], k=CHUNKS_PER_SEARCH)


fixed, document = chunks_for(fixed_chunks), chunks_for(document_chunks)
setups = {
    "Fixed chunks, semantic": semantic_search(fixed),
    "Document-aware chunks, semantic": semantic_search(document),
    "Document-aware chunks, keyword (BM25)": keyword_search(document),
    "Document-aware chunks, hybrid": hybrid_search(document),
}


# ---- 3. Score and report -----------------------------------------------------

lines = ["# Retrieval evaluation", "",
         "Does search find the document that answers the question? Recall@k = share of questions "
         "with a correct document in the top k; MRR = 1 / position of the first correct document, "
         "averaged (1.0 = always first).", ""]
best = {}
for set_name, qs in question_sets.items():
    results = {name: score(qs, search) for name, search in setups.items()}
    best[set_name] = max(results, key=lambda n: results[n].mrr)

    print(f"\n{set_name} ({len(qs)} questions)")
    print(f"  {'Setup':<40} {'Recall@1':>9} {'Recall@5':>9} {'MRR':>6}")
    lines += [f"## {set_name} ({len(qs)} questions)", "",
              "| Setup | Recall@1 | Recall@5 | MRR |", "|---|---|---|---|"]
    for name, s in results.items():
        print(f"  {name:<40} {s.recall_at_1:>9.0%} {s.recall_at_5:>9.0%} {s.mrr:>6.2f}")
        lines.append(f"| {name} | {s.recall_at_1:.0%} | {s.recall_at_5:.0%} | {s.mrr:.2f} |")

    # Per question type: where does each setup struggle? (MRR shows how high the answer
    # ranks, which matters even when it's always somewhere in the top 5)
    kinds = list(next(iter(results.values())).by_kind)
    counts = next(iter(results.values())).by_kind
    lines += ["", "MRR by question type (number of questions in brackets):", "",
              "| Setup | " + " | ".join(f"{k} ({counts[k][2]})" for k in kinds) + " |",
              "|---|" + "---|" * len(kinds)]
    for name, s in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{s.by_kind[k][1]:.2f}" for k in kinds) + " |")

    # The questions the best setup still misses
    s = results[best[set_name]]
    lines += ["", f"Missed by the best setup ({best[set_name]}): {len(s.misses)}", ""]
    for q, got in s.misses:
        lines.append(f"- {q.patient_id}: \"{q.question}\" wanted {', '.join(sorted(q.relevant))}; "
                     f"got {', '.join(got)}")
    lines.append("")

REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
print(f"\nQuestions: {QUESTIONS_CSV}\nReport: {REPORT_MD}")