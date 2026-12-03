# Retrieval evaluation

Does search find the document that answers the question? Recall@k = share of questions with a correct document in the top k; MRR = 1 / position of the first correct document, averaged (1.0 = always first).

## From the answer key (68 questions)

| Setup | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Fixed chunks, semantic | 53% | 93% | 0.68 |
| Document-aware chunks, semantic | 75% | 100% | 0.85 |
| Document-aware chunks, keyword (BM25) | 85% | 100% | 0.92 |
| Document-aware chunks, hybrid | 90% | 100% | 0.95 |

MRR by question type (number of questions in brackets):

| Setup | dose_change (3) | lab_value (32) | medicine_start (8) | medicine_stop (1) | plan (12) | visit_reason (12) |
|---|---|---|---|---|---|---|
| Fixed chunks, semantic | 0.58 | 0.63 | 0.94 | 1.00 | 0.67 | 0.67 |
| Document-aware chunks, semantic | 1.00 | 0.93 | 0.88 | 1.00 | 0.68 | 0.73 |
| Document-aware chunks, keyword (BM25) | 0.53 | 0.98 | 0.88 | 1.00 | 0.94 | 0.82 |
| Document-aware chunks, hybrid | 1.00 | 0.97 | 0.88 | 1.00 | 0.92 | 0.96 |

Missed by the best setup (Document-aware chunks, hybrid): 0

