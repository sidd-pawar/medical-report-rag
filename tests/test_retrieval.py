"""
test_retrieval.py - checks embedding, caching, semantic search, keyword search (BM25) and
hybrid search, using a fake embedder (no OpenAI calls, no cost).

The fake embedder turns a text into word counts: two texts that share words get similar
vectors. That's a crude stand-in for real meaning-based embeddings, but enough to check
that the index ranks, filters and caches correctly.
"""

import re

import numpy as np
import pytest

from medrag.chunking import Chunk
from medrag.retrieval import (BM25Index, SearchResult, VectorIndex, embed_texts,
                              reciprocal_rank_fusion, tokenize)

VOCABULARY = ["kidney", "egfr", "creatinine", "thyroid", "tsh", "cholesterol", "ldl",
              "statin", "glucose", "hba1c", "metformin", "plan", "dietitian"]


def fake_embedder(calls: list):
    """An embedder that counts vocabulary words, and records every text it is asked for."""
    def embed(texts):
        calls.extend(texts)
        vectors = []
        for text in texts:
            words = re.findall(r"[a-z0-9]+", text.lower())
            # +0.01 everywhere so no vector is all zeros (which has no direction)
            vectors.append([words.count(w) + 0.01 for w in VOCABULARY])
        return vectors
    return embed


def chunk(n, patient, text):
    """A minimal chunk for tests."""
    return Chunk(f"{patient}-NOTE-2024-01-0{n}#1", f"{patient}-NOTE-2024-01-0{n}", patient,
                 "clinic_note", f"2024-01-0{n}", 1, "Plan", text)


CHUNKS = [chunk(1, "P001", "Kidney function: eGFR 51, creatinine 139."),
          chunk(2, "P001", "HbA1c 7.4 and fasting glucose 7.0. Continue metformin."),
          chunk(3, "P001", "Plan: referred to a dietitian."),
          chunk(4, "P002", "Kidney function: eGFR 88, creatinine 80."),     # another patient
          chunk(5, "P002", "LDL cholesterol 3.2; statin dose increased.")]


@pytest.fixture
def index(tmp_path):
    vectors = embed_texts([c.text for c in CHUNKS], tmp_path / "emb.npz", embedder=fake_embedder([]))
    return VectorIndex(CHUNKS, vectors), tmp_path / "emb.npz"


def ask(index_and_cache, question, patient, k=3):
    index, cache = index_and_cache
    query = embed_texts([question], cache, embedder=fake_embedder([]))[0]
    return index.search(query, patient, k=k)


# =============================================================================
# CACHING
# =============================================================================

def test_each_text_is_embedded_only_once(tmp_path):
    calls = []
    cache = tmp_path / "emb.npz"
    embed_texts(["eGFR 51", "TSH 9.8"], cache, embedder=fake_embedder(calls))
    embed_texts(["eGFR 51", "TSH 9.8", "LDL 2.0"], cache, embedder=fake_embedder(calls))
    assert calls == ["eGFR 51", "TSH 9.8", "LDL 2.0"]       # the repeats came from the cache


def test_cached_vectors_come_back_unchanged_and_in_order(tmp_path):
    cache = tmp_path / "emb.npz"
    first = embed_texts(["kidney", "thyroid"], cache, embedder=fake_embedder([]))
    again = embed_texts(["thyroid", "kidney"], cache, embedder=fake_embedder([]))
    assert np.allclose(first[0], again[1]) and np.allclose(first[1], again[0])


def test_a_changed_text_gets_a_new_embedding(tmp_path):
    calls = []
    cache = tmp_path / "emb.npz"
    embed_texts(["eGFR 51"], cache, embedder=fake_embedder(calls))
    embed_texts(["eGFR 52"], cache, embedder=fake_embedder(calls))
    assert calls == ["eGFR 51", "eGFR 52"]


# =============================================================================
# SEARCH
# =============================================================================

def test_most_relevant_chunk_comes_first(index):
    results = ask(index, "How is my kidney function? eGFR?", "P001")
    assert results[0].chunk.doc_id == "P001-NOTE-2024-01-01"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_search_never_returns_another_patients_chunks(index):
    # The question matches P002's statin chunk word for word, but we search as P001
    results = ask(index, "LDL cholesterol 3.2; statin dose increased.", "P001", k=10)
    assert results and all(r.chunk.patient_id == "P001" for r in results)


def test_search_requires_a_patient(index):
    with pytest.raises(ValueError):
        ask(index, "kidney", "")


def test_k_limits_the_number_of_results(index):
    assert len(ask(index, "kidney", "P001", k=2)) == 2
    assert len(ask(index, "kidney", "P001", k=10)) == 3      # P001 only has 3 chunks


def test_chunks_and_vectors_must_match():
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, np.ones((2, 3)))


# =============================================================================
# KEYWORD SEARCH (BM25)
# =============================================================================

def test_tokenize_keeps_decimals_and_lowercases():
    assert tokenize("eGFR: 51 mL/min, HbA1c 7.4%") == ["egfr", "51", "ml", "min", "hba1c", "7.4"]


def test_bm25_finds_the_exact_words():
    results = BM25Index(CHUNKS).search("metformin", "P001")
    assert [r.chunk.doc_id for r in results] == ["P001-NOTE-2024-01-02"]   # no other chunk has it


def test_bm25_rare_words_count_more_than_common_ones():
    # "kidney" is in 2 chunks, "dietitian" in 1: a chunk with the rare word should win
    index = BM25Index(CHUNKS)
    results = index.search("kidney dietitian", "P001")
    assert results[0].chunk.doc_id == "P001-NOTE-2024-01-03"


def test_bm25_never_returns_another_patients_chunks():
    results = BM25Index(CHUNKS).search("LDL cholesterol statin", "P001")
    assert all(r.chunk.patient_id == "P001" for r in results)
    with pytest.raises(ValueError):
        BM25Index(CHUNKS).search("kidney", "")


# =============================================================================
# HYBRID (RECIPROCAL RANK FUSION)
# =============================================================================

def results(*indexes):
    """SearchResults for CHUNKS at the given positions, in that order."""
    return [SearchResult(CHUNKS[i], 1.0) for i in indexes]


def test_fusion_rewards_chunks_high_in_both_rankings():
    semantic, keyword = results(0, 1, 2), results(1, 3, 0)
    fused = [r.chunk.chunk_id for r in reciprocal_rank_fusion([semantic, keyword], k=4)]
    # 1 is 2nd + 1st, 0 is 1st + 3rd, 3 and 2 appear once each
    assert fused == [CHUNKS[1].chunk_id, CHUNKS[0].chunk_id, CHUNKS[3].chunk_id, CHUNKS[2].chunk_id]


def test_fusion_scores_follow_the_formula():
    fused = reciprocal_rank_fusion([results(0), results(0)], k=1)
    assert fused[0].score == pytest.approx(2 / 61)