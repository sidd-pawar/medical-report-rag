"""
retrieval.py - finds the chunks most relevant to a question, within one patient's documents.

Three ways to search, compared in scripts/evaluate_retrieval.py:
    VectorIndex             meaning-based ("semantic") search with embeddings
    BM25Index               keyword search: shared words, rare words counting most
    reciprocal_rank_fusion  "hybrid": merges the rankings of the other two

How meaning-based ("semantic") search works:
    1. EMBED     An embedding model turns each chunk into a list of 1,536 numbers (a
                 "vector") that captures its meaning. Texts about similar things get
                 similar vectors, even with different words: "kidney function" and
                 "eGFR dropped" end up close together.
    2. INDEX     All chunk vectors are kept in one numpy array.
    3. SEARCH    The question is embedded the same way, and compared with every chunk
                 of that patient using cosine similarity (how closely two vectors point
                 the same way: 1 = same meaning, 0 = unrelated). The highest scores win.

With a few hundred chunks, comparing the question with all of them takes well under a
millisecond, so a plain numpy array is enough. Vector databases (Chroma, Qdrant, pgvector)
do the same job with clever shortcuts that only matter at millions of chunks.

Privacy: every search must name a patient, and only that patient's chunks are scored.
Another patient's documents can never appear in the results.

Embeddings are cached in one file per model (data/llm_cache/embeddings/), so each text is
only sent to OpenAI once, and anyone can rebuild the index without an API key.
"""

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .chunking import Chunk
from .config import EMBEDDING_MODEL, get_api_key

# An Embedder takes a list of texts and returns one vector (list of numbers) per text.
# The real one calls OpenAI; tests pass in a fake one.
Embedder = Callable[[list[str]], list[list[float]]]


# =============================================================================
# 1. EMBEDDING (cached)
# =============================================================================

def openai_embedder(model: str = EMBEDDING_MODEL, batch_size: int = 256) -> Embedder:
    """
    Create an embedder that calls OpenAI's embedding API.

    Args:
        model:      e.g. "text-embedding-3-small" (1,536 numbers per text).
        batch_size: How many texts to send per request (the API accepts many at once,
                    which is much faster than one request per text).
    """
    from openai import OpenAI   # imported here so tests don't need the OpenAI package set up

    client = OpenAI(api_key=get_api_key())

    def embed(texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), batch_size):
            response = client.embeddings.create(model=model, input=texts[start:start + batch_size])
            vectors += [item.embedding for item in response.data]   # same order as the input
        return vectors

    return embed


def _key(model: str, text: str) -> str:
    """A short fingerprint of a text, used as its cache key. The same text always gets
    the same key, and any change to the text (or the model) gives a different one."""
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()[:20]


def embed_texts(texts: list[str], cache_file: Path, model: str = EMBEDDING_MODEL,
                embedder: Embedder | None = None) -> np.ndarray:
    """
    Get the embedding of every text, calling the model only for texts not yet cached.

    Args:
        texts:      The texts to embed (chunks or questions).
        cache_file: A .npz file holding every embedding made so far with this model.
        model:      The embedding model.
        embedder:   A fake embedder for tests. None = OpenAI (only created if needed).

    Returns:
        A numpy array with one row per text, in the same order as `texts`.
    """
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        saved = np.load(cache_file)                  # .npz: a zip of named numpy arrays
        cache = dict(zip(saved["keys"], saved["vectors"]))

    # dict.fromkeys removes repeated texts while keeping their order
    missing = [t for t in dict.fromkeys(texts) if _key(model, t) not in cache]
    if missing:
        vectors = (embedder or openai_embedder(model))(missing)
        for text, vector in zip(missing, vectors):
            cache[_key(model, text)] = np.asarray(vector, dtype=np.float32)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, keys=np.array(list(cache)),
                            vectors=np.stack(list(cache.values())))

    return np.stack([cache[_key(model, t)] for t in texts])


# =============================================================================
# 2 + 3. THE INDEX AND SEARCH
# =============================================================================

@dataclass(frozen=True)
class SearchResult:
    """One search hit: the chunk, and how well it matched (higher = better)."""
    chunk: Chunk
    score: float


class VectorIndex:
    """
    All chunks and their embeddings, ready to search.

    Example:
        index = VectorIndex(chunks, embed_texts([c.text for c in chunks], cache_file))
        question = embed_texts(["What did the doctor say about my kidneys?"], cache_file)[0]
        for hit in index.search(question, patient_id="P001", k=5):
            print(hit.score, hit.chunk.chunk_id)
    """

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        """
        Args:
            chunks:  The chunks, in any order.
            vectors: Their embeddings, one row per chunk, in the same order.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        # Scale every vector to length 1 once, so cosine similarity becomes a simple
        # dot product (multiply matching numbers and add them up)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.patients = np.array([c.patient_id for c in chunks])

    def search(self, query_vector: np.ndarray, patient_id: str, k: int = 5) -> list[SearchResult]:
        """
        Find the k chunks of one patient most similar to the query.

        Args:
            query_vector: The question's embedding.
            patient_id:   Whose documents to search. Required: searching everyone's
                          documents at once is not allowed.
            k:            How many results to return.

        Returns:
            Up to k SearchResults, best match first.
        """
        if not patient_id:
            raise ValueError("A patient_id is required: search never crosses patients")
        rows = np.flatnonzero(self.patients == patient_id)       # this patient's chunks only
        query = query_vector / np.linalg.norm(query_vector)
        scores = self.vectors[rows] @ query                        # cosine similarity per chunk
        best = np.argsort(-scores)[:k]                             # highest scores first
        return [SearchResult(self.chunks[rows[i]], float(scores[i])) for i in best]


# =============================================================================
# KEYWORD SEARCH (BM25)
# =============================================================================

def tokenize(text: str) -> list[str]:
    """
    Split text into lowercase words and numbers, e.g.
        "eGFR: 51 mL/min (flagged low)" -> ["egfr", "51", "ml", "min", "flagged", "low"]
    Decimal numbers stay whole ("7.4"), because the exact value can matter.
    """
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


class BM25Index:
    """
    Keyword search with BM25, the classic ranking formula behind most search engines.

    For each word the question and a chunk share, the chunk earns points:
        - more points if the word is RARE across all chunks ("potassium" beats "result"),
          measured by its IDF (inverse document frequency);
        - more points the more often the word appears in the chunk, but with diminishing
          returns (controlled by k1);
        - slightly fewer points in long chunks, which contain many words by chance
          (controlled by b).
    Unlike semantic search it only sees exact words: "kidney" won't match "renal". But
    it is very precise for names, numbers and dates, which semantic search can blur.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        """
        Args:
            chunks: The chunks to search.
            k1, b:  The standard BM25 settings (these defaults are the usual choice).
        """
        self.chunks, self.k1, self.b = chunks, k1, b
        self.words = [Counter(tokenize(c.text)) for c in chunks]          # word counts per chunk
        self.lengths = [sum(w.values()) for w in self.words]
        self.average_length = sum(self.lengths) / len(chunks)
        # In how many chunks does each word appear?
        appears_in = Counter(word for w in self.words for word in w)
        n = len(chunks)
        self.idf = {word: math.log(1 + (n - df + 0.5) / (df + 0.5)) for word, df in appears_in.items()}
        self.rows_by_patient: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.rows_by_patient[c.patient_id].append(i)

    def search(self, question: str, patient_id: str, k: int = 5) -> list[SearchResult]:
        """
        Find the k chunks of one patient with the highest BM25 score.

        Args:
            question:   The question text.
            patient_id: Whose documents to search (required, as for VectorIndex).
            k:          How many results to return.

        Returns:
            Up to k SearchResults, best first. Chunks sharing no words score 0 and are left out.
        """
        if not patient_id:
            raise ValueError("A patient_id is required: search never crosses patients")
        query = set(tokenize(question))
        scored = []
        for i in self.rows_by_patient.get(patient_id, []):
            counts, length = self.words[i], self.lengths[i]
            score = 0.0
            for word in query & counts.keys():
                tf = counts[word]
                score += self.idf[word] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.average_length))
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [SearchResult(self.chunks[i], score) for score, i in scored[:k]]


# =============================================================================
# HYBRID SEARCH (Reciprocal Rank Fusion)
# =============================================================================

def reciprocal_rank_fusion(rankings: list[list[SearchResult]], k: int = 5,
                           constant: int = 60) -> list[SearchResult]:
    """
    Merge several rankings of the same chunks into one.

    Each chunk earns 1 / (constant + its position) from every ranking it appears in, and
    the points are added up. A chunk near the top of BOTH lists beats one that is first
    in only one. Only positions are used, not the original scores, so rankings on
    different scales (cosine similarity vs BM25 points) can be combined fairly.

    Args:
        rankings: Ranked results from different searches, e.g. [semantic, keyword].
        k:        How many merged results to return.
        constant: The standard value 60 stops the very top positions from dominating.

    Returns:
        Up to k SearchResults, best first; score = the fused points.

    Example (positions):
        semantic: A, B, C      keyword: B, D, A
        B = 1/62 + 1/61 = 0.0325    A = 1/61 + 1/63 = 0.0323    ->  B, A, D, C
    """
    points: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for position, result in enumerate(ranking, start=1):
            points[result.chunk.chunk_id] += 1 / (constant + position)
            chunks[result.chunk.chunk_id] = result.chunk
    best = sorted(points, key=lambda chunk_id: points[chunk_id], reverse=True)[:k]
    return [SearchResult(chunks[chunk_id], points[chunk_id]) for chunk_id in best]