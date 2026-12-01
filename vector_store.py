"""Embeddings and FAISS search.

An embedding turns text into a list of numbers so that texts with similar meaning end up
close together. FAISS is the library that finds the closest ones quickly.
"""

import re
import zlib
from dataclasses import dataclass

import faiss
import numpy as np

import config
from pdf_processor import Chunk, ProcessedDocument


def load_embedder(backend="transformer"):
    if backend == "hashing":
        return HashingEmbedder()
    # imported here because it takes a few seconds to load
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL_NAME)


_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "it", "this", "that", "what", "which", "who", "how", "do", "does",
    "i", "you", "we", "they", "with", "as", "at", "by", "from", "about",
}


class HashingEmbedder:
    """Cheap fallback that only matches shared words, it has no idea about meaning.
    Used in the tests and as an offline backup, don't expect good search from it."""

    def __init__(self, dim=512):
        self.dim = dim

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word in _STOPWORDS or len(word) < 2:
                    continue
                # crc32 instead of hash() because hash() changes between runs
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        out = np.sqrt(out)
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-9)
        return out


@dataclass
class SearchHit:
    chunk: Chunk
    score: float    # cosine similarity, about 1 = same meaning, about 0 = unrelated


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self._chunks_by_doc = {}
        self._vectors_by_doc = {}
        self._pages_by_doc = {}
        self._index = None
        self._all_chunks = []

    def add_document(self, doc: ProcessedDocument, progress=None):
        if not doc.chunks:
            raise ValueError("document has no chunks")

        texts = [c.text for c in doc.chunks]
        batches = []
        step = 64
        for i in range(0, len(texts), step):
            batches.append(
                self.embedder.encode(texts[i:i + step], normalize_embeddings=True,
                                     show_progress_bar=False)
            )
            if progress:
                progress(min(i + step, len(texts)) / len(texts))

        # same name = replace the old version
        self._chunks_by_doc[doc.name] = list(doc.chunks)
        self._vectors_by_doc[doc.name] = np.vstack(batches).astype("float32")
        self._pages_by_doc[doc.name] = doc.page_count
        self._rebuild()

    def remove_document(self, name):
        for d in (self._chunks_by_doc, self._vectors_by_doc, self._pages_by_doc):
            d.pop(name, None)
        self._rebuild()

    def clear(self):
        self._chunks_by_doc.clear()
        self._vectors_by_doc.clear()
        self._pages_by_doc.clear()
        self._rebuild()

    def _rebuild(self):
        # FAISS can't easily delete single vectors, but rebuilding is instant at this size
        self._all_chunks = [c for chunks in self._chunks_by_doc.values() for c in chunks]
        if not self._all_chunks:
            self._index = None
            return
        matrix = np.vstack(list(self._vectors_by_doc.values())).astype("float32")
        index = faiss.IndexFlatIP(matrix.shape[1])  # inner product = cosine, vectors are normalised
        index.add(matrix)
        self._index = index

    def search(self, query, k=config.TOP_K, min_score=0.0):
        if self._index is None or not query.strip():
            return []
        q = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        scores, ids = self._index.search(np.asarray(q, dtype="float32"),
                                         min(k, len(self._all_chunks)))
        return [
            SearchHit(self._all_chunks[i], float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1 and s >= min_score
        ]

    @property
    def document_names(self):
        return list(self._chunks_by_doc)

    def stats(self):
        return {
            "documents": len(self._chunks_by_doc),
            "chunks": len(self._all_chunks),
            "pages": sum(self._pages_by_doc.values()),
        }
