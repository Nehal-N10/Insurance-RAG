"""Phase 4: embed chunks, build FAISS (dense) + BM25 (keyword) indexes."""
import json
import os
import re
from functools import lru_cache

import numpy as np
import faiss
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNKS_PATH = "../data/sample_policy_tagged.json"
INDEX_DIR = "../data/index"

OPTIONAL = re.compile(r"optional|additional premium|extra premium|opt(?:ed)? for|if opted", re.I)
OPTIONAL_TYPES = {"coverage", "rider_addon"}

STOP = {"the", "a", "an", "of", "for", "is", "are", "to", "in", "and", "or", "how", "what", "does", "do",
        "be", "on", "by", "with", "this", "that", "long"}
_stemmer = PorterStemmer()

# BM25 tokenization:  plain = words only | stem = stems only | dual = each word AND its stem
# dual keeps exact-word matches strong while still letting alcohol match alcoholism.
# Override without editing code:  BM25_MODE=plain python run_eval.py ...
BM25_MODE = os.environ.get("BM25_MODE", "dual")


@lru_cache(maxsize=None)
def stem(token):
    return _stemmer.stem(token)


def tokenize(text):
    """Lowercase words minus stopwords, optionally with stems (see BM25_MODE)."""
    words = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]
    if BM25_MODE == "plain":
        return words
    if BM25_MODE == "stem":
        return [stem(t) for t in words]
    out = []
    for t in words:                      # dual: the word itself, plus its stem when different
        out.append(t)
        st = stem(t)
        if st != t:
            out.append(st)
    return out


def add_flags(chunks):
    for c in chunks:
        c["is_optional"] = (
            c.get("clause_type") in OPTIONAL_TYPES
            and bool(OPTIONAL.search(c["text"]))
        )
    return chunks


class PolicyIndex:
    def __init__(self, chunks, embeddings=None):
        self.chunks = chunks
        self.model = SentenceTransformer(EMBED_MODEL)
        if embeddings is None:
            embeddings = self.model.encode(
                [c["text"] for c in chunks],
                normalize_embeddings=True, batch_size=32, show_progress_bar=True,
            )
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.faiss = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.faiss.add(self.embeddings)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def dense_search(self, query, k=5):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, idx = self.faiss.search(np.asarray(q, dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0])]

    def bm25_search(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, directory=INDEX_DIR):
        os.makedirs(directory, exist_ok=True)
        np.save(f"{directory}/embeddings.npy", self.embeddings)
        with open(f"{directory}/chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

    @classmethod
    def load(cls, directory=INDEX_DIR):
        with open(f"{directory}/chunks.json", encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks, embeddings=np.load(f"{directory}/embeddings.npy"))


TESTS = [
    "Is dental treatment covered?",
    "waiting period for pre-existing diseases",
    "how long is the free look period",
    "documents needed to submit a claim",
    "Excl01",
]


def pages_label(c):
    pages = c.get("pages") or [c["page"]]
    return f"{pages[0]}" if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"


def show(index, label, hits):
    print(f"  {label}")
    for i, s in hits:
        c = index.chunks[i]
        body = c["text"][len(c["heading"]):].strip()[:80].replace("\n", " ")
        print(f"    {s:6.3f} p.{pages_label(c):<5} [{c.get('clause_type')}] {c['heading'][:35]} | {body}")


if __name__ == "__main__":
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = add_flags(json.load(f))

    index = PolicyIndex(chunks)
    index.save()
    print(f"\nIndexed {len(chunks)} chunks | dim {index.embeddings.shape[1]} "
          f"| optional-flagged: {sum(c['is_optional'] for c in chunks)} "
          f"| spanning pages: {sum(len(c.get('pages', [])) > 1 for c in chunks)}")

    for q in TESTS:
        print(f"\nQ: {q}")
        show(index, "dense", index.dense_search(q, 3))
        show(index, "bm25 ", index.bm25_search(q, 3))