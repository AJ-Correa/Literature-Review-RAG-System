"""Search the chunks of one review: dense (FAISS), BM25, or both combined.

    python -m litrag.search reviews/neural-vrp                      # build the index (local only)
    python -m litrag.search reviews/neural-vrp "a question" [--mode dense|bm25|hybrid]
"""
import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def words(text):
    return re.findall(r"\w+", text.lower())


class BM25(BM25Okapi):
    def _calc_idf(self, nd):
        # the library's formula goes negative for words in over half of the chunks, and its fix ranks "the" above "vehicle"
        self.idf = {w: math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5)) for w, n in nd.items()}


def stamp(review, cfg):
    """What an index was built from: another model or other chunks make it invalid."""
    return f"{cfg['embedding_model']} {hashlib.sha1((review / 'local' / 'chunks.parquet').read_bytes()).hexdigest()}"


def fuse(rankings, k=60):
    """Reciprocal rank fusion: each list gives 1 / (k + rank), so the two score scales never mix."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def build(review, cfg):
    chunks = pd.read_parquet(review / "local" / "chunks.parquet")
    model = SentenceTransformer(cfg["embedding_model"])
    vectors = model.encode(list(chunks.text), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search: fast enough for tens of thousands of chunks
    index.add(np.asarray(vectors, dtype="float32"))
    faiss.write_index(index, str(review / "local" / "chunks.faiss"))
    (review / "local" / "chunks.faiss.txt").write_text(stamp(review, cfg), encoding="utf8")
    print(f"{index.ntotal} chunks indexed")


class Searcher:
    def __init__(self, review, cfg):
        self.cfg = cfg["retrieval"]
        built_from = review / "local" / "chunks.faiss.txt"
        if not built_from.exists() or built_from.read_text(encoding="utf8") != stamp(review, cfg):
            raise SystemExit(f"The index is missing or out of date. Build it: python -m litrag.search {review}")
        self.chunks = pd.read_parquet(review / "local" / "chunks.parquet")
        self.index = faiss.read_index(str(review / "local" / "chunks.faiss"))
        self.model = SentenceTransformer(cfg["embedding_model"])
        self.bm25 = BM25([words(t) for t in self.chunks.text])

    def dense(self, query, n):
        vector = self.model.encode([self.cfg["query_prefix"] + query], normalize_embeddings=True)
        return self.index.search(np.asarray(vector, dtype="float32"), n)[1][0].tolist()

    def sparse(self, query, n):
        scores = self.bm25.get_scores(words(query))
        return [i for i in np.argsort(-scores, kind="stable")[:n].tolist() if scores[i] > 0]

    def search(self, query, mode=None, top_k=None):
        """The best chunks, at most `max_per_paper` from each paper."""
        mode, n = mode or self.cfg["mode"], self.cfg["candidates"]
        found = {"dense": lambda: self.dense(query, n), "bm25": lambda: self.sparse(query, n),
                 "hybrid": lambda: fuse([self.dense(query, n), self.sparse(query, n)])}[mode]()
        hits = self.chunks.iloc[found]
        return hits[hits.groupby("paper_id").cumcount() < self.cfg["max_per_paper"]].head(top_k or self.cfg["top_k"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path, help="folder that litrag.chunk has already filled")
    ap.add_argument("question", nargs="?", help="leave out to build the index")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], help="default: the one in config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    sys.stdout.reconfigure(errors="replace")  # paper text has symbols a Windows terminal cannot print
    if not args.question:
        return build(args.review, cfg)
    for h in Searcher(args.review, cfg).search(args.question, args.mode).itertuples():
        body = " ".join(h.text.split("\n", 1)[1].split())
        print(f"\n[{h.paper_id}] {h.section}{f', p. {h.page}' if h.page else ''}\n  {body[:220]}")


if __name__ == "__main__":
    main()
