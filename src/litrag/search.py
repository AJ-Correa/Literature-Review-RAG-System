"""Search the chunks of one review: dense (FAISS), BM25, or both combined.

    python -m litrag.search reviews/neural-vrp                      # build the index (local only)
    python -m litrag.search reviews/neural-vrp "a question" [--mode dense|bm25|hybrid]
"""
import argparse
import hashlib
import math
import re
import sys
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from litrag.ingest import norm, title_key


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


ACRONYM = r"[A-Z][\w-]*[A-Z0-9][\w-]*"
INTRODUCES = r"\b(?:propos|present|introduc|develop|call|nam|term|dub)\w*\b"


def paper_names(papers, extra):
    """{name: paper id} of the methods that papers introduce: "POMO: ..." in the title, "we propose ... (LEHD)" in the abstract."""
    everything = " ".join(papers.title + ". " + papers.abstract)
    used_by = Counter(w for t in papers.title + " " + papers.abstract for w in set(re.findall(ACRONYM, t)))
    in_title, in_abstract = {}, {}
    for p in papers.itertuples():
        m = re.match(r"([^:]{3,30}):\s", p.title)
        if m and len(m[1].split()) <= 3 and re.search(ACRONYM, m[1]):
            in_title.setdefault(m[1], set()).add(p.id)
        for pattern in (rf"{INTRODUCES}[^.]{{0,200}}?\(({ACRONYM})\)", rf"{INTRODUCES}\s+(?:the |an? )?({ACRONYM})"):
            for name in re.findall(pattern, p.abstract):
                if used_by[name] <= 10:  # more than that is a common term such as PPO or MILP
                    in_abstract.setdefault(name, set()).add(p.id)
    names = {n: next(iter(ids)) for found in (in_abstract, in_title) for n, ids in found.items() if len(ids) == 1} | extra
    # "pomo" also means POMO, but "goal" does not mean GOAL
    ordinary = set(re.findall(r"\b[a-z][\w-]*", everything))
    return names | {n.lower(): i for n, i in names.items() if not set(n.lower().split()) <= ordinary and n.lower() not in names}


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
        self.model = SentenceTransformer(cfg["embedding_model"], device="cpu")  # one question is quick; leaves the GPU to the LLM
        # reads question and chunk together, so it judges better than the two searches; on the GPU when there is one
        self.reranker = CrossEncoder(self.cfg["reranker"], max_length=512, model_kwargs={"dtype": "float16" if torch.cuda.is_available() else "float32"}) if self.cfg.get("reranker") else None
        self.bm25 = BM25([words(t) for t in self.chunks.text])
        self.papers = pd.read_parquet(review / "local" / "papers.parquet")
        self.names = paper_names(self.papers, self.cfg.get("names") or {})

    def without_names(self, question):
        """Inside a paper its own name is on every page and hides the words that matter."""
        for n in sorted(self.names, key=len, reverse=True):
            question = re.sub(rf"(?<![\w-]){re.escape(n)}(?![\w-])", " ", question)
        return question if words(question) else None

    def named(self, question):
        """Ids of the papers a question points to: by method name, full title, or "Kool et al. (2019)"."""
        found = [i for n, i in self.names.items() if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", question)]
        asked = title_key(question)
        found += [p.id for p in self.papers.itertuples() if len(p.title.split()) >= 4 and title_key(p.title) in asked]
        for name, year in re.findall(r"([^\W\d_][\w-]+) et al\.?,? ?\(?(\d{4})?", question):
            found += [p.id for p in self.papers.sort_values("cited_by_count", ascending=False).itertuples() if len(p.authors)
                      and norm(p.authors[0].split()[-1]) == norm(name) and year in ("", str(p.year))][:1]
        return list(dict.fromkeys(found))

    def dense(self, query, n, only=None):
        vector = self.model.encode([self.cfg["query_prefix"] + query], normalize_embeddings=True)
        params = None if only is None else faiss.SearchParameters(sel=faiss.IDSelectorBatch(only))
        return [i for i in self.index.search(np.asarray(vector, dtype="float32"), n, params=params)[1][0].tolist() if i >= 0]

    def sparse(self, query, n, only=None):
        scores = self.bm25.get_scores(words(query))
        if only is not None:
            scores[~np.isin(np.arange(len(scores)), only)] = 0
        return [i for i in np.argsort(-scores, kind="stable")[:n].tolist() if scores[i] > 0]

    def rank(self, query, mode=None, only=None, n=None):
        """Chunks by relevance, best first. `only` limits them to some row numbers."""
        methods = {"dense": [self.dense], "bm25": [self.sparse], "hybrid": [self.dense, self.sparse]}[mode or self.cfg["mode"]]
        return self.chunks.iloc[fuse([m(query, n or self.cfg["candidates"], only) for m in methods])]

    def in_papers(self, query, ids, mode=None):
        return self.rank(self.without_names(query) or query, mode, np.flatnonzero(self.chunks.paper_id.isin(ids)))

    def top_papers(self, query, n, year_from=None, year_to=None):
        """Ids of the n papers with the most relevant chunks, published in the given years."""
        years = self.papers.set_index("id").year
        years = self.chunks.paper_id.map(years)
        only = np.flatnonzero((years >= (year_from or 0)) & (years <= (year_to or 9999)))
        return list(self.rank(query, only=only, n=20 * n).paper_id.unique()[:n])

    def rerank(self, query, hits):
        if not self.reranker or hits.empty:
            return hits
        hits = hits.head(self.cfg["candidates"])
        return hits.iloc[np.argsort(-self.reranker.predict([(query, t) for t in hits.text], batch_size=16), kind="stable")]

    def search(self, query, mode=None, top_k=None):
        """The best chunks: first from the papers the question names, then at most `max_per_paper` from each paper."""
        top_k = top_k or self.cfg["top_k"]
        hits = self.rerank(query, self.rank(query, mode))
        hits = hits[hits.groupby("paper_id").cumcount() < self.cfg["max_per_paper"]]
        if named := self.named(query):
            share = self.cfg["from_named_papers"]
            own = self.rerank(query, self.in_papers(query, named, mode))
            own = own[own.groupby("paper_id").cumcount() < max(1, share // len(named))].head(share)
            hits = pd.concat([own, hits[~hits.chunk_id.isin(own.chunk_id)]])
        return hits.head(top_k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path, help="folder that litrag.chunk has already filled")
    ap.add_argument("question", nargs="?", help="leave out to build the index")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], help="default: the one in config.yaml")
    ap.add_argument("--full", action="store_true", help="print whole chunks instead of their first 500 characters")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    sys.stdout.reconfigure(errors="replace")  # paper text has symbols a Windows terminal cannot print
    if not args.question:
        return build(args.review, cfg)
    searcher = Searcher(args.review, cfg)
    if named := searcher.named(args.question):
        print(f"Papers named in the question: {', '.join(named)}")
    for h in searcher.search(args.question, args.mode).itertuples():
        body = " ".join(h.text.split("\n", 1)[1].split())
        print(f"\n[{h.paper_id}] {h.section}{f', p. {h.page}' if h.page else ''}\n  {body if args.full else body[:500]}")


if __name__ == "__main__":
    main()
