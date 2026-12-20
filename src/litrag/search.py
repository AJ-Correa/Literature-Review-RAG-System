"""Search the chunks of one review: dense (FAISS), BM25, or both combined.

    python -m litrag.search reviews/neural-vrp                      # build the index (local only)
    python -m litrag.search reviews/neural-vrp "a question" [--mode dense|bm25|hybrid]
"""
import argparse
import hashlib
import math
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from litrag.chunk import TITLE_ONLY
from litrag.ingest import norm, title_key
from litrag.tables import best_cells


def words(text):
    return re.findall(r"\w+", text.lower())


class BM25(BM25Okapi):
    def _calc_idf(self, nd):
        # the library's formula goes negative for words in over half of the chunks, and its fix ranks "the" above "vehicle"
        self.idf = {w: math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5)) for w, n in nd.items()}


CITATION = re.compile(r"[(\[] ?([^\W\d_][\w'’-]+)[^()\[\];]{0,40}?\(?((?:19|20)\d\d)")  # "(Smith et al., 2020"


def names_of_papers(chunks, papers):
    """{name: paper ids}, learned from how the papers cite each other: "the Apgar score (Apgar, 1953)".

    A name needs three citing papers, and most of them must mean the same work, so "model" or "method" names nothing.
    shortcut: reads only citations by author and year, upgrade when a review has mostly numbered ones, "[12]"."""
    written, used = defaultdict(list), defaultdict(lambda: defaultdict(set))
    for p in papers.itertuples():
        if len(p.authors):
            written[norm(p.authors[0].split()[-1]), str(p.year)].append(p.id)
    for id_, text in zip(chunks.paper_id, chunks.text):
        text = " ".join(text.split())
        for m in CITATION.finditer(text):
            if not (ids := written.get((norm(m[1]), m[2]))):
                continue
            before = text[max(0, m.start() - 80):m.start()]
            short = re.search(r"\(([\w+-]+)\) ?$", before)  # "the Attention Model (AM) (Kool et al., 2019)"
            last = re.split(r"[^\w+ -]", before[:short.start()] if short else before)[-1].lower().split()
            for name in {" ".join(last[-k:]) for k in range(1, 5)} | ({short[1].lower()} if short else set()):
                used[name][tuple(ids)].add(id_)
    names = {}
    for name, works in used.items():
        ids, by = max(works.items(), key=lambda w: len(w[1]))
        if name and len(by) >= 3 and len(by) > sum(map(len, works.values())) / 2:
            names[name] = [i for i in ids if name in papers.title[papers.id == i].iloc[0].lower()] or list(ids)  # one author, several papers
    return names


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
        self.model = SentenceTransformer(cfg["embedding_model"], device="cpu")  # one question is quick; leaves the GPU to the LLM
        # reads question and chunk together, so it judges better than the two searches; on the GPU when there is one
        self.reranker = CrossEncoder(self.cfg["reranker"], max_length=512, model_kwargs={"dtype": "float16" if torch.cuda.is_available() else "float32"}) if self.cfg.get("reranker") else None
        self.bm25 = BM25([words(t) for t in self.chunks.text])
        self.papers = pd.read_parquet(review / "local" / "papers.parquet")
        self.names = names_of_papers(self.chunks, self.papers)

    def cited(self, question):
        """Ids of the papers a question points to by full title, or by first author and year, or "Smith et al.". All matches, not a guess."""
        asked, names = title_key(question), {norm(w) for w in re.findall(r"[^\W\d_][\w-]*", question) if w[0].isupper()}
        et_al = {norm(w) for w in re.findall(r"([^\W\d_][\w-]*) et al", question)}
        years = set(re.findall(r"\b\d{4}\b", question))
        found = []
        for p in self.papers.itertuples():
            author = norm(p.authors[0].split()[-1]) if len(p.authors) else None
            by_author = author in names and (str(p.year) in years or author in et_al and not years)
            if by_author or len(p.title.split()) >= 4 and title_key(p.title) in asked:
                found.append(p.id)
        return found

    def search_parts(self, question, parts, skip=0):
        """`search`, merged with a second one that first finds the paper a question describes and then the detail in it.

        `parts` has both: {"paper": "a trial of aspirin in older adults", "detail": "rate of major bleeding"}, and may have
        "chosen": the ids of the papers that a model picked from `candidates`, best first. The first one gets `chosen_places` of the
        first `top_k` places: its passages often rank low among those of other papers.
        `skip` leaves out the best passages, to read on when they had no answer."""
        hits = self.search(question)
        if not parts:
            return hits.iloc[skip:]
        detail, chosen = parts["detail"] or question, parts.get("chosen", [])
        ids = list(dict.fromkeys([*chosen, *self.candidates(question, parts)]))[:3]
        inside = self.rerank(detail, pd.concat([self.in_papers(detail, [i]).head(20) for i in ids]))
        best, k = fuse([list(hits.chunk_id), list(inside.chunk_id)]), self.cfg["top_k"]
        if chosen:
            own = list(inside.chunk_id[inside.paper_id == chosen[0]][:self.cfg.get("chosen_places", 0)])
            first = best[:k] + [c for c in own if c not in best[:k]]
            drop = [c for c in reversed(best[:k]) if c not in own][:len(first) - k]  # the last ones of the other papers
            first = [c for c in first if c not in drop]
            best = first + [c for c in best if c not in first]
        best = best[skip:skip + k]
        return pd.concat([hits, inside]).drop_duplicates("chunk_id").reset_index(names="row").set_index("chunk_id", drop=False).loc[best].set_index("row").rename_axis(None)

    def candidates(self, question, parts, n=30):
        """Ids of the papers that the question may describe, by its passages and by the paper part's abstracts."""
        paper = parts["paper"] or question
        by_chunks = [list(self.rank(q).head(self.cfg["candidates"]).paper_id.unique()[:20]) for q in (question, paper)]
        return fuse([*by_chunks, self.top_papers(paper, 20)])[:n]

    def with_headers(self, hits):
        """Passages of mostly numbers are tables from PDF text. They get the passage before them, which often has their column names."""
        def text(hit):
            words = hit.text.split("\n", 1)[-1].split()
            if hit.section.startswith("Table") or 4 * sum(any(c.isdigit() for c in w) for w in words) < len(words):
                return hit.text
            before = self.chunks[(self.chunks.paper_id == hit.paper_id) & (self.chunks.index == hit.Index - 1) & (self.chunks.page > 0)]
            if before.empty or before.section.iloc[0] != hit.section:
                return hit.text
            head, body = hit.text.split("\n", 1)
            return f"{head}\n{before.text.iloc[0].split(chr(10), 1)[1]}\n{body}"
        return hits.assign(text=[text(h) for h in hits.itertuples()])

    def introduced(self, question):
        """{name in the question: ids of the papers that other papers cite for it}, the longest names only."""
        asked, found = re.findall(r"[\w+-]+", question.lower()), {}
        for k in range(4, 0, -1):
            for name in (" ".join(asked[i:i + k]) for i in range(len(asked) - k + 1)):
                if len(self.names.get(name, [])) in (1, 2, 3) and not any(f" {name} " in f" {longer} " for longer in found):
                    found[name] = self.names[name]
        return found

    @lru_cache(8)  # questions about many papers search the same words in every paper
    def embed(self, query):
        return self.model.encode([self.cfg["query_prefix"] + query], normalize_embeddings=True)

    @lru_cache(8)
    def word_scores(self, query):
        return self.bm25.get_scores(words(query))

    def dense(self, query, n, only=None):
        vector = self.embed(query)
        params = None if only is None else faiss.SearchParameters(sel=faiss.IDSelectorBatch(only))
        return [i for i in self.index.search(np.asarray(vector, dtype="float32"), n, params=params)[1][0].tolist() if i >= 0]

    def sparse(self, query, n, only=None):
        scores = self.word_scores(query)
        if only is not None:
            scores = np.where(np.isin(np.arange(len(scores)), only), scores, 0)
        return [i for i in np.argsort(-scores, kind="stable")[:n].tolist() if scores[i] > 0]

    def rank(self, query, mode=None, only=None, n=None):
        """Chunks by relevance, best first. `only` limits them to some row numbers."""
        methods = {"dense": [self.dense], "bm25": [self.sparse], "hybrid": [self.dense, self.sparse]}[mode or self.cfg["mode"]]
        if only is None:  # a title alone answers nothing
            only = np.flatnonzero(self.chunks.section != TITLE_ONLY)
        return self.chunks.iloc[fuse([m(query, n or self.cfg["candidates"], only) for m in methods])]

    def in_papers(self, query, ids, mode=None):
        return self.rank(query, mode, np.flatnonzero(self.chunks.paper_id.isin(ids)))

    def top_papers(self, query, n, year_from=None, year_to=None):
        """Ids of the n papers whose abstracts fit best, published in the given years."""
        years = self.papers.set_index("id").year
        years = self.chunks.paper_id.map(years)
        only = np.flatnonzero((years >= (year_from or 0)) & (years <= (year_to or 9999)) & (self.chunks.section == "Abstract"))
        return list(self.rank(query, only=only, n=20 * n).paper_id.unique()[:n])

    def papers_about(self, query, n, year_from=None, year_to=None):
        """Ids of the n papers to read for a question about many papers: by abstract, and by any passage, as an abstract does not say everything."""
        years = self.chunks.paper_id.map(self.papers.set_index("id").year)
        in_years = (years >= (year_from or 0)) & (years <= (year_to or 9999))
        rankings = [self.rank(query, only=np.flatnonzero(in_years & rows), n=3000).paper_id.unique()
                    for rows in (self.chunks.section.isin(["Abstract", TITLE_ONLY]), True)]
        return fuse(rankings)[:n]

    def rerank(self, query, hits):
        if not self.reranker or hits.empty:
            return hits
        new = hits if "score" not in hits else hits[hits.score.isna()]  # the others were scored for the same question before
        hits = hits.assign(score=hits.get("score", pd.Series(index=hits.index, dtype=float)).combine_first(
            pd.Series(self.reranker.predict([(query, t) for t in new.text], batch_size=16), index=new.index, dtype=float)))
        return hits.sort_values("score", ascending=False, kind="stable")

    def search(self, query, mode=None, top_k=None):
        """The best chunks, at most `max_per_paper` of each paper.

        The paper of the best chunk and the papers the question cites or names are searched again on their own, for passages that
        only stand out inside their paper. Up to two places are kept for their tables with the best fitting cell: a reranker prefers sentences."""
        top_k, n = top_k or self.cfg["top_k"], self.cfg["candidates"]
        hits = self.rerank(query, self.rank(query, mode).head(n))
        again = list(dict.fromkeys([*self.cited(query), *(i for ids in self.introduced(query).values() for i in ids), *hits.paper_id[:1], *self.top_papers(query, 1)]))
        if again:
            own = pd.concat([self.in_papers(query, [id_], mode).head(max(5, n // len(again))) for id_ in again])
            hits = self.rerank(query, pd.concat([hits, own[~own.chunk_id.isin(hits.chunk_id)]]))
        found = hits[hits.groupby("paper_id").cumcount() < self.cfg["max_per_paper"]].head(top_k)
        tables = self.chunks[self.chunks.paper_id.isin(again) & self.chunks.section.str.startswith("Table") & (self.chunks.page > 0)]
        best = list(dict.fromkeys(i for score, i, *_ in best_cells(query, list(tables.text)) if score > 0))[:2]
        tables = tables.iloc[best]
        tables = tables[~tables.chunk_id.isin(found.chunk_id)]
        return pd.concat([found.head(top_k - len(tables)), tables])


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
    if cited := searcher.cited(args.question):
        print(f"Papers cited in the question: {', '.join(cited)}")
    for h in searcher.search(args.question, args.mode).itertuples():
        body = " ".join(h.text.split("\n", 1)[1].split())
        print(f"\n[{h.paper_id}] {h.section}{f', p. {h.page}' if h.page else ''}\n  {body if args.full else body[:500]}")


if __name__ == "__main__":
    main()
