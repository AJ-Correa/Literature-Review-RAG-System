"""Score the search on questions whose answer passage is known.

    python eval/retrieval.py reviews/neural-vrp eval/practice.jsonl
    python eval/retrieval.py reviews/neural-vrp eval/practice.jsonl --set top_k=8 max_per_paper=3

A passage counts as right when it comes from the right paper and contains every pattern in `has`, so the questions
keep working when the chunks change.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import binomtest

from litrag.ask import split
from litrag.search import Searcher


def rank(question, hits):
    """Position of the first right passage, or None."""
    for i, (paper, text) in enumerate(zip(hits.paper_id, hits.text), 1):
        if paper in question["papers"] and all(re.search(h, " ".join(text.split())) for h in question["has"]):
            return i
    return None


def exact_interval(right, n):
    """95% Clopper-Pearson interval of a share. A bootstrap would call 20 of 20 "100%-100%"."""
    ci = binomtest(int(right), n).proportion_ci(method="exact")
    return ci.low, ci.high


def interval(values, n=10_000):
    """95% interval of a mean over questions: exact for yes/no scores, otherwise a bootstrap."""
    if all(isinstance(v, bool) for v in values):
        return exact_interval(sum(values), len(values))
    values = np.asarray(values, float)
    means = values[np.random.default_rng(0).integers(len(values), size=(n, len(values)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="change settings of `retrieval` in config.yaml")
    ap.add_argument("--plain", action="store_true", help="search the question as it is, without a model that splits it into paper and detail")
    ap.add_argument("--llm", choices=["local", "claude"], help="default: the one in config.yaml")
    ap.add_argument("--missed", action="store_true", help="list the questions whose passage was not found")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    cfg["retrieval"] |= {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in args.set)}
    cfg["llm"]["use"] = args.llm or cfg["llm"]["use"]
    questions = [json.loads(x) for x in args.questions.read_text(encoding="utf8").splitlines() if x]
    questions = [q for q in questions if q.get("has")]
    searcher, ranks, seconds = Searcher(args.review, cfg), [], []
    searcher.search("warm up")
    for q in questions:
        start = time.perf_counter()
        hits = searcher.search_parts(q["question"], None if args.plain else split(q["question"], cfg["llm"], searcher=searcher))
        seconds.append(time.perf_counter() - start)
        ranks.append(rank(q, hits))
        if args.missed and ranks[-1] is None:
            print("missed:", q["question"])
    scores = {"hit@5": [bool(r and r <= 5) for r in ranks], f"hit@{cfg['retrieval']['top_k']}": [bool(r) for r in ranks], "MRR": [1 / r if r else 0 for r in ranks]}
    print(f"{' '.join(args.set) or 'config.yaml'}: {len(questions)} questions, "
          + ", ".join(f"{k} {np.mean(v):.2f} [{interval(v)[0]:.2f}-{interval(v)[1]:.2f}]" for k, v in scores.items())
          + f", search {np.median(seconds) * 1000:.0f} ms (p95 {np.percentile(seconds, 95) * 1000:.0f})")


if __name__ == "__main__":
    main()
