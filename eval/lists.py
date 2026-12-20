"""Score questions such as "Which papers since 2024 do X?": how many of the right papers the answer names, and how many it names wrongly.

    python eval/lists.py reviews/neural-vrp eval/lists.jsonl eval/results/lists.jsonl

`papers` must be named. `may_be` are borderline and count neither way.
"""
import argparse
import json
import re
import time
from pathlib import Path
from statistics import mean, median

import yaml

from litrag import ask
from litrag.search import Searcher


def score(question, named):
    """(share of the right papers that are named, share of the named papers that are right)"""
    right, named = set(question["papers"]), set(named) - set(question["may_be"])
    return len(named & right) / len(right), len(named & right) / len(named) if named else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--llm", choices=["local", "claude"], help="default: the one in config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    cfg["llm"]["use"] = args.llm or cfg["llm"]["use"]
    searcher, rows = Searcher(args.review, cfg), []
    ids = set(searcher.papers.id)
    with args.out.open("w", encoding="utf8", newline="\n") as out:
        for q in map(json.loads, args.questions.read_text(encoding="utf8").splitlines()):
            start = time.perf_counter()
            p = ask.plan(q["question"], [], cfg["about"], cfg["llm"])
            text, sources, note = ask.survey(p, searcher, cfg["llm"]) if p else ("", [], "")
            cited = list(dict.fromkeys(s.paper_id for s in sources))
            named = cited + [i for i in re.findall(r"\[([\w-]+)\]", note) if i in ids and i not in cited]  # the list under the answer
            recall, precision = score(q, named)
            rows.append({"question": q["question"], "years": [p["year_from"], p["year_to"]] if p else None, "answer": text, "cited": cited, "named": named,
                         "recall": recall, "precision": precision, "recall_cited": score(q, cited)[0], "seconds": round(time.perf_counter() - start, 1)})
            out.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            print(f"{recall:.0%} of the right papers, {precision:.0%} of the named papers right: {q['question']}")
            print(f"  missed: {', '.join(sorted({*q['papers']} - {*named})) or 'none'}; wrong: {', '.join(sorted({*named} - {*q['papers'], *q['may_be']})) or 'none'}")
    print(f"{len(rows)} questions: {mean(r['recall'] for r in rows):.0%} of the right papers named ({mean(r['recall_cited'] for r in rows):.0%} in the answer itself), "
          f"{mean(r['precision'] for r in rows):.0%} of the named papers right; median {median(r['seconds'] for r in rows):.0f} s")


if __name__ == "__main__":
    main()
