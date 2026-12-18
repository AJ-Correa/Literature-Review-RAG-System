"""Two choices the system makes before it answers: one paper or many, and whether to say that a question fits several values.

    python eval/routes.py reviews/neural-vrp --many eval/many.jsonl --vague eval/vague.jsonl --clear eval/dev.jsonl

`many` needs many papers, `vague` fits several values, `clear` has one answer in one paper. Clear questions show both false alarms.
"""
import argparse
import json
from pathlib import Path

import yaml
from retrieval import exact_interval

from litrag import ask
from litrag.search import Searcher


def share(name, right):
    low, high = exact_interval(sum(right), len(right))
    print(f"{name}: {sum(right)} of {len(right)} ({sum(right) / len(right):.0%}, 95% interval {low:.0%}-{high:.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path)
    for kind in ("many", "vague", "clear"):
        ap.add_argument(f"--{kind}", type=Path, required=True)
    ap.add_argument("--llm", choices=["local", "claude"], help="default: the one in config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    cfg["llm"]["use"] = args.llm or cfg["llm"]["use"]
    searcher = Searcher(args.review, cfg)
    routes, asks = {}, {}
    for kind in ("many", "vague", "clear"):
        questions = [json.loads(x)["question"] for x in getattr(args, kind).read_text(encoding="utf8").splitlines() if x]
        plans = [(ask.plan(q, [], cfg["about"], cfg["llm"]) or {"kind": "one"})["kind"] for q in questions]
        routes[kind] = [p == ("many" if kind == "many" else "one") for p in plans]
        asks[kind] = ["fits several values" in ask.answer(q, searcher, cfg["llm"])[0] for q in questions] if kind != "many" else []
        for q, right, asked in zip(questions, routes[kind], asks[kind] or routes[kind]):
            if not right or kind != "many" and asked != (kind == "vague"):
                print(f"  {kind}: {'wrong route' if not right else 'asks back' if asked else 'does not ask'}: {q}")
    share("questions over many papers that read many papers", routes["many"])
    share("questions about one paper that search one answer", routes["vague"] + routes["clear"])
    share("vague questions that are asked back", asks["vague"])
    share("clear questions that are not asked back", [not a for a in asks["clear"]])


if __name__ == "__main__":
    main()
