"""Answer every question with the whole system and score the answers. Needs Ollama.

    python eval/answers.py reviews/neural-vrp eval/practice.jsonl eval/results/practice.jsonl

Numbers are compared in code. Other answers are judged by the LLM against the reference answer, so read them yourself too:
every answer is saved in the output file. An interrupted run continues where it stopped.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from retrieval import interval

from litrag import ask
from litrag.search import Searcher

JUDGE = """Question: {question}
Reference answer: {answer}
Given answer: {given}

correct: true if the given answer states everything in the reference answer and contradicts none of it. Extra detail is fine."""
JUDGE_SCHEMA = {"type": "object", "required": ["correct"], "properties": {"correct": {"type": "boolean"}}}


def outcome(q, text, llm):
    """right, wrong, refused, or marked: a wrong number that the answer itself marks as not confirmed."""
    if text.startswith(ask.REFUSAL):
        return "right" if q["type"] == "none" else "refused"
    said = text.split("\n\n")[0]
    if q["type"] == "none":
        good = False
    elif q.get("numbers"):
        good = {float(n) for n in q["numbers"]} <= set(ask.values(said))
    else:
        good = json.loads(ask.ask_llm(llm, JUDGE.format(**q, given=said), JUDGE_SCHEMA))["correct"]
    return "right" if good else "marked" if "NOT CONFIRMED" in text else "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    questions = [json.loads(x) for x in args.questions.read_text(encoding="utf8").splitlines() if x]
    done = [json.loads(x) for x in args.out.read_text(encoding="utf8").splitlines()] if args.out.exists() else []
    known = {d["question"] for d in done}
    searcher = Searcher(args.review, cfg)
    with args.out.open("a", encoding="utf8", newline="\n") as out:
        for q in [q for q in questions if q["question"] not in known]:
            start = time.perf_counter()
            text, sources = ask.answer(q["question"], searcher, cfg["llm"])
            row = {"type": q["type"], "question": q["question"], "reference": q["answer"], "answer": text, "seconds": round(time.perf_counter() - start, 1),
                   "sources": [s.chunk_id for s in sources], "outcome": outcome(q, text, cfg["llm"])}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done.append(row)
    for kind in dict.fromkeys(d["type"] for d in done):
        rows = [d for d in done if d["type"] == kind]
        right = [d["outcome"] == "right" for d in rows]
        low, high = interval(right)
        print(f"{kind}: {sum(right)} of {len(rows)} right ({np.mean(right):.0%}, 95% interval {low:.0%}-{high:.0%}), "
              + ", ".join(f"{sum(d['outcome'] == o for d in rows)} {o}" for o in ("wrong", "marked", "refused"))
              + f"; median {np.median([d['seconds'] for d in rows]):.0f} s, p95 {np.percentile([d['seconds'] for d in rows], 95):.0f} s")


if __name__ == "__main__":
    main()
