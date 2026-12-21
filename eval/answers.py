"""Answer every question with the whole system and score the answers.

    python eval/answers.py reviews/neural-vrp eval/dev.jsonl eval/results/dev.jsonl
    python eval/answers.py reviews/neural-vrp eval/dev.jsonl eval/results/dev.jsonl --rescore    # only score the saved answers

Each answer gets one outcome, by rule. A local LLM as judge was too generous. Answers that name several values with what each
is for break the rules, so with --judge Claude decides the answers that the rules do not call right (see JUDGE); the rules stay
shown next to it. Its verdicts are kept in <out>.judged.json, so a rescore does not ask again.

    right        everything in `numbers` (in the `unit`, if given) and `says`, and no other value for the same thing;
                 a refusal, when the papers have no answer (type "none")
    conflicting  the right value, but also others for the same thing, so a reader cannot tell which one to use
    incomplete   only a part of a longer answer, or a value without its unit
    marked       the answer itself says that it is not confirmed. Whether the value was right is kept in `content`
    refused      no answer, although the papers have one
    wrong        anything else

Numbers in `also` are allowed next to the answer. A question with several right values lists them all in `numbers`.
The rules read numbers, not sentences: look at the conflicting answers yourself, some only add a correct detail.
Every answer is saved with a fingerprint of the settings, code and index that made it. An interrupted run continues where
it stopped, but never mixes answers of two versions.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml
from retrieval import exact_interval

from litrag import ask
from litrag.verify import Verifier

UNCERTAIN = "NOT CONFIRMED"
WORDS = "two three four five six seven eight nine ten eleven twelve".split()  # "one" is too often not a count
OUTCOMES = ("right", "wrong", "conflicting", "incomplete", "marked", "refused")
TIME = {"ms": 0.001, "millisecond": 0.001, "s": 1, "sec": 1, "second": 1, "m": 60, "min": 60, "minute": 60, "h": 3600, "hr": 3600, "hour": 3600,
        "d": 86400, "day": 86400, "week": 604800}
# shortcut: M is always a million. Add the unit to the number's line here when a review has answers in mol per litre
SCALE = {"k": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "billion": 1e9}
# words after a number that do not say what it counts: "128 and", "0.5 on"
FUNCTION = set("a above after all also an and are as at averaged because before below but by compared during each for from has have if in instead is it its less more"
               " of on only or over per respectively so than that the their then these this to under using versus vs was were when where which while with within without".split())


def normal_unit(unit):
    """(kind, factor): seconds and hours are the same kind. "percent" is "%", and "layers" is "layer"."""
    unit = re.sub(r"^(percent|per cent|pct)$", "%", unit.strip().rstrip(".")) if unit else ""
    single = unit if unit in TIME else unit.lower() if len(unit) > 1 and unit.lower() in TIME else re.sub(r"(?<=\w\w)s$", "", unit.lower())
    return ("time", TIME[single]) if single in TIME else (single, 1)


def said_numbers(text):
    """[(value, what it counts or its unit, how it is written)] for every number in a text."""
    flat = text.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))
    found = []
    for value, written in ask.values(flat).items():
        for m in re.finditer(rf"(?<![\w.,]){re.escape(written)}(?!\d|[.,]\d)", flat):
            after = re.match(r"\s*(%|[^\W\d_]+(?:[23]\b)?(?:/[^\W\d_]+)?)", flat[m.end():])
            unit = after[1] if after and after[1].lower() not in FUNCTION else ""
            scale = SCALE.get(unit, 1)
            if scale > 1:
                after = re.match(r"\s*\w+\s+([^\W\d_]+)", flat[m.end():])
                unit = after[1] if after and after[1].lower() not in FUNCTION else ""
            symbol = re.search(r"(\w+)\s*=\s*$", flat[:m.start()])
            found.append((float(f"{value * scale:.12g}"), unit or (f"{symbol[1]} =" if symbol else ""), written))
    return found


def same(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def score_numbers(q, said):
    """(how many of `numbers` the answer gives, how many of those lack the unit, the competing values)."""
    wanted, (kind, factor) = [float(str(n).replace("−", "-").replace(",", "")) for n in q["numbers"]], normal_unit(q.get("unit"))
    if kind not in ("%", "time"):  # "120,000 problem instances" also counts the instances
        kind, factor = "", 1
    said = re.sub(r"(?i)±\s*\d[\d.]*\s*%?|\b(?:tables?|fig(?:ure)?s?\.?|sections?)\s+[A-Z]?\.?\d+(?:\.\d+)*", " ", said)  # errors and places
    places = [len(str(n).partition(".")[2]) for n in q["numbers"]]

    def match(value, want, digits):  # 2.993 is 2.99 with more digits
        return same(value, want) or digits >= 2 and same(round(value, digits), want)
    asked = [v for v, _, _ in said_numbers(q["question"])] + [float(n) for n in re.findall(r"\d+(?:\.\d+)?", q["question"].replace(",", ""))]
    allowed = asked + [float(n) for n in q.get("also", [])]
    right, bare, others, right_units = set(), set(), [], set()
    for value, unit, written in said_numbers(said):
        its_kind, its_factor = normal_unit(unit)
        if kind and its_kind == kind:
            hits = [w for w, d in zip(wanted, places) if same(value * its_factor, w * factor) or its_factor == factor and match(value, w, d)]
            right |= set(hits)
        else:
            hits = [w for w, d in zip(wanted, places) if match(value, w, d)] if not kind or not its_kind else []
            (bare if kind else right).update(hits)
        if hits:
            right_units.add(its_kind)
        else:
            others.append((value, its_kind, written))
    if not kind and right_units and right_units <= {"%", "time"}:  # the answer itself tells the unit
        kind = right_units.pop()
    in_question = {normal_unit(w)[0] for w in re.findall(r"[^\W\d_]+", q["question"])}
    competing = [written for value, its_kind, written in others if not any(same(value, a) for a in allowed) and not re.fullmatch(r"(19|20)\d\d", written)
                 and (its_kind == kind if kind else not its_kind or its_kind in right_units or its_kind in in_question)]
    return len(right | bare), len(bare - right), list(dict.fromkeys(competing))


def whole(pattern):
    """The pattern, only at the start of a word. "4" does not count in "40"."""
    return rf"(?<![\w.])(?:{pattern})(?!(?<=\d)[.,]?\d)"


def says(pattern, text):
    return re.search(whole(pattern), text, re.I)


def content(q, text):
    """(right, wrong, conflicting or incomplete, the competing values), without looking at refusals and marks."""
    said = re.sub(r"\[\d+\]", "", text.split("\n\n")[0])
    said = re.sub(r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", lambda m: str(WORDS.index(m[1].lower()) + 2), said, flags=re.I)
    patterns = q.get("says", [])
    given, no_unit, competing = score_numbers(q, said) if q.get("numbers") else (0, 0, [])
    explained = {w for p in patterns for m in re.finditer(whole(p), said, re.I) for _, _, w in said_numbers(m[0])}
    competing = [c for c in competing if c not in explained]  # "10,000" that a pattern asks for does not compete
    given += sum(bool(says(p, said)) for p in patterns)
    wanted = len(set(map(float, q.get("numbers", [])))) + len(patterns)
    if given == wanted:
        return "conflicting" if competing else "incomplete" if no_unit else "right", competing
    return "incomplete" if given and not competing else "wrong", competing


def score(q, text):
    """{outcome, content, competing} of one answer."""
    if text.startswith(ask.REFUSAL):
        return {"outcome": "right" if q["type"] == "none" else "refused"}
    inside, competing = ("wrong", []) if q["type"] == "none" else content(q, text)
    return {"outcome": "marked" if UNCERTAIN in text else inside, "content": inside} | ({"competing": competing} if competing else {})


def loose(questions):
    """[(question, pattern)] for patterns in `says` that prove little: the question itself or the answers to other questions match them too."""
    texts = [q["question"] + " " + q["answer"] for q in questions]
    return [(q["question"], p) for q in questions for p in q.get("says", [])
            if says(p, q["question"]) or sum(bool(says(p, t)) for t, other in zip(texts, questions) if other is not q) >= max(2, 0.03 * len(questions))]


def fingerprint(review, cfg):
    """Short hashes of what decides an answer. Another one means: another system."""
    code = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sorted(Path(ask.__file__).parent.glob("*.py")))
    parts = {"config": json.dumps(cfg, sort_keys=True, default=str).encode(), "code": code, "index": (review / "local" / "chunks.faiss.txt").read_bytes()}
    return {k: hashlib.sha1(v).hexdigest()[:10] for k, v in parts.items()}


JUDGE = """A question about research papers, the answer that a checked source gives, and an answer to test.

Question: {question}
Expected answer: {expected}

Answer to test:
{answer}

Is the answer to test right?
- right: it gives the expected answer for what the question asks. Other values are fine if the answer clearly says what each one is for,
  such as another setting, run, table or paper. Small differences in rounding or wording are fine.
- wrong: it gives another value as the answer, gives the expected value for something else, leaves the reader unsure which value
  answers the question, or gives no answer."""
JUDGE_SCHEMA = {"type": "object", "required": ["verdict", "why"], "properties": {"verdict": {"enum": ["right", "wrong"]}, "why": {"type": "string"}}}
FLAGGED = ("wrong", "conflicting", "marked", "incomplete")


def judged(questions, done, llm, path):
    """{question: (verdict, why)} for answers that the rules did not call right, asked once and kept in `path`."""
    by_text, seen = {q["question"]: q for q in questions}, json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    todo = [d for d in done if d["question"] in by_text and by_text[d["question"]]["type"] != "none"
            and score(by_text[d["question"]], d["answer"])["outcome"] in FLAGGED]
    key = lambda d: hashlib.sha1((d["question"] + d["answer"]).encode()).hexdigest()[:16]

    def ask_judge(d):
        prompt = JUDGE.format(question=d["question"], expected=by_text[d["question"]]["answer"], answer=d["answer"].split("\n\n")[0])
        return json.loads(ask.ask_llm(llm, prompt, JUDGE_SCHEMA))
    new = [d for d in todo if key(d) not in seen]
    with ThreadPoolExecutor(ask.AT_ONCE) as pool:
        for d, v in zip(new, pool.map(ask_judge, new)):
            seen[key(d)] = [v["verdict"], v["why"]]
    path.write_text(json.dumps(seen, indent=1, ensure_ascii=False), encoding="utf8")
    return {d["question"]: seen[key(d)] for d in todo}


def report(questions, done, verdicts=None):
    """Print the share of right answers per type, and how far an answer without a mark can be trusted."""
    by_text = {q["question"]: q for q in questions}
    done = [d | score(by_text[d["question"]], d["answer"]) for d in done if d["question"] in by_text]
    if len(done) < len(questions):
        print(f"Only {len(done)} of {len(questions)} questions have an answer.")
    verdicts = verdicts or {}
    for d in done:
        if d["question"] in verdicts:
            d["rule"], d["outcome"] = d["outcome"], verdicts[d["question"]][0]
    if verdicts:
        print(f"Claude judged {len(verdicts)} answers that the rules did not call right: {sum(v[0] == 'right' for v in verdicts.values())} right")
    for kind in dict.fromkeys(d["type"] for d in done):
        rows = [d for d in done if d["type"] == kind]
        count = {o: sum(d["outcome"] == o for d in rows) for o in OUTCOMES}
        low, high = exact_interval(count["right"], len(rows))
        marked_right = sum(d["outcome"] == "marked" and d["content"] == "right" for d in rows)
        print(f"{kind}: {count['right']} of {len(rows)} right ({count['right'] / len(rows):.0%}, 95% interval {low:.0%}-{high:.0%}), "
              + ", ".join(f"{n} {o}" + (f" ({marked_right} with the right value)" if o == "marked" and n else "") for o, n in count.items() if o != "right")
              + f"; median {np.median([d['seconds'] for d in rows]):.0f} s, p95 {np.percentile([d['seconds'] for d in rows], 95):.0f} s")
    sure = [d for d in done if not d["answer"].startswith(ask.REFUSAL) and d["outcome"] != "marked"]
    if sure:
        good = sum(d["outcome"] == "right" for d in sure)
        low, high = exact_interval(good, len(sure))
        print(f"Trust: of {len(sure)} answers given without a warning, {good} are right ({good / len(sure):.0%}, 95% interval {low:.0%}-{high:.0%})")
    checked = [d for d in sure if "Check of each sentence" in d["answer"]]
    for name, rows in (("every sentence verified", [d for d in checked if ask.UNVERIFIED not in d["answer"]]),
                       ("a sentence not verified", [d for d in checked if ask.UNVERIFIED in d["answer"]])):
        if rows:
            print(f"  {name}: {sum(d['outcome'] == 'right' for d in rows)} of {len(rows)} right")
    for d in done:
        if d.get("competing") and d["content"] == "conflicting" and d["question"] not in verdicts:
            print(f"  check by hand, also says {', '.join(d['competing'])}: {d['question']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rescore", action="store_true", help="score the saved answers, whatever version made them, and change nothing")
    ap.add_argument("--llm", choices=["local", "claude"], help="default: the one in config.yaml")
    ap.add_argument("--judge", action="store_true", help="let Claude decide the answers that the rules do not call right")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))
    cfg["llm"]["use"] = args.llm or cfg["llm"]["use"]
    questions = [json.loads(x) for x in args.questions.read_text(encoding="utf8").splitlines() if x]
    if bad := [q["question"] for q in questions if q.get("type") != "none" and not q.get("numbers") and not q.get("says")]:
        raise SystemExit(f"{len(bad)} questions have nothing to score, such as: {bad[0]}")
    for question, pattern in loose(questions):
        print(f"loose pattern, a wrong answer may pass: {pattern!r} in {question}")
    done = [json.loads(x) for x in args.out.read_text(encoding="utf8").splitlines() if x] if args.out.exists() else []
    if args.rescore:
        versions = {json.dumps(d.get("made_by", "an unknown version")) for d in done}
        print(f"Saved answers, not new ones. Made by: {'; '.join(sorted(versions))}")
        return report(questions, done, judged(questions, done, cfg["llm"] | {"use": "claude"}, Path(f"{args.out}.judged.json")) if args.judge else None)
    now = fingerprint(args.review, cfg)
    if any(d.get("made_by") != now for d in done):
        raise SystemExit(f"{args.out} has answers of another version of the settings, code or index. Choose another output file, or use --rescore.")
    from litrag.search import Searcher  # loads the models, which scoring does not need
    known, searcher, verifier = {d["question"] for d in done}, Searcher(args.review, cfg), Verifier(cfg)
    with args.out.open("a", encoding="utf8", newline="\n") as out:
        for q in [q for q in questions if q["question"] not in known]:
            start = time.perf_counter()
            text, sources = ask.answer(q["question"], searcher, cfg["llm"], verifier=verifier)
            row = {"type": q["type"], "question": q["question"], "reference": q["answer"], "answer": text, "seconds": round(time.perf_counter() - start, 1),
                   "sources": [s.chunk_id for s in sources], **score(q, text), "made_by": now}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done.append(row)
    report(questions, done, judged(questions, done, cfg["llm"] | {"use": "claude"}, Path(f"{args.out}.judged.json")) if args.judge else None)


if __name__ == "__main__":
    main()
