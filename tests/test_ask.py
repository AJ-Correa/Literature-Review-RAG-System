import json
from pathlib import Path

import pandas as pd
import yaml

from litrag import ask

CFG = {"attempts": 2}


class FakeSearcher:
    def search(self, question):
        return pd.DataFrame({"paper_id": ["p", "q", "r"], "text": ["one", "two", "three"]})


def run(*replies, question="?"):
    replies = list(replies)
    text, sources = ask.answer(question, FakeSearcher(), CFG, llm=lambda cfg, prompt: replies.pop(0))
    return text, [s.paper_id for s in sources], len(replies)


def said(*sentences, found=True):
    return json.dumps({"found": found, "answer": [{"sentence": s, "passages": p} for s, p in sentences]})


def test_sources_are_renumbered_and_mapped_to_their_chunks():
    assert run(said(("A.", [3]), ("B.", [1, 3, 3]))) == ("A. [1]\nB. [2][1]", ["r", "p"], 0)


def test_answers_with_bad_sources_are_retried_then_refused():
    assert run(said(("A.", [9])), said(("A.", [2]))) == ("A. [1]", ["q"], 0)
    for bad in (said(("A.", [9])), said(("A.", [0])), said(("A.", [])), said(), '{"found": true, "ans', "[]"):
        text, sources, _ = run(bad, bad)
        assert text.startswith(ask.REFUSAL) and not sources


def test_refusal_is_not_retried():
    assert run(said(found=False), said(("A.", [1]))) == (ask.REFUSAL, [], 1)


def test_a_method_the_passages_never_mention_is_refused_without_asking_the_model():
    text, sources, left = run(said(("A.", [1])), question="What does SISR do?")
    assert "SISR" in text and not sources and left == 1
    assert run(said(("A.", [1])), question="What does ONE do?")[1] == ["p"]


def test_plan_drops_years_the_question_does_not_have():
    reply = {"question": "q", "kind": "many", "topic": "t", "detail": "d", "year_from": 2022, "year_to": 2024, "value": "", "methods": ""}
    p = ask.plan("Which papers since 2022?", [], "x", CFG, llm=lambda *a: json.dumps(reply))
    assert (p["year_from"], p["year_to"]) == (2022, None)
    assert ask.plan("?", [], "x", CFG, llm=lambda *a: json.dumps(reply | {"kind": "other"})) is None


def test_survey_keeps_only_findings_whose_quote_is_in_the_paper():
    quotes = {"a": "We train on 16\n VRP variants.", "b": "We train on 48 VRP variants.", "c": "We train on 16 VRP variants."}
    chunks = pd.DataFrame({"chunk_id": list("abc"), "paper_id": list("abc"), "text": ["A | s\nWe train on 16 VRP vari- ants."] * 3})

    class Searcher:
        papers = pd.DataFrame({"id": list("abc"), "title": list("abc"), "year": 2025})
        top_papers = staticmethod(lambda topic, n, a, b: list("abc"))
        in_papers = staticmethod(lambda query, ids: chunks[chunks.paper_id.isin(ids)])

    def llm(cfg, prompt, schema=None):
        if schema is not ask.EXTRACT_SCHEMA:
            assert "[2]" in prompt and "[3]" not in prompt
            return said(("Most use 16.", [2]))
        id_ = prompt.split('paper: "')[1][0]
        return json.dumps({"relevant": True, "finding": f"{id_} uses n.", "quote": quotes[id_]})
    p = {"question": "How many?", "topic": "t", "detail": "d", "year_from": None, "year_to": None}
    text, sources, note = ask.survey(p, Searcher(), CFG | {"survey_papers": 3}, llm)
    assert (text, [s.paper_id for s in sources]) == ("Most use 16. [1]", ["c"])
    assert "3 papers, 2 had" in note and "a uses n." in note and "b uses n." not in note


def test_asks_only_about_details_the_question_leaves_open():
    details = yaml.safe_load((Path(__file__).parents[1] / "reviews/neural-vrp/config.yaml").read_text(encoding="utf8"))["ask_about"]
    for question, n in {"Average gaps of diffusion models?": 2, "Gaps on n=50 instances?": 1, "Gaps on CVRP?": 1, "Gaps on TSP100?": 0,
                        "Gaps on n=50 VRP instances?": 0, "Gaps on large-scale CVRP?": 0, "Average gaps? (in general)": 0,
                        "Average gap on CVRP with 1000 nodes?": 0}.items():
        assert len(ask.missing_details(question, details)) == n, question


def test_general_or_empty_reply_leaves_the_question_open():
    for reply, expected in {"In general": "Q? (in general)", "": "Q? (in general)", "CVRP, n=100": "Q? (CVRP, n=100)"}.items():
        assert ask.clarify("Q?", ["size"], read=lambda prompt: reply) == expected


def test_numbers_are_averaged_in_code_and_dropped_when_not_in_the_right_passage():
    texts = {"a": "x\nOn VRP50 our gap is 1.5%.", "b": "x\nn = 50: 1.0% 2.0% 4.5%", "c": "x\nn = 50 and n = 100: the gap is 0.5%.", "d": "x\nn = 50: 9.9% for a baseline",
             "e": "x\nn = 50: 0.1%", "f": "x\nn = 50, time 7.5",
             "g": "x\nn = 50: an average gap of less than 4%"}
    given = {"a": ["1.5%"], "b": ["1.0%", "2.0%", "4.5%"], "c": ["0.5%"], "d": ["9.9%"], "e": ["0.1%"], "f": ["7.5"], "g": ["4%"]}
    meaning = {"1.5": ("A", "50"), "1.0": ("B", "n=50"), "0.5": ("C", "100"), "9.9": ("POMO", "50"), "4": ("G", "50")}
    chunks = pd.DataFrame({"chunk_id": list(texts), "paper_id": list(texts), "text": texts.values()})

    class Searcher:
        papers = pd.DataFrame({"id": list(texts), "title": list(texts), "abstract": "", "year": 2025})
        top_papers = staticmethod(lambda topic, n, a, b: list(texts))
        in_papers = staticmethod(lambda query, ids: chunks[chunks.paper_id.isin(ids)])

    def llm(cfg, prompt, schema=None):
        if schema is ask.FITS_SCHEMA:
            return json.dumps({"fits": '"e"' not in prompt})
        if schema is ask.WHAT_IS_SCHEMA:
            method, size = meaning[prompt.split("What is the number ")[1].split("%")[0]]
            return json.dumps({"method": method, "metric": "Optimality gap", "instance_size": size, "covers": "all"})
        id_ = prompt.split('paper: "')[1][0]
        return json.dumps({"relevant": True, "results": [{"method": id_.upper(), "conditions": "n=50", "numbers": given[id_]}]})
    p = {"question": "Gap at n=50?", "topic": "t", "detail": "d", "value": "average gap (%)", "methods": "solvers", "year_from": None, "year_to": None}
    text, sources, note = ask.survey_numbers(p, Searcher(), CFG | {"survey_papers": 7}, llm)
    assert [s.paper_id for s in sources] == ["a", "b"]
    assert "mean 2.000, median 2.000, lowest 1.500 (A), highest 2.500 (B)" in text and "Left out 4 numbers" in note and "confirmed for: c, d, f, g." in note


def test_the_measured_word_ignores_the_unit():
    for value, word in {"average optimality gap (%)": "gap", "inference time (milliseconds)": "time", "training time in hours": "time"}.items():
        assert ask.measured({"value": value}) == word
