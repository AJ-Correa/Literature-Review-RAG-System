import json

import pandas as pd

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
    reply = {"question": "q", "kind": "many", "topic": "t", "detail": "d", "year_from": 2022, "year_to": 2024}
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
