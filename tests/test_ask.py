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
