import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from litrag import ask

CFG = {"attempts": 2}


class FakeSearcher:
    papers = pd.DataFrame({"id": ["p", "q", "r"], "title": ["P", "Q", "R"]})
    texts = ["one", "two", "three"]

    def search(self, question):
        return pd.DataFrame({"paper_id": ["p", "q", "r"], "section": "Results", "text": self.texts})

    def named(self, text):
        return [id_ for name, id_ in {"POMO": "q", "AM": "p"}.items() if name in text]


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
    assert ask.missing_names("Large TSPs?", ["the TSP"]) == []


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


def test_values_reads_every_way_of_writing_a_number():
    assert list(ask.values("LR 10−4, then 3 × 10−4, 1e-3, 0.32% of 1,000 on CVRP100 with 12.5.")) == [1e-4, 3e-4, 1e-3, 0.32, 1000, 12.5]
    assert list(ask.values("3 × 10⁻⁴ on 50-node instances, pages 7-14")) == [3e-4, 50]


def test_a_number_of_another_method_is_retried_and_then_marked():
    class Searcher(FakeSearcher):
        texts = ["AM gap 1.67%", "POMO gap 0.32%", "three"]

    def llm_with(replies):
        def llm(cfg, prompt, schema=None):
            if schema is ask.MEANING_SCHEMA:
                return json.dumps({"method": "AM" if "AM gap" in prompt else "POMO", "metric": "gap", "setting": ""})
            return json.dumps({"conflict": "", "fits": True}) if schema is ask.ANSWERS_SCHEMA else replies.pop(0)
        return llm
    wrong, absent = said(("The gap is 1.67%.", [1])), said(("The gap is 0.5%.", [2]))
    right = said(("The gap is 0.32%.", [1]))  # passage 1 now, because the misleading one was removed
    def reply(*replies):
        return ask.answer("Gap of POMO?", Searcher(), CFG, llm_with(list(replies)))[0]
    assert reply(wrong, right) == "The gap is 0.32%. [1]"
    assert reply(said(("The gap is 0.32%.", [3]))) == "The gap is 0.32%. [1][2]"  # the passage that has it is added
    assert reply(wrong, said(found=False)) == ask.REFUSAL
    assert "NOT CONFIRMED" in reply(wrong, wrong) and "1.67 is not in the passages" in reply(wrong, wrong)
    assert "0.5 is not in the passages" in reply(absent, absent)
    both = reply(said(("The gap is 0.32%.", [2]), ("The gap is 1.67%.", [1])))
    assert both.startswith("The gap is 0.32%. [1]\n\nLeft out") and "1.67 seems to be: gap, AM" in both


def test_doubtful_numbers_from_other_papers_are_refused():
    class Searcher(FakeSearcher):
        texts = ["AM gap 1.67%", "AM gap 1.5%", "POMO"]

        def named(self, text):
            return [id_ for name, id_ in {"POMO": "r", "AM": "p"}.items() if name in text]

    def llm(cfg, prompt, schema=None):
        if schema is ask.MEANING_SCHEMA:
            return json.dumps({"method": "AM", "metric": "gap", "setting": ""})
        return said(("The gap is 1.67%.", [1])) if "1.67" in prompt else said(("The gap is 1.5%.", [1]))
    assert ask.answer("Gap of POMO?", Searcher(), CFG, llm) == (f"{ask.REFUSAL} (The numbers found belong to other papers.)", [])


def test_a_prompt_that_is_too_long_is_shortened():
    def llm(cfg, prompt):
        if "three" in prompt:
            raise ask.TooLong
        return said(("A.", [1]))
    assert ask.answer("?", FakeSearcher(), CFG, llm)[0] == "A. [1]"


def test_numbers_from_table_rows_are_recognised():
    text = "Method TSP CVRP\nOurs 7.84 0.94% 16.10 2.88%\nOurs reaches a gap of 2.88% on CVRP."
    def found(number, section):
        return ask.in_table(number, SimpleNamespace(section=section, text=text))
    assert found("0.94", "Results") and not found("2.88", "Results") and not found("0.94", "Table 1")  # exact tables are safe
