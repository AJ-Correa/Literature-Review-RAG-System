import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from litrag import ask

CFG = {"attempts": 2}


class FakeSearcher:
    papers = pd.DataFrame({"id": ["p", "q", "r"], "title": ["P", "Q", "R"], "year": 2020, "abstract": None})
    texts = ["one", "two", "three"]

    def search(self, question):
        return pd.DataFrame({"paper_id": ["p", "q", "r"], "section": "Results", "text": self.texts})

    def cited(self, text):
        return []

    def introduced(self, question):
        return {}

    def search_parts(self, question, parts, skip=0):
        return self.search(question) if not skip else pd.DataFrame({"paper_id": ["r"], "section": "Results", "text": ["four"]})

    def with_headers(self, hits):
        return hits

    def candidates(self, question, parts):
        return ["p", "q"]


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


def test_plan_drops_years_the_question_does_not_have():
    reply = {"question": "q", "kind": "many", "topic": "t", "detail": "d", "year_from": 2022, "year_to": 2024, "value": "", "methods": ""}
    p = ask.plan("Which papers since 2022?", [], "x", CFG, llm=lambda *a: json.dumps(reply))
    assert (p["year_from"], p["year_to"]) == (2022, None)
    assert ask.plan("?", [], "x", CFG, llm=lambda *a: json.dumps(reply | {"kind": "other"})) is None
    p = ask.plan("Which papers after 2021 and before 2025?", [], "x", CFG, llm=lambda *a: json.dumps(reply))
    assert (p["year_from"], p["year_to"]) == (2022, 2024)


def test_survey_keeps_only_findings_whose_quote_is_in_the_paper():
    quotes = {"a": "We train on 16\n VRP variants.", "b": "We train on 48 VRP variants.", "c": "We train on 16 VRP variants."}
    chunks = pd.DataFrame({"chunk_id": list("abc"), "paper_id": list("abc"), "text": ["A | s\nWe train on 16 VRP vari- ants."] * 3})

    class Searcher:
        papers = pd.DataFrame({"id": list("abc"), "title": list("abc"), "year": 2025, "authors": [["A B"], ["C D"], ["E F", "G H"]]})
        papers_about = staticmethod(lambda topic, n, a, b: list("abc"))
        in_papers = staticmethod(lambda query, ids: chunks[chunks.paper_id.isin(ids)])

    def llm(cfg, prompt, schema=None):
        if schema is not ask.EXTRACT_SCHEMA:
            assert "[2]" in prompt and "[3]" not in prompt
            return said(("Most use 16 [2].", [2]))
        groups.append(prompt.count("=== Paper"))
        ids = re.findall(r'=== Paper (\d+): "(.)', prompt)
        return json.dumps({"papers": [{"paper": int(n), "finding": f"{id_} uses n.", "quote": quotes[id_]} for n, id_ in ids] + [{"paper": 9, "finding": "x", "quote": "x"}]})
    p = {"question": "How many?", "topic": "t", "detail": "d", "year_from": None, "year_to": None}
    groups = []
    text, sources, note = ask.survey(p, Searcher(), CFG | {"survey_papers": 3, "read_together": 2}, llm)
    assert sorted(groups) == [1, 2]
    assert (text, [s.paper_id for s in sources]) == ("Most use 16 (F et al., 2025). [1]", ["c"])
    assert "3 papers, 2 had" in note and "a uses n." in note and "b uses n." not in note


def test_general_or_empty_reply_leaves_the_question_open():
    for reply, expected in {"In general": "Q? (in general)", "": "Q? (in general)", "CVRP, n=100": "Q? (CVRP, n=100)"}.items():
        assert ask.clarify("Q?", ["size"], read=lambda prompt: reply) == expected


def test_numbers_are_averaged_in_code_and_dropped_when_not_in_the_right_passage():
    texts = {"a": "x\nOn VRP50 our gap is 1.5%.", "b": "x\nn = 50: 1.0% 2.0% 4.5%", "c": "x\nn = 50 and n = 100: the gap is 0.5%.", "d": "x\nn = 50: 9.9% for a baseline",
             "e": "x\nn = 50: 0.1%", "f": "x\nn = 50, time 7.5",
             "g": "x\nn = 50: an average gap of less than 4%", "h": "x\nn = 50: 0.7% over three problems"}
    given = {"a": ["1.5%"], "b": ["1.0%", "2.0%", "4.5%"], "c": ["0.5%"], "d": ["9.9%"], "e": ["0.1%"], "f": ["7.5"], "g": ["4%"], "h": ["0.7%"]}
    meaning = {"1.5": ("A", "50"), "1.0": ("B", "n=50"), "0.5": ("C", "100"), "9.9": ("POMO", "50"), "4": ("G", "50"), "0.7": ("H", "50")}
    chunks = pd.DataFrame({"chunk_id": list(texts), "paper_id": list(texts), "text": texts.values()})

    class Searcher:
        papers = pd.DataFrame({"id": list(texts), "title": list(texts), "abstract": "", "year": 2025})
        papers_about = staticmethod(lambda topic, n, a, b: list(texts))
        in_papers = staticmethod(lambda query, ids: chunks[chunks.paper_id.isin(ids)])

    def llm(cfg, prompt, schema=None):
        if schema is ask.FITS_SCHEMA:
            return json.dumps({"fits": '"e"' not in prompt})
        if schema is ask.WHAT_IS_SCHEMA:
            method, size = meaning[prompt.split("What is the number ")[1].split("%")[0]]
            return json.dumps({"method": method, "metric": "Optimality gap", "conditions": size, "covers": "all", "own": method != "POMO"})
        id_ = prompt.split('paper: "')[1][0]
        return json.dumps({"relevant": True, "results": [{"method": id_.upper(), "conditions": "n=50", "same_conditions": id_ != "h", "numbers": given[id_]}]})
    p = {"question": "Gap at n=50?", "topic": "t", "detail": "d", "value": "average gap (%)", "methods": "solvers", "year_from": None, "year_to": None}
    text, sources, note = ask.survey_numbers(p, Searcher(), CFG | {"survey_papers": 7}, llm)
    assert [s.paper_id for s in sources] == ["a", "b"]
    assert "mean 2.000, median 2.000, lowest 1.500 (A), highest 2.500 (B)" in text and "Left out 4 numbers" in note and "confirmed for: c, d, f, g, h." in note


def test_the_measured_word_ignores_the_unit():
    for value, word in {"average optimality gap (%)": "gap", "inference time (milliseconds)": "time", "training time in hours": "time"}.items():
        assert ask.measured({"value": value}) == word


def test_values_reads_every_way_of_writing_a_number():
    for text, expected in {
            "LR 10−4, then 3 × 10−4, 1e-3, 0.32% of 1,000 on CVRP100 with 12.5.": [1e-4, 3e-4, 1e-3, 0.32, 1000, 12.5],
            "3 × 10⁻⁴ on 50-node instances, pages 7-14": [3e-4, 50, 7, 14],
            "-3.90%, OR .85 (0.7–0.9), p 0,05": [-3.9, 0.85, 0.7, 0.9, 0.05],
            "10–20 patients, 1990-2000, 12\u202f345 people": [10, 20, 1990, 2000, 12345],
            "TSP-100 and COVID-19": [], "32\nE016 and 4 × 10−4, 2e-3": [32, 0.0004, 0.002]}.items():
        assert list(ask.values(text)) == expected, text


def answer_with(texts, replies, question="?", sections="Results", verifier=None):
    class Searcher(FakeSearcher):
        def search(self, question):
            return pd.DataFrame({"paper_id": (["p", "q", "r"] * 2)[:len(texts)], "section": sections, "text": texts})
    replies = list(replies)
    return ask.answer(question, Searcher(), CFG, lambda cfg, prompt: replies.pop(0), verifier=verifier)[0]


def test_a_number_must_be_in_the_passages():
    texts = ["Drug A cured 61 of 80 patients (Lee, 1998).", "two", "three"]
    assert answer_with(texts, [said(("In 1998, drug A cured 61 of 80.", [1]))]) == "In 1998, drug A cured 61 of 80. [1]"
    assert answer_with(texts, [said(("Drug A cured 61.", [3]))]) == "Drug A cured 61. [1][2]"  # the passage that has it is added
    assert "90 is not in the passages" in answer_with(texts, [said(("Drug A cured 61 of 90.", [1]))])


def test_an_answer_that_nothing_confirms_gets_a_second_look():
    class Judge:
        def check(self, question, sentence, passages):
            from litrag.verify import Check
            return Check("verified" if "good" in sentence else "not verified", 1.0, 1, "x")
    texts = ["A | s\nx"] * 6
    bad, good = said(("A bad one.", [5])), said(("A good one.", [1]))
    assert answer_with(texts, [bad, good], verifier=Judge()).startswith("A good one. [1]")
    kept = answer_with(texts, [bad, said(found=False)], verifier=Judge())
    assert kept.startswith("A bad one. [1]") and "NOT VERIFIED" in kept  # marked, not deleted
    assert answer_with(texts, [good], verifier=Judge()).startswith("A good one. [1]")  # no second look


def test_numbers_that_look_like_years_are_checked():
    assert "2000 is not in the passages" in answer_with(["Training took 100 epochs."], [said(("It took 2000 epochs.", [1]))])
    assert answer_with(["We studied it."], [said(("The 2020 study did it.", [1]))]) == "The 2020 study did it. [1]"  # the year of the paper


TABLE = "T | Table 1\nTable 1: Results.\nDrug A | Men Rate: 5% | Women Rate: 7%\nDrug B | Men Rate: 9% | Women Rate: 8%"


def test_a_clear_table_value_is_accepted_and_a_vague_question_lists_the_others():
    clear = answer_with([TABLE], [said(("It is 7%.", [1]))], question="Rate of drug A in women?", sections="Table 1")
    assert clear == "It is 7%. [1]"
    vague = answer_with([TABLE], [said(("It is 7%.", [1]))], question="Rate of drug A?", sections="Table 1")
    assert "fits several values" in vague and "Men Rate: 5% (p)" in vague and "Women Rate: 7% (p)" in vague and "9%" not in vague


def test_a_prompt_that_is_too_long_is_shortened():
    def llm(cfg, prompt):
        if "three" in prompt:
            raise ask.TooLong
        return said(("A.", [1]))
    assert ask.answer("?", FakeSearcher(), CFG, llm)[0] == "A. [1]"


def test_each_sentence_shows_its_evidence_with_the_source_number_of_the_answer():
    from litrag.verify import Check
    checks = [Check("verified", 1.0, 1, "Aspirin helps."), Check("not verified", 0.1, 1, "x")]
    text = ask.evidence([("It helps.", [2]), ("It cures.", [1])], checks)
    assert '1. supported by [1] "Aspirin helps."' in text and '2. NOT VERIFIED, closest is [2] "x"' in text


def test_a_quote_must_have_the_same_numbers():
    assert ask.plain("a gap of 1.5 %") != ask.plain("a gap of 15%") and ask.plain("-3 to 5") != ask.plain("3 to 5")
    assert ask.plain("vari- ants, of 2") == ask.plain("variants of 2")


def test_other_values_from_other_papers_are_named():
    hits = [SimpleNamespace(paper_id="lee2019"), SimpleNamespace(paper_id="kim2021")]
    assert ask.from_papers("How many died?", [("Aspirin had 4 deaths.", [1]), ("Aspirin had 9 deaths.", [2])], hits) == ["4 (lee2019)", "9 (kim2021)"]
    assert ask.from_papers("How many died?", [("Aspirin had 4 deaths.", [1]), ("Aspirin had 9 deaths.", [1])], hits) == []
    assert ask.from_papers("?", [("Aspirin had 4 deaths.", [1]), ("The trial ran for 9 years in two countries.", [2])], hits) == []


def test_the_answer_comes_before_the_question_which_value_is_meant(monkeypatch, capsys):
    plan = {"question": "Rate?", "kind": "one", "value": "", "topic": "x", "detail": "x"}
    asked = []
    monkeypatch.setattr(ask, "plan", lambda *a: dict(plan))
    monkeypatch.setattr(ask, "answer", lambda question, *a, **k: (asked.append(question) or ("7%" if "women" in question else f"5%\n\n{ask.SEVERAL}"), []))
    monkeypatch.setattr(ask.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(ask.clarify, "__defaults__", ((), lambda prompt: "in women"))
    searcher = FakeSearcher()
    searcher.chunks = pd.DataFrame({"paper_id": ["p"], "page": [1]})
    assert ask.show("Rate?", searcher, {"llm": {}}) == "Rate? (in women)"
    assert asked == ["Rate?", "Rate? (in women)"] and capsys.readouterr().out.index("5%") >= 0


def test_a_question_is_split_or_searched_as_it_is():
    reply = json.dumps({"paper": " a trial of aspirin ", "detail": "rate of bleeding"})
    assert ask.split("?", CFG, lambda *a: reply) == {"paper": "a trial of aspirin", "detail": "rate of bleeding"}
    assert ask.split("?", CFG, lambda *a: "") is None and ask.split("?", CFG, lambda *a: "[]") is None


def test_reads_on_in_the_next_passages_when_the_first_have_no_answer():
    shown = []

    def llm(cfg, prompt, schema=None):
        if schema is ask.PARTS_SCHEMA:
            return json.dumps({"paper": "a", "detail": "b"})
        if schema is ask.PICK_SCHEMA:
            return json.dumps({"papers": []})
        shown.append(prompt)
        return said(("It is four.", [1])) if "four" in prompt else said(found=False)
    text, sources = ask.answer("?", FakeSearcher(), CFG, llm)
    assert (text, sources[0].text, len(shown)) == ("It is four. [1]", "four", 2)
    assert ask.answer("?", FakeSearcher(), CFG, lambda c, p, s=None: json.dumps({"paper": "a", "detail": "b"}) if s is ask.PARTS_SCHEMA else said(found=False)) == (ask.REFUSAL, [])


def test_the_model_picks_the_described_paper_among_the_candidates():
    def llm(cfg, prompt, schema=None):
        if schema is ask.PICK_SCHEMA:
            assert "[2] Q (2020)" in prompt
            return json.dumps({"papers": [2, 2, 7]})
        return json.dumps({"paper": "a study", "detail": "d"})
    searcher = FakeSearcher()
    assert ask.split("?", CFG, llm, searcher) == {"paper": "a study", "detail": "d", "chosen": ["q"]}
