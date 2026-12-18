import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from litrag import ask

CFG = {"attempts": 2}


class FakeSearcher:
    papers = pd.DataFrame({"id": ["p", "q", "r"], "title": ["P", "Q", "R"], "year": 2020})
    texts = ["one", "two", "three"]

    def search(self, question):
        return pd.DataFrame({"paper_id": ["p", "q", "r"], "section": "Results", "text": self.texts})

    def cited(self, text):
        return []

    def introduced(self, question):
        return {}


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
            return json.dumps({"method": method, "metric": "Optimality gap", "conditions": size, "covers": "all"})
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
    for text, expected in {
            "LR 10−4, then 3 × 10−4, 1e-3, 0.32% of 1,000 on CVRP100 with 12.5.": [1e-4, 3e-4, 1e-3, 0.32, 1000, 12.5],
            "3 × 10⁻⁴ on 50-node instances, pages 7-14": [3e-4, 50, 7, 14],
            "-3.90%, OR .85 (0.7–0.9), p 0,05": [-3.9, 0.85, 0.7, 0.9, 0.05],
            "10–20 patients, 1990-2000, 12\u202f345 people": [10, 20, 1990, 2000, 12345],
            "TSP-100 and COVID-19": []}.items():
        assert list(ask.values(text)) == expected, text


def answer_with(texts, replies, meaning=lambda passage: "x", fits=lambda prompt: True, question="?", sections="Results"):
    class Searcher(FakeSearcher):
        def search(self, question):
            return pd.DataFrame({"paper_id": ["p", "q", "r"][:len(texts)], "section": sections, "text": texts})
    replies = list(replies)

    def llm(cfg, prompt, schema=None):
        if schema is ask.MEANING_SCHEMA:
            return json.dumps({"method": meaning(prompt), "metric": "gap", "setting": ""})
        return json.dumps({"conflict": "", "fits": fits(prompt)}) if schema is ask.ANSWERS_SCHEMA else replies.pop(0)
    return ask.answer(question, Searcher(), CFG, llm)[0]


def test_a_number_with_another_meaning_is_retried_then_marked_or_left_out():
    def reply(*replies):
        return answer_with(["AM gap 1.67%", "POMO gap 0.32%", "three"], replies, question="Gap of POMO?",
                           meaning=lambda prompt: "AM" if "AM gap" in prompt else "POMO", fits=lambda prompt: "method: POMO" in prompt)
    wrong, right = said(("The gap is 1.67%.", [1])), said(("The gap is 0.32%.", [1]))
    assert reply(wrong, right) == "The gap is 0.32%. [1]"
    assert reply(said(("The gap is 0.32%.", [3]))) == "The gap is 0.32%. [1][2]"  # the passage that has it is added
    assert reply(wrong, said(found=False)) == ask.REFUSAL
    absent = said(("The gap is 0.5%.", [1]))
    assert "NOT CONFIRMED" in reply(absent) and "0.5 is not in the passages" in reply(absent)
    both = reply(said(("The gap is 0.32%.", [2]), ("The gap is 1.67%.", [1])))
    assert both.startswith("The gap is 0.32%. [1]\n\nLeft out") and "1.67 seems to be: gap, AM" in both


def test_numbers_that_look_like_years_are_checked():
    assert "2000 is not in the passages" in answer_with(["Training took 100 epochs."], [said(("It took 2000 epochs.", [1]))])
    assert answer_with(["We studied it."], [said(("The 2020 study did it.", [1]))]) == "The 2020 study did it. [1]"  # the year of the paper


TABLE = "T | Table 1\nTable 1: Results.\nDrug A | Men Rate: 5% | Women Rate: 7%\nDrug B | Men Rate: 9% | Women Rate: 8%"


def test_a_clear_table_value_is_accepted_and_a_vague_question_lists_the_others():
    clear = answer_with([TABLE], [said(("It is 7%.", [1]))], question="Rate of drug A in women?", sections="Table 1")
    assert clear == "It is 7%. [1]"
    vague = answer_with([TABLE], [said(("It is 7%.", [1]))], question="Rate of drug A?", sections="Table 1")
    assert "fits several values" in vague and "Men Rate: 5% (p)" in vague and "Women Rate: 7% (p)" in vague and "9%" not in vague
    other = answer_with([TABLE], [said(("It is 9%.", [1]))], question="Rate of drug A in women?", sections="Table 1", fits=lambda prompt: False)
    assert other == ask.REFUSAL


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


def test_each_sentence_shows_its_evidence_with_the_source_number_of_the_answer():
    from litrag.verify import Check
    hits = [SimpleNamespace(text="A | s\nx"), SimpleNamespace(text="B | s\nAspirin helps.")]
    verifier = SimpleNamespace(check=lambda q, s, passages: Check("verified", 1.0, 1, "Aspirin helps.") if "helps" in s else Check("not verified", 0.1, 1, "x"))
    text = ask.evidence("?", [("It helps.", [2]), ("It cures.", [1])], hits, verifier)
    assert '1. supported by [1] "Aspirin helps."' in text and '2. NOT VERIFIED, closest is [2] "x"' in text


def test_a_quote_must_have_the_same_numbers():
    assert ask.plain("a gap of 1.5 %") != ask.plain("a gap of 15%") and ask.plain("-3 to 5") != ask.plain("3 to 5")
    assert ask.plain("vari- ants, of 2") == ask.plain("variants of 2")


def test_other_values_from_other_papers_are_named():
    hits = [SimpleNamespace(paper_id="lee2019"), SimpleNamespace(paper_id="kim2021")]
    assert ask.from_papers("How many died?", [("Aspirin had 4 deaths.", [1]), ("Aspirin had 9 deaths.", [2])], hits) == ["4 (lee2019)", "9 (kim2021)"]
    assert ask.from_papers("How many died?", [("Aspirin had 4 deaths.", [1]), ("Aspirin had 9 deaths.", [1])], hits) == []
    assert ask.from_papers("?", [("Aspirin had 4 deaths.", [1]), ("The trial ran for 9 years in two countries.", [2])], hits) == []


def test_extra_detail_from_the_source_does_not_spoil_an_answer():
    texts = ["Drug A cured 61 of 80 patients (Lee, 1998)."]
    fits = lambda prompt: "cured 61" in prompt
    meaning = lambda prompt: "cured 61" if "number 61" in prompt else "patients"
    sentence = "In the study of 1998, drug A cured 61 of 80 patients."
    assert answer_with(texts, [said((sentence, [1]))], meaning=meaning, fits=fits, question="How many did drug A cure?") == f"{sentence} [1]"
    made_up = "Drug A cured 61 of 90 patients."
    assert "90 is not in the passages" in answer_with(texts, [said((made_up, [1]))], meaning=meaning, fits=fits, question="How many did drug A cure?")
