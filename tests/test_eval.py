import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "eval"))
import answers
import generate
from retrieval import exact_interval, interval

from litrag.ask import REFUSAL


def outcome(text, question="What dose did the trial of Smith et al. use?", **q):
    return answers.score({"type": "fact", "question": question, "answer": ""} | q, text)["outcome"]


@pytest.mark.parametrize("text, expected", [
    ("The dose was 5.2%. [1]", "right"),
    ("The dose was 5.2 percent. [1][12]", "right"),
    ("The dose was 5.2% or 7.1%. [1]", "conflicting"),
    ("The dose was 5.2%. [1]\nThe dose was 7.1%. [2]", "conflicting"),
    ("The dose was 5.2% for 40 patients over 3 weeks. [1]", "right"),  # other kinds of numbers do not compete
    ("The dose was 5.2. [1]", "incomplete"),  # no unit
    ("The dose was 5.2 mg. [1]", "wrong"),
    ("The dose was 7.1%. [1]", "wrong"),
    ("The dose was 15.2%. [5]", "wrong"),
    (f"{REFUSAL}", "refused"),
    ("The dose was 5.2%. [1]\n\nNOT CONFIRMED, check the source", "marked"),
])
def test_one_number_with_a_unit(text, expected):
    assert outcome(text, numbers=["5.2"], unit="%") == expected


def test_a_citation_is_not_the_answer():
    assert outcome("They do not say it. [3]", numbers=["3"]) == "wrong"


def test_numbers_without_a_unit():
    ask = {"question": "How many wards took part in 1918?", "numbers": ["12"]}
    assert outcome("12 wards took part in 1918.", **ask) == "right"
    assert outcome("12 wards took part, later 15 wards.", **ask) == "conflicting"
    assert outcome("12 wards took part, with 300 beds.", **ask) == "right"
    assert outcome("12 wards took part, or 15.", **ask) == "conflicting"
    assert outcome("12 wards took part, or 15.", **ask, also=["15"]) == "right"


def test_several_right_values():
    both = {"numbers": ["5", "8"], "unit": "mg"}
    assert outcome("5 mg for adults and 8 mg for teenagers", **both) == "right"
    assert outcome("5 mg for adults", **both) == "incomplete"
    assert outcome("5 mg for adults and 9 mg for teenagers", **both) == "wrong"
    assert outcome("5 mg, 8 mg and 9 mg", **both) == "conflicting"


def test_written_in_another_way():
    assert outcome("It took 90 minutes.", numbers=["1.5"], unit="h") == "right"
    assert outcome("It took 1.5 minutes.", numbers=["1.5"], unit="h") == "wrong"
    assert outcome("They used 30M letters.", numbers=["30000000"]) == "right"
    assert outcome("They used 0.2 M letters.", numbers=["200000"]) == "right"
    assert outcome("The sum was 23378, 10.2% more.", numbers=["10.2"]) == "right"  # the answer itself tells the unit
    assert outcome("The rate is 10−4.", numbers=["0.0001"]) == "right"


def test_text_answers():
    two = {"says": ["plague|pestilence", "famine"]}
    assert outcome("Plague and famine.", **two) == "right"
    assert outcome("Only the plague.", **two) == "incomplete"
    assert outcome("War.", **two) == "wrong"
    assert outcome("It was unlessened.", says=["less"]) == "wrong"
    assert outcome("40 wards", says=["4|four"]) == "wrong"


def test_unanswerable():
    assert outcome(REFUSAL, type="none") == "right"
    assert outcome("5 mg", type="none") == "wrong"
    assert answers.score({"type": "none", "question": "?"}, "5 mg\n\nNOT CONFIRMED") == {"outcome": "marked", "content": "wrong"}


def test_loose_patterns():
    questions = [{"question": "Did fewer patients relapse?", "answer": "Yes, fewer", "says": ["fewer"]},
                 {"question": "Which plant was used?", "answer": "foxglove", "says": ["foxglove"]}]
    assert answers.loose(questions) == [("Did fewer patients relapse?", "fewer")]


def test_intervals_are_honest_for_perfect_scores():
    low, high = exact_interval(20, 20)
    assert round(low, 3) == 0.832 and high == 1
    assert interval([True] * 20) == (low, high)


def test_fingerprint_changes_with_settings_and_index(tmp_path):
    (tmp_path / "local").mkdir()
    built = tmp_path / "local" / "chunks.faiss.txt"
    built.write_text("a")
    first = answers.fingerprint(tmp_path, {"top_k": 5})
    assert answers.fingerprint(tmp_path, {"top_k": 5}) == first
    assert answers.fingerprint(tmp_path, {"top_k": 6}) != first
    built.write_text("b")
    assert answers.fingerprint(tmp_path, {"top_k": 5})["index"] != first["index"]


def test_generated_questions_are_checked_by_rule():
    table = "Title | Table 1\nTable 1: Deaths\nWard A | 1918 Deaths: 12 | 1919 Deaths: 1,205\nWard B | 1918 Deaths: 3 (1%)"
    assert generate.cells(table) == [("Ward A", "1918 Deaths", "12"), ("Ward A", "1919 Deaths", "1,205")]
    assert generate.agree("12 mg", "a dose of 12 mg") and not generate.agree("12 mg", "13 mg")
    assert generate.agree("The plague", "plague") and not generate.agree("", "plague")
    passage = "Every nurse was asked to write down the hour of each visit."
    assert generate.copied("Why was every nurse asked to write down the hour?", passage, n=6)
    assert not generate.copied("What did nurses have to note?", passage, n=6)


def test_a_number_written_as_a_word_counts():
    q = {"type": "fact", "question": "How many departures work well?", "numbers": [3]}
    assert answers.score(q, "Three departures work well. [1]")["outcome"] == "right"


def test_only_percent_and_time_need_their_unit():
    q = {"type": "fact", "question": "How many were trained?", "numbers": [120000], "unit": "instances"}
    assert answers.score(q, "It trains on 120,000 problem instances. [1]")["outcome"] == "right"
    q = {"type": "fact", "question": "How large is the gap?", "numbers": [5], "unit": "%"}
    assert answers.score(q, "The gap is 5 h. [1]")["outcome"] != "right"


def test_errors_places_and_more_digits_are_no_contradiction():
    q = {"type": "table", "question": "How large is the gap?", "numbers": ["2.99"], "unit": "%"}
    for text in ("The gap is 2.99% ± 0.4% (Table 8).", "The gap is 2.993%, rounded to 2.99%."):
        assert answers.score(q, text)["outcome"] == "right"
    assert answers.score(q, "The gap is 2.99% or 3.1%.")["outcome"] == "conflicting"
    assert answers.score(q | {"numbers": ["3.8"]}, "The gap is 3.84%.")["outcome"] == "wrong"
