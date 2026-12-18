from litrag import verify

STUDY = ("Aspirin in older adults | Results\nAfter 4.6 years, aspirin did not reduce mortality. Major bleeding\noccurred in 3.8% of the aspirin group "
         "and in 2.7% of the placebo group. The ASPREE trial was run in two countries.")
TABLE = ("Aspirin in older adults | Table 2\nTable 2. Outcomes by study group (%).\nMajor bleeding | Aspirin: 3.8 | Placebo: 2.7 | Change: -3.9\n"
         "Stroke | Aspirin: 1.9 | Placebo: 2.1\nStroke | women | Aspirin: 1.2 | Placebo: 1.4")


def check(sentence, *passages, sure=lambda source, sentence: 1.0, denies=lambda source: 0.0):
    """With a stand-in for the model."""
    verifier = verify.Verifier({"verifier": "a model"})
    verifier.judge = lambda pairs: [(sure(*p), denies(p[0])) for p in pairs]
    return verifier.check("?", sentence, passages)


def test_table_values_need_the_right_row_and_column():
    assert check("Major bleeding occurred in 3.8% of the aspirin group.", TABLE) == ("verified", 1.0, 1, "Major bleeding | Aspirin: 3.8")
    for wrong in ("Major bleeding occurred in 3.8% of the placebo group.",  # another column
                  "Stroke occurred in 3.8% of the aspirin group.",  # another row
                  "Bleeding occurred in 1.9% of the group.",  # fits other cells better
                  "Major bleeding occurred in 5% of the aspirin group.",  # no such value
                  "The change in major bleeding was 3.9."):  # the sign differs
        assert check(wrong, TABLE).label == "not verified", wrong


def test_a_left_out_condition_is_not_verified():
    table = "Trial | Table 1\nTable 1. Results.\nDrug A | dose 10 | Deaths: 4\nDrug A | dose 20 | Deaths: 9"
    assert check("Drug A had 4 deaths.", table).label == "not verified"
    assert check("Drug A at dose 10 had 4 deaths.", table).label == "verified"


def test_the_quote_is_the_stretch_the_model_is_sure_of():
    found = check("Aspirin did not lower mortality.", TABLE, STUDY, sure=lambda source, _: 0.97 if source.endswith("did not reduce mortality.") else 0.2)
    assert found == ("verified", 0.97, 2, "After 4.6 years, aspirin did not reduce mortality.")


def test_numbers_and_names_must_be_in_the_source_whatever_the_model_says():
    assert check("Bleeding occurred in 3.8% of the aspirin group.", STUDY).label == "verified"
    assert check("Bleeding occurred in 38% of the aspirin group.", STUDY).label == "not verified"
    assert check("In the STAREE trial, aspirin did not reduce mortality.", STUDY).label == "not verified"


def test_an_unsure_model_still_shows_where_to_look():
    found = check("Aspirin reduces mortality.", STUDY, sure=lambda *_: 0.3)
    assert found.label == "not verified" and "did not reduce mortality" in found.quote


def test_a_stretch_that_denies_the_sentence_wins():
    found = check("Aspirin has an effect on mortality.", STUDY, denies=lambda source: 0.99 if source.endswith("did not reduce mortality.") else 0.0)
    assert found.label == "not verified" and found.quote.endswith("did not reduce mortality.")


def test_without_a_model_nothing_is_checked():
    assert verify.Verifier({}).check("?", "Aspirin works.", [STUDY]).label == "not checked"


def test_numbers_keep_their_sign():
    assert verify.numbers("from -3.9% to 2, 1e-4 and (–7)") == {-3.9, 2, 0.0001, -7}


def test_names_may_be_spelled_out_and_the_question_may_be_repeated():
    passage = "Lost Ancient Tablets | Results\nThe Lost Ancient Tablets were found in 12 caves."
    assert verify.unknown_names("LATs were found in caves.", passage) == []
    assert verify.unknown_names("The kroD100 tablets and GPT-4 were found.", passage) == ["GPT-4"]
    verifier = verify.Verifier({"verifier": "a model"})
    verifier.judge = lambda pairs: [(1.0, 0.0)] * len(pairs)
    assert verifier.check("What did Lee et al. (2025) find?", "Lee et al. (2025) found them in 12 caves.", [passage]).label == "verified"
    assert verifier.check("What did Lee et al. find?", "They were found in 13 caves.", [passage]).label == "not verified"


def test_every_number_in_the_names_of_a_cell_must_be_stated():
    table = ("Trials | Table 3\nTable 3. Deaths.\nPatients 100 | Drug A (dose=1000) | Deaths: 4\nPatients 500 | Drug A (dose=1000) | Deaths: 7\n"
             "Smith et al. [12] | Battles: 31")
    assert check("Drug A at a dose of 1000 had 4 deaths.", table).label == "not verified"
    found = verify.Verifier({"verifier": "a model"}).check("How many deaths in 100 patients?", "Drug A at a dose of 1000 had 4 deaths.", [table])
    assert found.label == "verified"
    assert check("Smith et al. count 31 battles.", table).label == "verified"  # a reference number is no condition


def test_references_and_footnote_marks_are_no_conditions():
    table = "Wars | Table 2\nTable 2. Battles.\nThe Hundred Years' War (Smith et al. 1998) | France∗2 | Battles in phase 3: 31"
    assert check("The Hundred Years' War had 31 battles in France in phase3.", table).label == "verified"


def test_a_table_must_have_the_names_of_the_sentence():
    table = "Trials | Table 4\nTable 4. Results.\nDrug A | Score: 31\nDrug B | Score: 44"
    assert check("Drug A has a score of 31.", table).label == "verified"
    assert check("Drug A has a HAMD score of 31.", table).label == "not verified"
