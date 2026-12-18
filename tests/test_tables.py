from types import SimpleNamespace

from tokenizers import Tokenizer, models, pre_tokenizers

from litrag import chunk, tables


def cells(*texts, tag="td", **attrs):
    extra = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return "".join(f'<{tag} class="ltx_td"{extra}>{t}</{tag}>' for t in texts)


def table(*rows, caption="Table 2: Gaps."):
    body = "".join(f'<tr class="ltx_tr">{r}</tr>' for r in rows)
    return f'<figure class="ltx_table"><figcaption>{caption}</figcaption><table class="ltx_tabular"><tbody>{body}</tbody></table></figure>'


HTML = table(cells("", "") + cells("TSP100", "<math>n=50<annotation>n=50</annotation></math>", colspan=2),
             cells("", "Method", "Obj.", "Gap", "Obj.", "Gap"),
             cells("RL", rowspan=2) + cells("AM<br>(greedy)", "8.12", "4.53%", "5.80", "-"),
             cells("POMO", "7.77", "0.14%", "5.69", "0.03%"),
             cells("", "", "CVRP100", "CVRP100", "CVRP50", "CVRP50"),
             cells("", "POMO", "15.73", "0.32%", "10.42", "0.45%"))


def test_every_value_gets_its_full_column_name():
    [(caption, rows)] = tables.read(HTML)
    assert caption == "Table 2: Gaps."
    assert rows == ["RL | AM (greedy) | TSP100 Obj.: 8.12 | TSP100 Gap: 4.53% | n=50 Obj.: 5.80",
                    "RL | POMO | TSP100 Obj.: 7.77 | TSP100 Gap: 0.14% | n=50 Obj.: 5.69 | n=50 Gap: 0.03%",
                    "POMO | CVRP100: 15.73 | CVRP100: 0.32% | CVRP50: 10.42 | CVRP50: 0.45%"]


def test_small_tables_without_results_are_left_out():
    assert tables.read(table(cells("a", "b"), cells("c", "d"))) == []


def ruled(row):
    return row.replace('class="ltx_td"', 'class="ltx_td ltx_border_t"')


def rows(*html):
    [(_, found)] = tables.read(table(*html))
    return found


def test_a_text_row_is_no_header_and_a_header_may_have_numbers():
    assert rows(ruled(cells("", "Ward 10", "Ward 20")), ruled(cells("Dose", "1.5", "2")), cells("Drug", "Aspirin", "Aspirin"),
                ruled(cells("Visits", "3", "4"))) == [
        "Dose | Ward 10: 1.5 | Ward 20: 2", "Drug | Ward 10: Aspirin | Ward 20: Aspirin", "Visits | Ward 10: 3 | Ward 20: 4"]


def test_medicine_table():
    assert rows(ruled(cells("Outcome", "Treatment", "Hazard ratio (95% CI)", "p")),
                ruled(cells("Death", "Drug A", "HR 0.85 (0.7-0.9)", "0.03")),
                cells("", "Drug B", "HR 0.91 (0.8-1.1)", "0.20"),
                ruled(cells("Women", colspan=4)),
                ruled(cells("Stroke", "Drug A", "HR 1.02 (0.9-1.2)", "0.61"))) == [
        "Death | Drug A | Hazard ratio (95% CI): HR 0.85 (0.7-0.9) | p: 0.03",
        "Death | Drug B | Hazard ratio (95% CI): HR 0.91 (0.8-1.1) | p: 0.20",
        "Women | Stroke | Drug A | Hazard ratio (95% CI): HR 1.02 (0.9-1.2) | p: 0.61"]


def test_history_table_with_years_as_header():
    assert rows(ruled(cells("Country", rowspan=2) + cells("Population", "Exports", colspan=2)),
                cells("1820", "1870", "1820", "1870"),
                ruled(cells("France", "31.2", "38.4", "0.5", "2.5")), cells("Spain", "12.2", "16.2", "-", "0.9")) == [
        "France | Population 1820: 31.2 | Population 1870: 38.4 | Exports 1820: 0.5 | Exports 1870: 2.5",
        "Spain | Population 1820: 12.2 | Population 1870: 16.2 | Exports 1870: 0.9"]


def test_a_group_name_over_one_of_its_columns_counts_for_all():
    assert rows(ruled(cells("", "", "1820", "", "", "1870", "")), cells("City", "Births", "Deaths", "Tax", "Births", "Deaths", "Tax"),
                ruled(cells("Lyon", "1", "2", "3", "4", "5", "6"))) == [
        "Lyon | 1820 Births: 1 | 1820 Deaths: 2 | 1820 Tax: 3 | 1870 Births: 4 | 1870 Deaths: 5 | 1870 Tax: 6"]


def test_numbers_that_name_a_row_are_part_of_its_name():
    found = rows(ruled(cells("Age", "Sex", "Year", "Cases")), ruled(cells("40", "F", "1990", "7")), cells("40", "F", "2000", "9"),
                 cells("50", "F", "1990", "8"), cells("50", "F", "2000", "6"))
    assert found[1] == "Age 40 | F | Year 2000 | Cases: 9"
    assert tables.cells("\n\n" + found[1]) == [("Age 40 | F | Year 2000", "Cases", "9")]


def test_several_rows_in_one_are_taken_apart():
    inner = '<table class="ltx_tabular"><tr class="ltx_tr"><td class="ltx_td">{}</td></tr><tr class="ltx_tr"><td class="ltx_td">{}</td></tr></table>'
    assert rows(ruled(cells("Group", "Mean")), ruled(cells("Both", "1")), ruled(cells(inner.format("Men", "Women"), "3.1<br>4.2"))) == [
        "Both | Mean: 1", "Men | Mean: 3.1", "Women | Mean: 4.2"]
    assert rows(ruled(cells("Group", "Mean")), ruled(cells("Both", "1")), ruled(cells("Men<br>over 60", "3.1<br>(0.3)")))[1] == "Men over 60 | Mean: 3.1 (0.3)"


def test_an_empty_check_mark_is_not_filled_in():
    assert rows(ruled(cells("Diet", "Sport", "Weight")), ruled(cells("✓", "", "80")), cells("", "✓", "82"), cells("✓", "✓", "78")) == [
        "Diet ✓ | Weight: 80", "Sport ✓ | Weight: 82", "Diet ✓ | Sport ✓ | Weight: 78"]


def test_tables_of_text_are_kept_and_cells_reads_back_every_line():
    found = rows(ruled(cells("Source", "Claim", "Evidence")),
                 ruled(cells("Letter", "The king left: in May", "Seen by two people who wrote about it later")),
                 cells("Diary", "He stayed | at home", "A single page without a date, found in the old house"))
    assert found[0].startswith("Letter | Claim: The king left")
    assert [(row, column) for row, column, _ in tables.cells("\n\n" + "\n".join(found))] == [
        ("Letter", "Claim"), ("Letter", "Evidence"), ("Diary", "Claim"), ("Diary", "Evidence")]


def test_leftovers_of_latex_commands_are_removed():
    command = '<span class="ltx_ERROR undefined">\\Block</span>'
    assert rows(ruled(cells("Device", command + "[c]Energy (J)", command + "1-2Time")), ruled(cells("Pump", "3", "4"))) == [
        "Pump | Energy (J): 3 | Time: 4"]


def test_exact_tables_replace_the_rows_of_the_pdf_text():
    tok = Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    words = "Our method is the best of all methods that we have tried in this long and careful study of routing problems."
    pages = [f"1 Introduction\n{words}", f"Table 2: Gaps.\nPOMO 7.77 0.14% 5.69 0.03%\n{words}\nOther 1.11 2.22 3.33"]
    paper = SimpleNamespace(id="p", title="T", abstract="", notes="")
    chunks = chunk.chunk_paper(paper, pages, tok, 200, 10, HTML)
    text, exact = chunks[0]["text"], chunks[-1]
    assert "0.14%" not in text and "3.33" in text
    assert (exact["section"], exact["page"]) == ("Table 2", 2) and "TSP100 Gap: 0.14%" in exact["text"]
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_a_long_row_is_split_and_every_piece_keeps_its_name():
    row = "POMO | CVRP Gap: 1% | OVRP Gap: 2% | VRPB Gap: 3%"
    assert chunk.split_row(row, lambda text: len(text.split()), 9) == ["POMO | CVRP Gap: 1% | OVRP Gap: 2%", "POMO | VRPB Gap: 3%"]


def test_a_long_cell_is_split_and_every_piece_keeps_its_names():
    pieces = chunk.split_row("Diary | Claim: a b c d e f g h", lambda text: len(text.split()), 8)
    assert pieces == ["Diary | Claim: a b c d", "Diary | Claim: e f g h"]


def test_sentences_with_table_numbers_stay_in_the_text():
    sentence = "The mean rose from 1.25 to 2.50 and then fell to 0.75 in the last year."
    found = [("", ["A | x: 1.25 | y: 2.50 | z: 0.75"])]
    assert chunk.drop_table_rows([f"Group A 1.25 2.50 0.75\n{sentence}"], found) == [sentence]


def test_side_by_side_tables_become_separate_rows():
    rows = [[("", 1, 1, True), ("Solver", 1, 1, True), ("Gap", 1, 1, True), ("", 1, 1, True), ("Solver", 1, 1, True), ("Gap", 1, 1, True)],
            [("VRPBL", 1, 1, False), ("2D-Ptr", 1, 1, False), ("4.4%", 1, 1, False), ("VRPBLTW", 1, 1, False), ("2D-Ptr", 1, 1, False), ("2.1%", 1, 1, False)]]
    assert tables.lines(rows) == ["VRPBL | 2D-Ptr | Gap: 4.4%", "VRPBLTW | 2D-Ptr | Gap: 2.1%"]


CHUNK = """Sym-NCO | Table 1
Table 1: Results on CVRP.
RL | POMO | TSP (N=100) Gap: 0.14% | CVRP (N=100) Gap: 0.98%
RL | POMO-MTL | TSP (N=100) Gap: 0.98% | CVRP (N=100) Gap: 2.50%"""


def test_the_cell_whose_row_and_column_fit_the_question_comes_first():
    assert tables.cells(CHUNK)[1] == ("RL | POMO", "CVRP (N=100) Gap", "0.98%")
    assert tables.best_cells("What gap does POMO reach on CVRP100?", [CHUNK])[0][2:] == ("RL | POMO", "CVRP (N=100) Gap", "0.98%")
    assert tables.best_cells("What gap does POMO-MTL reach on TSP100?", [CHUNK])[0][2:] == ("RL | POMO-MTL", "TSP (N=100) Gap", "0.98%")


def test_a_header_goes_on_while_its_cells_are_still_split():
    wide = [[("Year", 1, 1, False), ("1990", 4, 1, False), ("2000", 4, 1, False)],
            [("Dose", 1, 1, False)] + [(d, 2, 1, False) for d in ("5", "10", "5", "10")],
            [("Measure", 1, 1, False)] + [(m, 1, 1, False) for m in ("Cases", "Share") * 4],
            [("France", 1, 1, False)] + [(str(n), 1, 1, False) for n in range(11, 19)]]
    line = tables.lines(wide, {0, 1, 2, 3, 4})[0]
    assert "1990 Dose 10 Share: 14" in line and "2000 Dose 5 Cases: 15" in line


def test_a_short_form_of_the_question_words_finds_its_row():
    table = "Trials | Table 1\nTable 1. Outcomes.\nRCT | Deaths: 4\nObservational study | Deaths: 9"
    assert tables.best_cells("How many deaths were there in the randomized controlled trial?", [table])[0][4] == "4"


def test_a_group_name_need_not_reach_the_last_column():
    rows = [[("Group", 1, 1, False), ("Cases", 1, 1, False), ("Deaths", 1, 1, False), ("Share", 1, 1, False), ("Note", 1, 1, False)],
            [("", 1, 1, False), ("Women", 3, 1, False), ("", 1, 1, False)],
            [("Aspirin", 1, 1, False)] + [(n, 1, 1, False) for n in ("40", "4", "10%", "7")],
            [("", 1, 1, False), ("Men", 3, 1, False), ("", 1, 1, False)],
            [("Aspirin", 1, 1, False)] + [(n, 1, 1, False) for n in ("50", "9", "18%", "8")]]
    women, men = tables.lines(rows, {0, 1, 2, 3, 4})
    assert women.startswith("Women | Aspirin | Cases: 40") and men.startswith("Men | Aspirin | Cases: 50")


def test_words_in_place_of_results_are_values():
    cell = lambda text, span=1: (text, span, 1, False)
    rows = [[cell("Trial"), cell("Deaths"), cell("Days")], [cell("A"), cell("4"), cell("30")],
            [cell("B"), cell("not reported"), cell("not reported")], [cell("C"), cell("not reported", 2)]]
    assert tables.lines(rows, {1})[1:] == ["B | Deaths: not reported | Days: not reported", "C | Deaths: not reported | Days: not reported"]
