from types import SimpleNamespace

from tokenizers import Tokenizer, models, pre_tokenizers

from litrag import ask, chunk, tables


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


def test_tables_without_results_are_left_out():
    assert tables.read(table(cells("a", "b"), cells("c", "d"))) == []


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


def test_a_table_number_is_checked_by_its_names_without_the_model():
    hit = SimpleNamespace(section="Table 1", text=CHUNK)
    assert [ok for ok, _ in ask.meanings("What gap does POMO reach on CVRP100?", 0.98, hit)] == [True, False]
    assert [ok for ok, _ in ask.meanings("What gap does POMO reach on CVRP50?", 0.98, hit)] == [False, False]  # no such size here
    assert ask.meanings("?", 0.98, SimpleNamespace(section="Results", text=CHUNK)) == [None]
