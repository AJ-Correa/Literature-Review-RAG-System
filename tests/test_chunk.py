from types import SimpleNamespace

from tokenizers import Tokenizer, models, pre_tokenizers

from litrag import chunk

PAPER = """Some Title
Abstract
We study routing.
1 Introduction
Routing matters.
1. a list item that is not a heading
2 Method
2.1 Encoder
Text of the encoder.
7 Attention, learn to solve
Acknowledgements
We thank nobody.
References
Kool, W. Attention, learn to solve routing problems.
A Survey of routing with neural networks
{appendix}"""


def names(text):
    return [s[0] for s in chunk.sections(text)]


def test_sections_skip_lists_acknowledgements_and_references():
    body = ["", "Abstract", "1 Introduction", "2 Method", "2.1 Encoder"]
    assert names(PAPER.format(appendix="")) == body
    text = PAPER.format(appendix="Appendix A Proofs\nThe proof.")
    assert names(text) == body + ["Appendix"]
    assert not any("Kool" in text[s:e] for _, s, e in chunk.sections(text))


def test_addresses_contents_and_equations_are_no_headings_and_numbered_references_end_the_text():
    text = """1 University of Somewhere, Some City
2 Institute of History, jane@example.org
1 Introduction . . . . . . . 3
1 Introduction
Trade grew.
2 The total is x = a + b + more
2 Sources
Letters.
3. References
Smith, J. A history of trade."""
    assert names(text) == ["", "1 Introduction", "2 Sources"]


def test_appendix_is_not_confused_with_references():
    refs = 'References\nA. Laterre, and T. Barrett, "Title"\nA Survey of routing networks\n'
    assert chunk.appendix_start(refs + "B. Dietrich, and M. Udell\n") is None
    for heads in ("A. Proofs of it\nx\nB. More data", "A MORE PROOFS\nB MORE DATA", "A Proofs of it\nA.1 First proof"):
        assert chunk.appendix_start(refs + heads) == len(refs)


def test_running_headers_and_page_numbers_are_dropped():
    pages = [f"Le et al. {i}\nbody {w}\nmore {w}\nlast {w}\n{i}" for i, w in enumerate(["one", "two", "three"])]
    assert chunk.drop_running_headers(pages)[0] == "body one\nmore one\nlast one"


def test_number_tables_do_not_make_a_paper_unreadable():
    assert chunk.is_english("The cost of the route is in the table. " + "15.23 0.4 " * 500)
    assert not chunk.is_english("Транспортні технології за видами " * 50)


def test_chunks_respect_size_overlap_and_cover_the_text():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    words = [f"w{i}" for i in range(100)]
    paper = SimpleNamespace(id="x2020y", title="T", abstract=" ".join(words), notes="")
    out = chunk.chunk_paper(paper, [], tok, size=30, overlap=5)
    bodies = [c["text"].split("\n", 1)[1].split() for c in out]
    assert max(len(tok.encode(c["text"]).ids) for c in out) <= 30
    assert bodies[0][-5:] == bodies[1][:5]
    assert list(dict.fromkeys(w for b in bodies for w in b)) == words
    assert len({c["chunk_id"] for c in out}) == len(out)


def test_tables_of_contents_are_dropped():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    for text, kept in (("1 A . . . . . . . . . 2\n" * 3, 0), ("A route of cost [12].", 1)):
        paper = SimpleNamespace(id="x", title="T", abstract=text, notes="")
        assert len(chunk.chunk_paper(paper, [], tok, size=200, overlap=5)) == kept


def test_lines_shared_by_many_papers_are_a_template():
    note = "The publisher remains neutral with regard to claims in maps."
    papers = [[f"Own finding number {n} of this long study.\n{note}"] for n in range(5)]
    assert chunk.template_lines(papers) == {note} and chunk.template_lines(papers[:4]) == set()


def test_numbered_citations_get_the_name_of_the_paper():
    entries = "\n".join(f"[{n}] Author {n}. {t}. Journal, 1999." for n, t in enumerate(
        ["Aspirin in older adults", "Bread prices in Paris", "Our own long title here", "Unknown work", "Another unknown work", "Yet another one"], 1))
    pages = ["Aspirin helps [1, 4]. See [1-2] and [4]. A value in [1, 2].", f"References\n{entries}"]
    titles = {"aspirininolderadults": "Lee et al., 2019", "breadpricesinparis": "Roy, 2001", "ourownlongtitlehere": "Me, 2026"}
    named = chunk.name_citations(pages, titles, "ourownlongtitlehere")
    assert named[0] == "Aspirin helps [Lee et al., 2019; 4]. See [Lee et al., 2019; Roy, 2001] and [4]. A value in [1, 2]."
    assert "[3]" in named[1]
    assert chunk.name_citations(["Aspirin helps [1]."], titles) == ["Aspirin helps [1]."]  # no list


def test_a_paper_without_any_text_keeps_its_title():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    paper = SimpleNamespace(id="x", title="Routes for trucks", abstract="", notes="")
    assert [(c["section"], c["text"]) for c in chunk.chunk_paper(paper, [], tok, size=30, overlap=5)] == [("Title", "Routes for trucks | Title\nRoutes for trucks")]
