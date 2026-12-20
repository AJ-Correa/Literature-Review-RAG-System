"""Split abstracts, notes and PDF text into chunks: <review>/local/papers.parquet -> <review>/local/chunks.parquet.

    python -m litrag.chunk reviews/neural-vrp

"""
import argparse
import re
from bisect import bisect_right
from collections import Counter
from itertools import takewhile
from pathlib import Path

import pandas as pd
import pypdfium2
import yaml
from tokenizers import Tokenizer

from litrag import tables
from litrag.ingest import norm

NUMBERED = re.compile(r"(\d{1,2}|[IVX]{1,5})((?:\.\d{1,2}){0,2})\.?\s+([A-Z].{2,75})")
NAMED = re.compile(r"(abstract|introduction|conclusions?|acknowledge?ments?)\W*", re.I)
REFERENCES = re.compile(r"(?:(?:\d{1,2}|[IVX]{1,5})\.?\s*)?(references|bibliography|literature cited)\W*", re.I)
ENDS = ("References", "Bibliography", "Literature cited")
# an equation, an e-mail address or a line of a table of contents, not a heading
NOT_HEADING = re.compile(r"@|[∑∈∀∃∂∇←∪∩≤≥]|\s=(?:\s|$)|(?:\. ?){4}")
TITLE_ONLY = "Title"  # the section of a paper of which nothing else is known
JUNK = re.compile(r"(?:\. ?){8}")  # a table of contents: "2 Method . . . . . 4"
ROMAN = {r: i for i, r in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV".split(), 1)}


def pdf_pages(path):
    pdf = pypdfium2.PdfDocument(path)
    try:
        # U+FFFE and U+0002 are how pdfium marks a word hyphenated across lines
        return [re.sub(r"[￾\x02]\s*", "", p.get_textpage().get_text_range()).replace("\r", "") for p in pdf]
    finally:
        pdf.close()


def drop_running_headers(pages):
    """Remove first/last lines that repeat on 3+ pages, and bare page numbers."""
    def edges(lines):
        return {i for i in (0, 1, len(lines) - 2, len(lines) - 1) if 0 <= i < len(lines)}

    def key(line):
        return re.sub(r"[\d\W]+", "", line).lower()
    split = [p.strip().split("\n") for p in pages]
    seen = Counter(k for lines in split for k in {key(lines[i]) for i in edges(lines)})
    return ["\n".join(x for i, x in enumerate(lines) if i not in edges(lines) or (key(x) and seen[key(x)] < 3))
            for lines in split]


def template_lines(papers):
    """Lines that stand word for word in five or more papers: the form of a conference or a note of the publisher, not their own text."""
    return {line for line, n in Counter(x for pages in papers for x in {x.strip() for p in pages for x in p.split("\n")} if len(x) >= 30).items() if n >= 5}


def numbered_references(text):
    """{number: entry} of a reference list with the marks [1], [2], ... or 1., 2., ... {} without such a list."""
    best = {}
    for start in re.finditer(r"(?im)^\W*(?:(?:\d{1,2}|[IVX]{1,5})\.?\s*)?(?:references|bibliography|literature cited)\W*$", text):
        for mark in (r"\[{}\]", r"{}\.(?!\d)"):
            found, at = {}, start.end()
            for n in range(1, 1000):  # the numbers must follow on from each other, which years and pages do not
                m = re.compile(r"(?m)^\s*" + mark.format(n) + r"\s*").search(text, at, at + 3000)
                if not m:
                    break
                if n > 1:
                    found[n - 1] = text[at:m.start()]
                at = m.end()
            else:
                n += 1
            if n > 1:
                found[n - 1] = text[at:at + 400]
            if len(found) > len(best):
                best = found
    return best if len(best) >= 5 else {}


def name_citations(pages, titles, own=""):
    """Write [Smith et al., 2020] for [12] where entry 12 of the reference list is a paper of the base. `titles`: {norm(title): citation}.
    `own` is the title of the paper itself, which page headers put between the entries."""
    names = {}
    for n, entry in numbered_references("\n".join(pages)).items():
        entry = norm(entry)
        if fits := [t for t in titles if t in entry and t != own]:
            names[n] = titles[max(fits, key=len)]

    def replace(m):
        numbers = []
        for part in m[1].split(","):
            first, *last = map(int, re.split(r"[-–]", part))
            numbers += range(first, last[0] + 1) if last and last[0] - first < 30 else [first, *last]
        if not any(n in names for n in numbers):
            return m[0]
        return "[" + "; ".join([names[n] for n in numbers if n in names] + [str(n) for n in numbers if n not in names]) + "]"
    # shortcut: not superscripts, and "in [1, 10]" or "= [2, 5]" is left alone because it is mostly a range of values
    cite = re.compile(r"(?<![\w=∈×(])(?<!∈ )(?<!= )(?<!in )(?<!range )(?<!interval )\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\]|(?<=in )\[(\d{1,3})\]")
    return [cite.sub(lambda m: replace(m) if m[1] else replace(re.match(r"\[(\d+)\]", m[0])), page) for page in pages] if names else pages


def is_english(text):
    """False for other languages and for PDFs whose font table yields garbage."""
    words = re.findall(r"[^\W\d_]{2,}", text.lower())  # no numbers: result tables would dilute the share
    return sum(w in {"the", "of", "and", "to", "in", "is", "for"} for w in words) > 0.06 * max(len(words), 1)


def sections(text):
    """[(heading, start, end)] without acknowledgements and the reference list. Numbered headings must follow on from the last one,
    which is what separates them from list items, table rows and equations."""
    heads, last, sub = [(0, "")], 0, 0
    for m in re.finditer(r"[^\n]+", text):
        line = m[0].strip()
        if ref := REFERENCES.fullmatch(line):
            heads.append((m.start(), ref[1].capitalize()))
        elif NAMED.fullmatch(line):
            heads.append((m.start(), line.strip(" .:").capitalize()))
        elif h := NUMBERED.fullmatch(line):
            n = int(h[1]) if h[1].isdigit() else ROMAN.get(h[1], 0)
            if line[-1] in ",;" or not re.search(r"[A-Za-z]{4}", h[3]) or NOT_HEADING.search(line):
                continue
            if not h[2] and h[3].lower().startswith("introduction") and not any(name in ENDS for _, name in heads):
                # what came before was an address, "1 University of ...", or the table of contents
                heads, last = [x for x in heads if not x[1] or NAMED.fullmatch(x[1])], n - 1
            if not h[2] and n == last + 1:
                last, sub = n, 0
            elif h[2] and n == last and int(h[2].split(".")[1]) in (sub, sub + 1):
                sub = int(h[2].split(".")[1])
            else:
                continue
            heads.append((m.start(), line))
    refs = [i for i, (_, name) in enumerate(heads) if name in ENDS]
    out = [(name, s, e) for (s, name), (e, _) in zip(heads, heads[1:] + [(len(text), "")])]
    if refs:
        start = heads[refs[-1]][0]
        out = [s for s in out if s[1] < start]
        if (a := appendix_start(text[start:])) is not None:
            out.append(("Appendix", start + a, len(text)))
    return [s for s in out if not s[0].startswith("Acknowl")]


def appendix_start(refs):
    """Offset where the appendix begins after a reference list, or None."""
    starts = [m.start() for m in re.finditer(r"(?m)^\s*(?i:appendix|appendices|supplementary material)\b.{0,70}$", refs)][:1]
    title = r"\s+[A-Z][A-Za-z]{2,}[^,“\"\n]{2,70}$"
    for dot in (r"\.", ""):  # "A. Proofs ... B. Data" or "A Proofs ... B Data"
        # the next heading proves it: alone, "A ..." can be an author's initial or a wrapped reference title
        if after := re.search(rf"(?m)^(A\.1\.?|B{dot}){title}", refs):
            starts += [m.start() for m in re.finditer(rf"(?m)^A{dot}{title}", refs[:after.start()])][-1:]
    return min(starts, default=None)


def windows(text, tok, size, overlap):
    """[(start, end)] character spans of at most `size` tokens, cut between words."""
    spans = [s for s in tok.encode(text, add_special_tokens=False).offsets]
    out, i = [], 0
    while i < len(spans):
        j = min(i + size, len(spans))
        while j < len(spans) and j > i + size // 2 and spans[j][0] == spans[j - 1][1]:
            j -= 1
        out.append((spans[i][0], spans[j - 1][1]))
        if j == len(spans):
            break
        i = max(j - overlap, i + 1)
        while i < j - 1 and spans[i][0] == spans[i - 1][1]:
            i += 1
    return out


def split_cell(cell, length, room):
    """A long cell of text in pieces that each repeat the name of the column."""
    name, colon, text = cell.rpartition(": ")
    words = text.split(" ")
    if length(cell) <= room or len(words) < 2:
        return [cell]
    halves = words[:len(words) // 2], words[len(words) // 2:]
    return [piece for half in halves for piece in split_cell(name + colon + " ".join(half), length, room)]


def split_row(row, length, room):
    """A table row in pieces of at most `room` tokens. Each piece repeats the name of the row."""
    cells = row.split(" | ")
    names = list(takewhile(lambda cell: ": " not in cell, cells))
    if length(" | ".join(names)) > room // 2:
        names = []
    rest, pieces, piece = cells[len(names):], [], []
    for cell in (c for cell in rest for c in split_cell(cell, length, room - length(" | ".join([*names, ""])))):
        if piece and length(" | ".join([*names, *piece, cell])) > room:
            pieces.append(" | ".join([*names, *piece]))
            piece = []
        piece.append(cell)
    return [*pieces, " | ".join([*names, *piece])]


def table_chunks(paper, found, pages, tok, size):
    """Chunks of whole table rows, each under the caption of its table. `found` comes from tables.read."""
    out = []
    for caption, rows in found:
        label = re.match(r"(Table|Tab\.?)\s*([\w.]+?)[:.]?(?=\s|$)", caption, re.I)
        section = f"Table {label[2]}" if label else "Table"
        page = next((i for i, text in enumerate(pages, 1) if label and re.search(rf"(?im)^(table|tab\.)\s*{re.escape(label[2])}\b", text)), 1)
        head = f"{paper.title} | {section}\n{' '.join(caption.split()[:70])}"
        room, part, used = size - len(tok.encode(head).ids), [], 0
        def count(text):
            return len(tok.encode(text).ids)
        rows = [piece for row in rows for piece in (split_row(row, count, room) if count(row) > room else [row])]
        for row in [*rows, None]:
            length = count(row) if row else 0
            if part and (row is None or used + length > room):
                out.append({"section": section, "page": page, "text": "\n".join([head, *part])})
                part, used = [], 0
            if row:
                part.append(row)
                used += length
    return out


def drop_table_rows(pages, found):
    """Remove the lines of the PDF text that are rows of these tables: without columns they only mislead. Sentences stay."""
    known = set(re.findall(r"\d+\.\d+", " ".join(row for _, rows in found for row in rows)))

    def is_row(line):
        numbers = re.findall(r"\d+\.\d+", line)
        parts = line.split()
        words = sum(len(p) > 1 and p.strip("().,;:").isalpha() for p in parts)
        return (len(numbers) >= 3 and sum(n in known for n in numbers) >= 0.8 * len(numbers)
                and words <= sum(any(c.isdigit() for c in p) for p in parts))
    return ["\n".join(x for x in page.split("\n") if not is_row(x)) for page in pages]


def chunk_paper(paper, pages, tok, size, overlap, html=""):
    """Chunks of one paper. `pages` is the PDF text per page, or [] to use abstract and notes only."""
    found = tables.read(html) if html and pages else []
    from_tables = table_chunks(paper, found, pages, tok, size)
    pages = drop_table_rows(pages, found)
    parts = [("Abstract", paper.abstract, None), ("Notes", paper.notes, None)]
    if not (pages or paper.abstract or paper.notes):
        parts = [(TITLE_ONLY, paper.title, None)]
    if pages:
        pages = drop_running_headers(pages)
        text = "\n".join(pages)
        starts = [0]
        for p in pages:
            starts.append(starts[-1] + len(p) + 1)
        secs = sections(text)
        intro = next((i for i, s in enumerate(secs) if s[0].lower().endswith("introduction")), 0)
        if paper.abstract:
            secs = secs[intro:]  # before it: title, authors and the abstract we already have
        parts += [(name, text[s:e], (s, starts)) for name, s, e in secs if len(text[s:e].split()) >= 20]
    out = []
    for section, text, where in parts:
        room = size - len(tok.encode(f"{paper.title} | {section}\n").ids)
        for a, b in windows(text, tok, room, overlap):
            if len(JUNK.findall(text[a:b])) >= 3:
                continue
            page = bisect_right(where[1], where[0] + a) if where else 0  # 0 = not from the PDF
            out.append({"chunk_id": f"{paper.id}#{len(out)}", "paper_id": paper.id, "section": section,
                        "page": page, "text": f"{paper.title} | {section}\n{text[a:b]}"})
    return out + [{"chunk_id": f"{paper.id}#{len(out) + i}", "paper_id": paper.id, **t} for i, t in enumerate(from_tables)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path, help="folder that litrag.ingest has already filled")
    review = ap.parse_args().review
    cfg = yaml.safe_load((review / "config.yaml").read_text(encoding="utf8"))
    tok = Tokenizer.from_pretrained(cfg["embedding_model"])
    tok.no_truncation()
    tok.no_padding()
    texts, unreadable = {}, []
    papers = pd.read_parquet(review / "local" / "papers.parquet")
    for p in papers.itertuples():
        try:
            texts[p.id] = pdf_pages(review / p.pdf_path) if p.pdf_path else []
        except pypdfium2.PdfiumError:
            unreadable.append(p.id)
            texts[p.id] = []
        if texts[p.id] and not is_english(" ".join(texts[p.id])):
            unreadable.append(p.id)
            texts[p.id] = []
    rows, template = [], template_lines(texts.values())
    titles = {norm(p.title): f"{p.authors[0].split()[-1]}{' et al.' if len(p.authors) > 1 else ''}, {p.year}"
              for p in papers.itertuples() if len(p.authors) and len(norm(p.title)) >= 15}
    for p in papers.itertuples():
        pages = ["\n".join(x for x in page.split("\n") if x.strip() not in template) for page in name_citations(texts[p.id], titles, norm(p.title))]
        html = review / "local" / "html" / f"{p.id}.html"
        rows += chunk_paper(p, pages, tok, **cfg["chunks"], html=html.read_text(encoding="utf8") if html.exists() else "")
    df = pd.DataFrame(rows)
    df.to_parquet(review / "local" / "chunks.parquet", index=False)
    print(f"{len(df)} chunks from {df.paper_id.nunique()} of {len(papers)} papers; "
          f"{df[df.page > 0].paper_id.nunique()} with full text, "
          f"{df[df.section.str.match('Table')].paper_id.nunique()} with exact tables")
    print(f"PDF text not usable (broken, garbled or not English): {', '.join(unreadable) or 'none'}")


if __name__ == "__main__":
    main()
