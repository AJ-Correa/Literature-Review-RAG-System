"""Split abstracts, notes and PDF text into chunks: <review>/local/papers.parquet -> <review>/local/chunks.parquet.

    python -m litrag.chunk reviews/neural-vrp

"""
import argparse
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import pandas as pd
import pypdfium2
import yaml
from tokenizers import Tokenizer

NUMBERED = re.compile(r"(\d{1,2}|[IVX]{1,5})((?:\.\d{1,2}){0,2})\.?\s+([A-Z].{2,75})")
NAMED = re.compile(r"(abstract|introduction|conclusions?|acknowledge?ments?|references|bibliography)\W*", re.I)
# the NeurIPS paper checklist, and tables of contents ("2 Method . . . . . 4")
JUNK = re.compile(r"\[(?:Yes|No|N/?A|TODO)\]|^Guidelines:|answer NA means|(?:\. ?){8}", re.M)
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
        if NAMED.fullmatch(line):
            heads.append((m.start(), line.strip(" .:").capitalize()))
        elif h := NUMBERED.fullmatch(line):
            n = int(h[1]) if h[1].isdigit() else ROMAN.get(h[1], 0)
            if line[-1] in ",;" or not re.search(r"[A-Za-z]{4}", h[3]):
                continue
            if not h[2] and n == last + 1:
                last, sub = n, 0
            elif h[2] and n == last and int(h[2].split(".")[1]) in (sub, sub + 1):
                sub = int(h[2].split(".")[1])
            else:
                continue
            heads.append((m.start(), line))
    refs = [i for i, (_, name) in enumerate(heads) if name in ("References", "Bibliography")]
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


def chunk_paper(paper, pages, tok, size, overlap):
    """Chunks of one paper. `pages` is the PDF text per page, or [] to use abstract and notes only."""
    parts = [("Abstract", paper.abstract, None), ("Notes", paper.notes, None)]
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
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path, help="folder that litrag.ingest has already filled")
    review = ap.parse_args().review
    cfg = yaml.safe_load((review / "config.yaml").read_text(encoding="utf8"))
    tok = Tokenizer.from_pretrained(cfg["embedding_model"])
    tok.no_truncation()
    tok.no_padding()
    rows, unreadable = [], []
    papers = pd.read_parquet(review / "local" / "papers.parquet")
    for p in papers.itertuples():
        try:
            pages = pdf_pages(review / p.pdf_path) if p.pdf_path else []
        except pypdfium2.PdfiumError:
            unreadable.append(p.id)
            pages = []
        if pages and not is_english(" ".join(pages)):
            unreadable.append(p.id)
            pages = []
        rows += chunk_paper(p, pages, tok, **cfg["chunks"])
    df = pd.DataFrame(rows)
    df.to_parquet(review / "local" / "chunks.parquet", index=False)
    print(f"{len(df)} chunks from {df.paper_id.nunique()} of {len(papers)} papers; "
          f"{df[df.page > 0].paper_id.nunique()} with full text")
    print(f"PDF text not usable (broken, garbled or not English): {', '.join(unreadable) or 'none'}")


if __name__ == "__main__":
    main()
