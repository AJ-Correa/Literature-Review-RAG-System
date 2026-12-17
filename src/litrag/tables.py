"""Read tables from the HTML version that arXiv makes of a paper's LaTeX. The text of a PDF loses the columns of its tables."""
import re
from html.parser import HTMLParser

VOID = {"br", "hr", "img", "input", "link", "meta", "col", "source", "wbr", "area", "base", "embed", "track", "param"}
# a cell with a result: "3.168%", "(2m)", "-", "OOM". Not "TSP100" or "n=50", which are headers
RESULT = re.compile(r"[\W_]*\d.*|[-–—*]+|OOM|N/?A", re.I | re.S)


class Reader(HTMLParser):
    """Collects (caption, rows), where a row is a list of (text, colspan, rowspan, is_header)."""

    def __init__(self):
        super().__init__()
        self.stack, self.figures, self.tables = [], [], []  # an entry of stack is (tag, kind)
        self.caption = self.rows = self.cell = None
        self.depth = self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if self.cell is not None and tag == "br":
                self.cell[0] += " "
            return
        attrs = dict(attrs)
        classes, kind = (attrs.get("class") or "").split(), None
        if tag in ("annotation", "annotation-xml"):
            kind = "skip"
            self.skip += 1
        elif tag == "figure":
            kind = "figure"
            self.figures.append(["", []])
        elif tag == "figcaption" and self.figures:
            kind, self.caption = "caption", ""
        elif "ltx_tabular" in classes:
            kind = "table"
            self.depth += 1
            if self.depth == 1:
                self.rows = []
        elif self.depth == 1 and "ltx_tr" in classes:
            self.rows.append([])
        elif self.depth == 1 and self.rows and ("ltx_td" in classes or "ltx_th" in classes):
            def span(name):
                found = attrs.get(name) or next((c.rsplit("_", 1)[1] for c in classes if c.startswith(f"ltx_{name}_")), "1")
                return min(int(found), 50) if found.isdigit() and int(found) else 1
            kind, self.cell = "cell", ["", span("colspan"), span("rowspan"), "ltx_th_column" in classes]
        self.stack.append((tag, kind))

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell[0] += data
        elif self.caption is not None:
            self.caption += data

    def handle_endtag(self, tag):
        if tag not in (t for t, _ in self.stack):
            return
        while True:
            t, kind = self.stack.pop()
            if kind == "skip":
                self.skip -= 1
            elif kind == "caption":
                self.figures[-1][0], self.caption = clean(self.caption), None
            elif kind == "cell":
                self.rows[-1].append((clean(self.cell[0]), *self.cell[1:]))
                self.cell = None
            elif kind == "table":
                self.depth -= 1
                if not self.depth:
                    (self.figures[-1][1] if self.figures else self.tables).append(self.rows if self.figures else ("", self.rows))
            elif kind == "figure":
                caption, tables = self.figures.pop()
                if self.figures and not caption:  # a panel: the figure around it has the caption
                    self.figures[-1][1] += tables
                else:
                    self.tables += [(caption, rows) for rows in tables]
            if t == tag:
                return


def clean(text):
    return " ".join(re.sub(r"[\u200b\u2060-\u2064\ufeff]", "", text).split())


def grid(rows):
    """Rows of (text, is_header) where a cell that spans several columns or rows is repeated in each."""
    out, above = [], {}  # above: {column: (cell, rows it still covers)}
    for row in rows:
        line, below = [], {}
        for text, columns, height, header in row:
            while len(line) in above:
                line.append(above[len(line)][0])
            for _ in range(columns):
                if height > 1:
                    below[len(line)] = ((text, header), height - 1)
                line.append((text, header))
        while len(line) in above:
            line.append(above[len(line)][0])
        above = {i: (cell, left - 1) for i, (cell, left) in above.items() if left > 1} | below
        out.append(line)
    return out


def lines(rows):
    """One text line per table row, in which every value stands next to its full column name."""
    out, heads, group, in_head = [], [], "", False
    for row in grid(rows):
        filled = [(i, t, h) for i, (t, h) in enumerate(row) if t]
        if not filled:
            continue
        texts = {t for _, t, _ in filled}
        results = [t for _, t, h in filled if RESULT.fullmatch(t) and not h]
        if not results and len(texts) == 1 and (len(filled) > 1 or len(row) > 2) and (out or heads):
            group, in_head = filled[0][1], False  # a title over the next rows
            continue
        if not results and len(texts) > 1:
            heads = heads + [row] if in_head else [row]
            group, in_head = group if in_head else "", True
            continue
        in_head = False
        cells = [group] if group else []
        for i, text, _ in filled:
            if re.fullmatch(r"[-–—]+", text):
                continue
            name = " ".join(dict.fromkeys(h[i][0] for h in heads if i < len(h) and h[i][0]))
            cell = f"{name}: {text}" if name and RESULT.fullmatch(text) else text
            if cell not in cells:
                cells.append(cell)
        out.append(" | ".join(cells))
    return out


def read(html):
    """[(caption, lines)] of the tables with results in a paper."""
    reader = Reader()
    reader.feed(html)
    reader.close()
    found = [(caption, lines(rows)) for caption, rows in reader.tables]
    return [(caption, text) for caption, text in found if re.search(r"\d", "".join(text))]
