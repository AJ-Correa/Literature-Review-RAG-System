"""Read tables from the HTML version that arXiv makes of a paper's LaTeX. The text of a PDF loses the columns of its tables."""
import math
import re
from collections import Counter
from html.parser import HTMLParser

VOID = {"br", "hr", "img", "input", "link", "meta", "col", "source", "wbr", "area", "base", "embed", "track", "param"}
# a cell with a result: "3.168%", "(2m)", "-", "N/A". Not "TSP100" or "n=50", which are headers, or "2D-Ptr" and "2-opt"
RESULT = re.compile(r"(?![\W_]*\d+[a-z]*-[a-z])[\W_]*\d.*|[-–—*]+|N/?A", re.I | re.S)
DASH = re.compile(r"[-–—−*]+")
DECIMAL = re.compile(r"(?<!\S)[^\w\s]*\d+\.\d")  # a result after a word: "HR 0.85 (0.7-0.9)"
# an undefined LaTeX command leaves its name (read as "\"), its [options] and the size of a block, "2-1"
LEFTOVER = re.compile(r"\\[a-zA-Z@]*\*?(?:\s*\[[^\]]*\])*(?:\s*\d+-\d+(?![\d.,%/]))?")


class Reader(HTMLParser):
    """Collects (caption, rows, ruled). A row is a list of (text, colspan, rowspan, is_header); `ruled` has the rows under a full line."""

    def __init__(self):
        super().__init__()
        self.stack, self.figures, self.tables = [], [], []  # an entry of stack is (tag, kind)
        self.open = []  # the tables around this point, the outer one first: [rows, (line above, line below) of their cells, cell]
        self.caption, self.skip = None, 0

    def handle_starttag(self, tag, attrs):
        table = self.open[-1] if self.open else None
        if tag in VOID:
            if table and table[2] and tag == "br":
                table[2][0] += "\n"
            return
        attrs = dict(attrs)
        classes, kind = (attrs.get("class") or "").split(), None
        if tag in ("annotation", "annotation-xml") or "ltx_ERROR" in classes:
            if tag == "span":
                self.handle_data("\\")
            kind = "skip"
            self.skip += 1
        elif tag == "figure":
            kind = "figure"
            self.figures.append(["", []])
        elif tag == "figcaption" and self.figures:
            kind, self.caption = "caption", ""
        elif "ltx_tabular" in classes:
            kind = "table"
            self.open.append([[], [], None])
        elif table and "ltx_tr" in classes:
            table[0].append([])
            table[1].append([])
        elif table and table[0] and ("ltx_td" in classes or "ltx_th" in classes):
            def span(name):
                found = attrs.get(name) or next((c.rsplit("_", 1)[1] for c in classes if c.startswith(f"ltx_{name}_")), "1")
                return min(int(found), 50) if found.isdigit() and int(found) else 1
            kind, table[2] = "cell", ["", span("colspan"), span("rowspan"), "ltx_th_column" in classes]
            table[1][-1].append([any(c.startswith(f"ltx_border_{side}") for c in classes) for side in "tb"])
        self.stack.append((tag, kind))

    def handle_data(self, data):
        if self.skip:
            return
        if self.open and self.open[-1][2]:
            self.open[-1][2][0] += data.replace("\n", " ")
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
                rows, _, (text, *spans) = self.open[-1]
                rows[-1].append(("\n".join(filter(None, map(clean, text.split("\n")))), *spans))
                self.open[-1][2] = None
            elif kind == "table":
                self.end_table()
            elif kind == "figure":
                caption, tables = self.figures.pop()
                if self.figures and not caption:  # a panel: the figure around it has the caption
                    self.figures[-1][1] += tables
                else:
                    self.tables += [(caption, *table) for table in tables]
            if t == tag:
                return

    def end_table(self):
        rows, borders, _ = self.open.pop()
        if self.open and self.open[-1][2] and max(map(len, rows), default=0) < 2:  # it only breaks the lines of a cell
            self.open[-1][2][0] += "\n".join(text for row in rows for text, *_ in row)
            return
        ruled = {i for i, row in enumerate(borders) if row and all(above for above, _ in row)
                 or i and borders[i - 1] and all(below for _, below in borders[i - 1])}
        (self.figures[-1][1] if self.figures else self.tables).append((rows, ruled) if self.figures else ("", rows, ruled))


def clean(text):
    return " ".join(LEFTOVER.sub(" ", re.sub(r"[\u200b\u2060-\u2064\ufeff]", "", text)).split())


def split_rows(rows, ruled):
    """Give each row its own line where the author put several in one, with line breaks in its cells."""
    out, moved = [], set()
    for i, row in enumerate(rows):
        if i in ruled:
            moved.add(len(out))
        texts = [text.split("\n") for text, *_ in row]
        n = len(texts[0]) if row else 1
        results = [t for t in texts[1:] if all(map(RESULT.fullmatch, t))]
        # not where a cell has its error below it: "8.1", "(0.3)"
        if (n > 1 and results and all(len(t) == n for t in results) and all(len(t) in (1, n) for t in texts)
                and not any(all(t[k][0] in "(±[" for t in results) for k in range(1, n))):
            out.append([(t[0], width, height + (n - 1) * (len(t) == 1), header) for t, (_, width, height, header) in zip(texts, row)])
            out += [[(t[k], *cell[1:]) for t, cell in zip(texts, row) if len(t) == n] for k in range(1, n)]
        else:
            out.append([(" ".join(t), *cell[1:]) for t, cell in zip(texts, row)])
    return out, moved


def grid(rows):
    """Rows of (text, is_header) where a cell that spans several columns or rows is repeated, as the same object, in each."""
    out, above = [], {}  # above: {column: (cell, rows it still covers)}
    for row in rows:
        line, below = [], {}
        for text, columns, height, header in row:
            while len(line) in above:
                line.append(above[len(line)][0])
            cell = (text.replace(": ", ":\u00a0").replace(" | ", " |\u00a0"), header)  # `cells` splits at ": " and " | "
            for _ in range(columns):
                if height > 1:
                    below[len(line)] = (cell, height - 1)
                line.append(cell)
        while len(line) in above:
            line.append(above[len(line)][0])
        above = {i: (cell, left - 1) for i, (cell, left) in above.items() if left > 1} | below
        out.append(line)
    return out


def is_text(row):
    return not any(RESULT.fullmatch(t) or i and DECIMAL.search(t) for i, (t, _) in enumerate(row))


def is_marked(row):
    return all(header for t, header in row if t)


def is_title(row):
    """One text over the whole row, the name of the rows below it."""
    filled = [i for i, (t, _) in enumerate(row) if t]
    if not filled or DASH.fullmatch(row[filled[0]][0]) or any(row[i] is not row[filled[0]] for i in filled):
        return False
    if filled[0] == 0:
        return len(filled) > 1 or len(row) > 2
    return 1 < len(filled) and (filled[-1] == len(row) - 1 or 2 * len(filled) > len(row)) and is_text(row)


def title(rows, i, ruled):
    """The name that row i gives to the rows below it, or ""."""
    row = rows[i]
    filled = [k for k, (t, _) in enumerate(row) if t]
    last = row[filled[-1]]
    if is_title(row):
        return last[0] if i or row[0][0] and len(rows) > 1 else ""
    if not i or i == len(rows) - 1 or RESULT.fullmatch(last[0]):
        return ""
    if len(filled) == 1:  # in the middle of an empty row
        return last[0] if i in ruled else ""
    wide = len(row) > 3 and all(cell is last for cell in row[1:])  # "Sex | Women", where "Women" is as wide as the table
    return f"{row[0][0]} {last[0]}" if wide and not is_text(rows[i + 1]) else ""


def spans(row, above):
    """A cell goes on from the row above."""
    return any(a is b and a[0] for a, b in zip(row, above))


def divides(row, above):
    """Several cells stand under one wide cell of the row above."""
    return any(above[i] is above[i - 1] and above[i][0] and row[i] is not row[i - 1] for i in range(1, min(len(row), len(above))))


def repeats(row, above):
    """The same cells stand under each wide cell of the row above: 1990, 2000 | 1990, 2000."""
    parts = {}
    for cell, over in list(zip(row, above))[1:]:
        parts.setdefault(id(over), []).append(cell[0])
    parts = list(parts.values())
    return len(parts) > 1 and len(parts[0]) > 1 and all(p == parts[0] for p in parts)


def header_end(rows, start, ruled):
    """Index after the header that begins at `start`, or `start` if this is no header."""
    first, n = rows[start], len(rows)
    wordy = all(map(is_text, rows[start:]))
    end = start + 1
    while end < n - 1:
        above, row = rows[end - 1], rows[end]
        empty = not row[0][0]
        if is_title(row) and row[0][0]:
            break
        tied = spans(row, above)
        if divides(row, above) and divides(rows[end + 1], row) and is_text(rows[end + 1]):  # wide cells under wide cells: the names are not complete yet
            more = True
        elif end in ruled and wordy:
            more = False
        elif end in ruled:  # the line under the header, unless the header goes on after it
            more = tied and is_text(row) or (tied or divides(row, above)) and (
                is_text(row) and not is_text(rows[end + 1]) or empty and is_text(row)
                or is_text(rows[end + 1]) and end + 1 not in ruled
                or end + 1 in ruled and (tied or empty or is_marked(row) or repeats(row, above)
                                         or 2 * sum(is_text([("", 0), cell]) for cell in row[1:]) > len(row)))
        elif any(i in ruled for i in range(end + 1, end + 4)):
            more = (is_marked(row) or is_text(row) or empty or tied or divides(row, above)
                    or is_text(rows[end + 1]) and end + 1 not in ruled)
        else:
            more = is_text(row) and (empty or tied or divides(row, above))
        if not more:
            break
        end += 1
    if end < n and (not first[0][0] or is_marked(first) and len(first) > 2):
        return end
    if is_text(first):  # without lines, a table of text can do without a header
        sure = any(i in ruled for i in range(start + 1, n)) or not wordy
    else:  # years or sizes, not the first of the rows "name, value"
        sure = end in ruled and len(first) > 2
    return end if sure and end < n else start


def new_header_end(rows, i, ruled, head):
    """Index after a header in the middle of a table, or `i` if row i is not one."""
    row = rows[i]
    texts = [t for t in dict.fromkeys(row) if t[0]]
    if i > len(rows) - 2 or len(texts) < 2 or spans(row, rows[i - 1]):
        return i
    known = {t for line in head for t, _ in line if t}
    shared = any(t in known for t, _ in texts)
    again = not row[0][0] or row[0][0] in {line[0][0] for line in head}
    if not any(r in ruled for r in range(1, len(rows))):
        return header_end(rows, i, ruled) if is_text(row) and again and not is_text(rows[i + 1]) else i
    if i not in ruled or not (is_text(row) or again and (shared or is_marked(row))):
        return i
    end = header_end(rows, i, ruled)
    sure = again or shared or is_marked(row) or len({t for t, _ in texts}) == len(texts) and end + 1 not in ruled
    return end if sure and (end in ruled or again) and not is_text(rows[end]) else i


def fill_labels(block):
    """Put the missing row names in rows that start empty: the name is above them, or in the middle of them if the first row has none."""
    lead = [next(i for i, (t, _) in enumerate(row) if t) for row in block]
    for k in range(min(max(lead), min(map(len, block)) - 1)):
        if lead[0] <= k:
            for above, row, empty in zip(block, block[1:], lead[1:]):
                if k < empty and re.search(r"\w", above[k][0]):  # not a check mark: there, empty means no
                    row[k] = above[k]
        elif k == 0 or all(is_text([("", False), row[k + 1]]) for row in block):
            size = len(block) // max(sum(bool(row[k][0]) for row in block), 1)
            parts = [block[i:i + size] for i in range(0, len(block), size)]
            names = [[row[k] for row in part if row[k][0]] for part in parts]
            if all(len(n) == 1 for n in names):
                for part, [name] in zip(parts, names):
                    for row in part:
                        row[k] = name
    return block


def lines(rows, ruled=()):
    """One text line per table row, in which every value stands next to its full column name."""
    rows, ruled = split_rows(rows, ruled)
    filled = [i for i, row in enumerate(grid(rows)) if any(t for t, _ in row)]
    rows = [row for row in grid(rows) if any(t for t, _ in row)]
    ruled = {next((k for k, i in enumerate(filled) if i >= r), len(rows)) for r in ruled}
    out, group, head, body, titled, i = [], [], [], [], False, 0
    while i < len(rows):
        name = title(rows, i, ruled)
        first = not head and not out and not body
        end = i + 1 if name else header_end(rows, i, ruled) if first else new_header_end(rows, i, ruled, head)
        if end > i:
            out += body_lines(head, group, body)
            group = (group if titled else []) + ([name] if name else [])
            head, body, titled, i = head if name else rows[i:end], [], bool(name), end
            continue
        if not body or i in ruled and not spans(rows[i], rows[i - 1]):
            body.append([])  # body has the rows between two lines
        body[-1].append(list(rows[i]))
        titled, i = False, i + 1
    return out + body_lines(head, group, body)


def label_columns(names, body):
    """The columns that name a row: the first one, the text next to it, and the same again in a second table at its side."""
    cells = [[(i, row) for row in body if i < len(row) and row[i][0] and not DASH.fullmatch(row[i][0])] for i in range(len(names))]
    texts = [[row[i][0] for i, row in column] for column in cells]

    def result(text):
        return bool(RESULT.fullmatch(text) or DECIMAL.search(text))

    def gap(i, row):  # the same words in neighbouring cells or over several of them, in place of numbers: "not reported"
        return i and re.search(r"\w", row[i][0]) and any(0 < k < len(row) and row[k][0] == row[i][0] for k in (i - 1, i + 1))
    values = [any(map(result, column)) and 2 * sum(bool(result(row[i][0]) or gap(i, row)) for i, row in cell) >= len(column)
              for column, cell in zip(texts, cells)]
    first = next((i for i, column in enumerate(texts) if column), 0)
    if len(body) == 1 and values[first] and names[first]:
        return set()

    def next_value(start):
        return next((i for i in range(start, len(names)) if values[i] and texts[i]), len(names))

    def counts(i):  # whole numbers, which can be part of a name: a year, a size
        return not any(re.search(r"[.%]", t) for t in texts[i])
    end = next_value(first + 1)
    if end == len(names):  # only text
        end = first + 1
    elif end + 1 < next_value(end + 1) < len(names) and texts[end + 1] and names[end + 1] not in {*names[first:end], ""} and "%" not in "".join(texts[end]):
        end = next_value(end + 1)  # one number between the names: "Trial | 1990 | Women | 0.85"

    def rows_named(end):
        return len({tuple(t for t, _ in row[first:end]) for row in body})
    # rows of the same name: the next column tells them apart if it has the same few values for each name, such as 1990 and 2000
    while (end < len(names) - 1 and names[end] and len(texts[end]) == len(body) >= 2 * len(set(texts[end])) and counts(end)
           and rows_named(end) < min(len(body), rows_named(end + 1))):
        end += 1
    known = {*names[first:end], ""}
    return {*range(first, end), *(i for i in range(end, len(names)) if names[i] in known and not values[i])}


def fill_groups(above, below):
    """A header row in which a group name stands over one of its columns only, and the others are empty: | 1990 | | | 2000 | |"""
    for first in range(1, min(len(above), len(below))):
        size = next((i for i in range(1, len(below) - first) if below[first + i][0] == below[first][0]), 0)
        starts = range(first, len(below), size or 1)
        groups = [[cell for cell in above[s:s + size] if cell[0]] for s in starts]
        if (size > 1 and len(above) == len(below) == starts[-1] + size and all(len(g) == 1 for g in groups)
                and all(below[i][0] == below[i - size][0] for i in range(first + size, len(below)))):
            return above[:first] + [g[0] for g in groups for _ in range(size)]
    return above


def column_names(head, width):
    """The header cells above each column. A row of numbers over another header row is read with its own name: "Year 1990"."""
    head, parts = [fill_groups(*pair) for pair in zip(head, head[1:])] + head[-1:], [[] for _ in range(width)]
    for row in head:
        own = row[0][0] if row is not head[-1] and not any(row[0] is h[0] for h in head if h is not row) else ""
        numbers = all(RESULT.fullmatch(t) for t, _ in row[1:] if t)
        for i, (text, _) in enumerate(row[:width]):
            if text:
                parts[i].append(f"{own} {text}" if own and numbers and i else text)
    return [" ".join(dict.fromkeys(p)) for p in parts]


def body_lines(head, group, blocks):
    body = [row for block in blocks for row in fill_labels(block)]
    if not body:
        return []
    width = max(map(len, body))
    names = column_names(head, width)
    last = [next((h[i][0] for h in head[::-1] if i < len(h) and h[i][0]), "") for i in range(width)]
    labels = label_columns(last, body)
    out = []
    for row in body:
        cells, used, new, start = list(group), set(), [], 0  # new: the row names read since the last value
        own = None  # the row names before the first value
        for i, (text, _) in enumerate(row):
            name = names[i]
            if not text or DASH.fullmatch(text) or i and row[i] is row[i - 1] and (name == names[i - 1] or i in labels):
                continue
            if i in labels and (RESULT.fullmatch(text) or not re.search(r"\w", text)):
                text = f"{name} {text}".strip()  # "Size 50" or "Vaccine ✓" names the row
            if name and i not in labels:
                own = new if own is None else own
                if name in used and new:  # two tables side by side: the second half is a row of its own
                    out.append(" | ".join(cells[:start]))
                    cells, used = [*group, *own[:max(len(own) - len(new), 0)], *new], set()
                if cells and cells[-1].startswith(f"{name}: ") and (cells[-1][-1] in "±/" or text[0] == "±"):
                    cells[-1] += f" {text}"  # one value in two columns, to line up the signs
                    continue
                used.add(name)
                cell, new = f"{name}: {text}", []
            else:
                start = start if new else len(cells)
                cell = text
                new.append(text)
            cells.append(cell)
        out.append(" | ".join(cells))
    return [line for line in out if line]


def read(html):
    """[(caption, lines)] of the tables with results, or with a good deal of text, in a paper."""
    reader = Reader()
    reader.feed(html)
    reader.close()
    found = [(caption, lines(rows, ruled)) for caption, rows, ruled in reader.tables]
    return [(caption, text) for caption, text in found if re.search(r"\d", "".join(text)) or len(" ".join(text).split()) >= 20]


def cells(text):
    """[(row name, column name, value)] of a table chunk, the reverse of `lines`."""
    out = []
    for line in text.split("\n")[2:]:  # after the title and the caption
        parts = [part.rsplit(": ", 1) for part in line.split(" | ")]
        row = " | ".join(p[0] for p in parts if len(p) == 1)
        out += [(row, p[0], p[1]) for p in parts if len(p) == 2]
    return out


def terms(text):
    """Words and numbers on their own, so that CVRP100, CVRP-100 and "CVRP (N=100)" are alike, and so are 7k and 7,000."""
    text = re.sub(r"(?<![\w.])(\d+)k\b", r"\g<1>000", text, flags=re.I)
    return set(re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())))


def initials(text):
    """AM for "Attention Model": tables shorten names that answers write in full."""
    words = re.findall(r"[^\W\d_]+", text)
    return {"".join(w[0] for w in words[i:i + n]).lower() for n in range(2, 9) for i in range(len(words) - n + 1)}


def best_cells(question, texts):
    """[(score, index of the text, row, column, value)], best first: how well row and column names match the question.

    Rare words count more, and a short form made of the first letters of words in the question counts as those words. Words of a row name that the question does not have count a little against it: POMO is not POMO-MTL."""
    found = [(i, terms(" ".join(text.split("\n")[:2])), *cell) for i, text in enumerate(texts) for cell in cells(text)]
    asked, named = terms(question) | initials(question), [terms(f"{row} {column}") for _, _, row, column, _ in found]  # ACO for "ant colony optimization"
    used = Counter(t for names in named for t in names & asked)
    weight = {t: math.log(1 + len(found) / n) for t, n in used.items()}
    numbers = [t for t in weight if t[0].isdigit()]
    weight |= {t: max(weight[n] for n in numbers) for t in numbers}  # asked for sizes 500 and 1000, neither comes first
    scored = []
    for (i, head, row, column, value), names in zip(found, named):
        score = sum(weight[t] * (1 if t in names else 0.5) for t in weight if t in names or t in head)
        scored.append((score - 0.1 * len(names - asked), i, row, column, value))
    return sorted(scored, key=lambda c: -c[0])
