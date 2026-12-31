"""Where the boxes of a map go, and the way of each arrow around them. No drawing here (flow_view.py draws).

The boxes stand in rows that go across the whole map, like the blocks of a town. A line only goes along the streets: up and down
in the space between two columns, sideways in the space between two rows. So it cannot enter a box that is not one of its ends.

Arrows are drawn together only when that says nothing false: the experiments that wait for exactly the same things, in the same
way, share one line. Its sources meet in an upright bar, and one arrow leaves the bar for each target.
"""
from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass
from functools import lru_cache

BESIDE = 9  # from a box to the nearest upright line, and between two of them
LANE = 8  # the height that each line takes in the space between two rows
PORT = 9  # between two lines that leave or enter a box on the same side
HEAD = 9  # the least that an arrow's head needs before a box


@dataclass(frozen=True)
class Bundle:
    """Arrows drawn as one line: every source leads to every target, all in the same way."""

    sources: tuple
    targets: tuple
    decision: bool


@dataclass(frozen=True)
class Plan:
    """The order that gives the fewest crossings. It does not depend on the size of the window."""

    row: dict  # {box: its row}
    column: dict  # {box: its column}
    bundles: tuple
    street: dict  # {bundle: the space between rows that it goes along, 0 above the first row}, for the ones that pass a column
    upright: tuple  # for the space after each column, its upright lines from left to right: (bundle, whether it is the bar before the targets)


@dataclass(frozen=True)
class Layout:
    """What to draw: {box: (x, y, width, height)}, {arrow: its points}, the dots where lines of a bundle meet, and the size of it all."""

    boxes: dict
    ways: dict
    dots: tuple
    width: int
    height: int


def bundles(chart):
    """The arrows of a map, joined where every source leads to every target."""
    column = {k: i for i, keys in enumerate(chart.columns) for k in keys}
    causes = collections.defaultdict(list)
    for start, end, decision in chart.arrows:
        causes[end, decision].append(start)
    together = collections.defaultdict(list)
    for (end, decision), starts in causes.items():
        together[tuple(sorted(starts, key=str)), decision, column[end]].append(end)
    return tuple(Bundle(starts, tuple(ends), decision) for (starts, decision, _), ends in together.items())


def _uprights(plan_column, all_bundles):
    """For the space after each column, the upright lines it needs."""
    spaces = collections.defaultdict(list)
    for b in all_bundles:
        before = plan_column[b.targets[0]] - 1
        for c in sorted({plan_column[s] for s in b.sources} - {before}):
            spaces[c].append((b, False))
        spaces[before].append((b, True))
    return spaces


def _stretches(b, c, bar, row, column, street):
    """An upright line of a bundle: (its highest and lowest point, the points where lines reach it from the left, from the right).

    Heights are counted in half rows: a row r is 2r + 1, the street above it 2r."""
    left = [2 * row[s] + 1 for s in b.sources if column[s] == c]
    right = [2 * row[t] + 1 for t in b.targets] if bar else [2 * street[b]]
    if bar and any(column[s] < c for s in b.sources):
        left.append(2 * street[b])
    return min(left + right), max(left + right), left, right


def _cost(spaces, row, column, street):
    """How bad an order is: crossings first, then the length of the upright lines."""
    crossings = length = 0
    for c, lines in spaces.items():
        parts = [_stretches(b, c, bar, row, column, street) for b, bar in lines]
        passing = [2 * street[b] for b in street if min(column[s] for s in b.sources) < c < column[b.targets[0]] - 1
                   and not any(b is other for other, _ in lines)]
        for i, (top, bottom, left, right) in enumerate(parts):
            length += bottom - top
            crossings += sum(top < y < bottom for y in passing)
            for j, (_, _, other_left, other_right) in enumerate(parts):
                if j > i:  # it stands to the right: what comes to it from the left passes this one
                    crossings += sum(top < y < bottom for y in other_left)
                elif j < i:
                    crossings += sum(top < y < bottom for y in other_right)
    return 100 * crossings + length


@lru_cache(maxsize=16)
def plan(chart):
    """Choose the row of each box, the street of each long line and the order of the upright lines, one at a time, while it gets better."""
    columns = [c for c in chart.columns if c]
    column = {k: i for i, keys in enumerate(columns) for k in keys}
    rows = max(map(len, columns), default=1)
    row = {k: (rows - len(keys)) // 2 + j for keys in columns for j, k in enumerate(keys)}
    all_bundles = bundles(chart)
    street = {b: rows for b in all_bundles if min(column[s] for s in b.sources) < column[b.targets[0]] - 1}
    spaces = dict(_uprights(column, all_bundles))
    best = _cost(spaces, row, column, street)

    def middle(places):
        return abs(sum(places) / len(places) - (rows - 1) / 2)
    for _ in range(6):
        before = best
        for keys in columns:
            tried = {places: _cost(spaces, {**row, **dict(zip(keys, places, strict=True))}, column, street)
                     for places in itertools.permutations(range(rows), len(keys))}
            places = min(tried, key=lambda p: (tried[p], middle(p), p))
            row.update(zip(keys, places, strict=True))
        for b in street:
            tried = {s: _cost(spaces, row, column, {**street, b: s}) for s in range(rows + 1)}
            street[b] = min(tried, key=lambda s: (tried[s], -s))
        for c, lines in spaces.items():
            if len(lines) < 7:
                spaces[c] = list(min(itertools.permutations(lines), key=lambda order, c=c: _cost({c: order}, row, column, street)))
        best = _cost(spaces, row, column, street)
        if best >= before:
            break
    return Plan(row, column, all_bundles, street, tuple(tuple(spaces.get(c, ())) for c in range(len(columns) - 1)))


def least_width(chart, narrowest, last):
    """The least width at which every box has its narrowest width; last: the width of the last box."""
    spaces = [_space(lines) for lines in plan(chart).upright]
    return 4 + sum(spaces) + narrowest * len(spaces) + last


def _space(lines):
    """The width between two columns."""
    return 2 * BESIDE + BESIDE * max(0, len(lines) - 1) + HEAD


def lay_out(chart, width, box_height, between, widest, last):
    """Every box and every line, in pixels. between: the least between two rows; widest: of a box; last: the width of the last one."""
    p = plan(chart)
    if not p.row:
        return Layout({}, {}, (), width, box_height)
    rows = 1 + max(p.row.values())
    others = len(p.upright)
    box_width = min(widest, (width - 4 - last - sum(map(_space, p.upright))) // max(1, others))
    # The streets: as high as the lines in them need. In the first and the last one, nothing when there is no line.
    inside = collections.defaultdict(list)
    for b, s in p.street.items():
        inside[s].append(b)
    top, y = [], between
    street_y = {}
    for s in range(rows + 1):
        lines = inside[s]
        high = max(between, LANE * (len(lines) + 1)) if lines else between
        first = y - between if s == 0 else y
        for i, b in enumerate(lines):
            street_y[b] = round(first + high * (i + 1) / (len(lines) + 1))
        y = first + high
        top.append(y)
        y += box_height
    height = top[-1]
    left = [2]
    for lines in p.upright:
        left.append(left[-1] + box_width + _space(lines))
    boxes = {k: (left[p.column[k]], top[p.row[k]], last if p.column[k] == others and last else box_width, box_height) for k in p.row}
    line_x = {(b, bar, c): left[c] + box_width + BESIDE * (i + 1) for c, lines in enumerate(p.upright) for i, (b, bar) in enumerate(lines)}
    # On each side of a space, the lines at the height of one row have each its own height, also when they belong to boxes on both sides.
    port = {}
    for c in range(others):
        for r in range(rows):
            here = [b for b in p.bundles if any(p.column[s] == c and p.row[s] == r for s in b.sources)
                    or any(p.column[t] == c + 1 and p.row[t] == r for t in b.targets)]
            for i, b in enumerate(here):
                port[b, c, r] = round(top[r] + box_height / 2 + PORT * (i - (len(here) - 1) / 2))
    ways = {}
    for b in p.bundles:
        end = p.column[b.targets[0]] - 1
        bar = line_x[b, True, end]
        for s, t in itertools.product(b.sources, b.targets):
            c, x, _, w, _ = p.column[s], *boxes[s]
            points = [(x + w, port[b, c, p.row[s]])]
            if c < end:
                points += [(line_x[b, False, c], points[0][1]), (line_x[b, False, c], street_y[b]), (bar, street_y[b])]
            else:
                points.append((bar, points[0][1]))
            points += [(bar, port[b, end, p.row[t]]), (boxes[t][0], port[b, end, p.row[t]])]
            ways[s, t, b.decision] = _straight(points)
    return Layout(boxes, ways, _dots(p.bundles, ways), left[-1] + (last or box_width) + 2, height)


def _straight(points):
    """The points without the ones that say nothing: repeated, or in the middle of a straight stretch."""
    kept = []
    for point in points:
        if kept and point == kept[-1]:
            continue
        if len(kept) > 1 and (kept[-2][0] == kept[-1][0] == point[0] or kept[-2][1] == kept[-1][1] == point[1]):
            kept.pop()
        kept.append(point)
    return tuple(kept)


def _dots(all_bundles, ways):
    """Where three or more lines of a bundle meet."""
    found = []
    for b in all_bundles:
        mine = [ways[s, t, b.decision] for s, t in itertools.product(b.sources, b.targets)]
        stretches = {tuple(sorted(pair)) for way in mine for pair in itertools.pairwise(way)}
        for point in {p for way in mine for p in way}:
            directions = set()
            for (x1, y1), (x2, y2) in stretches:
                x, y = point
                if x1 == x2 == x and y1 <= y <= y2:
                    directions |= ({"up"} if y1 < y else set()) | ({"down"} if y < y2 else set())
                elif y1 == y2 == y and x1 <= x <= x2:
                    directions |= ({"left"} if x1 < x else set()) | ({"right"} if x < x2 else set())
            if len(directions) > 2:
                found.append(point)
    return tuple(sorted(found))
