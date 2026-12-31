"""The lines of the map of the grid go around the boxes, and say what the arrows of the map say: nothing more, nothing less."""
import itertools

import pytest

import campaigns
import flow_routes
import workflow

KNOWN = campaigns.load()
CHARTS = {track: workflow.draw_map(track, KNOWN) for track in workflow.tracks(KNOWN)}
# A made-up one: a source shared by two kinds of arrow, a target that waits for only one of two, and arrows that pass two columns.
CHARTS["inventado"] = workflow.Map((("a",), ("b", "c", "d"), ("e",), ("f", "g", "h"), ("#text",)),
                                   (("a", "b", False), ("a", "c", False), ("a", "d", False), ("b", "e", True), ("b", "f", False), ("c", "f", False), ("c", "g", False),
                                    ("d", "h", True), ("e", "g", True), ("e", "h", True), ("a", "h", False), ("f", "#text", False), ("g", "#text", False), ("h", "#text", False)))
SIZES = list(itertools.product((760, 1240, 1900), (42, 66)))
every = pytest.mark.parametrize("track, width, tall", [(t, w, h) for t in CHARTS for w, h in SIZES])
MARGIN = 3  # half of a line, and a little more


def laid(track, width, tall):
    """The boxes and the lines, at least as wide as the map asks for."""
    return flow_routes.lay_out(CHARTS[track], max(width, flow_routes.least_width(CHARTS[track], 150, 132)), tall, 6, 300, 132)


def stretches(points):
    """The straight pieces of a line, each as (left, top, right, bottom)."""
    return [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in itertools.pairwise(points)]


@every
def test_no_line_enters_a_box(track, width, tall):
    layout = laid(track, width, tall)
    for (start, end, _), points in layout.ways.items():
        for left, top, right, bottom in stretches(points):
            for key, (x, y, w, h) in layout.boxes.items():
                margin = 0 if key in (start, end) else MARGIN
                assert not (left < x + w + margin and right > x - margin and top < y + h + margin and bottom > y - margin), (start, end, key)


@every
def test_every_arrow_goes_from_its_source_to_its_target_and_none_is_missing(track, width, tall):
    layout = laid(track, width, tall)
    assert sorted(layout.ways) == sorted(CHARTS[track].arrows)
    for (start, end, _), points in layout.ways.items():
        x, y, w, h = layout.boxes[start]
        assert points[0][0] == x + w and y < points[0][1] < y + h
        x, y, w, h = layout.boxes[end]
        assert points[-1][0] == x and y < points[-1][1] < y + h and points[-2][1] == points[-1][1] and points[-2][0] <= x - 9, "it arrives sideways, with room for its head"
        assert all(a[0] == b[0] or a[1] == b[1] for a, b in itertools.pairwise(points)), "only upright and sideways"


@every
def test_arrows_share_a_line_only_when_all_of_them_exist(track, width, tall):
    layout, bundle_of = laid(track, width, tall), {}
    arrows = set(CHARTS[track].arrows)
    for b in flow_routes.bundles(CHARTS[track]):
        for s, t in itertools.product(b.sources, b.targets):
            assert (s, t, b.decision) in arrows, "a line that joins them would invent this arrow"
            bundle_of[s, t, b.decision] = b
    for (one, a), (other, b) in itertools.combinations(layout.ways.items(), 2):
        if bundle_of[one] == bundle_of[other]:
            continue
        for p, q in itertools.product(stretches(a), stretches(b)):
            across, along = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
            assert not (across >= 0 and along >= 0 and across + along > 0), f"{one} and {other} go one over the other"


@every
def test_the_boxes_do_not_touch_and_all_of_it_fits(track, width, tall):
    layout = laid(track, width, tall)
    for (x, y, w, h), (x2, y2, w2, h2) in itertools.combinations(layout.boxes.values(), 2):
        assert x + w < x2 or x2 + w2 < x or y + h < y2 or y2 + h2 < y
    for points in layout.ways.values():
        assert all(0 <= x <= layout.width and 0 <= y <= layout.height for x, y in points)
    assert layout.width <= max(width, flow_routes.least_width(CHARTS[track], 150, 132))


def test_the_main_map_says_with_few_lines_what_its_many_arrows_say():
    chart = CHARTS["dobra"]
    assert len(flow_routes.bundles(chart)) <= len(chart.arrows) / 3


def test_a_dot_is_only_where_lines_of_one_bundle_meet():
    layout = laid("inventado", 1240, 66)
    for dot in layout.dots:
        through = [arrow for arrow, points in layout.ways.items() if any(a[0] <= dot[0] <= a[2] and a[1] <= dot[1] <= a[3] for a in stretches(points))]
        assert len(through) > 1


def test_each_line_has_a_colour_of_its_own():
    pytest.importorskip("PySide6")  # not in the CI
    import flow_view
    import gui
    gui.QApplication.instance() or gui.application()
    for chart in CHARTS.values():
        view = flow_view.FlowMap()
        view.map, view.layout_ = chart, flow_routes.lay_out(chart, 1240, 66, 6, 300, 132)
        colours = [c.name() for c in view.colours().values()]
        assert len(set(colours)) == len(colours)
