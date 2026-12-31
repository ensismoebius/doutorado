"""The pictures of the grid tab: the map of the experiments, the steps of one, and the bar of its tasks.

They only draw what workflow.py decided. Each state has a colour, a sign and a word, so that none of
them depends on telling colours apart. The boxes are real buttons: Tab reaches them, Enter presses
them, and a screen reader reads their text.
"""
from __future__ import annotations

import itertools
import re

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QAbstractButton, QBoxLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

import flow_routes
import workflow
from campaigns import TRACKS

# Okabe-Ito colours, as in the thesis.
COLOURS = {"done": "#009E73", "before": "#009E73", "running": "#3A9BDC", "waiting": "#E69F00", "ready": "#CC79A7", "failed": "#D55E00",
           "locked": "#8c8c8c", "absent": "#8c8c8c"}
WHITE = QColor("#ffffff")
# The lines of the map, on a dark and on a light window. They are told apart also by where they go, by the dots and by the mouse.
LINES = {True: ("#56B4E9", "#F0A830", "#E08CC0", "#2CC49A", "#F0E442", "#FF8A5C", "#A79BFF"),
         False: ("#0072B2", "#B36B00", "#A8437E", "#007A59", "#7A7000", "#C24A00", "#5B4BC4")}


def sign(painter, state, box):
    """Draw a state's sign inside a square: a filled circle with a white shape; an outline when it is not of now."""
    colour, hollow = QColor(COLOURS[state]), state in ("before", "locked", "absent")
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(colour, box.width() * 0.09))
    painter.setBrush(Qt.BrushStyle.NoBrush if hollow else colour)
    painter.drawEllipse(box.adjusted(1, 1, -1, -1))
    ink = colour if hollow else WHITE
    painter.setPen(QPen(ink, box.width() * 0.12, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)

    def at(x, y):
        return QPointF(box.x() + x * box.width(), box.y() + y * box.height())
    if state in ("done", "before"):
        painter.drawPolyline(QPolygonF([at(0.28, 0.52), at(0.44, 0.67), at(0.72, 0.34)]))
    elif state == "running":
        painter.setBrush(ink)
        painter.drawPolygon(QPolygonF([at(0.40, 0.32), at(0.40, 0.68), at(0.69, 0.50)]))
    elif state == "waiting":  # a clock
        painter.drawPolyline(QPolygonF([at(0.5, 0.25), at(0.5, 0.52), at(0.67, 0.62)]))
    elif state == "ready":  # an arrow: go
        painter.drawPolyline(QPolygonF([at(0.27, 0.5), at(0.71, 0.5)]))
        painter.drawPolyline(QPolygonF([at(0.54, 0.32), at(0.72, 0.5), at(0.54, 0.68)]))
    elif state == "failed":
        painter.drawLine(at(0.5, 0.25), at(0.5, 0.55))
        painter.drawPoint(at(0.5, 0.73))
    elif state == "locked":
        painter.setBrush(ink)
        painter.drawRect(QRectF(at(0.34, 0.47), at(0.66, 0.70)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(QRectF(at(0.39, 0.27), at(0.61, 0.62)), 0, 180 * 16)
    else:
        painter.drawLine(at(0.35, 0.5), at(0.65, 0.5))
    painter.restore()


class Sign(QWidget):
    """A state's sign alone (the legend and the next-step box)."""

    def __init__(self, state, size=18):
        """state: one of COLOURS."""
        super().__init__()
        self.state = state
        self.setFixedSize(size, size)

    def show_state(self, state):
        """Change the sign."""
        self.state = state
        self.update()

    def paintEvent(self, _event):
        """Draw the sign."""
        sign(QPainter(self), self.state, QRectF(self.rect()))


def discard(boxes):
    """Take boxes off the screen now; Qt frees them when it can."""
    for box in boxes.values():
        box.hide()
        box.deleteLater()


class Box(QAbstractButton):
    """One experiment or one step: a sign, a title, a fact, and how much is done.

    An experiment has a long title (up to two lines) and a short fact; a step (step=True), a short title
    and a fact of up to two lines, over the whole width. In a box lower than LOW, each has one line.
    """

    LOW = 60

    def __init__(self, parent=None, step=False):
        """Start empty; put() fills it."""
        super().__init__(parent)
        self.step = step
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.state, self.title, self.fact, self.share = "locked", "", "", None

    def put(self, state, title, fact, share, tip=""):
        """Set what the box says."""
        self.state, self.title, self.fact, self.share = state, title, fact, share
        self.setText(f"{title}. {workflow.WORDS[state]}: {fact}")  # what a screen reader says
        self.setToolTip(tip or self.text())
        self.update()

    def sizeHint(self):
        """The least that holds two lines and the fact."""
        return QSize(150, 68)

    def paintEvent(self, _event):
        """Draw the box."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette, colour = self.palette(), QColor(COLOURS[self.state])
        chosen = self.isChecked()
        frame = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setBrush(palette.color(QPalette.ColorRole.Base))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(frame, 7, 7)
        tint = QColor(colour)
        tint.setAlpha(70 if chosen else 40 if self.underMouse() else 18 if self.state in ("locked", "absent", "before") else 30)
        painter.setBrush(tint)
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Text) if self.hasFocus() else colour, 2.6 if chosen else 1.2,
                            Qt.PenStyle.SolidLine))
        painter.drawRoundedRect(frame, 7, 7)
        sign(painter, self.state, QRectF(9, 8, 20, 20))
        left, width = 36, self.width() - 36 - 8
        text = palette.color(QPalette.ColorRole.Text)
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(text)
        measure = QFontMetrics(font)
        low = self.height() < self.LOW
        # The end of a long title is what tells two experiments apart ("…, BIOMEX-DB"): cut the middle.
        lines = ([measure.elidedText(self.title, Qt.TextElideMode.ElideRight if self.step else Qt.TextElideMode.ElideMiddle, width)]
                 if self.step or low else two_lines(self.title, measure, width))
        y = 4 if low and not self.step else 6 if low else 9 if self.step else 6
        for line in lines:
            painter.drawText(QRectF(left, y, width, measure.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line)
            y += measure.height()
        painter.setFont(self.font())
        small = QFontMetrics(self.font())
        quiet = QColor(text)
        quiet.setAlpha(190)
        painter.setPen(quiet)
        if self.step:
            left, y, width = 10, 26 if low else 30, self.width() - 18
        for line in two_lines(self.fact, small, width) if self.step and not low else [short(self.fact, small, width)]:
            painter.drawText(QRectF(left, y, width, small.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line)
            y += small.height()
        if self.share is not None and self.share < 1:
            track = QRectF(frame.x() + 8, frame.bottom() - 5, frame.width() - 16, 3)
            painter.setPen(Qt.PenStyle.NoPen)
            faint = QColor(colour)
            faint.setAlpha(70)
            painter.setBrush(faint)
            painter.drawRoundedRect(track, 1.5, 1.5)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(track.x(), track.y(), track.width() * self.share, track.height()), 1.5, 1.5)


def short(text, measure, width):
    """One line: without the word that adds least (the hour of a day, "prontas") when it does not fit, then with …."""
    if measure.elidedText(text, Qt.TextElideMode.ElideRight, width) != text:  # its own rounding decides, not horizontalAdvance
        text = re.sub(r" (?:prontas|\d\d:\d\d)$", "", text)
    return measure.elidedText(text, Qt.TextElideMode.ElideRight, width)


def two_lines(text, measure, width):
    """The text cut at a word into at most two lines; the second ends in … when it does not fit."""
    words, first = text.split(), ""
    while words and measure.horizontalAdvance(f"{first} {words[0]}".strip()) <= width:
        first = f"{first} {words.pop(0)}".strip()
    if not words:
        return [first]
    if not first:
        return [measure.elidedText(text, Qt.TextElideMode.ElideRight, width)]
    return [first, measure.elidedText(" ".join(words), Qt.TextElideMode.ElideRight, width)]


def arrow(painter, start, end, colour, dashed):
    """A curve from one box to another, with a head; dashed for "its result decides"."""
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(colour, 1.6, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
    tip, bend = QPointF(end.x() - 6, end.y()), max(18, (end.x() - start.x()) / 2)
    path = QPainterPath(start)
    path.cubicTo(QPointF(start.x() + bend, start.y()), QPointF(tip.x() - bend, tip.y()), tip)
    painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(colour)
    painter.drawPolygon(QPolygonF([end, QPointF(end.x() - 8, end.y() - 4.5), QPointF(end.x() - 8, end.y() + 4.5)]))


CLICK = "Clique para saber o que é e o que faz"
ROUND = 5  # the corners of a line


def way(painter, points, colour, width, dashed, behind=None):
    """A line of straight stretches with round corners. behind: the colour of the window, to interrupt the lines that it passes over."""
    path = QPainterPath(QPointF(*points[0]))
    for before, corner, after in zip(points, points[1:], points[2:], strict=False):
        for other, move in ((before, path.lineTo), (after, None)):
            length = abs(other[0] - corner[0]) + abs(other[1] - corner[1])
            step = min(ROUND, length / 2) / length
            point = QPointF(corner[0] + (other[0] - corner[0]) * step, corner[1] + (other[1] - corner[1]) * step)
            if move:
                move(point)
            else:
                path.quadTo(QPointF(*corner), point)
    end = QPointF(*points[-1])
    path.lineTo(QPointF(end.x() - 5, end.y()))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if behind is not None:
        painter.setPen(QPen(behind, width + 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for (x1, y1), (x2, y2) in itertools.pairwise(points):
            if y1 == y2:  # only what goes sideways passes over
                painter.drawLine(QPointF(min(x1, x2) + 3, y1), QPointF(max(x1, x2) - 3, y1))
    pen = QPen(colour, width)
    if dashed:
        pen.setDashPattern([4, 2.5])
    painter.setPen(pen)
    painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(colour)
    painter.drawPolygon(QPolygonF([end, QPointF(end.x() - 8, end.y() - 4.5), QPointF(end.x() - 8, end.y() + 4.5)]))


class FlowMap(QWidget):
    """The experiments of one track, from left to right in the order they have to be done.

    The lines go around the boxes (flow_routes.py), each in its own colour from where it leaves to the heads of its arrows. The ones
    of the chosen box are thick; while the mouse is on a box, the ones that do not touch it fade."""

    chosen = Signal(str)  # a campaign's key, or "@folder" for an install
    TALL, LOW = 66, 42  # of a box, with room and without
    TEXT, WIDE = 132, 300  # the width of the box of the text, and the most of the others
    NARROW, NARROW_LOW = 150, 185  # the least of the others: a low box has its title in one line
    GAP = 6  # between two rows with no line between them

    def __init__(self):
        """Start empty."""
        super().__init__()
        self.boxes, self.map, self.height_ = {}, workflow.Map((), ()), self.TALL
        self.layout_, self.over = None, None  # over: the box under the mouse
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def draw(self, track, snap, selected):
        """Show a track; keep the boxes when only their state changed, so that the focus stays."""
        new = workflow.draw_map(track, snap.known)
        if new != self.map or not self.boxes:
            discard(self.boxes)
            self.map, self.boxes = new, {}
            for key in (k for column in new.columns for k in column):
                box = self.boxes[key] = Box(self)
                box.clicked.connect(lambda _=False, k=key: self.chosen.emit(k))
                box.installEventFilter(self)
                box.show()
        for key, box in self.boxes.items():
            if key == workflow.TEXT_BOX:
                missing = workflow.missing_in_text(track, snap)
                words = f"falta{'m' if len(missing) > 1 else ''} {len(missing)}" if missing else "em dia"
                box.put("waiting" if missing else "done", "Texto da tese", words, None, CLICK)
            elif key.startswith("@"):
                first = next(c for c in snap.known.values() if c.folder == key[1:])
                step = workflow.steps(first, snap)[0]
                box.put(step.state, "Instalar o programa", step.fact, None, CLICK)
            else:
                campaign = snap.known[key]
                state, words, share = workflow.overall(campaign, snap)
                short = campaign.label.removeprefix(f"{TRACKS[track]}: ")
                box.put(state, short[0].upper() + short[1:], words, share, f"{campaign.label}\n{CLICK}")
            box.setChecked(key == selected)
        self.tighten(self.height_ == self.LOW)

    def eventFilter(self, box, event):  # noqa: N802 -- Qt's name
        """The mouse, or the keyboard, reached or left a box: its lines change colour."""
        if event.type() in (QEvent.Type.Enter, QEvent.Type.FocusIn):
            self.over = next((k for k, b in self.boxes.items() if b is box), None)
            self.update()
        elif event.type() in (QEvent.Type.Leave, QEvent.Type.FocusOut):
            self.over = None
            self.update()
        return super().eventFilter(box, event)

    def tighten(self, low):
        """Use low boxes, or tall ones."""
        self.height_ = self.LOW if low else self.TALL
        self.setMinimumWidth(flow_routes.least_width(self.map, self.NARROW_LOW if low else self.NARROW, self.TEXT) if self.boxes else 0)
        self.arrange()
        self.setFixedHeight(self.layout_.height if self.layout_ else self.height_)

    def arrange(self):
        """Give each box its place, and each arrow its way."""
        if not self.boxes:
            return
        self.layout_ = flow_routes.lay_out(self.map, max(self.width(), self.minimumWidth()), self.height_, self.GAP, self.WIDE, self.TEXT)
        for key, place in self.layout_.boxes.items():
            self.boxes[key].setGeometry(*place)
        self.update()

    def resizeEvent(self, event):
        """Place the boxes again."""
        super().resizeEvent(event)
        self.arrange()

    def colours(self):
        """{bundle: its colour}. The one that leads to the text passes by almost everything and says little: it is grey."""
        window = self.palette().color(QPalette.ColorRole.Window)
        shades, given = itertools.cycle(LINES[window.lightness() < 128]), {}
        for b in sorted(flow_routes.bundles(self.map), key=lambda b: (min(self.layout_.boxes[t][0] for t in b.targets), b.decision, b.sources)):
            given[b] = blend(self.palette(), 0.55) if workflow.TEXT_BOX in b.targets else QColor(next(shades))
        return given

    def paintEvent(self, _event):
        """Draw the lines, the ones that matter now over the others."""
        if not self.layout_:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        window = self.palette().color(QPalette.ColorRole.Window)
        mine = {k for k, box in self.boxes.items() if box.isChecked()} if self.over is None else {self.over}
        for lit in (False, True):
            for bundle, colour in self.colours().items():
                ways = [self.layout_.ways[s, t, bundle.decision] for s, t in itertools.product(bundle.sources, bundle.targets) if bool(mine & {s, t}) == lit]
                shade = colour if lit or self.over is None else mix(colour, window, 0.7)
                for points in ways:
                    way(painter, points, shade, 2.8 if lit else 1.7, bundle.decision, window)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(shade)
                for x, y in self.layout_.dots:  # a line that only passes over another has none
                    if any(passes(points, (x, y)) for points in ways):
                        painter.drawEllipse(QPointF(x, y), 3.6 if lit else 3.0, 3.6 if lit else 3.0)


class MapView(QScrollArea):
    """The map, that moves sideways when the window is narrower than the names of the experiments need."""

    def __init__(self):
        """An empty map."""
        super().__init__(widgetResizable=True, frameShape=QFrame.Shape.NoFrame, verticalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.map = FlowMap()
        self.setWidget(self.map)
        self.chosen = self.map.chosen
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @property
    def boxes(self):
        """The boxes of the map, by the key of the experiment."""
        return self.map.boxes

    def draw(self, track, snap, selected):
        """Show a track, and bring the chosen box into sight."""
        self.map.draw(track, snap, selected)
        self.fit()
        if selected in self.boxes:
            self.ensureWidgetVisible(self.boxes[selected], 20, 0)

    def tighten(self, low):
        """Use low boxes, or tall ones."""
        self.map.tighten(low)
        self.fit()

    def fit(self):
        """The height of the map, and of the bar that moves it when there is one."""
        needs_bar = self.map.minimumWidth() > self.width()
        self.setFixedHeight(self.map.height() + (self.horizontalScrollBar().sizeHint().height() if needs_bar else 0))

    def resizeEvent(self, event):
        """The bar may come or go."""
        super().resizeEvent(event)
        self.fit()


def passes(points, dot_):
    """Whether a line goes through a point."""
    return any(min(a[0], b[0]) <= dot_[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= dot_[1] <= max(a[1], b[1]) for a, b in itertools.pairwise(points))


def blend(palette, share):
    """A grey between the window and its text."""
    return mix(palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText), share)


def mix(a, b, share):
    """A colour between two: 0 is the first, 1 the second."""
    return QColor(*(round(x + (y - x) * share) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)))


class StepStrip(QWidget):
    """The steps of one experiment, numbered, with an arrow between them; a band above says on which machine each happens."""

    chosen = Signal(str)  # the step's key
    TALL, LOW = 74, 48  # of a step, with room and without
    ROOM, BAND = 20, 22

    def __init__(self):
        """Start empty."""
        super().__init__()
        self.boxes = {}
        self.tighten(False)

    def tighten(self, low):
        """Use low steps, or tall ones."""
        self.height_ = self.LOW if low else self.TALL
        self.setFixedHeight(self.BAND + self.height_ + 4)
        self.arrange()


    def draw(self, path, selected):
        """Show these steps."""
        if list(self.boxes) != [s.key for s in path]:
            discard(self.boxes)
            self.boxes = {}
            for step in path:
                box = self.boxes[step.key] = Box(self, step=True)
                box.clicked.connect(lambda _=False, k=step.key: self.chosen.emit(k))
                box.show()
        for number, step in enumerate(path, 1):
            self.boxes[step.key].put(step.state, f"{number}. {step.title}", step.fact, step.share, CLICK)
            self.boxes[step.key].setChecked(step.key == selected)
        self.arrange()

    def arrange(self):
        """Share the width among the steps."""
        if self.boxes:
            width = min(240, (self.width() - 4 - self.ROOM * (len(self.boxes) - 1)) // len(self.boxes))
            for i, box in enumerate(self.boxes.values()):
                box.setGeometry(2 + i * (width + self.ROOM), self.BAND, width, self.height_)
        self.update()

    def resizeEvent(self, event):
        """Place the boxes again."""
        super().resizeEvent(event)
        self.arrange()

    def paintEvent(self, _event):
        """Draw the arrows and the band."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        boxes = [b.geometry() for b in self.boxes.values()]
        for a, b in itertools.pairwise(boxes):
            arrow(painter, QPointF(a.right() + 1, a.center().y()), QPointF(b.left(), b.center().y()),
                  self.palette().color(QPalette.ColorRole.Mid), False)
        for here, keys in itertools.groupby(self.boxes, key=lambda k: k in workflow.ON_THIS_MACHINE):
            keys = list(keys)
            self.draw_place(painter, self.boxes[keys[0]].geometry().left(), self.boxes[keys[-1]].geometry().right(), here)

    def draw_place(self, painter, left, right, here):
        """One stretch of the band: a bracket over the steps, with the name of the place."""
        colour = QColor("#56B4E9" if here else "#E69F00")
        painter.setPen(QPen(colour, 2))
        painter.drawPolyline(QPolygonF([QPointF(left + 1, self.BAND - 2), QPointF(left + 1, 9), QPointF(right - 1, 9), QPointF(right - 1, self.BAND - 2)]))
        font = QFont(self.font())
        font.setPixelSize(12)
        painter.setFont(font)
        measure = QFontMetrics(font)
        text = workflow.HERE if here else workflow.THERE
        if measure.horizontalAdvance(text) + 24 > right - left:
            text = "aqui" if here else "no grid"
        width = measure.horizontalAdvance(text) + 14
        middle = QRectF((left + right - width) / 2, 0, width, 18)
        painter.fillRect(middle, self.palette().color(QPalette.ColorRole.Window))
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        painter.drawText(middle, Qt.AlignmentFlag.AlignCenter, text)


# The kinds of task in the bar: (name, states, colour).
KINDS = (("prontas", ("COMPLETED",), "#009E73"), ("rodando", ("RUNNING", "COMPLETING"), "#3A9BDC"),
         ("na fila", ("PENDING", "UNKNOWN"), "#E69F00"), ("esperando vaga", ("WAITING",), "#F0E442"),
         ("canceladas", ("CANCELLED",), "#CC79A7"), ("com falha", (), "#D55E00"), ("não enviadas", (None,), "#8c8c8c"))


def kind_of(state):
    """The kind a task's state belongs to; what is in no list is a failure."""
    return next((name for name, states, _ in KINDS if state in states), "com falha")


class Shares(QWidget):
    """The bar of the tasks: how much of it each state takes."""

    LEAST = 120  # narrower, a state with few tasks cannot be seen

    def __init__(self):
        """Empty."""
        super().__init__()
        self.counts = {}
        self.setFixedHeight(13)
        self.setMinimumWidth(self.LEAST)

    def paintEvent(self, _event):
        """Draw the bar."""
        total = sum(self.counts.values())
        if not total:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 1, self.width(), 11), 5, 5)
        painter.setClipPath(clip)
        x = 0.0
        for name, _, colour in KINDS:
            width = self.width() * self.counts[name] / total
            painter.fillRect(QRectF(x, 1, width + 0.5, 11), QColor(colour))
            x += width


class TaskBar(QWidget):
    """How many tasks are in each state: a button per state, which filters the list, the bar, and when they end.

    All of it is on one line when it fits; otherwise the bar and the end go under the buttons.
    """

    filtered = Signal(str)  # a kind's name, or "" for all

    def __init__(self):
        """Build the buttons, the bar and the text of the end."""
        super().__init__()
        self.counts = {}
        self.whole = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.whole.setContentsMargins(0, 0, 0, 0)
        self.whole.setSizeConstraint(QBoxLayout.SizeConstraint.SetNoConstraint)  # minimumSizeHint says it: one line must be able to become two
        row = QHBoxLayout()
        self.buttons = {}
        for name, _, colour in KINDS:
            button = self.buttons[name] = QPushButton(checkable=True, toolTip=f"Mostrar na lista só as tarefas {name}")
            button.setIcon(dot(colour))
            button.clicked.connect(lambda on, n=name: self.press(n if on else ""))
            row.addWidget(button)
        self.shares = Shares()
        self.ends = QLabel(visible=False)
        rest = QHBoxLayout()
        rest.addWidget(self.shares, 1)
        rest.addWidget(self.ends)
        row.addStretch(1)
        self.whole.addLayout(row)
        self.whole.addLayout(rest, 1)

    def widths(self):
        """(what the buttons take, what the bar and the end take)."""
        gap, shown = self.whole.spacing(), [b.sizeHint().width() for b in self.buttons.values() if not b.isHidden()]
        return sum(shown) + gap * len(shown), Shares.LEAST + (0 if self.ends.isHidden() else gap + self.ends.sizeHint().width())

    def one_line(self):
        """The width that everything takes on one line."""
        return sum(self.widths()) + self.whole.spacing()

    def minimumSizeHint(self):
        """The width of the wider of the two lines, and the height of the lines there are now."""
        line = self.buttons["prontas"].sizeHint().height()
        two = self.whole.direction() == QBoxLayout.Direction.TopToBottom
        return QSize(max(self.widths()), line + (self.whole.spacing() + max(self.shares.height(), self.ends.sizeHint().height()) if two else 0))

    def sizeHint(self):
        """The height does not depend on what is offered."""
        return self.minimumSizeHint()

    def arrange(self):
        """One line or two."""
        way = QBoxLayout.Direction.LeftToRight if self.width() >= self.one_line() else QBoxLayout.Direction.TopToBottom
        if way != self.whole.direction():
            self.whole.setDirection(way)
            self.updateGeometry()

    def resizeEvent(self, event):
        """Choose again."""
        super().resizeEvent(event)
        self.arrange()

    def press(self, name):
        """Keep one filter at a time."""
        for other, button in self.buttons.items():
            button.setChecked(other == name)
        self.filtered.emit(name)

    def draw(self, states, ends="", why=""):
        """states: the state of every task (None for one not sent); ends: when they end, in few words; why: the same in full."""
        self.counts = {name: 0 for name, _, _ in KINDS}
        for state in states:
            self.counts[kind_of(state)] += 1
        for name, button in self.buttons.items():
            button.setText(f"{self.counts[name]} {name}")
            button.setVisible(self.counts[name] > 0 or button.isChecked())
        self.ends.setText(ends)
        self.ends.setToolTip(why)
        self.ends.setVisible(bool(ends))
        self.shares.counts = self.counts
        self.shares.update()
        self.updateGeometry()  # other buttons, or a longer text
        self.arrange()


def dot(colour):
    """A small coloured circle, as an icon."""
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(4, 4, 16, 16)
    painter.end()
    return QIcon(pixmap)
