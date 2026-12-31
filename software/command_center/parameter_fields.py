"""The fields of the Parâmetros tab: one kind for each kind of value, so that a value that makes no sense is hard to write.

    one option             a list to choose from               a power of 2      a list of the powers
    several options        boxes to tick                       a whole number    − and +, that stop at the limits
    a list of numbers      one box per number, × and +         a decimal number  only digits and a comma
    a list of pairs        a table with a named column for each number
    [2n, n]                only n is written; the other is calculated and shown

A field knows nothing of the other parameters. The panel tells it which of its × and ticks would break a rule (offer), and the
rules are the ones of parameter_file.py: there is no second list of limits here.
"""
from __future__ import annotations

from PySide6.QtCore import QRegularExpression, Qt, QTimer, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

import gui
import parameter_file as pf

TYPING_MS = 600  # a pause this long means that the person finished typing
LARGEST = 2_000_000_000  # of a whole number without a limit
HIGHEST_POWER = 16  # 65 536
FEW = 12  # with this many possible whole numbers or less, they are ticked instead of written
ACROSS = 4  # numbers in each line of a list
WRONG = f"border: 2px solid {gui.RED};"


class Field(QWidget):
    """What every kind has. read() gives the value or raises ParameterError; put() shows one."""

    told = Signal()  # the person changed it
    wide = False  # whether it needs the whole width of the card

    def __init__(self, about):
        """about: the texts and the limits of the parameter."""
        super().__init__()
        self.about, self.value = about, None
        self.timer = QTimer(self, singleShot=True, interval=TYPING_MS)
        self.timer.timeout.connect(self.told)

    def flush(self):
        """What was typed counts now, without waiting for the pause."""
        if self.timer.isActive():
            self.timer.stop()
            self.told.emit()

    def left(self):
        """Enter, or the person went to another place: what was typed counts, and is shown as it was understood."""
        self.flush()
        QTimer.singleShot(0, self.tidy)

    def tidy(self):
        """Write the value again, in order, once nobody is typing here."""
        if not self.busy() and not self.timer.isActive() and self.value is not None and self.readable():
            self.put(self.value, force=True)

    def readable(self):
        """Whether what is written is a value."""
        try:
            self.read()
        except pf.ParameterError:
            return False
        return True

    def busy(self):
        """Whether the person is writing in it."""
        focus = QApplication.focusWidget()
        return isinstance(focus, (QLineEdit, QSpinBox)) and self.isAncestorOf(focus)

    def choices_left(self):
        """[(the value after a click, what to call with the reason that forbids it, or with nothing)]."""
        return []


class Fixed(Field):
    """Only to be read."""

    def __init__(self, about):
        """A text."""
        super().__init__(about)
        self.label = QLabel(wordWrap=True)
        _alone(self, self.label)

    def read(self):
        """The value that was put."""
        return self.value

    def put(self, value, force=False):
        """Write it."""
        self.value = value
        self.label.setText(pf.shown(value))


class Options(QComboBox):
    """A list of options that the wheel of the mouse does not change while the page is scrolled."""

    def wheelEvent(self, event):  # noqa: N802 -- Qt's name
        """Leave the wheel to the page."""
        event.ignore()


class One(Field):
    """One option of a list, or one power of 2."""

    def __init__(self, about):
        """The options."""
        super().__init__(about)
        self.box = Options()
        self.options = list(about.choices) or [2 ** e for e in range(1, HIGHEST_POWER + 1) if 2 ** e >= (about.min or 1) and 2 ** e <= (about.max or LARGEST)]
        self.box.addItems([str(o) for o in self.options])
        self.box.activated.connect(self.told)
        _alone(self, self.box)

    def read(self):
        """The chosen one."""
        return self.options[self.box.currentIndex()]

    def put(self, value, force=False):
        """Choose it."""
        self.value = value
        if value not in self.options:  # written in the file by hand: it is shown, and the panel says what is wrong
            self.options.append(value)
            self.box.addItem(str(value))
        self.box.setCurrentIndex(self.options.index(value))


class Several(Field):
    """Options to tick: names, or a few whole numbers."""

    def __init__(self, about):
        """The boxes."""
        super().__init__(about)
        self.numbers = not about.choices
        self.wide = self.numbers
        self.options = list(about.choices) or list(range(int(about.min), int(about.max) + 1))
        self.boxes = {o: QCheckBox(str(o)) for o in self.options}
        line = QHBoxLayout(self) if self.numbers else QVBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        for box in self.boxes.values():
            box.clicked.connect(self.told)
            line.addWidget(box)
        line.addStretch(1)

    def read(self):
        """The ticked ones: numbers in order; of names, the order they had stays, and a new one goes to the end."""
        return self._ordered([o for o, box in self.boxes.items() if box.isChecked()])

    def _ordered(self, chosen):
        return sorted(chosen) if self.numbers else sorted(chosen, key=lambda o: self.value.index(o) if o in self.value else len(self.value))

    def put(self, value, force=False):
        """Tick them."""
        self.value = list(value)
        for option, box in self.boxes.items():
            box.setChecked(option in value)

    def choices_left(self):
        """Each box, clicked."""
        now = self.read()
        return [(self._ordered([o for o in now if o != option] if option in now else [*now, option]), lambda reason, box=box: _forbid(box, reason))
                for option, box in self.boxes.items()]


class Whole(Field):
    """A whole number with − and +."""

    def __init__(self, about, value_of=lambda n: n, number_in=lambda v: v):
        """value_of(number): the value of the parameter; number_in(value): the number to write."""
        super().__init__(about)
        self.value_of, self.number_in = value_of, number_in
        self.box = Spin()
        self.box.setRange(int(about.min if about.min is not None else about.above + 1 if about.above is not None else 0),
                          int(about.max) if about.max is not None else LARGEST)
        self.box.setSingleStep(2 if about.even else 1)
        self.box.setKeyboardTracking(False)
        self.box.valueChanged.connect(self._changed)
        self.box.lineEdit().textEdited.connect(lambda _: self.timer.start())
        self.box.editingFinished.connect(self.left)
        self.note = QLabel()
        _alone(self, self.box, self.note)
        self.note.setVisible(value_of(1) != 1)

    def _changed(self):
        self.timer.stop()
        self.told.emit()

    def read(self):
        """The number that is written, also before Enter."""
        text = self.box.lineEdit().text()
        if not text.strip():
            raise pf.ParameterError("falta o valor")
        return self.value_of(pf.number(text, True))

    def put(self, value, force=False):
        """Write it, unless the person is writing."""
        self.value = value
        if self.value_of(1) != 1:
            self.note.setText(f"camada do meio: {pf.shown(value[0])}")
        if force or not self.busy() or not self.box.lineEdit().isModified():
            self.box.blockSignals(True)
            self.box.setValue(self.number_in(value))
            self.box.blockSignals(False)


class Spin(QSpinBox):
    """A whole number that the wheel does not change while the page is scrolled. No thousands separator: 1000."""

    def __init__(self):
        """Values are written without a separator."""
        super().__init__()
        self.setGroupSeparatorShown(False)
        self.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToPreviousValue)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):  # noqa: N802
        """Leave the wheel to the page."""
        event.ignore()


def _digits(line, whole):
    """Let a line take only what may be part of a number that is not negative."""
    line.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d*" if whole else r"\d*[,.]?\d*"), line))


class DecimalNumber(Field):
    """A decimal number."""

    def __init__(self, about):
        """One line."""
        super().__init__(about)
        self.line = QLineEdit()
        _digits(self.line, False)
        self.line.textEdited.connect(lambda _: self.timer.start())
        self.line.editingFinished.connect(self.left)
        _alone(self, self.line)

    def read(self):
        """The number; decimal even when it is written without a comma."""
        if not self.line.text().strip():
            raise pf.ParameterError("falta o valor")
        return float(pf.number(self.line.text(), False))

    def put(self, value, force=False):
        """Write it, unless the person is writing."""
        self.value = value
        if force or not self.busy():
            self.line.setText(pf.shown(value))


class Numbers(Field):
    """A list of numbers, or of rows with a named column for each number: a box for each one, × to take it out and + for one more."""

    wide = True

    def __init__(self, about, like):
        """like: the value of the file, that says how the numbers are written."""
        super().__init__(about)
        self.like, self.whole = like, pf.only_whole(like, about)
        self.columns = about.columns or ("",)
        self.lines, self.out = [], []  # lines: a list of QLineEdit for each item
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(4)
        self.more = QPushButton(f"+ {about.item.lower() if about.item else 'valor'}", clicked=self.add, toolTip="Acrescenta um lugar vazio para você preencher")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.addLayout(self.grid)
        layout.addStretch(1)

    def _build(self, count):
        """Make the boxes for this many items."""
        while self.grid.count():
            item = self.grid.takeAt(0).widget()
            if item is not self.more:
                item.hide()
                item.deleteLater()
        self.lines, self.out = [], []
        table = bool(self.about.columns)
        for c, name in enumerate(self.about.columns):
            unit = self.about.units[c]
            self.grid.addWidget(QLabel(f"{name} ({unit})" if unit else name), 0, c + 1)
        for i in range(count):
            boxes = [QLineEdit() for _ in self.columns]
            for c, line in enumerate(boxes):
                _digits(line, self.whole)
                line.setFixedWidth(110 if table else 62)
                line.setAccessibleName(f"{self.about.label}: {self.place(i, c)}")
                line.textEdited.connect(lambda _: self.timer.start())
                line.editingFinished.connect(self.left)
            out = QPushButton("×", clicked=lambda _=False, i=i: self.remove(i))
            out.setFixedWidth(24)
            out.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            if table:
                self.grid.addWidget(QLabel(f"{self.about.item} {i + 1}"), i + 1, 0)
                for c, line in enumerate(boxes):
                    self.grid.addWidget(line, i + 1, c + 1)
                self.grid.addWidget(out, i + 1, len(boxes) + 1)
            else:
                self.grid.addWidget(boxes[0], i // ACROSS, 2 * (i % ACROSS))
                self.grid.addWidget(out, i // ACROSS, 2 * (i % ACROSS) + 1)
            out.setVisible(not self.about.count)
            self.lines.append(boxes)
            self.out.append(out)
        if table:
            self.grid.addWidget(self.more, count + 1, 1)
        else:
            self.grid.addWidget(self.more, count // ACROSS, 2 * (count % ACROSS), 1, 2)
        self.more.setVisible(not self.about.count)
        for box in self.findChildren(QWidget):
            if box.isHidden() and box in [*sum(self.lines, []), *(self.out if not self.about.count else [])]:
                box.show()

    def place(self, i, column):
        """The name of a box, to say what is wrong with it."""
        name = f"{self.about.item} {i + 1}" if self.about.item else f"{i + 1}º valor"
        return f"{name}, {self.columns[column].lower()}" if self.about.columns else name

    def read(self):
        """The list. Every box is looked at, and the ones that are wrong are marked."""
        found, said = [], ""

        def wrong(i, column, what):
            nonlocal said
            self.lines[i][column].setStyleSheet(WRONG)
            said = said or f"{self.place(i, column)}: {what}"
        for i, boxes in enumerate(self.lines):
            row = []
            for c, line in enumerate(boxes):
                line.setStyleSheet("")
                try:
                    if not line.text().strip():
                        raise pf.ParameterError("falta o valor")
                    row.append(pf.number(line.text(), self.whole))
                    if what := pf.problem_of_number(self.about, row[-1]):
                        raise pf.ParameterError(what)
                except pf.ParameterError as error:
                    wrong(i, c, str(error))
            if len(row) == len(boxes):
                value = row if self.about.columns else row[0]
                if value in found:
                    wrong(i, 0, "já está na lista")
                    for line in boxes:
                        line.setStyleSheet(WRONG)
                found.append(value)
        if said:
            raise pf.ParameterError(said)
        return pf.arranged(found, self.like, self.about)

    def put(self, value, force=False):
        """Write the list, unless the person is writing in it."""
        self.value = [list(v) if isinstance(v, (list, tuple)) else v for v in value]
        if not force and self.busy():
            return
        if len(self.lines) != len(value):
            self._build(len(value))
        for boxes, item in zip(self.lines, value, strict=True):
            for line, number in zip(boxes, item if self.about.columns else [item], strict=True):
                line.setText(pf.shown(number))
                line.setStyleSheet("")

    def _texts(self):
        return [[line.text() for line in boxes] for boxes in self.lines]

    def _write(self, texts):
        self._build(len(texts))
        for boxes, row in zip(self.lines, texts, strict=True):
            for line, text in zip(boxes, row, strict=True):
                line.setText(text)

    def add(self):
        """One more, empty: the window does not invent a value."""
        self.flush()
        self._write([*self._texts(), [""] * len(self.columns)])
        self.lines[-1][0].setFocus()
        self.told.emit()

    def remove(self, i):
        """Take one out."""
        self.flush()
        self._write([row for j, row in enumerate(self._texts()) if j != i])
        self.told.emit()

    def choices_left(self):
        """Each ×. While something is wrong in the list, an empty or wrong box can always go."""
        try:
            now = self.read()
        except pf.ParameterError:
            for out in self.out:
                _forbid(out, "" if len(self.out) > 1 else "a lista não pode ficar vazia")
            return []
        in_boxes = [[pf.number(line.text(), self.whole) for line in boxes] for boxes in self.lines]
        items = in_boxes if self.about.columns else [row[0] for row in in_boxes]
        items = [pf.arranged([item], self.like, self.about)[0] for item in items]
        return [([v for v in now if v != item], lambda reason, out=out: _forbid(out, reason)) for item, out in zip(items, self.out, strict=True)]


def _forbid(box, reason):
    """Disable a × or a tick, with the reason in its tooltip; enable it without one."""
    box.setEnabled(not reason)
    box.setToolTip(f"Não pode: {reason}" if reason else "")


def _alone(field, *parts):
    """Fill a field with its parts, one under the other."""
    column = QVBoxLayout(field)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(4)
    for part in parts:
        column.addWidget(part)


def field_for(about, value):
    """The field that this kind of value needs; value: any value of the parameter."""
    if about.locked:
        return Fixed(about)
    if isinstance(value, str) or about.power_of_two:
        return One(about)
    if about.double:
        return Whole(about, lambda n: [2 * n, n], lambda v: v[1])
    if isinstance(value, list):
        few = not about.choices and pf.only_whole(value, about) and about.min is not None and about.max is not None and about.max - about.min < FEW
        return Several(about) if about.choices or few else Numbers(about, value)
    return Whole(about) if isinstance(value, int) else DecimalNumber(about)
