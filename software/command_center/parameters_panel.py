"""The window's Parâmetros tab: the values that every program of the thesis reads, to look at and to change.

The subjects are on the left. Each parameter of the chosen subject is a card with its name, what it is, and a field to change it.
A click on a card explains the parameter under the list of commands. What was changed and not saved stays marked: ✎ what the
person wrote, ⇄ what moved by itself because it depends on that, with the reason, and ✗ what stops the saving. Nothing is written
before "Salvar".

parameter_file.py knows the values, their limits and which ones move together; this file only shows and asks.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSplitter, QVBoxLayout, QWidget)

import explain
import gui
import parameter_file as pf

CHANGED = "changed"  # the first line of the subjects
TYPING_MS = 600  # a pause this long means that the person finished typing
ABOUT = "Escolha um assunto e mude o valor no próprio campo. Clique em um cartão para ler a explicação completa, embaixo da lista de comandos."
WARNING = ("Os resultados guardados foram feitos com os valores antigos. Até os experimentos rodarem de novo, a geração dos números da tese "
           "vai parar e avisar quais faltam.")


def safe(text):
    """The text as it is, inside HTML."""
    return text.replace("&", "&amp;").replace("<", "&lt;")


def tint(colour):
    """A background, in the words of a style sheet, that lets the text be read on a light and on a dark window."""
    shade = QColor(colour)
    return f"rgba({shade.red()}, {shade.green()}, {shade.blue()}, 60)"


def paragraph(text=""):
    """A text that breaks its lines and takes only the height it needs, whatever the width of the window."""
    label = QLabel(text, wordWrap=True)
    policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # Fixed would cut at the height of another width
    policy.setHeightForWidth(True)
    label.setSizePolicy(policy)
    return label


class Options(QComboBox):
    """A list of options that the wheel of the mouse does not change while the page is scrolled."""

    def wheelEvent(self, event):  # noqa: N802 -- Qt's name
        """Leave the wheel to the page."""
        event.ignore()


class Card(QFrame):
    """One parameter: its name, what it is, the field with its value, and what happened to it."""

    typed = Signal(str, str)  # the parameter and the text of the value
    clicked = Signal(str)
    undone = Signal(str)

    def __init__(self, key, about, value):
        """about: the texts of the parameter; value: any value of it, which says what kind of field it needs."""
        super().__init__()
        self.key, self.about, self.look = key, about, None
        self.setObjectName("card")
        self.name = paragraph(f"<b>{safe(about.label)}</b>")
        what = paragraph(about.what)
        shade = self.palette().text().color()
        softer = f"color: rgba({shade.red()}, {shade.green()}, {shade.blue()}, 175)"
        what.setStyleSheet(softer)
        self.boxes = {}
        self.timer = QTimer(self, singleShot=True, interval=TYPING_MS)
        self.timer.timeout.connect(self.tell)
        if about.locked:
            self.field = QLabel()
        elif about.choices and isinstance(value, str):
            self.field = Options()
            self.field.addItems(about.choices)
            self.field.activated.connect(self.tell)
        elif about.choices:
            self.field = QWidget()
            column = QVBoxLayout(self.field)
            column.setContentsMargins(0, 0, 0, 0)
            for choice in about.choices:
                self.boxes[choice] = QCheckBox(choice)
                self.boxes[choice].clicked.connect(self.tell)
                column.addWidget(self.boxes[choice])
        else:
            self.field = QLineEdit()
            self.field.textEdited.connect(lambda _: self.timer.start())
            self.field.editingFinished.connect(self.left)
        self.field.setFixedWidth(170)
        self.field.setAccessibleName(about.label)
        self.said = paragraph()
        self.undo = QPushButton("Desfazer", clicked=lambda: self.undone.emit(key), toolTip="Volta ao valor do arquivo e desfaz também o que mudou junto")
        texts, right, row = QVBoxLayout(), QVBoxLayout(), QHBoxLayout(self)
        texts.setSpacing(4)
        right.setSpacing(4)
        for part in (self.name, what, self.said):
            texts.addWidget(part)
        texts.addStretch(1)
        right.addWidget(self.field)
        if about.locked or about.unit:
            unit = QLabel("🔒 só para consulta" if about.locked else about.unit)
            unit.setStyleSheet(softer)
            right.addWidget(unit)
        right.addWidget(self.undo)
        right.addStretch(1)
        row.setContentsMargins(12, 9, 12, 9)
        row.setSpacing(16)
        row.addLayout(texts, 1)
        row.addLayout(right)
        self.said.hide()
        self.undo.hide()
        for part in (self, *self.findChildren(QWidget)):
            part.installEventFilter(self)

    def eventFilter(self, part, event):  # noqa: N802 -- Qt's name
        """A click anywhere in the card, or reaching its field by the keyboard, chooses it."""
        if event.type() == QEvent.Type.MouseButtonPress and part is not self.undo or event.type() == QEvent.Type.FocusIn and part is not self.undo:
            self.clicked.emit(self.key)
        return super().eventFilter(part, event)

    def text(self):
        """The value in the field, as text."""
        if self.boxes:
            # The order the person knows stays; a new one goes to the end.
            chosen = [c for c, box in self.boxes.items() if box.isChecked()]
            return "; ".join(sorted(chosen, key=lambda c: self.order.index(c) if c in self.order else len(self.order)))
        return self.field.currentText() if isinstance(self.field, QComboBox) else self.field.text()

    def tell(self, *_):
        """Say what is in the field."""
        self.timer.stop()
        self.typed.emit(self.key, self.text())

    def left(self):
        """Enter, or the person went to another field: what was typed counts at once."""
        if self.timer.isActive():
            self.tell()
        self.show_value(self.value)

    def show_value(self, text):
        """Put a value in the field, unless the person is writing there."""
        self.value = text
        if self.boxes:
            self.order = text.split("; ")
            for choice, box in self.boxes.items():
                box.setChecked(choice in self.order)
        elif isinstance(self.field, QComboBox):
            self.field.setCurrentText(text)
        elif self.field.text() != text and not (isinstance(self.field, QLineEdit) and self.field.hasFocus() and self.field.isModified()):
            self.field.setText(text)

    def show_state(self, sign, colour, said, chosen):
        """sign and colour: what happened to it, or nothing; said: the line under it; chosen: whether it is being explained."""
        if (sign, colour, said, chosen) == self.look:
            return
        self.look = (sign, colour, said, chosen)
        self.name.setText(f"<b>{sign} {safe(self.about.label)}</b>" if sign else f"<b>{safe(self.about.label)}</b>")
        self.said.setText(said)
        self.said.setVisible(bool(said))
        self.undo.setVisible(bool(sign))
        border = "palette(highlight)" if chosen else colour or "rgba(128, 128, 128, 80)"
        self.setStyleSheet(f"QFrame#card {{ border: 2px solid {border}; border-radius: 6px;{f' background: {tint(colour)};' if colour else ''} }}")


class ParametersPanel(QWidget):
    """The Parâmetros tab."""

    explained = Signal(str, str)  # a title and a text for the panel under the list of commands
    saved_values = Signal()  # the file was written

    def __init__(self, names=dict, busy=lambda: False):
        """names(): {command: label}, for the texts; busy(): whether a command is running, that may be reading the file."""
        super().__init__()
        self.names, self.busy = names, busy
        self.saved, self.stored, self.edits, self.wrong = {}, {}, {}, {}  # wrong: {key: (text that is no value, what is wrong)}
        self.sections, self.fields = pf.texts()
        self.state = pf.Settled({}, {}, {})
        self.news = ""  # what the last button said
        self.key = None  # the parameter being explained
        self.cards = {}
        self.worker = gui.Worker()
        self.worker.done.connect(self.effect_known)
        self.build()
        self.read()

    # Layout

    def build(self):
        """The parts, from top to bottom."""
        layout = QVBoxLayout(self)
        layout.addWidget(paragraph(ABOUT))
        self.notice = paragraph()
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.notice.linkActivated.connect(self.go)
        self.notice.hide()
        layout.addWidget(self.notice)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        self.filter = QLineEdit(placeholderText="Procurar um parâmetro", clearButtonEnabled=True)
        self.filter.textChanged.connect(self.show_page)
        self.subjects = QListWidget()
        self.subjects.setStyleSheet("QListWidget::item { padding: 5px; }")
        for name, label in ((CHANGED, ""), *((n, s.label) for n, s in self.sections.items())):
            item = QListWidgetItem(label, self.subjects)
            item.setData(gui.ROLE, name)
        self.subjects.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bold = self.subjects.font()
        bold.setBold(True)
        width = max(QFontMetrics(bold).horizontalAdvance(f"{s.label} (10)") for s in self.sections.values()) + 40  # the margins and the scroll bar
        self.subjects.setCurrentRow(1)
        self.subjects.currentItemChanged.connect(self.subject_chosen)
        column.addWidget(self.filter)
        column.addWidget(self.subjects, 1)
        self.page = QWidget()
        self.page_layout = QVBoxLayout(self.page)
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame, horizontalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.page)
        self.split = QSplitter(childrenCollapsible=False)
        self.split.addWidget(left)
        self.split.addWidget(self.scroll)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([width, 600])
        layout.addWidget(self.split, 1)
        row = QHBoxLayout()
        self.save_button = QPushButton("Salvar…", clicked=self.save, toolTip="Mostra a lista do que muda e pede a sua confirmação")
        self.save_button.setStyleSheet(f"QPushButton:enabled {{ background: {gui.GREEN}; color: white; font-weight: bold; }}")
        self.effect_button = QPushButton("Ver o que precisa rodar de novo", clicked=self.ask_effect,
                                         toolTip="Compara os valores da tela com os resultados guardados, sem salvar. Leva cerca de 1 minuto")
        self.undo_all_button = QPushButton("Desfazer tudo", clicked=self.undo_all, toolTip="Volta aos valores que estão no arquivo")
        self.stored_button = QPushButton("Usar os valores do repositório", clicked=self.use_stored,
                                         toolTip="Põe na tela os valores da última versão guardada no repositório. Só grava quando você salvar")
        self.buttons = (self.save_button, self.effect_button, self.undo_all_button, self.stored_button)
        for button in self.buttons:
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)

    def build_cards(self):
        """A heading for each subject and a card for each of its parameters, once."""
        self.headings = {}
        for name, section in self.sections.items():
            self.headings[name] = paragraph(f"<h3>{safe(section.label)}</h3>{safe(section.about)}")
            self.page_layout.addWidget(self.headings[name])
            for key in (k for k, f in self.fields.items() if f.section == name):
                card = self.cards[key] = Card(key, self.fields[key], self.saved[key])
                card.typed.connect(self.typed)
                card.clicked.connect(self.choose)
                card.undone.connect(self.undo)
                self.page_layout.addWidget(card)
        self.nothing = paragraph()
        self.page_layout.addWidget(self.nothing)
        self.page_layout.addStretch(1)

    # Reading

    def shown(self):
        """The tab was opened: the file may have changed since."""
        self.read()
        self.explain()

    def read(self):
        """Read the file again; what was typed and not saved stays."""
        try:
            self.saved, self.stored = pf.read(), pf.committed()
            if set(self.saved) != set(self.fields):
                raise pf.ParameterError(f"parameter_texts.toml e {pf.FILE.name} não têm os mesmos parâmetros: {', '.join(sorted(set(self.saved) ^ set(self.fields)))}")
        except pf.ParameterError as error:
            self.saved, self.edits, self.wrong = {}, {}, {}
            self.split.setEnabled(False)
            self.tell(safe(str(error)), gui.RED)
            for button in self.buttons:
                button.setEnabled(False)
            return
        if not self.cards:
            self.build_cards()
        self.split.setEnabled(True)
        self.settle()

    # Changing

    def typed(self, key, text):
        """A value was typed or chosen."""
        self.news = ""
        try:
            value = pf.parse(text, self.saved[key], self.fields[key])
        except pf.ParameterError as error:
            self.wrong[key] = (text, str(error))
            self.settle()
            return
        self.wrong.pop(key, None)
        self.edits.pop(key, None)
        # Kept only when it says something: back to the value of the file, it is no change any more.
        if not pf.same(value, pf.settle(self.saved, self.edits).values[key]):
            self.edits[key] = value
        self.settle()

    def undo(self, key):
        """Undo a parameter, or what moved it."""
        self.news = ""
        self.wrong.pop(key, None)
        self.edits.pop(self.root_of(key), None)
        self.cards[key].timer.stop()
        self.settle(written=True)

    def root_of(self, key):
        """The change of the person behind something that moved by itself; the parameter itself when nothing moved it."""
        seen = set()
        while key in self.state.moved and key not in seen:
            seen.add(key)
            key = self.state.moved[key][1]
        return key

    def undo_all(self):
        """The values of the file."""
        self.news = ""
        self.edits, self.wrong = {}, {}
        self.settle(written=True)

    def use_stored(self):
        """The values of the last version in the repository, on the screen."""
        self.wrong = {}
        self.edits = {k: self.stored[k] for k in self.saved if k in self.stored and not pf.same(self.stored[k], self.saved[k])}
        self.news = "" if self.edits else "O arquivo já tem os valores do repositório."
        self.settle(written=True)

    def changed(self):
        """The parameters whose value is not the one of the file, in the order of the list."""
        return [k for k in self.fields if k in self.wrong or (k in self.state.values and not pf.same(self.state.values[k], self.saved[k]))]

    # Showing

    def settle(self, written=False):
        """Follow the dependencies and show everything again. written: also over what is being typed."""
        self.state = pf.settle(self.saved, self.edits)
        changed = self.changed()
        for key, card in self.cards.items():
            if written and isinstance(card.field, QLineEdit):
                card.field.setModified(False)
            card.show_value(self.wrong[key][0] if key in self.wrong else pf.shown(self.state.values[key]))
        self.mark(changed)
        for i in range(self.subjects.count()):
            item = self.subjects.item(i)
            name = item.data(gui.ROLE)
            inside = [k for k in changed if name in (CHANGED, self.fields[k].section)]
            label = "Só o que mudou" if name == CHANGED else self.sections[name].label
            item.setText(f"{label} ({len(inside)})" if inside else label)
            font = item.font()
            font.setBold(bool(inside))
            item.setFont(font)
        ready = bool(changed) and not self.wrong and not self.state.problems
        self.save_button.setEnabled(ready)
        self.effect_button.setEnabled(not self.wrong and not self.state.problems and not self.worker_busy())
        self.undo_all_button.setEnabled(bool(changed or self.edits))
        self.stored_button.setEnabled(any(k in self.stored and not pf.same(self.stored[k], self.saved[k]) for k in self.saved))
        self.show_page()
        self.show_notice(changed)
        self.explain()

    def mark(self, changed):
        """Colour every card by what happened to it."""
        for key, card in self.cards.items():
            card.show_state(*self.situation(key, key in changed), key == self.key)

    def situation(self, key, changed):
        """(sign, colour, words) of a parameter."""
        before = f" No arquivo: {pf.shown(self.saved[key])}." if changed else ""
        if key in self.wrong:
            return "✗", gui.RED, f"Valor inválido: {self.wrong[key][1]}.{before}"
        if key in self.state.problems:
            return "✗", gui.RED, f"{self.state.problems[key]}{before}"
        if key in self.state.moved:
            why, cause = self.state.moved[key]
            return "⇄", gui.ORANGE, f"Mudou junto com \"{self.fields[cause].label}\". {why}{before}"
        if changed:
            return "✎", gui.BLUE, f"Você mudou. Ainda não foi salvo.{before}"
        if key in self.stored and not pf.same(self.stored[key], self.saved[key]):
            return "", "", f"Salvo. No repositório ainda está {pf.shown(self.stored[key])}."
        return "", "", ""

    def show_notice(self, changed):
        """Say above the cards what moved by itself, what is wrong, and what the last button found. A click on a name goes to its card."""
        def link(key):
            return f"<a href='{key}' style='color: palette(text)'><b>{safe(self.fields[key].label)}</b></a>"
        lines = [f"✗ {link(k)}: {safe(said)}" for k, said in
                 [*((k, w[1]) for k, w in self.wrong.items()), *((k, p) for k, p in self.state.problems.items() if k not in self.wrong)]]
        for key, (why, cause) in self.state.moved.items():
            lines.append(f"⇄ {link(key)} mudou sozinho de {safe(pf.shown(self.saved[key]))} para <b>{safe(pf.shown(self.state.values[key]))}</b>, "
                         f"porque você mudou {link(self.root_of(cause))}. {safe(why)}")
        if self.news:
            lines.append(safe(self.news))
        elif changed and not lines:
            lines.append(f"✎ {len(changed)} {'campo modificado' if len(changed) == 1 else 'campos modificados'}. Ainda não foi salvo.")
        self.tell("<br>".join(lines), gui.RED if self.wrong or self.state.problems else gui.ORANGE if self.state.moved else gui.BLUE)

    def tell(self, text, colour):
        """Write in the notice; nothing hides it."""
        self.notice.setText(text)
        self.notice.setStyleSheet(f"QLabel {{ background: {tint(colour)}; border-radius: 6px; padding: 8px; }}")
        self.notice.setVisible(bool(text))

    def subject_chosen(self, *_):
        """Another subject: from its beginning, and without the words of the last search."""
        self.filter.clear()
        self.show_page()
        self.scroll.verticalScrollBar().setValue(0)

    def show_page(self, *_):
        """Show the cards that have the words, in any subject; without words, the ones of the chosen subject."""
        words, item = self.filter.text().lower().split(), self.subjects.currentItem()
        subject, changed, headed = item.data(gui.ROLE) if item else CHANGED, set(self.changed()), set()
        for key, card in self.cards.items():
            about = self.fields[key]
            if words:
                text = f"{self.sections[about.section].label} {about.label} {about.what} {key}".lower()
                shown = all(w in text for w in words)
            else:
                shown = key in changed or key in self.state.problems if subject == CHANGED else about.section == subject
            card.setVisible(shown)
            headed |= {about.section} if shown else set()
        for name, heading in getattr(self, "headings", {}).items():
            heading.setVisible(name in headed)
        if self.cards:
            self.nothing.setText("Nenhum parâmetro tem essas palavras." if words else "Nenhum parâmetro foi modificado.")
            self.nothing.setVisible(not headed)

    def go(self, key):
        """Show a card, wherever it is, and explain it."""
        if self.cards[key].isHidden():
            self.filter.clear()
            self.subjects.setCurrentRow(1 + list(self.sections).index(self.fields[key].section))
        self.choose(key)
        QTimer.singleShot(0, lambda: self.scroll.ensureWidgetVisible(self.cards[key], 0, 40))

    # Explaining

    def choose(self, key):
        """Mark a card and explain its parameter under the list of commands."""
        self.key = key
        self.mark(self.changed())
        self.explain()

    def explain(self):
        """Explain what is chosen, under the list of commands."""
        key = self.key
        if not self.isVisible() or key is None or not self.saved:
            return
        flagged = key in self.wrong or key in self.state.problems or key in self.state.moved
        rows = pf.explanation(key, self.state.values[key], self.saved[key], self.stored.get(key), self.situation(key, False)[2] if flagged else "", self.names())
        self.explained.emit(self.fields[key].label, explain.as_paragraphs(rows, gui.BLUE))

    # What it means, and saving

    def worker_busy(self):
        """Whether the comparison with the results is going on."""
        return self.effect_button.text().startswith("Comparando")

    def ask_effect(self):
        """Find which experiments these values would send back to the grid."""
        values = dict(self.state.values)
        self.effect_button.setText("Comparando com os resultados…")
        self.effect_button.setEnabled(False)
        self.asked = values
        self.worker.start(lambda: pf.in_words(pf.effect(values)))

    def effect_known(self, result, error):
        """Show what was found."""
        self.effect_button.setText("Ver o que precisa rodar de novo")
        changed = self.changed()
        if error is not None:
            self.news = str(error)
        elif self.asked != self.state.values:
            self.news = "Os valores mudaram durante a comparação. Clique de novo em \"Ver o que precisa rodar de novo\"."
        else:
            outside = [self.sections[s].label for s in dict.fromkeys(self.fields[k].section for k in changed) if self.sections[s].after != "experiment"]
            self.news = result + (f" Veja também o painel dos campos de: {', '.join(outside)}. Eles têm outro caminho para refazer os resultados." if outside else "")
        self.settle()

    def summary(self):
        """The changes, one per line, for the confirmation."""
        lines = []
        for key in self.changed():
            how = "mudou junto" if key in self.state.moved else "você mudou"
            lines.append(f"• {self.fields[key].label}: {pf.shown(self.saved[key])} → {pf.shown(self.state.values[key])} ({how})")
        return "\n".join(lines)

    def save(self):
        """Ask, and write the file."""
        if self.busy():
            QMessageBox.information(self, "Comando em andamento", "Um comando está rodando e pode estar lendo os parâmetros. Espere ele terminar para salvar.")
            return
        changed = self.changed()
        afters = list(dict.fromkeys(self.sections[self.fields[k].section].after for k in changed))
        text = f"Gravar no arquivo de parâmetros?\n\n{self.summary()}" + (f"\n\n{WARNING}" if set(afters) - {"report", "raspberry", "firing"} else "")
        if QMessageBox.question(self, "Salvar os parâmetros", text) != QMessageBox.StandardButton.Yes:
            return
        try:
            pf.save(self.state.values, self.saved)
        except pf.ParameterError as error:
            self.news = str(error)
            self.read()
            return
        names = self.names()
        self.edits, self.news = {}, f"Salvo. {pf.after_in_words(afters, names)}"
        self.read()
        self.saved_values.emit()

    def may_close(self):
        """Ask before the window closes with changes that were not saved."""
        if not self.saved or not self.changed():
            return True
        return QMessageBox.question(self, "Parâmetros sem salvar", f"Fechar sem salvar estas mudanças?\n\n{self.summary()}") == QMessageBox.StandardButton.Yes
