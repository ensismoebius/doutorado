"""The window's guide tab: the steps from the downloaded repository to the final results, one page each.

On the left, every step by chapter with the sign of where it is. On the right, the chosen step: what it does, why, how
long it takes, what it asks, the button that does it, and, when there are results, where they are and how to read them,
with an example taken from the file. guide.py decides all of it; this file only shows it and passes on the clicks.

The commands run in the window's queue, one at a time: the next one starts when the one before ended well. An experiment
of the grid is moved on by the grid's tab, whose next step appears here too.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSplitter, QStackedWidget, QTextBrowser,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import campaigns
import engine
import explain
import flow_view
import guide
import guide_state
import gui
import settings
import workflow
from catalogue import REPO

ROLE = Qt.ItemDataRole.UserRole
OPENS = {"grid": "Abrir as configurações do grid…", "login": "Informar o acesso…", "raspberry": "Informar o acesso…", "bases": "Já tenho as bases em outra pasta…"}


def safe(text):
    """Text as it is, inside HTML."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;")


def icon(state):
    """The sign of a state, for the list; one for the small and one for the selected row is the same."""
    picture = QPixmap(32, 32)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    flow_view.sign(painter, "absent" if state == "skipped" else state, QRectF(1, 1, 30, 30))
    painter.end()
    return QIcon(picture)


def label(text="", grow=True):
    """A text that wraps and never asks for more width than there is."""
    made = QLabel(text, wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
    if grow:
        made.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return made


class GuidePanel(QWidget):
    """The guide tab."""

    run = Signal(str, list)  # a command and its engine.py arguments, for the window's queue
    settings_wanted = Signal(str)  # a tab of the settings
    show_file = Signal(object)  # a file to look at
    see_output = Signal()
    see_grid = Signal()

    def __init__(self, grid_panel):
        """grid_panel: the grid's tab, which talks to the cluster."""
        super().__init__()
        self.grid, self.looks, self.key, self.known, self.committed = grid_panel, [], "", {}, frozenset()
        self.programs, self.going, self.line, self.again, self.asked = None, "", "", False, False  # going: the command of the guide that is running
        self.worker = gui.Worker()
        self.worker.done.connect(self.read)
        self.grid.moved.connect(self.grid_moved)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_choice())
        self.pages.addWidget(self.build_guide())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages)

    # Layout

    def build_choice(self):
        """The first page: which of the two ways."""
        page, text = QWidget(), guide.read_file()
        column = QVBoxLayout(page)
        column.setContentsMargins(28, 22, 28, 22)
        column.setSpacing(14)
        column.addWidget(label("<span style='font-size: 19px'><b>Do repositório aos resultados da tese</b></span>"))
        column.addWidget(label(safe(text["welcome"])))
        column.addWidget(label("<b>O que você quer fazer?</b> Dá para trocar depois, sem perder o que já foi feito."))
        self.choices = {}
        for key, way in text["ways"].items():
            box = QFrame(frameShape=QFrame.Shape.StyledPanel)
            row = QHBoxLayout(box)
            row.setContentsMargins(16, 12, 16, 12)
            row.addWidget(label(f"<span style='font-size: 15px'><b>{safe(way['title'])}</b></span><br>{safe(way['about'])}<br><br><b>Pergunta que responde:</b> "
                                f"{safe(way['answers'])}<br><b>Tempo:</b> {safe(way['time'])}"), 1)
            self.choices[key] = QPushButton("Começar", clicked=lambda _=False, key=key: self.choose_way(key))
            self.choices[key].setMinimumHeight(36)
            row.addWidget(self.choices[key])
            column.addWidget(box)
        self.choice_problem = label()
        column.addWidget(self.choice_problem)
        column.addStretch(1)
        return page

    def build_guide(self):
        """The list of steps beside the page of one."""
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        self.way = label()
        self.bar = QProgressBar(maximum=1, value=0)
        self.tree = QTreeWidget(columnCount=1, headerHidden=True, uniformRowHeights=True, rootIsDecorated=False)
        self.tree.setIndentation(12)
        self.tree.currentItemChanged.connect(lambda item, _: item and item.data(0, ROLE) and self.open(item.data(0, ROLE)))
        for widget in (self.way, self.bar):
            column.addWidget(widget)
        column.addWidget(self.tree, 1)
        self.change = QPushButton("Trocar de caminho…", flat=True, clicked=lambda: self.pages.setCurrentIndex(0))
        column.addWidget(self.change)
        split = QSplitter(Qt.Orientation.Horizontal, childrenCollapsible=False)
        split.addWidget(left)
        split.addWidget(self.build_page())
        split.setStretchFactor(1, 1)
        split.setSizes([330, 750])
        return split

    def build_page(self):
        """One step: its title, where it is, the explanation, what it asks, and the buttons."""
        page = QWidget()
        column = QVBoxLayout(page)
        self.title = label()
        head = QHBoxLayout()
        self.sign = flow_view.Sign("locked", 26)
        head.addWidget(self.sign)
        head.addWidget(self.title, 1)
        column.addLayout(head)
        self.text = QTextBrowser(openLinks=False, frameShape=QFrame.Shape.NoFrame)
        self.text.anchorClicked.connect(self.clicked)
        column.addWidget(self.text, 1)
        self.form = QWidget()
        self.fields, self.form_rows = {}, QVBoxLayout(self.form)
        self.form_rows.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.form)
        self.note = label()
        column.addWidget(self.note)
        row = QHBoxLayout()
        self.back = QPushButton("◀ Anterior", clicked=lambda: self.step_by(-1))
        self.next = QPushButton("Próximo ▶", clicked=lambda: self.step_by(1))
        self.now = QPushButton("Ir para o passo de agora", clicked=self.go_now)
        self.leave = QPushButton(clicked=self.leave_out)
        self.other = QPushButton(clicked=self.second)
        self.go = QPushButton(clicked=self.act)
        self.go.setMinimumHeight(36)
        for button in (self.back, self.next, self.now):
            row.addWidget(button)
        row.addStretch(1)
        for button in (self.leave, self.other, self.go):
            row.addWidget(button)
        column.addLayout(row)
        return page

    # Reading

    def refresh(self):
        """Look at everything again, outside the window's thread."""
        try:
            state = guide_state.load()
        except guide_state.StateError as problem:
            self.pages.setCurrentIndex(0)
            self.choice_problem.setText(f"<span style='color:{gui.RED}'>{safe(problem)}</span>")
            return
        self.choice_problem.setText("")
        if not state["way"]:
            self.pages.setCurrentIndex(0)
            return
        snap = self.grid.snap

        def work():
            known = snap.known if snap else campaigns.load()
            facts = guide.facts(state["way"], snap, known)
            looks = guide.look(state, facts)
            if snap:
                guide.remember(looks)
            return state, facts, looks, workflow.committed_results(known)
        self.again = not self.worker.start(work)  # something changed while it was reading: once more when it ends

    def read(self, result, error):
        """Show what was found, keeping the page that is open."""
        if self.again:
            self.refresh()
            return
        if error is not None:
            self.pages.setCurrentIndex(1)
            self.note.setText(f"<span style='color:{gui.RED}'>{safe(error)}</span>")
            return
        state, facts, self.looks, self.committed = result
        self.known, self.programs = facts["known"], facts["programs"]
        if self.key not in {k.step.key for k in self.looks}:
            page = state["page"]
            self.key = page if page in {k.step.key for k in self.looks} else guide.current(self.looks).step.key
        self.way.setText(f"<b>{safe(guide.read_file()['ways'][state['way']]['title'])}</b>")
        done, total = guide.share(self.looks)
        self.bar.setMaximum(total)
        self.bar.setValue(done)
        self.bar.setFormat(f"{done} de {total} passos prontos")
        self.pages.setCurrentIndex(1)
        self.draw_list()
        self.draw_page()

    def draw_list(self):
        """The steps by chapter."""
        self.tree.blockSignals(True)
        self.tree.clear()
        branch = None
        for one in self.looks:
            if branch is None or branch.text(0) != one.step.chapter:
                branch = QTreeWidgetItem(self.tree, [one.step.chapter])
                font = branch.font(0)
                font.setBold(True)
                branch.setFont(0, font)
                branch.setFlags(Qt.ItemFlag.ItemIsEnabled)
            row = QTreeWidgetItem(branch, [one.step.title + (" (opcional)" if one.step.optional else "")])
            row.setData(0, ROLE, one.step.key)
            row.setIcon(0, icon(one.state))
            row.setToolTip(0, f"{one.step.title}: {guide.WORDS[one.state]}{f', {one.fact}' if one.fact else ''}")
            if one.step.key == self.key:
                self.tree.setCurrentItem(row)
        self.tree.expandAll()
        self.tree.scrollToItem(self.tree.currentItem())
        self.tree.blockSignals(False)

    # The page

    def one(self):
        """The Look of the open step."""
        return next(k for k in self.looks if k.step.key == self.key)

    def open(self, key):
        """Open the page of a step, and remember it."""
        self.key, self.asked = key, False
        guide_state.change(page=key)
        self.draw_list()
        self.draw_page()

    def go_now(self):
        """Open the step to do now."""
        self.open(guide.current(self.looks).step.key)

    def step_by(self, by):
        """The step before or after, in the order of the list."""
        keys = [k.step.key for k in self.looks]
        self.open(keys[max(0, min(len(keys) - 1, keys.index(self.key) + by))])

    def draw_page(self):
        """Everything about the open step."""
        one, step = self.one(), self.one().step
        self.sign.show_state("absent" if one.state == "skipped" else one.state)
        self.title.setText(f"<span style='font-size: 17px'><b>{safe(step.title)}</b></span><br><span style='color:{gui.GREY}'>{safe(step.chapter)}: "
                           f"{guide.WORDS[one.state]}{safe(f', {one.fact}') if one.fact else ''}</span>")
        place = self.text.verticalScrollBar().value() if self.text.property("step") == step.key else 0
        self.text.setHtml(self.html(one))
        self.text.setProperty("step", step.key)
        self.text.verticalScrollBar().setValue(place)
        self.draw_form(step, one.state)
        self.draw_actions()
        if step.campaign and one.state not in guide.OVER and self.isVisible() and not self.asked and not self.grid.snap and not self.grid.shut_out \
                and not settings.login_problem():
            self.asked = True
            self.grid.update_status()

    def html(self, one):
        """The explanation, the programs of the first step, and the results with how to read them."""
        step = one.step
        parts = [explain.as_paragraphs(guide.about(step, self.known), gui.BLUE)]
        parts += [f"<p>🔗 <a href='{safe(address)}'>{safe(text)}</a></p>" for text, address in step.links]
        if step.key == "programs":
            rows = "".join(f"<tr><td style='color:{gui.GREEN if i['ok'] else gui.RED if i['essential'] else gui.GREY}'>{'✓' if i['ok'] else '✗' if i['essential'] else '–'}&nbsp;</td>"
                           f"<td><b>{safe(i['label'])}</b>&nbsp;&nbsp;</td><td>{safe(i['why'])}{'' if i['ok'] else f'<br><i>{safe(i['fix'])}</i>'}</td></tr>"
                           for i in self.programs["items"])
            parts.append(f"<table cellpadding='2'>{rows}</table>")
        if step.commands and one.state not in guide.OVER:
            left = {name for name, _ in one.left}
            rows = "".join(f"<li>{'✓ ' if name not in left else ''}{safe(engine.find(name).label)}</li>" for name, _ in step.commands)
            parts.append(f"<p style='margin-bottom: 0'><b style='color:{gui.BLUE}'>O que o botão roda, nesta ordem.</b></p><ol style='margin-top: 2px'>{rows}</ol>")
        if one.state in ("done", "before") or step.key == "read":
            parts.append(self.results(step))
        return "".join(parts)

    def results(self, step):
        """Where the results are and how to read them."""
        parts = []
        for r in guide.readings(step, {k.step.key: k.step for k in self.looks}):
            shown = r.path.relative_to(REPO) if r.path and REPO in r.path.parents else r.path or r.file
            links = (f"<a href='show:{safe(r.path)}'>ver aqui</a> · <a href='open:{safe(r.path)}'>abrir</a> · <a href='open:{safe(r.path.parent)}'>abrir a pasta</a>"
                     if r.path else "ainda não existe")
            columns = "".join(f"<tr><td style='white-space: nowrap'><code>{safe(name)}</code>&nbsp;&nbsp;</td><td>{safe(meaning)}.</td></tr>" for name, meaning in r.columns)
            parts.append(
                f"<p style='margin-top: 14px; margin-bottom: 2px'><b style='font-size: 14px'>{safe(r.title)}</b><br><span style='color:{gui.GREY}'>{safe(shown)}</span> &nbsp; {links}</p>"
                f"<p style='margin: 2px 0'>{safe(r.what)}</p>" + (f"<table cellpadding='2'>{columns}</table>" if columns else "")
                + (f"<p style='margin: 2px 0'><b style='color:{gui.GREEN}'>Exemplo:</b> {safe(r.example)}</p>" if r.example else "")
                + (f"<p style='margin: 2px 0'><b style='color:{gui.ORANGE}'>Cuidado:</b> {safe(r.care)}</p>" if r.care else ""))
        return (f"<hr><p><b style='color:{gui.BLUE}; font-size: 15px'>Onde estão os resultados e como lê-los</b></p>" + "".join(parts)) if parts else ""

    def clicked(self, url):
        """A link of the page: a file to look at here, one for its own program, or a page of the internet."""
        kind, _, path = url.toString(QUrl.ComponentFormattingOption.FullyDecoded).partition(":")
        if kind == "show":
            self.show_file.emit(Path(path))
        elif kind == "open":
            gui.open_outside(self, Path(path))
        else:
            gui.open_outside(self, url.toString())

    def draw_form(self, step, state):
        """The questions of the step, with what was answered."""
        if self.form.property("step") == step.key and self.fields:
            self.form.setVisible(state not in guide.OVER)
            return
        while self.form_rows.count():
            old = self.form_rows.takeAt(0).widget()
            old.setParent(None)
            old.deleteLater()
        self.fields, answers = {}, guide_state.load()["answers"]
        for ask in step.ask:
            self.form_rows.addWidget(label(f"<b>{safe(ask['label'])}.</b> {safe(ask['help'])}"))
            line, row = QWidget(), QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            field = QLineEdit(answers.get(ask["name"], ""))
            field.textChanged.connect(lambda text, name=ask["name"]: guide_state.change(answers={name: text.strip()}))
            row.addWidget(field, 1)
            row.addWidget(QPushButton("Procurar…", clicked=lambda _=False, field=field: self.browse(field)))
            line.setLayout(row)
            self.form_rows.addWidget(line)
            self.fields[ask["name"]] = field
        self.form.setProperty("step", step.key)
        self.form.setVisible(bool(step.ask) and state not in guide.OVER)

    def browse(self, field):
        """Choose a folder."""
        folder = QFileDialog.getExistingDirectory(self, "Escolher a pasta", field.text() or str(Path.home()))
        if folder:
            field.setText(folder)

    def draw_actions(self):
        """The buttons, and the line that says what is happening."""
        one, step = self.one(), self.one().step
        over, locked = one.state in guide.OVER, one.state == "locked"
        go, other, note, colour = "", "", one.note, gui.ORANGE if one.state in ("failed", "locked") else gui.GREY
        if step.campaign:
            there = self.grid_step(step.campaign)
            go = there.button if there and there.action and not over else "" if self.grid.snap or over else "Perguntar ao grid"
            other = "Ver na aba do grid"
            if self.grid.worker.busy or self.grid.shut_out:
                note = self.grid.state.text()  # already HTML, written by the grid's tab
        elif step.commands:
            go = "Continuar" if len(one.left) < len(step.commands) and one.left else "Rodar"
            go = "" if over and not one.left else go
        elif step.confirm and not over:
            go = step.confirm
        elif step.settings and not over:
            go = OPENS[step.settings]
        if step.settings and go != OPENS[step.settings] and not (over and step.settings == "bases"):
            other = OPENS[step.settings]
        if self.going:
            note, colour, go = f"Rodando: {engine.find(self.going).label}. {safe(self.line[-160:])}", gui.BLUE, ""
            other = "Ver a execução"
        self.go.setVisible(bool(go))
        self.go.setText(go)
        self.go.setEnabled(not locked and not self.grid.worker.busy)
        turn = one.state in guide.OPEN and not locked
        self.go.setStyleSheet(f"QPushButton:enabled {{ background: {gui.GREEN}; color: white; font-weight: bold; padding: 4px 16px; border-radius: 4px; }}" if turn else "")
        self.other.setVisible(bool(other))
        self.other.setText(other)
        self.note.setVisible(bool(note))
        self.note.setText(f"<span style='color:{colour}'>{note if step.campaign and note == self.grid.state.text() or self.going else safe(note)}</span>")
        undo = one.state in ("skipped", "before") and step.key in {**guide_state.load()["skipped"], **guide_state.load()["kept"]}
        keep = guide.may_keep(step, self.committed)
        self.leave.setVisible(not self.going and (undo or not over and one.state not in ("running", "waiting") and (keep or step.optional)))
        self.leave.setText("Desfazer a escolha" if undo else "Usar o resultado do autor" if keep else "Pular este passo")
        self.leave.setToolTip("" if undo else "O resultado que veio no repositório entra no lugar deste passo. Dá para desfazer." if keep else "Dá para voltar a ele depois.")
        keys = [k.step.key for k in self.looks]
        self.back.setEnabled(self.key != keys[0])
        self.next.setEnabled(self.key != keys[-1])
        self.now.setVisible(guide.current(self.looks).step.key != self.key)

    def grid_step(self, campaign):
        """The next step of an experiment in the grid's tab, without the tables, which are a step of the guide."""
        if not self.grid.snap:
            return None
        return workflow.next_step([s for s in workflow.steps(campaign, self.grid.snap) if s.key != "tables"])

    # Acting

    def choose_way(self, key):
        """One of the two ways was chosen."""
        guide_state.change(way=key)
        self.key = ""
        self.refresh()
        if self.grid.snap:  # what counts as done changes with the way
            self.grid.update_status()

    def act(self):
        """The main button."""
        one, step = self.one(), self.one().step
        if step.campaign:
            there = self.grid_step(step.campaign)
            if there is None:
                self.grid.update_status()
            elif there.action.startswith("go:"):
                self.open(f"exp:{there.action.partition(':')[2]}")
            elif self.grid.shut_out:
                self.settings_wanted.emit("login")
            else:
                self.grid.choose(step.campaign.key)
                self.grid.choose_step(there.key)
                self.grid.act()
        elif step.commands:
            self.start(one)
        elif step.confirm:
            guide.say_done(step.key, self.looks)
            self.refresh()
        else:
            self.settings_wanted.emit(step.settings)

    def second(self):
        """The button beside it."""
        step = self.one().step
        if self.going:
            self.see_output.emit()
        elif step.campaign:
            if self.grid.snap:
                self.grid.choose(step.campaign.key)
            self.see_grid.emit()
        else:
            self.settings_wanted.emit(step.settings)

    def start(self, one):
        """Run the first command that is left; the others follow when it ends well."""
        answers = guide_state.load()["answers"]
        for ask in one.step.ask:
            problem = guide.wrong_answer(ask, answers.get(ask["name"], ""))
            if problem:
                self.note.setText(f"<span style='color:{gui.RED}'>{safe(problem)}</span>")
                self.note.show()
                return
        long = [engine.find(name) for name, _ in one.left]
        warnings = [f"{t.label}: {t.confirm}" for t in long if t.confirm]
        if warnings and QMessageBox.question(self, one.step.title, "\n\n".join(warnings) + "\n\nComeçar?") != QMessageBox.StandardButton.Yes:
            return
        self.run_first(one)

    def run_first(self, one):
        """Hand the first command that is left to the window."""
        name, box = one.left[0]
        guide_state.change(running={"step": one.step.key, "command": name, "at": guide_state.now()})
        self.going, self.line = name, ""
        self.draw_actions()
        self.run.emit(name, [] if box is None else ["--set", f"args={guide.box_of(box, guide_state.load()['answers'])}"])

    def take_line(self, line):
        """The last line the running command wrote."""
        if self.going and line.strip():
            self.line = line.strip()
            self.draw_actions()

    def command_ended(self, name, code):
        """A command of the window ended: go on with the step, or show what happened."""
        if name != self.going:
            self.refresh()
            return
        running, self.going = guide_state.load()["running"], ""
        guide_state.change(running=None)
        if code or not running:
            self.refresh()
            return
        state = guide_state.load()
        known = self.known
        one = next((k for k in guide.look(state, {**guide.facts(state["way"], self.grid.snap, known), "programs": self.programs}) if k.step.key == running["step"]), None)
        if one is not None and one.left and one.state != "locked" and one.left[0][0] != name:
            self.run_first(one)
        else:
            self.refresh()

    def leave_out(self):
        """Skip the step, use the author's result, or undo that."""
        if self.one().state in ("skipped", "before"):
            guide.undo(self.key)
        else:
            guide.leave_out(self.key, self.looks, self.committed)
        self.refresh()
        if self.one().step.campaign and self.grid.snap:
            self.grid.update_status()

    def grid_moved(self):
        """The grid's tab learned something, or started or ended a request."""
        if not self.looks or self.pages.currentIndex() == 0:
            return
        if self.grid.worker.busy or self.grid.shut_out:
            self.draw_actions()
        else:
            self.refresh()
