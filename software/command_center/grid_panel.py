"""The window's grid tab: what to run on GridUnesp, in which order, where it is, and what to do next.

From top to bottom:

    how full the grid is, and whether the program that sends the tasks is running there
    the map: the experiments of one track, from left to right in the order they have to be done
    the chosen experiment: its steps, and a box with the next one and the button that does it
    its tasks: how many are in each state, the list, and the output of one of them

In a low window the boxes of the map and of the steps get lower and the legend becomes a button; in one
lower still, the tab scrolls.

workflow.py decides the steps and the texts, flow_view.py draws them, grid.py talks to the cluster.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStyledItemDelegate, QTabBar, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget)

import campaigns
import explain
import flow_view
import forecast
import grid
import gui
import settings
import workflow

ROLE = Qt.ItemDataRole.UserRole
LIMIT = re.compile(r"(\d+-)?\d{1,2}:\d\d:\d\d")
REASONS = {"Priority": "há outros trabalhos na frente", "Resources": "é uma das próximas da fila", "None": "",
           "JobHeldUser": "você pausou esta tarefa", "BeginTime": "tem hora marcada para começar"}
URGENT = ("failed", "ready", "running", "waiting")


def limit_in_words(limit):
    """A partition's limit, "7-00:00:00", as "até 7 dias"."""
    days = int(limit.partition("-")[0]) if "-" in limit else 0
    return f"até {days} dia{'s' if days > 1 else ''}" if days else f"até {limit}"


class Bar(QStyledItemDelegate):
    """A cell with a progress bar behind its text: the item's ROLE holds the share done, 0 to 1 (None: only the text)."""

    def paint(self, painter, option, index):
        """The bar first, the text over it."""
        share = index.data(ROLE)
        if share is not None:
            box = option.rect.adjusted(1, 2, -1, -2)
            for width, strength in ((box.width(), 40), (round(box.width() * share), 130)):
                colour = QColor(gui.BLUE)
                colour.setAlpha(strength)
                painter.fillRect(box.x(), box.y(), width, box.height(), colour)
        super().paint(painter, option, index)


class SendDialog(QDialog):
    """What will be sent, with a chance to change the queue and the time limit."""

    def __init__(self, parent, campaign, count, what, partitions):
        """Say what will happen and offer the two values; partitions: {name: limit}, from the cluster."""
        super().__init__(parent)
        self.setWindowTitle(campaign.label)
        layout = QFormLayout(self)
        layout.addRow(QLabel(f"<b>{what}: {workflow.many(count, 'tarefa', 'tarefas')}</b><br>{campaign.note}<br><br>Quem envia as tarefas é um programa que roda no servidor "
                             "do grid. Ele continua tentando até haver vaga, mesmo com este computador desligado.", wordWrap=True))
        self.partition = QComboBox()
        self.partition.addItem("a fila que o experimento já usa", "")
        for name, limit in partitions.items():
            if name != "gpu":  # the programs do not use one
                self.partition.addItem(f"{name} ({limit_in_words(limit)})", name)
        self.time = QLineEdit(placeholderText="por exemplo 2-00:00:00")
        self.time.textChanged.connect(self.check)
        layout.addRow("Fila", self.partition)
        layout.addRow("Tempo limite", self.time)
        layout.addRow("", QLabel("Se você deixar o campo vazio, vale o tempo limite do próprio experimento. Para 2 dias, escreva 2-00:00:00. Para 12 horas, escreva 12:00:00.", wordWrap=True))
        buttons = QDialogButtonBox()
        self.go = buttons.addButton("Enviar", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Voltar", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def check(self, text):
        """Only a time the grid understands can be sent."""
        self.go.setEnabled(not text.strip() or bool(LIMIT.fullmatch(text.strip())))

    def extra(self):
        """The sbatch arguments chosen here."""
        chosen, limit = self.partition.currentData(), self.time.text().strip()
        return ([f"--partition={chosen}"] if chosen else []) + ([f"--time={limit}"] if limit else [])


class NextStep(QFrame):
    """The box that says what the chosen step is and what to do, with the one button that does it."""

    def __init__(self):
        """Start empty."""
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        row = QHBoxLayout(self)
        self.sign = flow_view.Sign("locked", 30)
        self.text = QLabel(wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.button = QPushButton()
        self.button.setMinimumHeight(36)
        row.addWidget(self.sign)
        row.addWidget(self.text, 1)
        row.addWidget(self.button)

    def show_step(self, step, title, warning, free):
        """title: what the box is headed with; warning: what another experiment has to say; free: whether the button may be pressed."""
        self.sign.show_state(step.state)
        text = f"<b>{title}.</b> {step.help.replace('<', '&lt;')}"
        self.text.setText(text + (f"<br><span style='color:{gui.ORANGE}'>{warning}</span>" if warning else ""))
        self.button.setVisible(bool(step.action))
        self.button.setText(step.button)
        self.button.setEnabled(free)
        turn = step.state in ("ready", "failed")
        self.button.setStyleSheet(f"QPushButton:enabled {{ background: {gui.GREEN}; color: white; font-weight: bold; padding: 4px 14px; "
                                  "border-radius: 4px; }" if turn else "")


class Content(QWidget):
    """What the tab scrolls. The scroll area would give it the height it prefers; it needs only its least (GridPanel.fit)."""

    def heightForWidth(self, _width):
        """The least height that holds everything."""
        return self.minimumHeight()


class GridPanel(QWidget):
    """The grid tab."""

    wanted = Signal(list)  # commands (group:target) for the main window to run
    access = Signal()  # the login has to be looked at in the settings
    moved = Signal()  # it learned something of the grid, or began or ended a request (the guide shows it too)
    explained = Signal(str, str)  # a title and a text, for the window to show under the commands ("" closes it)

    def __init__(self):
        """Build the tab; nothing connects until it is shown."""
        super().__init__()
        self.campaigns, self.answer, self.snap, self.before = {}, None, None, {}
        self.key, self.step, self.kind = None, None, ""  # the chosen experiment, step (None: the next one) and kind of task
        self.fetching, self.shut_out = None, False  # shut_out: the login was missing or refused
        self.cluster = None  # the grid of the settings
        self.worker, self.after = gui.Worker(), None
        self.message, self.settled, self.since = "", "", 0.0  # what is being asked, what the top said before, and since when
        self.reading, self.next_reading = None, None  # (experiment, task) whose output is being read, or waits for the request before
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self.count_seconds)
        self.worker.done.connect(self.finished)
        self.worker.line.connect(self.say)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.content = Content()
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.scroll.setWidget(self.content)
        around = QVBoxLayout(self)
        around.setContentsMargins(0, 0, 0, 0)
        around.addWidget(self.scroll)
        layout = QVBoxLayout(self.content)
        layout.addLayout(self.build_top())
        self.forgotten = QLabel(wordWrap=True, visible=False)  # a phase on disk that the job scripts do not know
        self.forgotten.setStyleSheet(f"color: {gui.ORANGE}")
        self.forgotten.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.forgotten)
        layout.addLayout(self.build_map())
        layout.addWidget(self.build_experiment())
        layout.addWidget(self.build_tasks(), 1)
        layout.addLayout(self.build_actions())
        self.built = True
        self.refresh()

    # Layout

    def build_top(self):
        """How full the grid is, and the update."""
        top = QHBoxLayout()
        self.room = QProgressBar(maximum=1, value=0, format="o grid ainda não foi consultado")
        self.room.setFixedWidth(260)
        self.room.setToolTip("Mostra quantos trabalhos o grid tem agora, somando os de todas as pessoas, e quantos ele aceita no máximo.\n"
                             "Quando o grid está cheio, ele recusa trabalhos novos. O programa de envio continua tentando até as suas tarefas entrarem.")
        self.state = QLabel("Abra esta aba para consultar o grid.", wordWrap=True)
        self.state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.others = QPushButton(flat=True, visible=False, clicked=self.show_others,
                                  toolTip="Mostra os seus trabalhos que não foram enviados por esta janela")
        self.automatic = QCheckBox(checked=True)
        self.settings_changed()
        self.automatic.toggled.connect(lambda on: self.timer.start() if on and self.answer else self.timer.stop())
        self.update_button = QPushButton("Atualizar", clicked=self.update_status)
        self.moving = QProgressBar(maximum=0, textVisible=False, visible=False)  # moves while the grid is being asked
        self.moving.setFixedSize(90, 14)
        top.addWidget(self.room)
        top.addWidget(self.moving)
        top.addWidget(self.state, 1)
        for widget in (self.others, self.automatic, self.update_button):
            top.addWidget(widget)
        return top

    def build_map(self):
        """The tracks, the map of one, and what the signs mean."""
        column = QVBoxLayout()
        self.tracks = QTabBar(expanding=False, drawBase=False)
        self.tracks.currentChanged.connect(self.track_changed)
        row = QHBoxLayout()
        row.addWidget(self.tracks, 1)
        self.signs = QPushButton("O que significam os sinais?", flat=True, visible=False, clicked=self.explain_signs)
        row.addWidget(self.signs)
        column.addLayout(row)
        self.map = flow_view.MapView()
        self.map.chosen.connect(self.open_experiment)
        column.addWidget(self.map)
        self.legend = QWidget()
        legend = QHBoxLayout(self.legend)
        legend.setContentsMargins(0, 0, 0, 0)
        legend.setSpacing(4)
        for state in ("ready", "running", "waiting", "failed", "locked", "done", "before"):
            legend.addWidget(flow_view.Sign(state, 14))
            legend.addWidget(QLabel(workflow.WORDS[state]))
            legend.addSpacing(8)
        legend.addWidget(QLabel("━▶ precisa terminar antes"))
        legend.addSpacing(8)
        legend.addWidget(QLabel("╌▶ o resultado mostra se o experimento seguinte precisa rodar de novo"))
        legend.addStretch(1)
        for i in range(legend.count()):
            if isinstance(legend.itemAt(i).widget(), QLabel):
                legend.itemAt(i).widget().setStyleSheet(f"color: {gui.GREY}; font-size: 11px")
        column.addWidget(self.legend)
        return column

    def build_experiment(self):
        """The chosen experiment: its name, its steps, and the next one."""
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 4, 0, 0)
        self.title = QLabel(textFormat=Qt.TextFormat.RichText)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.strip = flow_view.StepStrip()
        self.strip.chosen.connect(self.open_step)
        self.next = NextStep()
        self.next.button.clicked.connect(self.act)
        self.bar = flow_view.TaskBar()
        self.bar.filtered.connect(self.filter_tasks)
        self.line = QBoxLayout(QBoxLayout.Direction.LeftToRight)  # beside each other in a wide window (fit)
        self.line.addWidget(self.next, 1)
        self.line.addWidget(self.bar, 1)
        for widget in (self.title, self.strip):
            column.addWidget(widget)
        column.addLayout(self.line)
        return box

    def build_tasks(self):
        """The list of tasks, and the output of one."""
        self.tree = QTreeWidget(columnCount=6, uniformRowHeights=True, rootIsDecorated=False,
                                selectionMode=QTreeWidget.SelectionMode.ExtendedSelection)
        self.tree.setHeaderLabels(["Tarefa", "Situação", "Tempo", "Andamento", "Trabalho", "Observação"])
        self.tree.setItemDelegateForColumn(3, Bar(self.tree))
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for column, width in enumerate((225, 115, 70, 200, 70)):
            self.tree.setColumnWidth(column, width)
        self.tree.itemSelectionChanged.connect(self.selection_changed)
        self.tree.itemDoubleClicked.connect(lambda *_: self.show_output())
        self.output = QPlainTextEdit(readOnly=True, placeholderText="Dê dois cliques em uma tarefa para ler aqui o que ela escreveu.")
        self.output.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        split = QSplitter(Qt.Orientation.Horizontal, childrenCollapsible=False)
        split.addWidget(self.tree)
        self.output_title = QLabel("Saída da tarefa")
        self.output_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.output_moving = QProgressBar(maximum=0, textVisible=False, visible=False)
        self.output_moving.setFixedHeight(6)
        right = QWidget()
        lines = QVBoxLayout(right)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(2)
        for widget in (self.output_title, self.output_moving, self.output):
            lines.addWidget(widget)
        split.addWidget(right)
        split.setMinimumHeight(90)  # the heading and three tasks
        split.setSizes([720, 280])  # the last column says why a task waits
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(split, 1)
        return box

    def build_actions(self):
        """What can be done besides the next step: with the selected tasks, and with the whole experiment."""
        self.buttons = {
            "output": QPushButton("Ver a saída", clicked=self.show_output, toolTip="Mostra o que a tarefa selecionada escreveu até agora"),
            "some": QPushButton("Enviar selecionadas…", clicked=lambda: self.send("some"), toolTip="Envia só as tarefas selecionadas na lista"),
            "retry": QPushButton("Reenviar falhas…", clicked=self.retry,
                                 toolTip="Envia de novo as tarefas que falharam. Se você selecionar algumas na lista, envia só essas."),
            "forget": QPushButton("Esquecer…", clicked=self.forget,
                                  toolTip="Tira da lista as tarefas selecionadas que falharam ou foram canceladas e que você não vai refazer.\n"
                                          "Use, por exemplo, quando elas foram trocadas por tarefas menores. O registro delas continua no grid."),
            "pause": QPushButton("Pausar o envio", clicked=self.pause,
                                 toolTip="Pausa o envio das tarefas que ainda não entraram no grid. As que já entraram continuam."),
            "first": QPushButton("Enviar este primeiro…", clicked=self.first,
                                 toolTip="Quando há vários experimentos esperando, o programa de envio cuida de um por vez.\n"
                                         "Este botão passa o experimento escolhido para o primeiro lugar. Antes de mudar, você vê como a ordem vai ficar."),
            "cancel": QPushButton("Cancelar…", clicked=self.cancel,
                                  toolTip="Cancela as tarefas selecionadas. Se nenhuma estiver selecionada, cancela todas as que ainda não terminaram."),
            "reset": QPushButton("Começar de novo…", clicked=self.reset,
                                 toolTip="Limpa a lista de tarefas enviadas, para você enviar o experimento inteiro outra vez. Nenhum resultado é apagado."),
        }
        row = QHBoxLayout()
        row.addWidget(QLabel("Tarefas:"))
        for key, button in self.buttons.items():
            if key == "pause":
                row.addSpacing(16)
                row.addWidget(QLabel("Experimento inteiro:"))
            row.addWidget(button)
        row.addStretch(1)
        return row

    # Talking to the cluster

    def settings_changed(self):
        """Take the interval of the settings, and try again when the login was the problem."""
        minutes = int(settings.load()["update_minutes"])
        self.timer.setInterval(minutes * 60_000)
        self.automatic.setText(f"atualizar a cada {minutes} min")
        chosen = settings.load()["cluster"]
        changed, self.cluster = self.cluster not in (None, chosen), chosen
        if changed:  # what the screen shows is another grid's
            self.answer, self.snap, self.before = None, None, {}
            self.timer.stop()
            self.room.setFormat("o grid ainda não foi consultado")
            self.room.setValue(0)
            self.state.setText("Abra esta aba para consultar o grid.")
            self.others.hide()
            self.refresh()
        if self.shut_out or changed and self.isVisible():
            self.update_status()

    def shown(self):
        """The tab was opened: connect the first time."""
        if self.answer is None and not self.worker.busy:
            self.update_status()

    def ask(self, message, work=lambda: None, after=None, changes=True):
        """Run a request outside the window's thread, one at a time; one that changes something is followed by a new look at the grid."""
        def both():
            asked = settings.load()["cluster"]
            result = work()
            if not changes:
                return result, None, asked
            known = campaigns.load()
            return result, workflow.snapshot(known, grid.status(known)), asked
        if self.worker.start(both):
            self.after, self.message, self.settled, self.since = after, message, self.state.text(), time.monotonic()
            self.state.setText(message)
            self.moving.show()
            self.clock.start()
            self.refresh()

    def count_seconds(self):
        """While waiting: how long it has been."""
        waited = f"{time.monotonic() - self.since:.0f} s"
        self.state.setText(f"{self.message} {waited}")
        if self.reading:
            self.output_title.setText(f"Buscando a saída de {self.reading[1]}… {waited}")

    def update_status(self):
        """Ask the cluster where everything is."""
        self.ask("Consultando o grid…")

    def finished(self, result, error):
        """Show the answer, or the problem, and go on with the reading that waited."""
        self.clock.stop()
        self.moving.hide()
        self.output_moving.hide()
        reading, self.reading = self.reading, None
        if error is not None and reading:
            self.output_title.setText(f"Não consegui ler a saída de {reading[1]}")
            self.output.setPlainText(str(error))
        self.take(result, error)
        waiting, self.next_reading = self.next_reading, None
        if waiting and self.snap and not self.worker.busy:
            if error is None:
                self.read_output(*waiting)
            else:
                self.output_moving.hide()
                self.output_title.setText(f"Não consegui ler a saída de {waiting[1]}: o grid não respondeu. Dê dois cliques na tarefa para tentar de novo.")

    def take(self, result, error):
        """Show the answer, or the problem."""
        fetching, self.fetching = self.fetching, None
        self.shut_out = isinstance(error, grid.LoginError)
        if error is not None:
            since = f" A tela ainda mostra a situação das {time.strftime('%H:%M', time.localtime(self.answer['now']))}." if self.answer else ""
            self.state.setText(f"<span style='color:{gui.RED}'>{str(error).replace('<', '&lt;') or type(error).__name__}.{since}</span>")
            self.refresh()
            if self.shut_out:
                self.timer.stop()  # a refused password must not be tried again by itself
                self.next.setVisible(True)
                self.next.show_step(workflow.Step("access", "Acesso", "failed", "", str(error), "access", "Abrir as Configurações…"),
                                    "O que fazer agora: corrigir o acesso ao grid", "", True)
            if isinstance(error, grid.MixedResults) and fetching:
                self.offer_to_set_aside(error, fetching)
            return
        value, snap, asked = result
        if asked != self.cluster:  # the grid was changed in the settings while the other one answered
            self.update_status()
            return
        if snap is None:
            self.state.setText(self.settled)
            self.refresh()
        else:
            self.show_snapshot(snap)
        if self.after:
            self.after(value)
        if self.automatic.isChecked():
            self.timer.start()

    def say(self, text):
        """Add a line to the output pane."""
        self.output.appendPlainText(text)

    # Showing the state

    def show_snapshot(self, snap):
        """Show new facts, keeping what was chosen."""
        self.snap, self.answer, self.campaigns = snap, snap.answer, snap.known
        for key, campaign in self.campaigns.items():
            self.announce(key, campaign, workflow.tasks_of(campaign, snap))
        if self.key not in self.campaigns:
            self.key, self.step = self.most_urgent(self.campaigns), None
        self.draw_tracks()
        self.state.setText(f"{self.sender_text()} Consultado às {time.strftime('%H:%M')}.")
        used, limit = self.answer["in_system"], self.answer["limit"]
        self.room.setMaximum(limit)
        self.room.setValue(min(used, limit))
        self.room.setFormat(f"grid: {used} de {limit} trabalhos")
        problems = campaigns.forgotten(self.campaigns)
        self.forgotten.setText("\n".join(problems))
        self.forgotten.setVisible(bool(problems))
        self.others.setVisible(bool(self.answer["others"]))
        self.others.setText(f"Outros trabalhos ({len(self.answer['others'])})")
        self.refresh()

    def sender_text(self):
        """What the program that asks the grid for room is doing, over every experiment."""
        every = self.answer["campaigns"].values()
        refused = sum(workflow.count(c["tasks"], "WAITING") for c in every if c["error"])
        held = sum(workflow.count(c["tasks"], "WAITING") for c in every if c["paused"] and not c["error"])
        waiting = sum(workflow.count(c["tasks"], "WAITING") for c in every if not c["paused"] and not c["error"])
        red = f"<span style='color:{gui.RED}'><b>%s</b> %s Veja a etapa Enviar.</span>"
        said = []
        if refused:
            said.append(red % ("O grid recusou uma tarefa.", f"{workflow.many(refused, 'tarefa está parada', 'tarefas estão paradas')} por causa disso."))
        if waiting and not self.answer["loop"]:
            said.append(red % ("O programa de envio parou no grid.", f"{workflow.many(waiting, 'tarefa está esperando', 'tarefas estão esperando')} para entrar no grid."))
        elif waiting:
            said.append(f"O programa de envio está funcionando, e {workflow.many(waiting, 'tarefa está esperando', 'tarefas estão esperando')} vaga no grid.")
        if held:
            said.append(f"Você pausou o envio de {workflow.many(held, 'tarefa', 'tarefas')}.")
        said = said or ["Nenhuma tarefa está esperando: todas as que você enviou já entraram no grid."]
        if any(c["watched"] for c in every):
            said.append("Se uma tarefa parar por falta de tempo, o próprio grid envia essa tarefa de novo.")
        return " ".join(said)

    def most_urgent(self, keys):
        """The experiment that most needs the author, or the first."""
        states = {k: workflow.overall(self.campaigns[k], self.snap)[0] for k in keys}
        return next((k for wanted in URGENT for k, s in states.items() if s == wanted), next(iter(keys)))

    def draw_tracks(self):
        """One tab for each map, with a dot in the colour of what most needs attention there."""
        present = workflow.tracks(self.campaigns)
        self.tracks.blockSignals(True)
        if [self.tracks.tabData(i) for i in range(self.tracks.count())] != list(present):
            while self.tracks.count():
                self.tracks.removeTab(0)
            for track, label in present.items():
                self.tracks.setTabData(self.tracks.addTab(label), track)
        for i, track in enumerate(present):
            states = {workflow.overall(c, self.snap)[0] for c in self.campaigns.values() if c.track == track}
            state = next((s for s in URGENT if s in states), "done")
            self.tracks.setTabIcon(i, flow_view.dot(flow_view.COLOURS[state]))
            self.tracks.setTabToolTip(i, f"{present[track]}: {workflow.WORDS[state]}")
            if track == self.campaigns[self.key].track:
                self.tracks.setCurrentIndex(i)
        self.tracks.blockSignals(False)

    def track_changed(self, index):
        """Another map: choose in it what most needs the author."""
        track = self.tracks.tabData(index)
        if self.snap and track:
            self.choose(self.most_urgent({k: c for k, c in self.campaigns.items() if c.track == track}))

    def choose(self, key):
        """An experiment (or "@folder", its install) was chosen in the map."""
        if key.startswith("@"):
            here = self.campaigns[self.key]
            if here.folder != key[1:]:
                self.key = next(k for k, c in self.campaigns.items() if c.folder == key[1:] and c.track == here.track)
            self.step = "install"
        else:
            self.key, self.step = key, None
        self.kind = ""
        self.explained.emit("", "")  # it was about what was chosen before
        self.bar.press("")
        self.tree.clearSelection()
        self.draw_tracks()
        self.refresh()

    def choose_step(self, key):
        """A step was chosen: say where it is and what to do."""
        self.step = key
        self.refresh()

    def open_experiment(self, key):
        """An experiment (or the install) was clicked in the map: choose it, and say what it is. The text has no steps to choose."""
        if key == workflow.TEXT_BOX:
            track = self.campaigns[self.key].track
            self.refresh()  # the click marked its box
            self.show_explanation("Texto da tese", explain.text_of_the_thesis(workflow.missing_in_text(track, self.snap)))
            return
        self.choose(key)
        if key.startswith("@"):
            self.show_explanation("Etapa: Instalar o programa", explain.step("install"))
        else:
            self.show_explanation(self.campaigns[key].label, workflow.about(self.campaigns[key], self.snap) if self.snap else explain.experiment(self.campaigns[key], self.campaigns))

    def open_step(self, key):
        """A step was clicked: choose it, and say what it is."""
        self.choose_step(key)
        title = next(s.title for s in workflow.steps(self.campaigns[self.key], self.snap) if s.key == key)
        self.show_explanation(f"Etapa: {title}", explain.step(key))

    def fit(self):
        """Use tall boxes when everything fits with them, low ones when not; never less height than the content needs."""
        if not hasattr(self, "built"):  # still being built
            return
        layout = self.content.layout()
        # The box needs some 700 pixels for its text; the line of the tasks, what its buttons take.
        wide = self.scroll.viewport().width() >= 700 + self.bar.one_line()
        self.line.setDirection(QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom)
        self.bar.setMinimumWidth(self.bar.one_line() if wide else 0)

        def needed():
            layout.invalidate()
            layout.activate()
            width = self.scroll.viewport().width()
            return max(layout.totalMinimumHeightForWidth(width), layout.totalMinimumSize().height())
        self.tighten(False)
        if needed() > self.height():
            self.tighten(True)
        self.content.setMinimumHeight(needed())

    def tighten(self, low):
        """Take less height, or the usual."""
        self.map.tighten(low)
        self.strip.tighten(low)
        self.legend.setVisible(not low)
        self.signs.setVisible(low)
        self.content.layout().setContentsMargins(9, 4 if low else 9, 9, 4 if low else 9)
        self.content.layout().setSpacing(3 if low else 6)

    def explain_signs(self):
        """The legend, where the explanations go."""
        self.show_explanation("O que significam os sinais", explain.SIGNS)

    def show_explanation(self, title, rows):
        """Ask the window to show an explanation."""
        self.explained.emit(title, explain.as_paragraphs(rows, gui.BLUE))

    def resizeEvent(self, event):
        """Use the height there is."""
        super().resizeEvent(event)
        self.fit()

    def refresh(self):
        """Draw everything below the top from the facts and the choice, and say that something moved."""
        self.redraw()
        self.moved.emit()

    def redraw(self):
        """The drawing itself."""
        free = not self.worker.busy
        self.update_button.setEnabled(free)
        if not self.snap:
            self.title.setText("<b>O caminho dos experimentos aparece aqui depois da primeira consulta.</b>")
            self.next.setVisible(False)
            self.selection_changed()
            return
        campaign = self.campaigns[self.key]
        path = workflow.steps(campaign, self.snap)
        now = workflow.next_step(path)
        step = next((s for s in path if s.key == self.step), now)
        self.map.draw(campaign.track, self.snap, self.key)
        self.title.setText(f"<span style='font-size: 15px'><b>{campaign.label}</b></span>  "
                           f"<span style='color:{gui.GREY}'>{workflow.many(len(campaign.tasks), 'tarefa', 'tarefas')} · nome usado nos comandos: {campaign.key}</span>")
        self.strip.draw(path, step.key)
        self.next.setVisible(True)
        number = path.index(step) + 1
        heading = "Sobre esta etapa"
        if step is now:
            heading = {"ready": "O que fazer agora", "failed": "O que fazer agora", "running": "O que está acontecendo",
                       "waiting": "O que está acontecendo"}.get(step.state, "Não há nada para fazer agora")
        self.next.show_step(step, f"{heading} (etapa {number}, {step.title})", workflow.advice(campaign, self.snap), free)
        self.draw_tasks(campaign)
        self.selection_changed()
        self.fit()

    def draw_tasks(self, campaign):
        """List the chosen experiment's tasks, keeping the selection and the place."""
        tasks = self.shown_tasks(campaign)
        names = [t.name for t in campaign.tasks] + sorted(set(tasks) - {t.name for t in campaign.tasks})
        now = self.snap.answer["now"]
        self.bar.draw([tasks[n]["state"] if n in tasks else None for n in names], forecast.end_of_all(tasks, now),
                      f"{forecast.whole(tasks, now)}\nA central refaz essa conta a cada consulta ao grid, pelo ritmo das tarefas. Por isso, a hora pode mudar.")
        chosen, place = set(self.selected()), self.tree.verticalScrollBar().value()
        self.tree.blockSignals(True)
        self.tree.clear()
        for name in names:
            task = tasks.get(name, {})
            state = task.get("state")
            pending, begins = state == "PENDING", workflow.begins(task) if task else ""
            reason = task.get("reason", "") if pending else ""
            # When the grid says when, that it is behind others adds nothing, and the column has room for one of them.
            note = "; ".join(filter(None, ["" if begins and reason in ("Priority", "Resources") else REASONS.get(reason, reason),
                                           "rodou em outra pasta do grid; o resultado está neste computador" if task.get("here") else "",
                                           f"começa em {begins} (previsão)" if begins else ""]))
            row = QTreeWidgetItem(self.tree, [name, grid.STATES.get(state, state.lower()) if state else "não enviada",
                                              task.get("elapsed", ""), "", task.get("job", ""), note])
            row.setData(0, ROLE, name)
            if state == "RUNNING":
                self.draw_forecast(row, forecast.of(name, tasks))
            kind = flow_view.kind_of(state)
            row.setIcon(1, self.icons()[kind])
            row.setHidden(bool(self.kind) and kind != self.kind)
            row.setSelected(name in chosen)
        self.tree.blockSignals(False)
        self.tree.verticalScrollBar().setValue(place)

    def draw_forecast(self, row, found):
        """The bar and the expected end of a running task."""
        row.setText(3, forecast.in_words(found, self.snap.answer["now"]) if found else "ainda sem previsão")
        row.setData(3, ROLE, found.share if found else None)
        row.setToolTip(3, found.why + (" No começo da tarefa, essa previsão ainda pode errar muito." if found.share < forecast.EARLY else "") if found else "Ainda não dá para prever o fim desta tarefa: ela não completou nenhuma parte, e nenhuma tarefa parecida terminou.")

    def icons(self):
        """The dots of the kinds of task."""
        if not hasattr(self, "_icons"):
            self._icons = {name: flow_view.dot(colour) for name, _, colour in flow_view.KINDS}
        return self._icons

    def filter_tasks(self, kind):
        """Show only one kind of task ("" for all)."""
        self.kind = kind
        self.tree.clearSelection()
        tasks = self.shown_tasks(self.campaigns[self.key])
        for i in range(self.tree.topLevelItemCount()):
            row = self.tree.topLevelItem(i)
            state = tasks.get(row.data(0, ROLE), {}).get("state")
            row.setHidden(bool(kind) and flow_view.kind_of(state) != kind)

    def shown_tasks(self, campaign):
        """The grid tasks, plus completed local results absent from the grid."""
        tasks = dict(self.sent())
        if self.results_here(campaign):
            tasks.update({task.name: {"state": "COMPLETED", "here": True}
                          for task in campaign.tasks if task.name not in tasks})
        return tasks

    def results_here(self, campaign):
        """Whether local results are complete and no new run is required."""
        if not workflow.complete_here(campaign, self.snap):
            return False
        return not any(step.key == "run" and step.fact in workflow.AGAIN
                       for step in workflow.steps(campaign, self.snap))

    def announce(self, key, campaign, tasks):
        """Tell the desktop when a campaign ends, or when a task of it newly fails."""
        failed = {n for n, t in tasks.items() if t["state"] in grid.BROKEN}
        done = bool(tasks) and all(t["state"] in (*grid.FAILED, "COMPLETED") for t in tasks.values())
        old = self.before.get(key)
        self.before[key] = (done, failed)
        if old is None or not shutil.which("notify-send"):
            return
        if done and not old[0]:
            subprocess.Popen(["notify-send", settings.cluster()["CLUSTER_NAME"], f"Terminou: {campaign.label} ({grid.tally(tasks)})"])
        elif failed - old[1]:
            subprocess.Popen(["notify-send", settings.cluster()["CLUSTER_NAME"], f"{workflow.many(len(failed - old[1]), 'tarefa falhou', 'tarefas falharam')} em {campaign.label}"])

    # What is chosen

    def selected(self):
        """The names of the selected tasks."""
        return [item.data(0, ROLE) for item in self.tree.selectedItems()]

    def sent(self):
        """What the cluster knows of the chosen experiment's tasks."""
        return workflow.tasks_of(self.campaigns[self.key], self.snap) if self.snap else {}

    def failed(self):
        """The tasks to send again: the failed ones, of the selected when there is a selection."""
        names = self.selected()
        return [n for n, t in self.sent().items() if t["state"] in grid.FAILED and (not names or n in names)]

    def alive(self):
        """The tasks that can be cancelled, of the selected when there is a selection."""
        names = self.selected()
        return [n for n, t in self.sent().items() if t["state"] not in (*grid.FAILED, "COMPLETED") and (not names or n in names)]

    def selection_changed(self):
        """Enable what makes sense now."""
        enabled = dict.fromkeys(self.buttons, False)
        if self.snap and not self.worker.busy:
            campaign, tasks, names = self.campaigns[self.key], self.sent(), self.selected()
            complete_here = self.results_here(campaign)
            facts = self.answer["campaigns"].get(self.key, {"paused": False})
            path = {s.key: s for s in workflow.steps(campaign, self.snap)}
            prepared = all(path[k].state == "done" for k in ("install", "prepare") if k in path)
            waiting = workflow.count(tasks, "WAITING")
            enabled = {
                "output": len(names) == 1 and "job" in tasks.get(names[0], {}), "some": not complete_here and prepared and not workflow.moved(campaign, self.snap) and bool(set(names) - set(tasks)),
                # sending needs a whole program in the grid; a half-installed one would fail the task again
                "forget": bool(names) and all(tasks.get(n, {}).get("state") in grid.FAILED for n in names),
                "retry": bool(self.failed()) and not workflow.moved(campaign, self.snap) and self.answer["installs"][campaign.folder]["state"] == "ready", "pause": bool(waiting),
                "first": bool(waiting) and not facts["paused"] and bool(workflow.ahead(campaign, self.snap)), "cancel": bool(self.alive()),
                "reset": not complete_here and bool(tasks) and all(t["state"] in (*grid.FAILED, "COMPLETED", "WAITING") for t in tasks.values())}
            self.buttons["pause"].setText("Continuar o envio" if facts["paused"] else "Pausar o envio")
            self.buttons["reset"].setToolTip(
                "Não é preciso começar de novo: os resultados já estão neste computador. Só será preciso rodar de novo se o código ou algum parâmetro mudar."
                if complete_here else
                "Limpa a lista de tarefas enviadas, para você enviar o experimento inteiro outra vez. Nenhum resultado é apagado.")
        for key, button in self.buttons.items():
            button.setEnabled(bool(enabled[key]))

    # Acting

    def act(self):
        """Do what the box of the chosen step offers."""
        if self.shut_out:
            self.access.emit()
            return
        path = workflow.steps(self.campaigns[self.key], self.snap)
        step = next((s for s in path if s.key == self.step), workflow.next_step(path))
        action, _, value = step.action.partition(":")
        if action == "go":
            self.choose(value)
        elif action in ("send_trial", "send_all"):
            self.send(action.removeprefix("send_"))
        elif action in ("install", "tables"):
            campaign = self.campaigns[self.key]
            self.wanted.emit([campaign.install] if action == "install" else list(campaign.after))
        else:
            self.tree.clearSelection()
            {"retry": self.retry, "resume": self.resume, "first": self.first, "reset": self.reset, "fetch": self.fetch}[action]()

    def send(self, what):
        """Send the short trial, everything that is left, or the selected tasks."""
        campaign, sent = self.campaigns[self.key], self.sent()
        wanted = {"trial": list(campaign.smoke), "all": [t.name for t in campaign.tasks], "some": self.selected()}[what]
        new = [n for n in wanted if n not in sent]
        dialog = SendDialog(self, campaign, len(new), {"trial": "Teste curto", "all": "Tudo o que falta", "some": "Tarefas escolhidas"}[what],
                            self.answer["partitions"])
        if dialog.exec() == QDialog.DialogCode.Accepted:
            extra = dialog.extra()
            self.step = None
            self.ask("Enviando…", lambda: grid.submit(campaign, new, extra))

    def pause(self):
        """Pause or continue offering what is not in the queue yet."""
        if self.answer["campaigns"][self.key]["paused"]:
            self.resume()
        else:
            key = self.key
            self.ask("Pausando…", lambda: grid.call("pause", campaign=key))

    def resume(self):
        """Offer the waiting tasks (again)."""
        key, self.step = self.key, None
        self.ask("Continuando o envio…", lambda: grid.call("resume", campaign=key))

    def first(self):
        """Offer this experiment's tasks before the others', after showing the order now and then."""
        key, now = self.key, workflow.order(self.snap)
        then = sorted(now, key=lambda line: line[0] != key)  # stable: the others keep their order

        def listed(lines):
            return "".join(f"<li>{'<b>' if k == key else ''}{label}{'</b>' if k == key else ''}: {workflow.many(n, 'tarefa', 'tarefas')} esperando</li>" for k, label, n in lines)
        if self.sure(f"<b>Ordem de envio agora</b><ol>{listed(now)}</ol><b>Ordem depois</b><ol>{listed(then)}</ol>"
                     "Nenhuma tarefa é cancelada. As que já entraram no grid continuam, e os outros experimentos só esperam um pouco mais.<br><br>Quer mudar a ordem?"):
            self.ask("Mudando a ordem…", lambda: grid.call("first", campaign=key))

    def retry(self):
        """Send the failed tasks again, maybe with more time."""
        campaign, failed = self.campaigns[self.key], self.failed()
        dialog = SendDialog(self, campaign, len(failed), "Tarefas que falharam", self.answer["partitions"])
        if dialog.exec() == QDialog.DialogCode.Accepted:
            extra = dialog.extra()
            self.ask("Reenviando…", lambda: grid.retry(campaign, failed, extra))

    def sure(self, text):
        """Ask before something that cannot be undone."""
        return QMessageBox.question(self, "Confirmar", text) == QMessageBox.StandardButton.Yes

    def cancel(self):
        """Cancel the selected tasks, or the whole experiment."""
        key, alive = self.key, self.alive()
        running = sum(self.sent()[n]["state"] == "RUNNING" for n in alive)
        if self.sure(f"Quer cancelar {workflow.many(len(alive), 'tarefa', 'tarefas')} de \"{self.campaigns[key].label}\"?"
                     + (f"\n\n{workflow.many(running, 'delas está rodando', 'delas estão rodando')} agora, e o que já foi calculado pode se perder." if running else "")):
            self.ask("Cancelando…", lambda: grid.call("cancel", campaign=key, names=alive))

    def forget(self):
        """Take the selected tasks, cancelled or failed, out of the experiment."""
        key, names = self.key, self.selected()
        if self.sure(f"Quer tirar {workflow.many(len(names), 'tarefa', 'tarefas')} da lista de \"{self.campaigns[key].label}\"?\n\nDepois disso, o experimento pode terminar sem elas. "
                     "Nenhum resultado é apagado."):
            self.tree.clearSelection()
            self.ask("Tirando da lista…", lambda: grid.call("forget", campaign=key, names=names))

    def show_output(self):
        """Show the end of the selected task's output."""
        key, names = self.key, self.selected()
        if len(names) == 1 and "job" in self.sent().get(names[0], {}):
            self.read_output(key, names[0])
        elif len(names) == 1:
            self.output_title.setText(f"{names[0]} ainda não escreveu nada, porque não entrou no grid")
            self.output.clear()

    def read_output(self, key, name):
        """Read a task's output now, or as soon as the request in progress ends; say so at once."""
        self.output.setPlaceholderText("Carregando…")
        self.output.clear()
        self.output_moving.show()
        if self.worker.busy:
            self.next_reading = (key, name)
            self.output_title.setText(f"A saída de {name} aparece assim que a consulta anterior terminar. Estou esperando…")
            return

        def after(value):
            if self.next_reading:  # another task was asked for meanwhile
                return
            self.output_title.setText(f"Saída de {name}")
            self.output.setPlainText(value["text"])
            self.output.verticalScrollBar().setValue(self.output.verticalScrollBar().maximum())
        self.reading = (key, name)
        self.output_title.setText(f"Buscando a saída de {name}…")
        self.ask("Lendo a saída da tarefa…", lambda: grid.call("log", campaign=key, task=name), after, changes=False)

    def show_others(self):
        """List the author's jobs that were not sent from here."""
        self.output_title.setText("Outros trabalhos seus no grid")
        self.output.setPlainText("\n".join(f"{j['job']:16} {j['name']:28} {grid.STATES.get(j['state'], j['state']):16} {j['elapsed']}"
                                           for j in self.answer["others"]))

    def fetch(self):
        """Bring the results to this machine."""
        campaign = self.fetching = self.campaigns[self.key]
        self.step = None
        self.output.clear()
        self.output_title.setText(f"Trazendo os resultados: {campaign.label}")
        self.output_moving.show()
        self.ask("Trazendo os resultados…", lambda: grid.fetch(campaign, self.worker.line.emit),
                 lambda _: self.output_title.setText(f"Resultados trazidos: {campaign.label}"))

    def offer_to_set_aside(self, error, campaign):
        """The folder here has older results, in git: keep them under another name and bring the new ones."""
        if self.sure(f"A pasta {error.folder.name} deste computador já tem resultados antigos, que estão no git.\n\n"
                     "Quer guardar os antigos em outra pasta, com a data de hoje no nome, e trazer os novos? Nada é apagado."):
            def work():
                self.worker.line.emit(f"resultados anteriores guardados em {grid.set_aside(error.folder).name}")
                grid.fetch(campaign, self.worker.line.emit)
            self.ask("Trazendo os resultados…", work)

    def reset(self):
        """Forget the experiment's jobs so that it can be sent again."""
        key = self.key
        if self.sure(f"Quer limpar a lista de tarefas enviadas de \"{self.campaigns[key].label}\" e começar de novo?\n\n"
                     "Os resultados que estão no grid não são apagados. Se eles ainda estiverem na pasta do experimento, as tarefas novas não vão começar."):
            self.step = None
            self.ask("Reiniciando…", lambda: grid.call("reset", campaign=key))
