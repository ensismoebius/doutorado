"""The window's grid tab: send campaigns of jobs to GridUnesp and follow them (grid.py does the work)."""
from __future__ import annotations

import shutil
import subprocess
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import campaigns
import grid
import gui

ROLE = Qt.ItemDataRole.UserRole
EVERY = 120  # seconds between automatic updates; the shared connection stays open in between
COLOURS = {"COMPLETED": gui.GREEN, "RUNNING": gui.BLUE, "COMPLETING": gui.BLUE, "PENDING": gui.ORANGE, "WAITING": gui.GREY,
           "UNKNOWN": gui.GREY}


class SendDialog(QDialog):
    """What will be sent, with a chance to change the partition and the time limit."""

    def __init__(self, parent, campaign, count, what):
        """Say what will happen and offer the two values."""
        super().__init__(parent)
        self.setWindowTitle(campaign.label)
        layout = QFormLayout(self)
        layout.addRow(QLabel(f"{what}: {count} trabalho(s), de ~/{campaign.folder} no grid.\n{campaign.note}\n\n"
                             "O envio continua sozinho no grid enquanto não houver vaga, mesmo com esta janela fechada.", wordWrap=True))
        self.partition = QComboBox()
        self.partition.addItems(["como definido", "short", "medium", "long"])
        self.time = QLineEdit(placeholderText="como definido (dias-horas:min:seg)")
        layout.addRow("Partição", self.partition)
        layout.addRow("Tempo limite", self.time)
        buttons = QDialogButtonBox()
        buttons.addButton("Enviar", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Cancelar", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def extra(self):
        """The sbatch arguments chosen here."""
        chosen = self.partition.currentText()
        return ([] if chosen == "como definido" else [f"--partition={chosen}"]) + (
            [f"--time={self.time.text().strip()}"] if self.time.text().strip() else [])


class GridPanel(QWidget):
    """The campaigns and their tasks, the buttons that act on them, and a task's output."""

    def __init__(self):
        """Build the tab; nothing connects until it is shown."""
        super().__init__()
        self.campaigns, self.answer, self.before = {}, None, {}
        self.worker, self.after = gui.Worker(), None
        self.worker.done.connect(self.finished)
        self.worker.line.connect(self.say)
        self.timer = QTimer(self, interval=EVERY * 1000)
        self.timer.timeout.connect(self.update_status)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.state = QLabel("Clique em Atualizar para consultar o grid.", wordWrap=True)
        self.automatic = QCheckBox(f"atualizar a cada {EVERY // 60} min", checked=True)
        self.automatic.toggled.connect(lambda on: self.timer.start() if on and self.answer else self.timer.stop())
        top.addWidget(self.state, 1)
        top.addWidget(self.automatic)
        self.update_button = QPushButton("Atualizar", clicked=self.update_status)
        top.addWidget(self.update_button)
        layout.addLayout(top)
        self.tree = QTreeWidget(columnCount=5, uniformRowHeights=True, selectionMode=QTreeWidget.SelectionMode.ExtendedSelection)
        self.tree.setHeaderLabels(["Experimento e tarefas", "Situação", "Trabalho", "Tempo", "Observação"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.tree.setColumnWidth(0, 430)
        self.tree.setColumnWidth(1, 260)
        self.tree.itemSelectionChanged.connect(self.selection_changed)
        self.tree.itemDoubleClicked.connect(lambda *_: self.show_output())
        self.output = QPlainTextEdit(readOnly=True)
        self.output.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        split = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False)
        split.addWidget(self.tree)
        split.addWidget(self.output)
        split.setSizes([520, 220])
        layout.addWidget(split, 1)
        self.buttons = {
            "smoke": QPushButton("Enviar teste curto", clicked=lambda: self.send("smoke")),
            "all": QPushButton("Enviar tudo", clicked=lambda: self.send("all")),
            "some": QPushButton("Enviar selecionadas", clicked=lambda: self.send("some")),
            "pause": QPushButton("Pausar o envio", clicked=self.pause),
            "retry": QPushButton("Reenviar as que falharam", clicked=self.retry),
            "cancel": QPushButton("Cancelar", clicked=self.cancel),
            "output": QPushButton("Ver a saída", clicked=self.show_output),
            "fetch": QPushButton("Trazer os resultados", clicked=self.fetch),
            "reset": QPushButton("Começar de novo", clicked=self.reset),
        }
        rows = [QHBoxLayout(), QHBoxLayout()]
        for number, button in enumerate(self.buttons.values()):
            rows[number // 5].addWidget(button)
        for row in rows:
            row.addStretch(1)
            layout.addLayout(row)
        self.selection_changed()

    # Talking to the cluster

    def shown(self):
        """The tab was opened: connect the first time."""
        if self.answer is None and not self.worker.busy:
            self.update_status()

    def ask(self, message, work, after=None):
        """Run a request outside the window's thread, one at a time."""
        def both():
            result = work()
            return result, grid.call("status")
        if self.worker.start(both):
            self.after = after
            self.state.setText(message)
            self.selection_changed()

    def update_status(self):
        """Ask the cluster where everything is."""
        def work():
            self.campaigns = campaigns.load()
        self.ask("Consultando o grid…", work)

    def finished(self, result, error):
        """Show the answer, or the problem."""
        if error is not None:
            self.state.setText(f"<span style='color:{gui.RED}'>{type(error).__name__}: {error}</span>")
            self.selection_changed()
            return
        value, self.answer = result
        self.draw()
        if self.after:
            self.after(value)
        if self.automatic.isChecked():
            self.timer.start()

    def say(self, text):
        """Add a line to the output pane."""
        self.output.appendPlainText(text)

    # Showing the state

    def draw(self):
        """Fill the tree, keeping what was open and selected."""
        chosen = {item.data(0, ROLE) for item in self.tree.selectedItems()}
        opened = {self.tree.topLevelItem(i).data(0, ROLE) for i in range(self.tree.topLevelItemCount())
                  if self.tree.topLevelItem(i).isExpanded()}
        self.tree.blockSignals(True)
        self.tree.clear()
        for key, campaign in self.campaigns.items():
            sent = self.answer["campaigns"].get(key, {"tasks": {}, "paused": False, "error": ""})
            total, tasks = len(campaign.tasks), sent["tasks"]
            here = bool(campaign.results) and any((grid.NN / campaign.results).glob("*"))
            text = f"{grid.tally(tasks)} (de {total})" if tasks else f"já há resultados aqui ({total})" if here else f"não enviado ({total})"
            branch = QTreeWidgetItem(self.tree, [campaign.label, text, "", "", sent["error"] or ("envio pausado" if sent["paused"] else campaign.note)])
            branch.setData(0, ROLE, (key, None))
            branch.setToolTip(4, branch.text(4))
            branch.setForeground(4, QColor(gui.RED if sent["error"] else gui.GREY))
            names = [t.name for t in campaign.tasks] + sorted(set(tasks) - {t.name for t in campaign.tasks})
            for name in names:
                task = tasks.get(name)
                state = task["state"] if task else ""
                begins = task.get("begins", "") if task and state == "PENDING" else ""
                note = " ".join(filter(None, [task.get("reason", "") if task and state == "PENDING" else "",
                                              f"previsão {begins}" if begins not in ("", "N/A") else ""]))
                leaf = QTreeWidgetItem(branch, [name, grid.STATES.get(state, state.lower()) if task else "não enviada",
                                                task.get("job", "") if task else "", task.get("elapsed", "") if task else "", note])
                leaf.setData(0, ROLE, (key, name))
                leaf.setForeground(1, QColor(COLOURS.get(state, gui.RED if task else gui.GREY)))
                leaf.setSelected((key, name) in chosen)
            branch.setExpanded((key, None) in opened)
            branch.setSelected((key, None) in chosen)
            self.announce(key, campaign, tasks)
        if self.answer["others"]:
            branch = QTreeWidgetItem(self.tree, ["Outros trabalhos seus no grid", str(len(self.answer["others"]))])
            for job in self.answer["others"]:
                QTreeWidgetItem(branch, [job["name"], grid.STATES.get(job["state"], job["state"].lower()), job["job"], job["elapsed"],
                                         job["reason"]])
        self.tree.blockSignals(False)
        loop = "o envio automático está trabalhando" if self.answer["loop"] else "nada esperando envio"
        self.state.setText(f"Consultado às {time.strftime('%H:%M')}. O grid tem {self.answer['in_system']} de {self.answer['limit']} "
                           f"trabalhos; {loop}.")
        self.selection_changed()

    def announce(self, key, campaign, tasks):
        """Tell the desktop when a campaign ends, or when a task of it newly fails."""
        failed = {n for n, t in tasks.items() if t["state"] in grid.FAILED}
        done = bool(tasks) and all(t["state"] in (*grid.FAILED, "COMPLETED") for t in tasks.values())
        old = self.before.get(key)
        self.before[key] = (done, failed)
        if old is None or not shutil.which("notify-send"):
            return
        if done and not old[0]:
            subprocess.Popen(["notify-send", "Grid UNESP", f"Terminou: {campaign.label} ({grid.tally(tasks)})"])
        elif failed - old[1]:
            subprocess.Popen(["notify-send", "Grid UNESP", f"{len(failed - old[1])} tarefa(s) falharam: {campaign.label}"])

    def chosen(self):
        """(the campaign of the selection, the names of its selected tasks); (None, []) without one campaign."""
        picked = [item.data(0, ROLE) for item in self.tree.selectedItems() if item.data(0, ROLE)]
        keys = {key for key, _ in picked}
        if len(keys) != 1:
            return None, []
        return self.campaigns[keys.pop()], [name for _, name in picked if name]

    def sent(self, campaign):
        """What the cluster knows of a campaign's tasks."""
        return self.answer["campaigns"].get(campaign.key, {}).get("tasks", {}) if self.answer else {}

    def selection_changed(self):
        """Enable the buttons that make sense for the selection."""
        campaign, names = self.chosen()
        free = not self.worker.busy and campaign is not None
        tasks = self.sent(campaign) if campaign else {}
        scope = {n: t for n, t in tasks.items() if not names or n in names}
        waiting = any(t["state"] == "WAITING" for t in tasks.values())
        paused = bool(campaign and self.answer and self.answer["campaigns"].get(campaign.key, {}).get("paused"))
        enabled = {
            "smoke": free and bool(campaign.smoke) and not set(campaign.smoke) <= set(tasks),
            "all": free and len(tasks) < len(campaign.tasks),
            "some": free and bool(set(names) - set(tasks)),
            "pause": free and waiting,
            "retry": free and any(t["state"] in grid.FAILED for t in scope.values()),
            "cancel": free and any(t["state"] not in (*grid.FAILED, "COMPLETED") for t in scope.values()),
            "output": free and len(names) == 1 and "job" in tasks.get(names[0], {}),
            "fetch": free and bool(campaign.results) and any(t["state"] == "COMPLETED" for t in tasks.values()),
            "reset": free and bool(tasks),
        }
        for key, button in self.buttons.items():
            button.setEnabled(bool(enabled[key]))
        self.buttons["pause"].setText("Continuar o envio" if paused else "Pausar o envio")
        self.update_button.setEnabled(not self.worker.busy)

    # Acting

    def send(self, what):
        """Send the short trial, everything, or the selected tasks."""
        campaign, names = self.chosen()
        wanted = {"smoke": list(campaign.smoke), "all": [t.name for t in campaign.tasks], "some": names}[what]
        new = [n for n in wanted if n not in self.sent(campaign)]
        dialog = SendDialog(self, campaign, len(new), {"smoke": "Teste curto", "all": "Tudo o que falta", "some": "Tarefas escolhidas"}[what])
        if dialog.exec() == QDialog.DialogCode.Accepted:
            extra = dialog.extra()
            self.ask("Enviando…", lambda: grid.submit(campaign, new, extra))

    def pause(self):
        """Pause or continue offering what is not in the queue yet."""
        campaign, _ = self.chosen()
        do = "resume" if self.answer["campaigns"][campaign.key]["paused"] else "pause"
        self.ask("Pausando…" if do == "pause" else "Continuando…", lambda: grid.call(do, campaign=campaign.key))

    def retry(self):
        """Send the failed tasks again, maybe with more time."""
        campaign, names = self.chosen()
        failed = [n for n, t in self.sent(campaign).items() if t["state"] in grid.FAILED and (not names or n in names)]
        dialog = SendDialog(self, campaign, len(failed), "Tarefas que falharam")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            extra = dialog.extra()
            self.ask("Reenviando…", lambda: grid.retry(campaign, failed, extra))

    def sure(self, text):
        """Ask before something that cannot be undone."""
        return QMessageBox.question(self, "Confirmar", text) == QMessageBox.StandardButton.Yes

    def cancel(self):
        """Cancel the selected tasks, or the whole campaign."""
        campaign, names = self.chosen()
        alive = [n for n, t in self.sent(campaign).items() if t["state"] not in (*grid.FAILED, "COMPLETED") and (not names or n in names)]
        if self.sure(f"Cancelar {len(alive)} tarefa(s) de \"{campaign.label}\"?"):
            self.ask("Cancelando…", lambda: grid.call("cancel", campaign=campaign.key, names=alive))

    def show_output(self):
        """Show the end of the selected task's output."""
        campaign, names = self.chosen()
        if campaign and len(names) == 1 and "job" in self.sent(campaign).get(names[0], {}):
            def after(value):
                self.output.setPlainText(value["text"])
                self.output.verticalScrollBar().setValue(self.output.verticalScrollBar().maximum())
            self.ask("Lendo a saída…", lambda: grid.call("log", campaign=campaign.key, task=names[0]), after)

    def fetch(self):
        """Bring the campaign's results to this machine."""
        campaign, _ = self.chosen()
        self.output.clear()
        self.ask("Trazendo os resultados…", lambda: grid.fetch(campaign, self.worker.line.emit))

    def reset(self):
        """Forget the campaign so that it can be sent again."""
        campaign, _ = self.chosen()
        if self.sure(f"Esquecer os envios de \"{campaign.label}\", para enviar tudo outra vez?\n\n"
                     "Os resultados no grid não são apagados; o próprio script recusa se ainda estiverem na pasta."):
            self.ask("Reiniciando…", lambda: grid.call("reset", campaign=campaign.key))
