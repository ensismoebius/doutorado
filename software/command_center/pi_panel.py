"""The window's Raspberry Pi tab: how long one authentication takes on the device, what is measured, and what is missing.

From top to bottom: what to do now, with the button that does it; how far the measurement is; the tables of times;
and, once everything is measured, the slowest authentication of each case against the limit.

Nothing here connects to the device (raspberry.py says why); only "Testar o acesso", in the settings, does.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QProgressBar, QPushButton, QSizePolicy, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import flow_view
import gui
import raspberry
from grid_panel import NextStep

COLOURS = {"done": gui.GREEN, "running": gui.BLUE, "queued": gui.GREY, "old": gui.ORANGE, "missing": gui.GREY}
ABOUT = ("Uma autenticação só serve se responder em até 2 segundos no Raspberry Pi 3. Aqui se mede, no próprio aparelho, o tempo de "
         "cada parte: calcular o vetor de características, passar o vetor pela rede e comparar com o cadastro. Vale o maior tempo de 20 repetições.")


def milliseconds(value):
    """A time for the list, or nothing."""
    return "" if value is None else f"{value:.1f}".replace(".", ",")


class PiPanel(QWidget):
    """The Raspberry Pi tab."""

    wanted = Signal(list)  # commands (group:target) for the main window to run
    access = Signal()  # open the settings of the device

    def __init__(self):
        """Build the tab; it reads the files when it is shown."""
        super().__init__()
        self.worker, self.step = gui.Worker(), None
        self.worker.done.connect(self.finished)
        self.timer = QTimer(self, interval=3000)
        self.timer.timeout.connect(self.refresh)
        layout = QVBoxLayout(self)
        about = QLabel(ABOUT, wordWrap=True)
        about.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(about)
        self.next = NextStep()
        self.next.button.clicked.connect(self.act)
        self.next.hide()
        layout.addWidget(self.next)
        self.bar = QProgressBar(maximum=1000, visible=False)
        layout.addWidget(self.bar)
        self.problem = QLabel("Lendo as medidas…", wordWrap=True)
        self.problem.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.problem)
        self.tables = self.build_list(["Tabela de tempos", "Situação", "Vetor mais lento (ms)", "Rede mais lenta (ms)", "Observação"])
        self.attempts = self.build_list(["Autenticação mais lenta", "Vetor (ms)", "Rede e comparação (ms)", "Total (ms)", "Parte do limite"])
        self.attempts.setRootIsDecorated(True)
        self.attempts.hide()
        split = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False)
        split.addWidget(self.attempts)
        split.addWidget(self.tables)
        layout.addWidget(split, 1)
        row = QHBoxLayout()
        self.buttons = [QPushButton(text, clicked=action, toolTip=tip) for text, action, tip in (
            ("Compilar de novo", lambda: self.wanted.emit(["raspberry:build"]), "Depois de mudar o código C++"),
            ("Medir tudo de novo…", lambda: self.wanted.emit(["raspberry:all"]), "Repete todas as tabelas"),
            ("Refazer o relatório", lambda: self.wanted.emit(["raspberry:report"]), "Soma as partes, compara com o limite e escreve a tabela da tese"),
            ("Configurar o acesso…", self.access.emit, "O IP, o usuário e a senha do Raspberry Pi"))]
        for button in self.buttons:
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)

    @staticmethod
    def build_list(headings):
        """An empty list with these headings."""
        tree = QTreeWidget(columnCount=len(headings), uniformRowHeights=True, rootIsDecorated=False)
        tree.setHeaderLabels(headings)
        tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        return tree

    # Reading

    def shown(self):
        """The tab was opened: read, and go on reading while it is open."""
        self.refresh()
        self.timer.start()

    def hidden(self):
        """Another tab was opened."""
        self.timer.stop()

    def refresh(self):
        """Read the files again, outside the window's thread."""
        self.worker.start(raspberry.look)

    def finished(self, result, error):
        """Show what was read."""
        self.problem.setVisible(error is not None)
        if error is not None:
            self.problem.setText(f"<span style='color:{gui.RED}'>Não consegui ler as medidas: {str(error).replace('<', '&lt;')}</span>")
            return
        tables, now, found, self.step, weak = result
        self.next.show_step(self.step, self.step.title, raspberry.WEAK if weak else "", True)
        self.next.show()
        for button in self.buttons[:3]:  # they would change what is being measured
            button.setEnabled(not now)
        self.bar.setVisible(bool(now))
        if now:
            at, count = now["runs"].index(now["run"]), len(now["runs"])
            self.bar.setValue(int(1000 * (at + now["rows"] / now["of"]) / count))
            self.bar.setFormat(f"tabela {at + 1} de {count}: {now['rows']} de {now['of']} tempos")
        self.draw_tables(tables)
        self.draw_attempts(raspberry.attempts(found) if found else [])

    def draw_tables(self, tables):
        """One line for each table of times, updated in place so that the list does not jump."""
        while self.tables.topLevelItemCount() < len(tables):
            QTreeWidgetItem(self.tables)
        for i, r in enumerate(tables):
            item = self.tables.topLevelItem(i)
            fact = f"{raspberry.WORDS[r.state]} {'em ' if r.state in ('done', 'old') else ''}{r.fact}".strip()
            for column, text in enumerate((r.label, fact, milliseconds(r.vector), milliseconds(r.network), r.warning)):
                item.setText(column, text)
            item.setIcon(1, flow_view.dot(COLOURS[r.state]))
            item.setForeground(4, QBrush(QColor(gui.ORANGE)))

    def draw_attempts(self, attempts):
        """One line for each base and source, its slowest extractor; the others under it."""
        opened = {self.attempts.topLevelItem(i).text(0).partition(":")[0] for i in range(self.attempts.topLevelItemCount()) if self.attempts.topLevelItem(i).isExpanded()}
        self.attempts.clear()
        self.attempts.setVisible(bool(attempts))
        above = {}
        for base, source, extractor, *times, share in attempts:
            case = f"{base}, {source}"
            texts = [*map(milliseconds, times), f"{100 * share:.1f} %".replace(".", ",")]
            if case not in above:
                above[case] = QTreeWidgetItem(self.attempts, [f"{case}: {extractor}", *texts])
                above[case].setIcon(4, flow_view.dot(gui.GREEN if share <= 1 else gui.RED))
            else:
                QTreeWidgetItem(above[case], [extractor, *texts])
        for case, item in above.items():
            item.setExpanded(case in opened)

    def act(self):
        """The button of the next step."""
        if self.step.action == "access":
            self.access.emit()
        else:
            self.wanted.emit([self.step.action])
