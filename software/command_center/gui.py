"""The command centre's window: run the project's commands, look at what they make, and use the grid.

    software/command_center/run.sh

- On the left: what was clicked last, explained; before any click, what the open tab is for.
- On the right, six tabs: the guide, from a downloaded repository to the final results; the commands, with their values, "Rodar" and the output (the
  list is read from the repository by discovery.py, again on F5 and whenever the window gets the focus, so a new script appears by itself, marked
  with ●); the files (pictures, PDFs, tables) beside a preview; the parameters of the thesis, to change them; the grid, to send jobs and follow them; and the response time measured on the Raspberry Pi.

The window only shows and asks. engine.py runs the commands, in a process of its own, and grid.py
talks to the cluster; both do the same from a terminal.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import catalogue
import descriptions
import discovery
import engine
import explain
import guide_state
import menu
import parameters
import settings
import valid
from catalogue import NEEDS, OUT, REPO, Group, Need, written

try:
    from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
    from PySide6.QtGui import (
        QColor, QFontDatabase, QKeySequence, QMovie, QPalette, QPixmap, QShortcut, QTextCharFormat)
    from PySide6.QtPdf import QPdfDocument
    from PySide6.QtPdfWidgets import QPdfView
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
        QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
        QSizePolicy, QSplitter, QStackedWidget, QStyleFactory, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
except ImportError:
    sys.exit("the window needs PySide6: ~/.venv/bin/pip install PySide6")

# Okabe-Ito, as in the thesis; its sky blue reads on light and dark windows alike, its blue only on light.
GREEN, RED, GREY, ORANGE, BLUE = "#009E73", "#D55E00", "#8c8c8c", "#E69F00", "#3A9BDC"
ANIMATED, PICTURES = {".gif"}, {".png", ".jpg", ".jpeg", ".svg", ".webp"}
TEXT_LIMIT = 1 << 20  # show at most 1 MiB of a text file
ROLE = Qt.ItemDataRole.UserRole
FOUND_BY = Qt.ItemDataRole.UserRole + 1  # what the search also reads: the first part of the description
SEEN = OUT / "seen.json"
CHECKED, UNCHECKED = Qt.CheckState.Checked, Qt.CheckState.Unchecked


def size_text(size):
    """Write a file size the way the list shows it."""
    return f"{size / 1024:,.0f} kB".replace(",", ".") if size >= 1024 else f"{size} B"


LEGEND = "✓ deu certo   ✗ falhou   ✎ valores mudados   ● novo na lista"


def when(seconds):
    """A moment as day/month hour:minute."""
    return time.strftime("%d/%m %H:%M", time.localtime(seconds))


def read_json(path, empty):
    """The content of a JSON file, or `empty` when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty


def write_json(path, value):
    """Write a JSON file in out/."""
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def open_outside(parent, path):
    """Open a file or folder in the desktop's program for it."""
    try:
        subprocess.Popen(["xdg-open", str(path)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        QMessageBox.critical(parent, "Programa não encontrado", "xdg-open não está instalado (pacote xdg-utils).")


# ── Light or dark, as the desktop is ──────────────────────────────────────────────────────────


def desktop_is_dark():
    """Whether the desktop asks for dark windows (the key GNOME, GTK and most others keep); None if it does not say."""
    try:
        text = subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"], capture_output=True, text=True,
                              timeout=3, check=False).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return "dark" in text if text.strip() else None


def dark_palette():
    """A dark palette for the Fusion style."""
    role, palette = QPalette.ColorRole, QPalette()
    for r, colour in {role.Window: "#2b2d30", role.WindowText: "#dfe1e5", role.Base: "#1e1f22", role.AlternateBase: "#2b2d30",
                      role.Text: "#dfe1e5", role.Button: "#3c3f41", role.ButtonText: "#dfe1e5", role.ToolTipBase: "#3c3f41",
                      role.ToolTipText: "#dfe1e5", role.PlaceholderText: "#8a8e95", role.BrightText: "#ff6b68",
                      role.Link: "#56B4E9", role.Highlight: "#2f65ca", role.HighlightedText: "#ffffff", role.Light: "#5a5d63",
                      role.Midlight: "#4a4d52", role.Mid: "#8a8e95", role.Dark: "#1a1b1d", role.Shadow: "#000000"}.items():
        palette.setColor(r, QColor(colour))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, r, QColor("#6f737a"))
    return palette


DARK_BOXES = """
QTreeView::indicator, QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #9aa0a8; border-radius: 2px;
                                             background: #1e1f22; }
QTreeView::indicator:checked, QCheckBox::indicator:checked { background: #56B4E9; border-color: #56B4E9; }
QTreeView::indicator:indeterminate { border-color: #56B4E9;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1e1f22, stop:0.34 #1e1f22, stop:0.35 #56B4E9,
                                stop:0.65 #56B4E9, stop:0.66 #1e1f22, stop:1 #1e1f22); }
"""


# ── Work outside the window's thread ──────────────────────────────────────────────────────────


class Worker(QObject):
    """Calls a function in a thread; done(result, error) arrives in the window's thread."""

    done = Signal(object, object)
    line = Signal(str)

    def __init__(self):
        """Start idle."""
        super().__init__()
        self.busy = False

    def start(self, work):
        """Run work() unless something is already running; return whether it started."""
        if self.busy:
            return False
        self.busy = True
        threading.Thread(target=self._run, args=(work,), daemon=True).start()
        return True

    def _run(self, work):
        try:
            result, error = work(), None
        except (Exception, SystemExit) as problem:  # noqa: BLE001 -- shown to the author, whatever it is
            result, error = None, problem
        self.busy = False
        self.done.emit(result, error)


class Runner(QObject):
    """Runs engine.py, one command after the other; the output arrives as signals."""

    line = Signal(str)
    started = Signal(str)  # command
    ended = Signal(str, int)  # command, exit code
    empty = Signal()  # after the `ended` of the last command
    _exited = Signal(str, int)  # from the reading thread

    def __init__(self):
        """Start idle."""
        super().__init__()
        self.queue, self.process, self.current = [], None, ""
        self._exited.connect(self._after)

    def add(self, name, arguments):
        """Queue a command with its engine.py arguments."""
        self.queue.append((name, arguments))
        if not self.running():
            self.next()

    def _after(self, name, code):
        """Tell how a command ended, and only then go on: `empty` must find its failure already counted."""
        self.ended.emit(name, code)
        self.next()

    def next(self):
        """Start the next queued command."""
        if not self.queue:
            self.process = None
            self.empty.emit()
            return
        self.current, arguments = self.queue.pop(0)
        command = [catalogue.PY, "-u", str(catalogue.HERE / "engine.py"), self.current, "--confirm", *arguments]
        self.process = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
        self.started.emit(self.current)
        threading.Thread(target=self._read, args=(self.process, self.current), daemon=True).start()

    def _read(self, process, name):
        for text in process.stdout:
            self.line.emit(text.rstrip("\n"))
        self._exited.emit(name, process.wait())

    def running(self):
        """Whether a command is running, or ended and is still to be counted."""
        return self.process is not None

    def stop(self):
        """Forget the queue and stop the running command with everything it started."""
        self.queue.clear()
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)


# ── Looking at a file ─────────────────────────────────────────────────────────────────────────


class Picture(QLabel):
    """An image scaled to fit, sharp on high-resolution screens; animations play."""

    def __init__(self):
        """Start empty, and let the layout make it as small as it likes."""
        super().__init__(alignment=Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(1, 1)
        self.original = self.movie = None

    def show_file(self, path):
        """Show a picture, or play an animation."""
        self.stop()
        movie = QMovie(str(path))
        if path.suffix.lower() in ANIMATED and movie.isValid() and movie.frameCount() != 1:
            self.movie = movie
            movie.frameChanged.connect(lambda _: self.show_pixmap(movie.currentPixmap()))
            movie.start()
        else:
            self.show_pixmap(QPixmap(str(path)))

    def stop(self):
        """Stop an animation that is playing."""
        if self.movie:
            self.movie.stop()
            self.movie.deleteLater()
            self.movie = None

    def show_pixmap(self, pixmap):
        """Keep the full-size picture and show it scaled."""
        self.original = pixmap
        self.rescale()

    def rescale(self):
        """Fit the picture into the label, in the screen's own pixels; never enlarge it."""
        if self.original is None or self.original.isNull():
            return
        ratio = self.devicePixelRatioF()
        room = QSize(round(self.width() * ratio), round(self.height() * ratio))
        picture = self.original
        if picture.width() > room.width() or picture.height() > room.height():
            picture = picture.scaled(room, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        picture.setDevicePixelRatio(ratio)
        self.setPixmap(picture)

    def resizeEvent(self, event):
        """Rescale when the pane changes size."""
        super().resizeEvent(event)
        self.rescale()


class Preview(QWidget):
    """The selected file: its name and buttons on top, and below it as a picture, a PDF or text."""

    HINT = "Escolha um arquivo na lista para vê-lo aqui.\nDois cliques abrem o arquivo no programa dele."

    def __init__(self):
        """Build the pages; the first one says what to do."""
        super().__init__()
        self.path = self.shown = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.title)
        self.details = QLabel()
        self.details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.details)
        bar = QHBoxLayout()
        self.zoom = [QPushButton("−", clicked=lambda: self.scale(1 / 1.25)), QPushButton("+", clicked=lambda: self.scale(1.25)),
                     QPushButton("Largura", clicked=self.fit)]
        self.outside = [QPushButton("Abrir no programa", clicked=lambda: open_outside(self, self.path)),
                        QPushButton("Abrir a pasta", clicked=lambda: open_outside(self, self.path.parent))]
        for button in (*self.zoom, *self.outside):
            bar.addWidget(button)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.message = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self.picture = Picture()
        self.pdf = QPdfDocument(self)
        self.pdf_view = QPdfView()
        self.pdf_view.setDocument(self.pdf)
        self.pdf_view.setPageMode(QPdfView.PageMode.MultiPage)
        self.text = QPlainTextEdit(readOnly=True, lineWrapMode=QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        for page in (self.message, self.picture, self.pdf_view, self.text):
            self.pages.addWidget(page)
        self.show_file(None)

    def scale(self, factor):
        """Zoom the PDF."""
        self.pdf_view.setZoomFactor(self.pdf_view.zoomFactor() * factor)
        self.pdf_view.setZoomMode(QPdfView.ZoomMode.Custom)

    def fit(self):
        """Fit the PDF to the width."""
        self.pdf_view.setZoomMode(QPdfView.ZoomMode.FitToWidth)

    def say(self, text):
        """Show a message instead of a file."""
        self.message.setText(text)
        self.pages.setCurrentWidget(self.message)

    def show_file(self, path):
        """Show a file in the page that suits it; the same PDF, rebuilt, stays at the place it was read."""
        self.picture.stop()
        there = path is not None and path.is_file()
        for button in (*self.zoom, *self.outside):
            button.setEnabled(there)
        for button in self.zoom:
            button.setVisible(there and path.suffix.lower() == ".pdf")
        if not there:
            self.path = self.shown = None
            self.title.clear()
            self.details.clear()
            self.say(self.HINT)
            return
        stat = path.stat()
        again, self.path = self.shown and self.shown[0] == path, path
        if self.shown == (path, stat.st_mtime_ns):
            return
        self.shown = (path, stat.st_mtime_ns)
        self.title.setText(f"<b>{path.name}</b>")
        self.title.setToolTip(str(path))
        self.details.setText(f"{size_text(stat.st_size)} · gerado em {when(stat.st_mtime)}")
        suffix = path.suffix.lower()
        if suffix in ANIMATED | PICTURES:
            self.picture.show_file(path)
            self.pages.setCurrentWidget(self.picture)
        elif suffix == ".pdf":
            place = self.pdf_view.verticalScrollBar().value() if again else 0
            self.pdf.load(str(path))
            if not again:
                self.fit()
            self.pages.setCurrentWidget(self.pdf_view)
            QTimer.singleShot(0, lambda: self.pdf_view.verticalScrollBar().setValue(place))
        else:
            self.show_text(path, stat.st_size)

    def show_text(self, path, size):
        """Show a text file, or say that it has to be opened in its program."""
        with path.open("rb") as file:
            data = file.read(TEXT_LIMIT)
        if b"\0" in data[:8192]:
            self.say(f"{path.name} não é texto nem imagem.\nUse \"Abrir no programa\".")
            return
        self.text.setPlainText(data.decode("utf-8", errors="replace") + ("\n\n[… cortado em 1 MiB]" if size > TEXT_LIMIT else ""))
        self.pages.setCurrentWidget(self.text)


# ── The values of one run ─────────────────────────────────────────────────────────────────────


class ValuesForm(QWidget):
    """Every value a command takes: what it cannot run without, and every parameter found in its scripts."""

    changed = Signal()

    KINDS = {"option": "Opções", "words": "Opções", "constant": "Constantes do programa (só nesta execução)",
             "environment": "Variáveis de ambiente"}

    def __init__(self, name, target, narrow=False):
        """Build one field for each thing that can be given; narrow is for the panel under the list, which scrolls it whole."""
        super().__init__()
        self.name, self.target, self.narrow, self.problems = name, target, narrow, []
        self.answers, self.fields, self.steps, self.ready = {}, [], [], False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.form = QWidget()
        self.column = QVBoxLayout(self.form)
        if narrow:  # the fields shrink to the panel; a sideways scroll would hide their right ends
            self.form.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(self.form)
        else:
            scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
            scroll.setWidget(self.form)
            layout.addWidget(scroll, 1)
        self.add_questions()
        self.add_parameters()
        self.column.addStretch(1)
        self.trial = QCheckBox("Só para experimentar, sem mudar a tese" if narrow else "Só para experimentar: gravar numa pasta à parte e manter os arquivos da tese",
                               enabled=bool(target.makes))
        self.trial.setToolTip("Grava numa pasta à parte e mantém os arquivos da tese.")
        if not target.makes:
            self.trial.setToolTip("Este comando não declara quais arquivos escreve, então não há como protegê-los.")
        self.terminal = QCheckBox("Abrir num terminal" if narrow else "Abrir num terminal (programas que redesenham a tela)", checked=target.mode == "terminal")
        self.terminal.setToolTip("Para os programas que redesenham a tela.")
        if narrow:  # the panel keeps it beside "Rodar", always in sight; without a list of files there is nothing to offer
            self.trial.setVisible(False)
        else:
            layout.addWidget(self.trial)
        layout.addWidget(self.terminal)
        self.command = QLabel(wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.command.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.command)
        self.ready = True
        self.refresh()

    def rows(self, box):
        """A form inside a group, laid out for the width there is."""
        form = QFormLayout(box)
        if self.narrow:
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        return form

    def add_questions(self):
        """The values the command cannot run without (a target's asks)."""
        questions = [a for a in self.target.asks if a.name != "args"]
        if questions:
            box = QGroupBox("O que rodar")
            form = self.rows(box)
            for ask in questions:
                field = QComboBox(editable=True)
                field.addItems(list(ask.choices() if callable(ask.choices) else ask.choices))
                field.setCurrentText(ask.example)
                field.currentTextChanged.connect(self.refresh)
                field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                form.addRow(ask.label, field)
                self.answers[ask.name] = (ask, field)
            self.column.addWidget(box)

    def add_parameters(self):
        """A field for every parameter of every step."""
        suggested = next((a.example for a in self.target.asks if a.name == "args"), "")
        for number, step in enumerate(self.target.steps):
            found = parameters.read(step, suggested)
            self.steps.append(found)
            script, _ = parameters.script_of(step)
            title = script.name if script else step.argv[0]
            forms = {}
            for parameter in found:
                kind = self.KINDS[parameter.kind]
                if kind not in forms:
                    box = QGroupBox(f"{title}: {kind.lower()}" if len(self.target.steps) > 1 else kind)
                    forms[kind] = self.rows(box)
                    self.column.addWidget(box)
                field = self.make_field(parameter)
                note = parameter.help + (f" (padrão: {parameter.default})" if parameter.default and parameter.default != parameter.value else "")
                label = QLabel(parameter.name + (" *" if parameter.required else ""))
                label.setToolTip(note)
                forms[kind].addRow(label, field)
                if note.strip():
                    small = QLabel(note.strip(), wordWrap=True)
                    small.setStyleSheet(f"color: {GREY}")
                    forms[kind].addRow("", small)
                self.fields.append((number, parameter, field))

    def make_field(self, parameter):
        """The control that suits a parameter."""
        if parameter.type == "bool":
            field = QCheckBox(checked=parameter.value in ("true", "True"))
            field.toggled.connect(self.refresh)
        elif parameter.choices:
            field = QComboBox()
            given = parameter.required and parameter.value  # else empty: never pick one for the author
            field.addItems([*([] if given else [""]), *parameter.choices])
            field.setCurrentText(parameter.value or "")
            field.currentTextChanged.connect(self.refresh)
        else:
            field = QLineEdit(parameter.value or "", placeholderText=parameter.default or "não usado")
            field.textChanged.connect(self.refresh)
            if parameter.type == "text" and any(w in parameter.name.lower() for w in ("dir", "out", "file", "path", "db", "root", "src")):
                action = field.addAction(self.style().standardIcon(self.style().StandardPixmap.SP_DirOpenIcon),
                                         QLineEdit.ActionPosition.TrailingPosition)
                action.triggered.connect(lambda: self.browse(field, parameter.name.lower().endswith(("dir", "root", "src"))))
        return field

    def browse(self, field, folder):
        """Pick a file or a folder for a field."""
        path = (QFileDialog.getExistingDirectory(self, "Pasta", str(REPO)) if folder
                else QFileDialog.getOpenFileName(self, "Arquivo", str(REPO))[0])
        if path:
            field.setText(path)

    @staticmethod
    def text_of(field):
        """What a field says."""
        if isinstance(field, QCheckBox):
            return "true" if field.isChecked() else "false"
        return field.currentText() if isinstance(field, QComboBox) else field.text()

    @staticmethod
    def put(field, text):
        """Write a value in a field."""
        if isinstance(field, QCheckBox):
            field.setChecked(text in ("true", "True"))
        elif isinstance(field, QComboBox):
            field.setCurrentText(text or "")
        else:
            field.setText(text or "")

    def changes(self):
        """The values that differ from the command's own, as engine.py --change wants them."""
        result = {}
        for number, parameter, field in self.fields:
            text = self.text_of(field)
            if text != (parameter.value or ("false" if parameter.type == "bool" else "")):
                result.setdefault(str(number), []).append([parameter.kind, parameter.name, text or None])
        return result

    def use_original(self):
        """Back to the command's own values."""
        for _, parameter, field in self.fields:
            self.put(field, parameter.value)
        for ask, field in self.answers.values():
            field.setCurrentText(ask.example)
        self.trial.setChecked(False)
        self.terminal.setChecked(self.target.mode == "terminal")

    def use(self, values):
        """Fill the form with values() of another moment."""
        self.use_original()
        for number, parameter, field in self.fields:
            for kind, name, text in values["changes"].get(str(number), []):
                if (kind, name) == (parameter.kind, parameter.name):
                    self.put(field, text)
        for name, text in values["answers"].items():
            if name in self.answers:
                self.answers[name][1].setCurrentText(text)
        self.trial.setChecked(values.get("trial", False))
        self.terminal.setChecked(values.get("terminal", self.target.mode == "terminal"))

    def use_valid(self):
        """The values of the last run that ended well. A parameter that is gone since is left out; the panel says so."""
        entry = valid.load()[self.name]
        self.use({"changes": {str(n): step for n, step in enumerate(entry["steps"])}, "answers": entry["answers"], "trial": entry["trial"]})

    def values(self):
        """What the form says, to give back to use()."""
        return {"changes": self.changes(), "answers": {n: self.text_of(f) for n, (_, f) in self.answers.items()},
                "trial": self.trial.isChecked(), "terminal": self.terminal.isChecked()}

    def touched(self):
        """Whether something differs from the command's own values."""
        return bool(self.changes()) or any(self.text_of(f) != a.example for a, f in self.answers.values()) or self.trial.isChecked() or (
            self.terminal.isChecked() != (self.target.mode == "terminal"))

    def refresh(self, *_):
        """Show the command as it will run, or what is wrong with a value."""
        if not self.ready:
            return
        problems = self.problems = [f"{p.name} {problem}" for _, p, f in self.fields if (problem := parameters.check(p, self.text_of(f)))]
        lines = []
        for number, step in enumerate(self.target.steps):
            wanted = {(k, n): t for k, n, t in self.changes().get(str(number), [])}
            if not problems:
                argv, env = engine.fill(parameters.apply(step, self.steps[number], wanted),
                                        {n: self.text_of(f) for n, (_, f) in self.answers.items()} | {"args": ""})
                shown = [Path(a).name if a.startswith("/") else a for a in argv]
                lines.append("$ " + " ".join([*(f"{k}={v}" for k, v in env.items()), *shown]))
        self.command.setText("\n".join(problems or lines)[:1500])
        self.command.setStyleSheet(f"color: {RED if problems else GREY}")
        self.changed.emit()

    def arguments(self):
        """engine.py's arguments for these values."""
        changes, answers = self.changes(), {n: self.text_of(f) for n, (_, f) in self.answers.items()}
        result = [word for name, text in answers.items() for word in ("--set", f"{name}={text}")]
        result += [word for a in self.target.asks if a.name == "args" for word in ("--set", f"args={a.example}")]
        result += ["--change", json.dumps(changes)] if changes else []
        return result + (["--trial"] if self.trial.isChecked() else []) + (["--terminal"] if self.terminal.isChecked() else [])


class ValuesDialog(QDialog):
    """The form in a window of its own: for the commands that need a value when several run in a row."""

    def __init__(self, parent, name, target):
        """Wrap the form."""
        super().__init__(parent)
        self.setWindowTitle(f"{target.label}: parâmetros")
        self.resize(820, 640)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(descriptions.html(target.help), wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse))
        self.form = ValuesForm(name, target)
        layout.addWidget(self.form, 1)
        buttons = QDialogButtonBox()
        go = buttons.addButton("Rodar", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Pular", QDialogButtonBox.ButtonRole.RejectRole)
        self.form.changed.connect(lambda: go.setEnabled(not self.form.problems))
        go.setEnabled(not self.form.problems)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class SidePanel(QFrame):
    """Something about what was clicked: a title, a text that scrolls, and a foot that does not."""

    def __init__(self, close_help):
        """close_help: the tip of the ✕; with none there is no ✕, and the panel is always there."""
        super().__init__(frameShape=QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 4, 6)
        top = QHBoxLayout()
        self.title = QLabel(wordWrap=True)
        top.addWidget(self.title, 1)
        if close_help:
            close = QPushButton("✕", flat=True, clicked=self.hide, toolTip=close_help)
            close.setFixedWidth(28)
            top.addWidget(close, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        self.about = QLabel(wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse, alignment=Qt.AlignmentFlag.AlignTop)
        body = QWidget()
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 0, 6, 0)
        self.body.addWidget(self.about)
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)
        self.foot = QVBoxLayout()
        self.foot.setContentsMargins(0, 0, 4, 0)
        layout.addLayout(self.foot)
        self.setVisible(not close_help)

    def head(self, text):
        """Set the title."""
        self.title.setText(f"<span style='font-size: 15px'><b>{text}</b></span>")


class CommandPanel(SidePanel):
    """The values of the chosen command, and the button that runs it. What it does is said on the left of the window."""

    run = Signal(str, list)  # the command and engine.py's arguments
    edited = Signal(str)  # the command whose values were touched, or put back
    said = Signal(str)  # what a button just did

    def __init__(self):
        """Start hidden, with nothing chosen."""
        super().__init__("Fechar (Esc). Clicar em um comando abre de novo; o que foi preenchido fica guardado")
        self.form, self.kept = None, {}  # kept: {command: values} typed and not yet put back
        self.body.addStretch(1)
        row = QHBoxLayout()
        self.original = QPushButton("Valores originais", clicked=self.put_back,
                                    toolTip="Desfaz o que foi mudado aqui. Os arquivos já gerados não mudam")
        self.last = QPushButton("Última que funcionou", clicked=self.put_last,
                                toolTip="Os valores da última execução deste comando que terminou bem")
        for button in (self.original, self.last):
            row.addWidget(button)
        self.foot.addLayout(row)
        self.safe = QVBoxLayout()  # the form's "Só para experimentar"
        self.foot.addLayout(self.safe)
        self.go = QPushButton("▶  Rodar", clicked=self.start)
        self.go.setMinimumHeight(36)
        self.go.setStyleSheet(f"QPushButton:enabled {{ background: {GREEN}; color: white; font-weight: bold; border-radius: 4px; }}")
        self.foot.addWidget(self.go)

    # Its content

    def show_command(self, name, target):
        """Show a command, with the values typed for it before, if any."""
        self.head(target.label)
        self.about.hide()
        if self.form is None or self.form.name != name or self.form.target != target:
            if self.form is not None:
                for old in (self.form.trial, self.form):
                    old.hide()
                    old.deleteLater()
            try:
                self.form = ValuesForm(name, target, narrow=True)
            except (SyntaxError, ValueError) as error:  # a script that cannot be read cannot be filled in; its own run will say more
                self.form = None
                self.about.setText(f"<span style='color:{RED}'>Não consegui ler os parâmetros do script: {error}</span>")
                self.about.show()
                self.follow()
                return
            if name in self.kept:
                self.form.use(self.kept[name])
            self.form.changed.connect(self.follow)
            self.body.insertWidget(1, self.form)
            self.safe.addWidget(self.form.trial)
            self.form.trial.setVisible(bool(target.makes))
            self.scroll.verticalScrollBar().setValue(0)
        self.follow()

    def follow(self):
        """After a change: remember it, and allow only what can run."""
        self.go.setEnabled(self.form is not None and not self.form.problems)
        touched = self.form is not None and self.form.touched()
        self.original.setEnabled(touched)
        self.last.setEnabled(self.form is not None and self.form.name in valid.load())
        if self.form is None:
            return
        before = self.form.name in self.kept
        if touched:
            self.kept[self.form.name] = self.form.values()
        else:
            self.kept.pop(self.form.name, None)
        if before != touched:
            self.edited.emit(self.form.name)

    def put_back(self):
        """The command's own values again."""
        names = [name for step in self.form.changes().values() for _, name, _ in step]
        names += [ask.label for ask, field in self.form.answers.values() if self.form.text_of(field) != ask.example]
        self.form.use_original()
        self.said.emit((f"Voltou ao original: {', '.join(names)}." if names else "Tudo voltou ao original.") + " Os arquivos já gerados não mudaram.")

    def put_last(self):
        """The values of the last run that ended well."""
        self.form.use_valid()
        self.said.emit("Os valores da última vez que funcionou estão nos campos.")

    def start(self):
        """Run what is on the screen."""
        if self.go.isEnabled():
            self.run.emit(self.form.name, self.form.arguments())


class Description(SidePanel):
    """The left of the window: what was clicked last. With nothing clicked, what the open tab is for."""

    def __init__(self):
        """Always there; the divider beside it can close it."""
        super().__init__("")
        self.setMinimumWidth(230)
        self.resting = ("", "")

    def rest(self, title, text):
        """What to say while nothing is clicked."""
        self.resting = (title, text)
        self.show_text("", "")

    def show_text(self, title, text):
        """Show an explanation; with no title, what the tab is for."""
        title, text = (title, text) if title else self.resting
        self.head(title)
        self.about.setText(text)
        self.scroll.verticalScrollBar().setValue(0)


# ── The window ────────────────────────────────────────────────────────────────────────────────


class Window(QMainWindow):
    """The main window."""

    def __init__(self):
        """Read the repository and build the window."""
        super().__init__()
        self.setWindowTitle("Central da tese")
        self.groups, self.history, self.new = {}, {}, set()
        self.runner, self.scanner = Runner(), Worker()
        self.runner.line.connect(self.take_line)
        self.runner.started.connect(self.command_started)
        self.runner.ended.connect(self.command_ended)
        self.runner.empty.connect(self.queue_empty)
        self.scanner.done.connect(self.scanned)
        self.started = time.monotonic()
        self.total = self.finished = self.failed = 0
        central = QWidget()
        layout = QVBoxLayout(central)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.description = Description()
        self.split.addWidget(self.description)
        self.split.addWidget(self.build_tabs())
        self.split.setCollapsible(1, False)  # the description can be put away by the divider
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([330, 1170])
        layout.addWidget(self.split, 1)
        layout.addLayout(self.build_bottom())
        self.setCentralWidget(central)
        self.panel.run.connect(self.run_filled)
        self.panel.edited.connect(self.mark_edited)
        self.panel.said.connect(lambda text: self.runner.running() or self.status.setText(text))
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.close_boxes)
        QShortcut(QKeySequence.StandardKey.Refresh, self, self.scan)
        QShortcut(QKeySequence.StandardKey.Find, self, self.find)
        self.scan()

    # Layout

    def build_run(self):
        """The commands, and beside them the values of the chosen one over the output of what runs."""
        self.filter = QLineEdit(placeholderText="Procurar um comando (Ctrl+F)", clearButtonEnabled=True)
        self.filter.textChanged.connect(self.apply_filter)
        self.commands = QTreeWidget(columnCount=2, uniformRowHeights=True)
        self.commands.setHeaderLabels(["Comando", "Última vez"])
        self.commands.header().setStretchLastSection(False)
        self.commands.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.commands.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.commands.currentItemChanged.connect(self.describe)
        self.commands.itemClicked.connect(self.about_category)
        self.commands.itemClicked.connect(self.describe)  # also when the chosen one is clicked again after closing its panel
        self.commands.itemChanged.connect(self.box_changed)
        self.commands.itemDoubleClicked.connect(lambda item, _: item.data(0, ROLE) and self.start_chosen())
        top = QWidget()
        top.setMinimumWidth(250)
        column = QVBoxLayout(top)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.filter)
        column.addWidget(self.commands, 1)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Rodar marcados", clicked=self.run_ticked,
                                  toolTip="Um depois do outro. Se um falhar, os seguintes rodam assim mesmo"))
        row.addWidget(QPushButton("Desmarcar", clicked=self.untick))
        row.addStretch(1)
        row.addWidget(QPushButton("Atualizar (F5)", clicked=self.scan))
        column.addLayout(row)
        legend = QLabel(LEGEND, wordWrap=True)
        legend.setStyleSheet(f"color: {GREY}")
        column.addWidget(legend)
        self.panel = CommandPanel()
        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=50000, placeholderText="A saída do comando aparece aqui.")
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.work = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False)
        self.work.addWidget(self.panel)
        self.work.addWidget(self.log)
        self.work.setStretchFactor(1, 1)
        self.work.setSizes([400, 300])
        run = QSplitter(Qt.Orientation.Horizontal, childrenCollapsible=False)
        run.addWidget(top)
        run.addWidget(self.work)
        run.setStretchFactor(1, 1)
        run.setSizes([400, 700])
        return run

    def build_tabs(self):
        """The guide, the commands, the files, the parameters, the grid and the Raspberry Pi."""
        from grid_panel import GridPanel  # here, so that a problem with the grid files does not stop the window
        self.tabs = QTabWidget()
        self.run_tab = self.build_run()
        self.tabs.addTab(self.run_tab, "Execução")  # the guide's tab is put before it, below: it needs the grid's
        self.tabs.addTab(self.build_files(), "Arquivos")
        from parameters_panel import ParametersPanel
        self.parameters = ParametersPanel(lambda: {f"{g}:{t}": target.label for g, group in self.groups.items() for t, target in group.targets.items()},
                                          self.runner.running)
        self.parameters.explained.connect(self.description.show_text)
        self.parameters.saved_values.connect(lambda: self.status.setText("Parâmetros da tese salvos."))
        self.tabs.addTab(self.parameters, "Parâmetros")
        self.grid = GridPanel()
        self.grid.wanted.connect(lambda names: [self.run_one(name) for name in names])
        self.grid.explained.connect(self.description.show_text)
        self.grid.access.connect(lambda: self.open_settings("login"))
        self.tabs.addTab(self.grid, settings.cluster()["CLUSTER_NAME"])
        from pi_panel import PiPanel  # it takes its pieces from this file and from the grid's
        self.pi = PiPanel()
        self.pi.wanted.connect(lambda names: [self.run_one(name) for name in names])
        self.pi.access.connect(lambda: self.open_settings("raspberry"))
        self.tabs.addTab(self.pi, "Raspberry Pi")
        from guide_panel import GuidePanel
        self.guide = GuidePanel(self.grid)
        self.guide.run.connect(lambda name, arguments: self.enqueue(name, arguments, False))
        self.guide.settings_wanted.connect(self.open_settings)
        self.guide.show_file.connect(self.show_result)
        self.guide.see_output.connect(lambda: self.tabs.setCurrentWidget(self.run_tab))
        self.guide.see_grid.connect(lambda: self.tabs.setCurrentWidget(self.grid))
        self.runner.line.connect(self.guide.take_line)
        self.runner.ended.connect(self.guide.command_ended)
        self.tabs.insertTab(0, self.guide, "Guia")
        self.tabs.setCurrentWidget(self.guide if self.guide_first() else self.run_tab)
        self.tabs.currentChanged.connect(self.tab_changed)
        self.tab_changed(0)
        return self.tabs

    @staticmethod
    def guide_first():
        """Open at the guide for who never ran anything here, and for who is in the middle of it."""
        try:
            return bool(guide_state.load()["way"]) or not engine.read_history()
        except guide_state.StateError:
            return True  # the guide says what to do about it

    def show_result(self, path):
        """Show a file in the Arquivos tab, for the guide."""
        self.tabs.setCurrentWidget(self.files_tab)
        self.files.setCurrentItem(None)
        self.preview.show_file(path)

    def tab_changed(self, _index):
        """Say what the tab is for; while the grid is not shown its width must not widen the window."""
        self.description.rest(*self.about_tab())
        policy = QSizePolicy.Policy.Preferred if self.tabs.currentWidget() is self.grid else QSizePolicy.Policy.Ignored
        self.grid.setSizePolicy(policy, QSizePolicy.Policy.Preferred)
        if self.tabs.currentWidget() is self.grid:
            self.grid.shown()
        if self.tabs.currentWidget() is self.parameters:
            self.parameters.shown()
        if self.tabs.currentWidget() is self.run_tab and self.chosen():
            self.describe()
        self.pi.shown() if self.tabs.currentWidget() is self.pi else self.pi.hidden()
        if self.tabs.currentWidget() is self.guide:
            self.guide.refresh()

    def about_tab(self):
        """(title, text) of the open tab, for the left of the window."""
        tab = next(name for name, widget in (("guide", self.guide), ("run", self.run_tab), ("files", self.files_tab), ("parameters", self.parameters),
                                             ("grid", self.grid), ("pi", self.pi)) if widget is self.tabs.currentWidget())
        return self.tabs.tabText(self.tabs.currentIndex()), explain.as_paragraphs(explain.TABS[tab], BLUE)

    def find(self):
        """Ctrl+F: the search of the open tab, or the one of the commands."""
        own = {self.parameters: self.parameters.filter, self.files_tab: self.file_filter}.get(self.tabs.currentWidget())
        if own is None:
            self.tabs.setCurrentWidget(self.run_tab)
        (own or self.filter).setFocus()

    def build_files(self):
        """The files the commands wrote, beside a preview of the selected one."""
        self.files = QTreeWidget(columnCount=2, uniformRowHeights=True)
        self.files.setHeaderLabels(["Arquivo", "Data"])
        self.files.header().setStretchLastSection(False)
        self.files.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.files.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.files.currentItemChanged.connect(lambda item, _: self.preview.show_file(self.path_of(item)))
        self.files.itemClicked.connect(self.about_file)
        self.files.itemDoubleClicked.connect(lambda item, _: self.path_of(item) and open_outside(self, self.path_of(item)))
        self.file_filter = QLineEdit(placeholderText="Procurar um arquivo", clearButtonEnabled=True)
        self.file_filter.textChanged.connect(lambda text: self.filter_tree(self.files, text))
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.file_filter)
        column.addWidget(self.files, 1)
        self.preview = Preview()
        files = QSplitter(Qt.Orientation.Horizontal, childrenCollapsible=False)
        files.addWidget(left)
        files.addWidget(self.preview)
        files.setStretchFactor(1, 1)
        files.setSizes([500, 570])
        self.files_tab = files
        return files

    def build_bottom(self):
        """Progress, status, and the stop button."""
        row = QHBoxLayout()
        self.progress = QProgressBar(maximum=1, value=0, visible=False)  # only while something runs, and until the next look
        self.progress.setFormat("%v de %m")
        self.progress.setMaximumWidth(220)
        self.status = QLabel("Lendo o repositório…")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.stop_button = QPushButton("Parar", clicked=self.stop, enabled=False,
                                       toolTip="Para o comando e esquece os que esperam a vez. Os arquivos que ele já gravou ficam, "
                                               "mas o último pode estar incompleto")
        row.addWidget(self.progress)
        row.addWidget(self.status, 1)
        self.settings_button = QPushButton("Configurações…", clicked=self.open_settings)
        row.addWidget(self.settings_button)
        row.addWidget(self.stop_button)
        return row

    # Reading the repository

    def changeEvent(self, event):
        """Look for new scripts when the window gets the focus back."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and self.groups:
            self.scan()

    def scan(self):
        """Read the commands and the files again, outside the window's thread."""
        import settings_dialog  # here: it needs this file

        def work():
            discovery.forget()
            groups = discovery.groups()
            valid.seed(groups)  # a command seen for the first time starts with the values it has now
            return groups, engine.read_history(), catalogue.media(groups), sum(settings_dialog.pending().values())
        self.scanner.start(work)

    def scanned(self, result, error):
        """Show what the scan found."""
        if error is not None:
            self.status.setText(f"Não consegui ler o repositório: {error}")
            return
        groups, history, media, missing = result
        self.settings_button.setText(f"Configurações ({missing} pendente{'s' if missing > 1 else ''})…" if missing else "Configurações…")
        self.settings_button.setStyleSheet(f"color: {RED}" if missing else "")
        names = {f"{g}:{t}" for g, group in groups.items() for t in group.targets}
        seen = read_json(SEEN, None)
        if seen is None:  # the first time everything is new, which would say nothing
            write_json(SEEN, sorted(names))
            seen = names
        self.new = names - set(seen)
        first = not self.groups
        changed = groups != self.groups
        self.groups, self.history = groups, history
        if changed:
            self.draw_commands()
        self.draw_history()
        self.draw_files(media)
        if self.new:
            self.status.setText("1 comando novo na lista, marcado com ●" if len(self.new) == 1 else
                                f"{len(self.new)} comandos novos na lista, marcados com ●")
        elif first:
            self.status.setText("Pronto.")

    def draw_commands(self):
        """Fill the tree of commands, keeping the ticks, the open groups and the choice."""
        self.commands.blockSignals(True)
        old = self.chosen()
        ticked, open_groups = set(self.ticked()), {self.commands.topLevelItem(i).text(0) for i in range(self.commands.topLevelItemCount())
                                                   if self.commands.topLevelItem(i).isExpanded()}
        first = self.commands.topLevelItemCount() == 0
        self.commands.clear()
        for number, category in enumerate(menu.categories(self.groups)):
            branch = QTreeWidgetItem(self.commands, [category.label])
            branch.setToolTip(0, category.about)
            branch.setExpanded(category.label in open_groups or (first and number == 0))
            for name in category.commands:
                target = self.target(name)
                leaf = QTreeWidgetItem(branch, [self.name_in_list(name)])
                leaf.setData(0, ROLE, name)
                leaf.setData(0, FOUND_BY, target.help.split("\n")[0])
                leaf.setToolTip(0, descriptions.html(target.help))
                if not target.endless:
                    leaf.setCheckState(0, CHECKED if name in ticked else UNCHECKED)
                if name in self.new:
                    leaf.setForeground(0, QColor(ORANGE))
                    branch.setExpanded(True)
                if name == old:
                    self.commands.setCurrentItem(leaf)
            self.draw_group_box(branch)
        self.commands.blockSignals(False)
        self.apply_filter(self.filter.text())

    @staticmethod
    def boxes(branch):
        """The rows of a group that have a box."""
        rows = (branch.child(i) for i in range(branch.childCount()))
        return [row for row in rows if row.data(0, Qt.ItemDataRole.CheckStateRole) is not None]

    def draw_group_box(self, branch):
        """A group's box: ticked when all of its commands are, half ticked when some are."""
        states = [row.checkState(0) == CHECKED for row in self.boxes(branch)]
        if states:
            branch.setCheckState(0, CHECKED if all(states) else Qt.CheckState.PartiallyChecked if any(states) else UNCHECKED)

    def box_changed(self, item, column):
        """A box was clicked: a group's box sets those of its commands (only the ones in view, when filtered)."""
        if column != 0:
            return
        self.commands.blockSignals(True)
        if item.parent() is None:
            for row in self.boxes(item):
                if not row.isHidden():
                    row.setCheckState(0, item.checkState(0))
            self.draw_group_box(item)
        else:
            self.draw_group_box(item.parent())
        self.commands.blockSignals(False)

    def leaves(self):
        """Every command's row."""
        for i in range(self.commands.topLevelItemCount()):
            branch = self.commands.topLevelItem(i)
            yield from (branch.child(j) for j in range(branch.childCount()))

    def draw_history(self):
        """Write when each command last ran, green or red."""
        self.commands.blockSignals(True)
        for leaf in self.leaves():
            last = self.history.get(leaf.data(0, ROLE))
            leaf.setText(1, f"{'✓' if last['ok'] else '✗'} {when(last['at'])}" if last else "")
            leaf.setForeground(1, QColor((GREEN if last["ok"] else RED) if last else GREY))
        self.commands.blockSignals(False)
        if self.panel.isVisible():
            self.describe()

    @staticmethod
    def filter_tree(tree, text):
        """Show only the rows whose text, description or category has every word typed."""
        words = text.lower().split()

        def visit(item, above):
            line = f"{above} {item.text(0)} {item.data(0, ROLE) or ''} {item.data(0, FOUND_BY) or ''}".lower()
            below = [visit(item.child(i), line) for i in range(item.childCount())]
            shown = any(below) if item.childCount() else all(w in line for w in words)
            item.setHidden(not shown)
            if words and shown and item.childCount():
                item.setExpanded(True)
            return shown
        for i in range(tree.topLevelItemCount()):
            visit(tree.topLevelItem(i), "")

    def apply_filter(self, text):
        """Filter the commands."""
        self.filter_tree(self.commands, text)

    # The chosen command

    def chosen(self):
        """The name of the selected command, or None."""
        item = self.commands.currentItem()
        return item.data(0, ROLE) if item else None

    def target(self, name):
        """The Target of a command's name."""
        group, _, key = name.partition(":")
        return self.groups[group].targets[key]

    def about_category(self, item, *_):
        """Say what a clicked category is for."""
        if item.parent() is None:
            self.description.show_text(item.text(0), item.toolTip(0))

    def describe(self, *_):
        """Show the selected command: what it does on the left, and its values over the output."""
        name = self.chosen()
        if name is None:
            self.panel.hide()
            return
        target, last = self.target(name), self.history.get(name)
        lines = [descriptions.html(target.help)]
        lines += [f"Duração: {target.cost}"] if target.cost else []
        lines += [f"<span style='color:{ORANGE}'>Pede confirmação: {target.confirm}</span>"] if target.confirm else []
        for need in target.needs:
            need = need if isinstance(need, Need) else NEEDS[need]
            ok, found = need.check()
            lines += [] if ok else [f"<span style='color:{RED}'>{need.label}: {found}. Resolver: {need.fix.replace('<', '&lt;')}</span>"]
        lines += [f"<span style='color:{RED}'>Não existe mais: {a}</span>" for a in discovery.gone(target)]
        if last:
            lines.append(f"Última vez: {when(last['at'])}, {last['seconds']:.0f} s, {'deu certo' if last['ok'] else 'falhou'}")
        lines.append(self.about_valid(name, target))
        lines += [f"<span style='color:{GREY}'>Arquivo: {target.source}</span>"] if target.source else []
        lines.append(f"<span style='color:{GREY}'>No terminal: run.sh {name}</span>")
        if self.tabs.currentWidget() is self.run_tab:
            self.description.show_text(target.label, "<br>".join(line for line in lines if line))
        self.panel.show_command(name, target)
        self.panel.show()

    def about_valid(self, name, target):
        """What is kept of the last run that ended well, and where it differs from the values of now."""
        entry = valid.load().get(name)
        if entry is None:
            return ""
        ran = entry["from"] == "run"
        what = f"Valores da última vez que funcionou, em {when(entry['at'])}" if ran else f"Valores anotados em {when(entry['at'])}, antes de uma mudança no script"
        try:
            found = valid.differences(target, entry)
        except (SyntaxError, ValueError, OSError):  # the panel already says that the script cannot be read
            return ""
        if not found:  # nothing to warn of
            return f"{what}: iguais aos de agora" if ran else ""
        shown = [f"{n} era {then or 'vazio'}" + (" e não existe mais" if now is None else f", agora é {now or 'vazio'}") for n, then, now in found[:4]]
        text = "; ".join(shown) + (f"; e mais {len(found) - 4}" if len(found) > 4 else "")
        return f"<span style='color:{ORANGE}'>{what}: {text.replace('<', '&lt;')}</span>"

    def close_boxes(self):
        """Put away the values of the command, and what was explained."""
        self.panel.hide()
        self.description.show_text("", "")

    def mark_edited(self, name):
        """A pencil beside the commands whose values were changed and will run changed."""
        self.commands.blockSignals(True)
        for leaf in self.leaves():
            if leaf.data(0, ROLE) == name:
                leaf.setText(0, self.name_in_list(name))
        self.commands.blockSignals(False)

    def name_in_list(self, name):
        """A command's name with its marks."""
        return ("✎ " if name in self.panel.kept else "") + ("● " if name in self.new else "") + self.target(name).label

    # Running

    def ticked(self):
        """The names of the ticked commands, in the order of the list."""
        return [leaf.data(0, ROLE) for leaf in self.leaves() if leaf.checkState(0) == CHECKED]

    def untick(self):
        """Untick everything."""
        for leaf in self.leaves():
            if leaf.checkState(0) == CHECKED:
                leaf.setCheckState(0, UNCHECKED)

    def agreed(self, target):
        """Ask before a long command or one that changes something elsewhere."""
        return not target.confirm or QMessageBox.question(
            self, target.label, f"{target.confirm}\n\nRodar mesmo assim?") == QMessageBox.StandardButton.Yes

    def start_chosen(self):
        """A double click: run the chosen command as its panel shows it, unless a value has to be confirmed there first."""
        self.describe()
        if self.target(self.chosen()).asks:
            self.panel.go.setFocus()
        else:
            self.panel.start()

    def run_filled(self, name, arguments):
        """Run what the panel shows."""
        if self.agreed(self.target(name)):
            self.enqueue(name, arguments)

    def run_one(self, name):
        """Run a command with the values typed for it, or its own; ask for them first when it cannot run without."""
        target = self.target(name)
        if name in self.panel.kept and self.agreed(target):
            form = ValuesForm(name, target)
            form.use(self.panel.kept[name])
            self.enqueue(name, form.arguments())
        elif name not in self.panel.kept and target.asks:
            self.run_with_values(name)
        elif name not in self.panel.kept and self.agreed(target):
            self.enqueue(name, [])

    def run_with_values(self, name):
        """Open the form of a command, then run it."""
        target = self.target(name)
        try:
            dialog = ValuesDialog(self, name, target)
        except (SyntaxError, ValueError) as error:
            QMessageBox.critical(self, target.label, f"Não consegui ler os parâmetros do script: {error}")
            return
        if dialog.exec() == QDialog.DialogCode.Accepted and self.agreed(target):
            self.enqueue(name, dialog.form.arguments())

    def run_ticked(self):
        """Run every ticked command, one after the other; those that need values show their form first."""
        names = self.ticked()
        if not names:
            QMessageBox.information(self, "Nada marcado", "Marque pelo menos um comando na lista.")
            return
        asking = sum(bool(self.target(n).asks) for n in names)
        if len(names) > 5 and QMessageBox.question(
                self, "Rodar marcados", f"Rodar {len(names)} comandos, um depois do outro?" + (
                    f"\n{asking} deles mostram antes um formulário; Cancelar no formulário pula o comando." if asking else "")
                ) != QMessageBox.StandardButton.Yes:
            return
        for name in names:
            self.run_one(name)

    def enqueue(self, name, arguments, show=True):
        """Put a command in the queue and show the output (the guide stays where it is and shows the last line)."""
        if name in self.new:  # it has been used: no longer new
            write_json(SEEN, sorted({*read_json(SEEN, []), name}))
        if not self.runner.running() and not self.runner.queue:
            self.log.clear()
            self.total = self.finished = self.failed = self.stopped = 0
            self.wrong = []  # the names of those that failed
            self.progress.setPalette(self.palette())
            self.progress.show()
            self.started, self.began = time.monotonic(), int(time.time())
        self.total += 1
        self.progress.setMaximum(self.total)
        self.progress.setValue(self.finished)
        self.stop_button.setEnabled(True)
        if show:
            self.tabs.setCurrentWidget(self.run_tab)
        self.runner.add(name, arguments)
        self.command_started(self.runner.current)  # again: there may be one more waiting now

    def take_line(self, line):
        """Show a line of output in the colour its beginning asks for."""
        if line.startswith((">>", "$ ")):
            self.write(line, BLUE if line.startswith(">>") else GREY, line.startswith(">>"))
        elif line.startswith("ok "):
            self.write(line, GREEN, True)
        elif line.startswith("FALHOU"):
            self.write(line, RED, True)
        else:
            self.write(line)

    def write(self, text, colour=None, bold=False):
        """Append a line, keeping the end in view unless the author scrolled up."""
        bar = self.log.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        form = QTextCharFormat()
        if colour:
            form.setForeground(QColor(colour))
        form.setFontWeight(700 if bold else 400)
        cursor = self.log.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(("" if self.log.document().isEmpty() else "\n") + text, form)
        if follow:
            bar.setValue(bar.maximum())

    def command_started(self, name):
        """Say what is running, and what a failure would do to the others."""
        several = f" ({self.finished + 1} de {self.total}; se um falhar, os outros rodam assim mesmo)" if self.total > 1 else ""
        self.status.setText(f"Rodando: {self.target(name).label}…{several}")

    def stop(self):
        """Stop what is running; after a minute there is something to lose, so ask."""
        if time.monotonic() - self.started < 60 or QMessageBox.question(
                self, "Parar", "Parar o comando e esquecer os que esperam a vez?\n\nOs arquivos que ele já gravou ficam, mas o último pode estar "
                "incompleto.") == QMessageBox.StandardButton.Yes:
            self.runner.stop()

    def command_ended(self, name, code):
        """Count a finished command."""
        self.finished += 1
        self.failed += code > 0
        self.wrong += [self.target(name).label] if code > 0 else []
        self.stopped += code < 0
        self.progress.setValue(self.finished)
        if code:
            colours = self.progress.palette()
            colours.setColor(QPalette.ColorRole.Highlight, QColor(RED))
            self.progress.setPalette(colours)
        if code < 0:
            self.write(f"{name}: parado a pedido. Os arquivos que ele já gravou ficaram; o último pode estar incompleto.", RED, True)

    def wrote_files(self):
        """Whether a command of this queue wrote files. Only of the commands that declare theirs can this be known."""
        return any(run["at"] >= self.began and run["files"] for run in engine.read_history().values())

    def queue_empty(self):
        """Everything asked for has ended."""
        self.stop_button.setEnabled(False)
        seconds = time.monotonic() - self.started
        if self.stopped:
            text = "Parado a pedido."
        elif self.failed:
            text = ("O comando falhou. O motivo está nas últimas linhas da aba Execução." if self.finished == 1 else
                    f"Falhou: {', '.join(self.wrong)} ({self.failed} de {self.finished}). O motivo está na aba Execução, antes da linha FALHOU.")
        else:
            text = f"Concluído em {seconds:.0f} s. " + ("O que foi gerado está na aba Arquivos." if self.wrote_files()
                                                         else "A resposta está na aba Execução.")
        self.status.setText(text)
        self.scan()
        if self.grid.answer:  # an install or new tables move the steps of the grid tab
            self.grid.update_status()

    def open_settings(self, tab=""):
        """Open the settings, at the first tab where something is missing unless one is asked for."""
        import settings_dialog
        missing = settings_dialog.pending()
        settings_dialog.SettingsDialog(self, tab or next((t for t, n in missing.items() if n), "login")).exec()
        self.grid.settings_changed()
        self.pi.refresh()
        self.guide.refresh()
        self.tabs.setTabText(self.tabs.indexOf(self.grid), settings.cluster()["CLUSTER_NAME"])
        self.scan()

    # Files

    def about_file(self, item, *_):
        """Say where a clicked file comes from, or what a clicked command or category makes."""
        path, above = self.path_of(item), item.parent() if self.path_of(item) else item
        maker = next((target for group in self.groups.values() for target in group.targets.values() if above and target.label == above.text(0)), None)
        if maker is None and path is not None:
            name = next((n for n, run in self.history.items() if str(path.relative_to(REPO)) in run.get("files", [])), None)
            maker = self.target(name) if name and name.partition(":")[2] in self.groups.get(name.partition(":")[0], Group("", {})).targets else None
        rows = [("Pasta", str(path.parent.relative_to(REPO))), ("Data", when(path.stat().st_mtime))] if path and path.is_file() else []
        text = explain.as_paragraphs(rows, BLUE)
        if maker:
            text += explain.as_paragraphs([("Gerado pelo comando", maker.label)], BLUE) + descriptions.html(maker.help)
        elif path is None:
            return self.description.show_text("", "")
        self.description.show_text(path.name.replace("_", "_\u200b") if path else maker.label, text)  # a long name may break its line after each _

    def draw_files(self, media):
        """List the files by command, newest run first on top, keeping the selected one."""
        keep = self.path_of(self.files.currentItem())
        opened = {self.files.topLevelItem(i).text(0) for i in range(self.files.topLevelItemCount()) if self.files.topLevelItem(i).isExpanded()}
        first = self.files.topLevelItemCount() == 0
        self.files.blockSignals(True)
        self.files.clear()
        recent = sorted(self.history.items(), key=lambda item: -item[1]["at"])[:15]
        latest = list(dict.fromkeys(REPO / f for _, h in recent for f in h.get("files", [])[:40]))
        self.add_files("Gerados por último", {"": [p for p in latest if p.is_file()]}, keep, first or "Gerados por último" in opened)
        for category in menu.categories(self.groups):
            targets = [self.target(name) for name in category.commands]
            made = {target.label: written(target) for target in targets if target.makes}
            self.add_files(category.label, made, keep, category.label in opened)
        for label, paths in media.items():
            self.add_files(label, {"": paths}, keep, label in opened)
        self.files.blockSignals(False)
        self.filter_tree(self.files, self.file_filter.text())
        if self.files.currentItem() is None or keep is None:
            self.preview.show_file(None)
        else:
            self.preview.show_file(keep)

    def add_files(self, label, sections, keep, expanded):
        """Add a branch of files; sections with a name get a row of their own."""
        sections = {name: paths for name, paths in sections.items() if paths}
        if not sections:
            return
        branch = QTreeWidgetItem(self.files, [label])
        for name, paths in sections.items():
            parent = QTreeWidgetItem(branch, [name]) if name else branch
            for path in paths:
                item = QTreeWidgetItem(parent, [path.name, when(path.stat().st_mtime)])
                item.setData(0, ROLE, str(path))
                item.setToolTip(0, str(path.relative_to(REPO)))
                if path == keep and self.files.currentItem() is None:
                    self.files.setCurrentItem(item)
        branch.setExpanded(expanded)

    @staticmethod
    def path_of(item):
        """The file a row stands for, or None."""
        value = item.data(0, ROLE) if item else None
        return Path(value) if value else None

    def closeEvent(self, event):
        """Ask before closing during a run. Jobs on the grid go on in any case."""
        if self.runner.running():
            if QMessageBox.question(self, "Comando em andamento", "Parar o comando e fechar?") != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.runner.stop()
        elif not self.parameters.may_close():
            event.ignore()
            return
        self.preview.picture.stop()
        event.accept()


def application():
    """The Qt application, with the desktop's light or dark colours."""
    if os.environ.get("QT_STYLE_OVERRIDE", "").lower() not in {"", *(k.lower() for k in QStyleFactory.keys())}:  # noqa: SIM118 -- a Qt list
        del os.environ["QT_STYLE_OVERRIDE"]  # a style this Qt does not have
    QApplication.setStyle("Fusion")
    app = QApplication(sys.argv)
    app.setApplicationName("Central da tese")
    if desktop_is_dark():
        app.setPalette(dark_palette())
        app.setStyleSheet(DARK_BOXES)
    return app


def main():
    """Open the window."""
    settings.apply()
    app = application()
    window = Window()
    window.resize(1500, 900)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
