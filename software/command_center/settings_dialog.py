"""The settings window: which grid and what it is like, its login, the Raspberry Pi, the data bases, and the programs this machine needs.

settings.py reads, checks and writes everything; this file only shows it. No password is ever shown: the
field is empty, and leaving it empty keeps the one in the file.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QPushButton, QScrollArea, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import catalogue
import descriptions
import flow_view
import grid
import gui
import raspberry
import settings

ROLE = Qt.ItemDataRole.UserRole
TABS = ("grid", "login", "raspberry", "bases", "programs")


def program_rows():
    """[(name, whether it is there, what was found, how to get it)] of what the commands need, except the login and the bases."""
    rows = []
    for key, need in catalogue.NEEDS.items():
        if key not in ("grid", "raspberry", "coretto", "biomex"):
            there, found = need.check()
            rows.append((need.label, there, found, need.fix))
    return rows


def base_rows():
    """[(file, name, what needs it, whether it has to be here, whether it is)]."""
    return [(*base, (settings.DATABASES / base[0]).exists()) for base in settings.BASES]


def pending():
    """{tab: how many things are missing there}."""
    described = settings.cluster()
    return {"grid": int(settings.UNDECIDED in described.values()), "login": int(bool(settings.login_problem())),
            "raspberry": int(bool(settings.raspberry_pi.problem())), "bases": sum(needed and not there for *_, needed, there in base_rows()),
            "programs": sum(not there for _, there, *_ in program_rows())}


def note(text):
    """A paragraph of explanation."""
    label = QLabel(text, wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setStyleSheet("font-size: 12px")
    return label


class SettingsDialog(QDialog):
    """Everything that can be set, on five tabs; a red dot marks the tab where something is missing."""

    def __init__(self, parent=None, tab="login"):
        """Build the tabs with the values of now."""
        super().__init__(parent)
        self.setWindowTitle("Configurações")
        self.resize(860, 680)
        self.fields, self.described, self.worker, self.asking = {}, {}, gui.Worker(), ""
        self.worker.done.connect(self.answered)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        for page, title in ((self.build_grid(), "Grid"), (self.build_login(), "Acesso ao grid"),
                            (self.build_raspberry(), "Raspberry Pi"), (self.build_bases(), "Bases de dados"),
                            (self.build_programs(), "Programas desta máquina")):
            self.tabs.addTab(page, title)
        self.tabs.setCurrentIndex(TABS.index(tab))
        layout.addWidget(self.tabs, 1)
        self.message = QLabel(wordWrap=True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Salvar", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Fechar", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.show_cluster()
        self.show_raspberry()
        self.draw()

    # The tabs

    def field(self, form, name):
        """A text field for a setting, with its explanation under it."""
        setting = settings.SETTINGS[name]
        edit = self.fields[name] = QLineEdit(settings.load()[name], placeholderText=setting.default or "automático")
        form.addRow(setting.label, edit)
        form.addRow("", note(setting.help))
        return edit

    def build_login(self):
        """The file, the user and the password or key, and a button to try them."""
        page = QWidget()
        form = QFormLayout(page)
        self.whose = QLabel()
        form.addRow("Grid", self.whose)
        path = self.field(form, "login_file")
        self.with_finder(path, self.pick_file)
        path.editingFinished.connect(self.show_login)
        self.user = QLineEdit()
        self.auth = QComboBox()
        self.auth.addItem("com senha", "password")
        self.auth.addItem("com chave ssh", "key")
        self.password = QLineEdit(echoMode=QLineEdit.EchoMode.Password)
        self.key = QLineEdit(placeholderText="a que o ssh escolher")
        self.with_finder(self.key, self.pick_key)
        form.addRow("Usuário", self.user)
        form.addRow("Entrar", self.auth)
        form.addRow("Senha", self.password)
        form.addRow("Arquivo da chave", self.key)
        self.auth.currentIndexChanged.connect(lambda: [form.setRowVisible(self.password, self.auth.currentData() == "password"),
                                                       form.setRowVisible(self.key, self.auth.currentData() == "key")])
        form.setRowVisible(self.key, False)
        row = QHBoxLayout()
        self.try_button = QPushButton("Salvar e testar o acesso", clicked=self.try_login)
        row.addWidget(self.try_button)
        self.result = QLabel(wordWrap=True)
        row.addWidget(self.result, 1)
        form.addRow("", row)
        form.addRow("", note("O teste entra no grid uma vez. Se a senha estiver errada, não tente muitas vezes: depois de alguns erros, há grids que bloqueiam o endereço "
                             "desta máquina por um tempo."))
        return page

    def build_raspberry(self):
        """The address, the user and the password or key of the device, and a button to try them."""
        page = QWidget()
        form = QFormLayout(page)
        form.addRow(note("O aparelho onde se mede quanto tempo uma autenticação demora. Ele precisa estar ligado, na mesma rede desta máquina, e "
                         "com o acesso por SSH ativado. A tese mede no Raspberry Pi 3 Model B ou B+."))
        self.pi_host = QLineEdit(placeholderText="por exemplo 192.168.0.10")
        self.pi_user = QLineEdit()
        self.pi_auth = QComboBox()
        self.pi_auth.addItem("com senha", "password")
        self.pi_auth.addItem("com a chave ssh desta conta, sem senha", "key")
        self.pi_password = QLineEdit(echoMode=QLineEdit.EchoMode.Password)
        for label, field in (("Endereço IP", self.pi_host), ("Usuário", self.pi_user), ("Entrar", self.pi_auth), ("Senha", self.pi_password)):
            form.addRow(label, field)
        self.pi_auth.currentIndexChanged.connect(lambda: form.setRowVisible(self.pi_password, self.pi_auth.currentData() == "password"))
        row = QHBoxLayout()
        self.pi_button = QPushButton("Salvar e testar o acesso", clicked=self.try_raspberry)
        row.addWidget(self.pi_button)
        self.pi_result = QLabel(wordWrap=True)
        row.addWidget(self.pi_result, 1)
        form.addRow("", row)
        form.addRow("", note(f"Fica em {settings.raspberry_pi.LOGIN}, fora do repositório, e só você pode ler. O teste entra no aparelho uma vez, e "
                             "por isso não é feito durante uma medição."))
        return page

    def with_finder(self, edit, action):
        """A folder icon in a field, to look for its file."""
        find = edit.addAction(self.style().standardIcon(self.style().StandardPixmap.SP_DirOpenIcon), QLineEdit.ActionPosition.TrailingPosition)
        find.setToolTip("Escolher o arquivo")
        find.triggered.connect(action)

    def build_grid(self):
        """Which grid, what it is like, and what this machine does with it."""
        page = QWidget()
        column = QVBoxLayout(page)
        top = QHBoxLayout()
        self.which = QComboBox()
        for name in settings.clusters():
            self.which.addItem(f"{settings.cluster(name)['CLUSTER_NAME']}  ({name}.env)", name)
        self.which.setCurrentIndex(self.which.findData(settings.load()["cluster"]))
        self.which.currentIndexChanged.connect(self.show_cluster)
        top.addWidget(QLabel("Grid onde os trabalhos rodam"))
        top.addWidget(self.which, 1)
        top.addWidget(QPushButton("Outro grid…", clicked=self.new_cluster, toolTip="Descrever um grid que ainda não está na lista. Serve qualquer um que use o Slurm."))
        self.examine_button = QPushButton("Salvar e examinar", clicked=self.examine, toolTip="Entra no grid, vê o que ele tem e compara com o que está escrito aqui")
        top.addWidget(self.examine_button)
        column.addLayout(top)
        self.found = QLabel(wordWrap=True, visible=False, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        inside = QWidget()
        rows = QVBoxLayout(inside)
        rows.addWidget(self.found)
        like = QGroupBox("Como ele é (vai para o git: não tem usuário nem senha)")
        form = QFormLayout(like)
        for key, (label, text) in settings.CLUSTER_WORDS.items():
            if key == "CLUSTER_STAGER":
                edit = QComboBox()
                edit.addItems(["own", "job-nanny"])
            else:
                edit = QLineEdit()
            self.described[key] = edit
            form.addRow(label, edit)
            form.addRow("", note(text))
        rows.addWidget(like)
        here = QGroupBox("O que esta central faz com ele")
        form = QFormLayout(here)
        for name in ("thesis_folder", "paper_folder", "build_cpus", "update_minutes"):
            self.field(form, name)
        rows.addWidget(here)
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setWidget(inside)
        column.addWidget(scroll, 1)
        return page

    def build_bases(self):
        """Which bases are here, and how to point at them when they are somewhere else."""
        page = QWidget()
        column = QVBoxLayout(page)
        column.addWidget(note(f"Todos os programas procuram as bases em {settings.DATABASES}. O lugar é fixo porque os perfis da tese o citam, "
                              "nesta máquina e no grid. Se as bases estiverem em outra pasta, a central cria aqui um atalho para ela."))
        self.bases = QTreeWidget(columnCount=3, rootIsDecorated=False)
        self.bases.setHeaderLabels(["Base", "Situação", "Serve para"])
        self.bases.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        column.addWidget(self.bases, 1)
        self.link_button = QPushButton("As bases estão em outra pasta…", clicked=self.link)
        row = QHBoxLayout()
        row.addWidget(self.link_button)
        row.addWidget(note("Para baixar e conferir as bases: software/nn/.wiki/Guides/Data-Bases.md"), 1)
        column.addLayout(row)
        return page

    def build_programs(self):
        """What is installed, and the command that installs what is not."""
        page = QWidget()
        column = QVBoxLayout(page)
        form = QFormLayout()
        terminal = self.fields["terminal"] = QComboBox(editable=True)
        terminal.addItem("")
        terminal.addItems([n for n in ("kitty", "alacritty", "foot", "konsole", "gnome-terminal", "xterm") if catalogue.shutil.which(n)])
        terminal.setCurrentText(settings.load()["terminal"])
        form.addRow(settings.SETTINGS["terminal"].label, terminal)
        form.addRow("", note(settings.SETTINGS["terminal"].help))
        column.addLayout(form)
        self.programs = QTreeWidget(columnCount=3, rootIsDecorated=False)
        self.programs.setHeaderLabels(["Do que os comandos precisam", "Situação", "Como instalar"])
        self.programs.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.programs.itemSelectionChanged.connect(lambda: self.copy_button.setEnabled(bool(self.programs.selectedItems())))
        column.addWidget(self.programs, 1)
        row = QHBoxLayout()
        self.copy_button = QPushButton("Copiar o comando de instalação", enabled=False, clicked=lambda: QApplication.clipboard().setText(
            self.programs.selectedItems()[0].data(0, ROLE)))
        row.addWidget(self.copy_button)
        row.addWidget(QPushButton("Verificar de novo", clicked=self.draw))
        row.addStretch(1)
        column.addLayout(row)
        return page

    # Showing

    def draw(self):
        """Fill the lists and mark the tabs where something is missing."""
        good, bad, idle = (flow_view.dot(c) for c in (gui.GREEN, gui.RED, gui.GREY))
        self.bases.clear()
        for name, label, use, needed, there in base_rows():
            row = QTreeWidgetItem(self.bases, [f"{label} ({name})", "está aqui" if there else "falta" if needed else "não está aqui", use])
            row.setIcon(1, good if there else bad if needed else idle)
        self.link_button.setEnabled(not settings.DATABASES.exists())
        self.link_button.setToolTip("" if self.link_button.isEnabled() else f"{settings.DATABASES} já existe")
        self.programs.clear()
        for label, there, found, fix in program_rows():
            row = QTreeWidgetItem(self.programs, [label, "instalado" if there else found, "" if there else fix])
            row.setIcon(1, good if there else bad)
            row.setData(0, ROLE, fix)
        for i, count in enumerate(pending().values()):
            self.tabs.setTabIcon(i, bad if count else good)

    def show_cluster(self):
        """Show the grid chosen in the list: its description, and this machine's settings and login for it."""
        name = self.which.currentData()
        known = settings.cluster_path(name).is_file()
        for key, value in (settings.cluster(name) if known else settings.NEW_CLUSTER).items():
            edit = self.described[key]
            edit.setCurrentText(value) if isinstance(edit, QComboBox) else edit.setText(value)
        values = settings.load(name)
        for setting in settings.OF_CLUSTER:
            self.fields[setting].setText(values[setting])
        self.found.hide()
        self.show_login()

    def show_login(self):
        """Show the user of the chosen file, and say whether it holds a password."""
        path = Path(self.fields["login_file"].text().strip() or settings.DEFAULT_LOGIN)
        found = settings.login(path)
        self.whose.setText(f"<b>{self.which.currentText().split('  (')[0]}</b> {self.described['CLUSTER_HOST'].text()}")
        self.user.setText(found["user"])
        self.auth.setCurrentIndex(self.auth.findData(found["auth"]))
        self.key.setText(found["key"])
        self.password.clear()
        self.password.setPlaceholderText("guardada; preencha só para trocar" if found["password"] else "ainda não há senha neste arquivo")

    def show_raspberry(self):
        """Show the address and the user of the device, and say whether there is a password."""
        found = settings.raspberry_pi.read()
        self.pi_host.setText(found["host"])
        self.pi_user.setText(found["user"])
        self.pi_auth.setCurrentIndex(self.pi_auth.findData("key" if found["host"] and not found["password"] else "password"))
        self.pi_password.clear()
        self.pi_password.setPlaceholderText("guardada; preencha só para trocar" if found["password"] else "ainda não há senha guardada")

    def save_raspberry(self):
        """Write the login of the device if it changed; leaving everything empty is allowed."""
        now, host, user = settings.raspberry_pi.read(), self.pi_host.text().strip(), self.pi_user.text().strip()
        key = self.pi_auth.currentData() == "key"
        changed = (host, user) != (now["host"], now["user"]) or bool(self.pi_password.text()) or key == bool(now["password"])
        if (host or user or self.pi_password.text()) and (changed or settings.raspberry_pi.problem()):
            settings.write_raspberry(host, user, self.pi_password.text(), key)

    def say(self, text, colour):
        """Show the outcome of what was asked."""
        self.message.setText(f"<span style='color:{colour}'>{text.replace('<', '&lt;')}</span>")

    # Acting

    def pick_file(self):
        """Choose the login file, one that exists or a new one."""
        path = QFileDialog.getSaveFileName(self, "Arquivo do acesso", self.fields["login_file"].text(), options=QFileDialog.Option.DontConfirmOverwrite)[0]
        if path:
            self.fields["login_file"].setText(path)
            self.show_login()

    def pick_key(self):
        """Choose the private key."""
        path = QFileDialog.getOpenFileName(self, "Chave ssh (o arquivo sem .pub)", str(Path.home() / ".ssh"))[0]
        if path:
            self.key.setText(path)

    def new_cluster(self):
        """Start the description of a grid; nothing is written before Salvar."""
        name, ok = QInputDialog.getText(self, "Outro grid", "Um nome curto para o arquivo dele (letras minúsculas e números):")
        name = name.strip()
        if not ok:
            return
        try:
            settings.check_cluster(name, {})
        except settings.SettingsError as error:
            self.say(str(error), gui.RED)
            return
        if self.which.findData(name) < 0:
            self.which.addItem(f"{name}  ({name}.env)", name)
        self.which.setCurrentIndex(self.which.findData(name))
        self.say("Preencha o nome e o endereço, depois o acesso na aba ao lado, e volte para examinar o grid: ele diz quais filas tem.", gui.GREY)

    def link(self):
        """Point at the folder that holds the bases."""
        folder = QFileDialog.getExistingDirectory(self, "Pasta que tem as bases", str(Path.home()))
        if folder:
            try:
                settings.link_databases(folder)
                self.say(f"Pronto: {settings.DATABASES} agora leva a {folder}.", gui.GREEN)
            except (settings.SettingsError, OSError) as error:
                self.say(str(error), gui.RED)
            self.draw()

    def save(self):
        """Write everything, or say what is wrong and write nothing; return whether it was written."""
        values = {name: (field.currentText() if isinstance(field, QComboBox) else field.text()).strip() for name, field in self.fields.items()}
        name = values["cluster"] = self.which.currentData()
        values["login_file"] = str(Path(values["login_file"]).expanduser()) if values["login_file"] else settings.defaults(name)["login_file"]
        described = {k: (edit.currentText() if isinstance(edit, QComboBox) else edit.text()).strip() for k, edit in self.described.items()}
        try:
            settings.check(values)
            settings.check_cluster(name, described)
            self.save_raspberry()
            path, host = Path(values["login_file"]), described["CLUSTER_HOST"]
            now = settings.login(path)
            typed = {"user": self.user.text().strip(), "auth": self.auth.currentData(), "key": self.key.text().strip() if self.auth.currentData() == "key" else ""}
            private = path.is_file() and not path.stat().st_mode & 0o077
            nothing_yet = not path.is_file() and not typed["user"]  # a grid may be described before there is a login for it
            if not nothing_yet and (self.password.text() or host != now["host"] or typed != {k: now[k] for k in typed} or not private):
                settings.write_login(path, typed["user"], self.password.text(), typed["auth"], typed["key"], host)
            settings.write_cluster(name, described)
            settings.save(**values)
        except (settings.SettingsError, OSError) as error:
            self.say(str(error), gui.RED)
            return False
        self.which.setItemText(self.which.currentIndex(), f"{described['CLUSTER_NAME']}  ({name}.env)")
        catalogue.GROUPS["grid"] = descriptions.describe("grid", catalogue.grid_group())  # its commands carry the folders and the processors
        self.show_login()
        self.show_raspberry()
        self.draw()
        self.say("Configurações salvas.", gui.GREEN)
        return True

    def try_login(self):
        """Save, then enter the grid once."""
        if self.save() and self.start("login", grid.try_login):
            self.result.setText("Entrando no grid…")

    def try_raspberry(self):
        """Save, then enter the Raspberry Pi once."""
        if self.save() and self.start("raspberry", raspberry.try_access):
            self.pi_result.setText("Entrando no Raspberry Pi…")

    def examine(self):
        """Save, then ask the grid what it has."""
        if self.save() and self.start("examine", grid.examine):
            self.found.setText("Examinando o grid…")
            self.found.show()

    def start(self, what, work):
        """Ask the grid or the Raspberry Pi one thing at a time."""
        if not self.worker.start(work):
            return False
        self.asking = what
        self.try_button.setEnabled(False)
        self.examine_button.setEnabled(False)
        self.pi_button.setEnabled(False)
        return True

    def answered(self, result, error):
        """The grid or the Raspberry Pi answered."""
        self.try_button.setEnabled(True)
        self.examine_button.setEnabled(True)
        self.pi_button.setEnabled(True)
        if self.asking == "raspberry":
            self.pi_result.setText(f"<span style='color:{gui.RED if error else gui.GREEN}'>"
                                   f"{(str(error) if error else f'O Raspberry Pi aceitou o acesso: {result}').replace('<', '&lt;')}</span>")
            return
        if self.asking == "examine":
            wrong = f"<span style='color:{gui.RED}'>{str(error).replace('<', '&lt;')}</span>"
            self.found.setText(wrong if error else "<br>".join(
                f"<span style='color:{gui.GREEN if good else gui.RED}'>{'✓' if good else '✗'} {text.replace('<', '&lt;')}</span>" for good, text in result))
            return
        self.result.setText(f"<span style='color:{gui.RED if error else gui.GREEN}'>{str(error).replace('<', '&lt;') if error else 'O grid aceitou o acesso.'}</span>")
