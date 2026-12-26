"""What the command centre lets the author set, where it is kept, and whether it is complete.

    run.sh config                          show the settings and what is missing
    run.sh config --set build_cpus=4       change one
    run.sh config --set cluster=gridunesp  choose the grid; its login, folders and processors come with it
    run.sh config --login                  write the user and password of the chosen grid (asked here, never shown)
    run.sh config --test                   try the login once
    run.sh config --raspberry              write the address, user and password of the Raspberry Pi (asked here, never shown)
    run.sh config --test-raspberry         enter it once
    run.sh config --examine                ask the grid what it has, and compare it with its description

The settings are in out/settings.json (not in git), some of them once for each grid (OF_CLUSTER). A login is
NOT among them: it stays in a file of its own, readable only by the author, and this file only says which one.
What a grid is like (address, queues, compiler) is in the repository, software/nn/scripts/pipeline/cluster/<name>.env:
any Slurm cluster can be described there. Every script that opens a connection reads both files through
GRIDUNESP_ENV_FILE and CLUSTER_FILE (apply() sets them for what the centre runs).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FILE = HERE / "out" / "settings.json"
DEFAULT_LOGIN = REPO / "software/nn/scripts/pipeline/meeting01/.env"  # GridUnesp's; the other grids' are in LOGINS
LOGINS = Path.home() / ".config/thesis-grid"
DATABASES = Path.home() / "Documentos/academico/UNESP/doutorado/databases"  # software/nn/scripts/data/databases_dir.py
FOLDER = r"[\w-]+(/[\w-]+)*"

sys.path.insert(0, str(REPO / "software/nn/scripts/pipeline/cluster"))
import cluster_file  # noqa: E402  (the path insert must run first)

sys.path.insert(0, str(REPO / "software/nn/scripts/pipeline/thesis"))
import raspberry_pi  # noqa: E402  (the login of the Raspberry Pi: read, written and used there)

CLUSTERS = cluster_file.FOLDER
UNSAID = "access.grid.unesp.br"  # whose login a file that names no machine is (gridunesp_config.py)


@dataclass(frozen=True)
class Setting:
    """One value: its default, the text that explains it, and the pattern a whole value must match."""

    label: str
    default: str
    pattern: str
    help: str


SETTINGS = {
    "cluster": Setting("Grid", "gridunesp", r"[a-z0-9][a-z0-9_-]*", "Onde os trabalhos rodam. Serve qualquer grid que use o Slurm."),
    "login_file": Setting("Arquivo do acesso", str(DEFAULT_LOGIN), r"/.+",
                          "Onde a central e os scripts leem o acesso a este grid. Só você pode ler esse arquivo, e ele nunca vai para o git."),
    "thesis_folder": Setting("Pasta do programa da tese no grid", "software/nn_neuron", FOLDER,
                             "A partir da sua pasta pessoal no grid. Trocar a pasta pede uma instalação nova."),
    "paper_folder": Setting("Pasta do estudo preliminar no grid", "software/nn", FOLDER,
                            "Separada da outra: instalar um programa não mexe nos trabalhos do outro."),
    "build_cpus": Setting("Processadores para compilar no grid", "6", r"[1-9]\d?",
                          "De 1 a 99, sem passar do que uma máquina do grid tem (26 no GridUnesp). Com poucos, a compilação começa logo; "
                          "com muitos, espera horas quando o grid está cheio."),
    "update_minutes": Setting("Minutos entre consultas ao grid", "2", r"[1-9]|[1-5]\d", "De 1 a 59, com a aba do grid aberta."),
    "terminal": Setting("Terminal", "", r"[\w./+-]*", "Para os programas que redesenham a tela. Vazio: o primeiro encontrado."),
}
OF_CLUSTER = ("login_file", "thesis_folder", "paper_folder", "build_cpus")  # kept once for each grid


class SettingsError(ValueError):
    """A value that cannot be used; the message says why and what to do."""


# ── Reading and writing ───────────────────────────────────────────────────────────────────────


def defaults(cluster):
    """Every setting's default when this grid is the chosen one. Each grid has a login file of its own."""
    login = DEFAULT_LOGIN if cluster == SETTINGS["cluster"].default else LOGINS / f"{cluster}.env"
    return {**{k: s.default for k, s in SETTINGS.items()}, "cluster": cluster, "login_file": str(login)}


def check(values):
    """Refuse values that would fail later, or that are unsafe; return them with the defaults of the rest."""
    unknown = sorted(set(values) - set(SETTINGS))
    if unknown:
        raise SettingsError(f"configuração desconhecida: {', '.join(unknown)} (há: {', '.join(SETTINGS)})")
    for name, value in values.items():
        if not re.fullmatch(SETTINGS[name].pattern, value):
            raise SettingsError(f"{SETTINGS[name].label}: {value!r} não serve. {SETTINGS[name].help}")
    full = {**defaults(values.get("cluster", SETTINGS["cluster"].default)), **values}
    if full["thesis_folder"] == full["paper_folder"]:
        raise SettingsError("As duas pastas do grid precisam ser diferentes: cada instalação apaga o programa que está na pasta dela.")
    login = Path(full["login_file"])
    if login != DEFAULT_LOGIN and login.resolve().is_relative_to(REPO):
        raise SettingsError(f"{login} fica dentro do repositório, que é público: a senha poderia ir para o git ou para o grid. "
                            "Escolha um arquivo fora dele, ou o padrão.")
    return full


def _stored():
    """The file: {setting: value, "of": {grid: {setting of OF_CLUSTER: value}}}."""
    return {"of": {}, **(json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {})}


def load(cluster=None):
    """Every setting, the author's value or the default, for the chosen grid (or another one)."""
    try:
        stored = _stored()
        own = {k: v for k, v in stored.items() if k != "of"}
        chosen = cluster or own.get("cluster", SETTINGS["cluster"].default)
        return check({**own, **stored["of"].get(chosen, {}), "cluster": chosen})
    except (SettingsError, json.JSONDecodeError) as problem:
        raise SettingsError(f"{FILE}: {problem}") from problem


def save(**changes):
    """Change settings; only what differs from the default is written. A change of grid brings that grid's own values."""
    full = check({**load(changes.get("cluster")), **changes})
    if not cluster_path(full["cluster"]).is_file():
        raise SettingsError(f"o grid {full['cluster']!r} não está descrito em {CLUSTERS} (há: {', '.join(clusters())})")
    usual, stored = defaults(full["cluster"]), _stored()
    kept = {k: v for k, v in full.items() if k not in OF_CLUSTER and v != SETTINGS[k].default}
    of = {**stored["of"], full["cluster"]: {k: full[k] for k in OF_CLUSTER if full[k] != usual[k]}}
    of = {name: values for name, values in of.items() if values}
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps({**kept, **({"of": of} if of else {})}, ensure_ascii=False, indent=1), encoding="utf-8")
    apply()
    return full


def apply():
    """Let every script this process starts read the chosen grid and its login."""
    chosen = load()
    os.environ["GRIDUNESP_ENV_FILE"], os.environ["CLUSTER_FILE"] = chosen["login_file"], str(cluster_path(chosen["cluster"]))


# ── The grids ─────────────────────────────────────────────────────────────────────────────────


def cluster_path(name):
    """The description of a grid."""
    return CLUSTERS / f"{name}.env"


def clusters():
    """The grids that are described."""
    return sorted(p.stem for p in CLUSTERS.glob("*.env"))


def cluster(name=None):
    """What the chosen grid (or another) is like: {CLUSTER_...: value}."""
    path = cluster_path(name or load()["cluster"])
    try:
        return cluster_file.read(path)
    except (cluster_file.ClusterError, OSError) as problem:
        raise SettingsError(str(problem)) from problem


UNDECIDED = "--partition=a_definir"  # a new description's queues, until the grid has been examined
NEW_CLUSTER = {"CLUSTER_NAME": "", "CLUSTER_HOST": "", "CLUSTER_PORT": "22", "CLUSTER_JOB_SETUP": "", "CLUSTER_CONDA_SETUP": "",
               "CLUSTER_CONDA_ENV": "meeting01-build", "CLUSTER_SBATCH_DAY": UNDECIDED, "CLUSTER_SBATCH_DAYS": UNDECIDED, "CLUSTER_STAGER": "own",
               "CLUSTER_SCRATCH": "/tmp"}


def check_cluster(name, values):
    """Refuse a description that cannot be used."""
    if not re.fullmatch(SETTINGS["cluster"].pattern, name):
        raise SettingsError(f"o nome {name!r} não serve para um arquivo: use letras minúsculas, números, - e _")
    for key, value in values.items():
        if not re.fullmatch(cluster_file.KEYS[key][1], value):
            raise SettingsError(f"{CLUSTER_WORDS[key][0]}: {value!r} não serve. {CLUSTER_WORDS[key][1]}")


CLUSTER_WORDS = {  # what the settings window writes for each line of a description
    "CLUSTER_NAME": ("Nome", "Como ele aparece nas telas."),
    "CLUSTER_HOST": ("Endereço", "A máquina de entrada, a do ssh."),
    "CLUSTER_PORT": ("Porta", "Quase sempre 22."),
    "CLUSTER_SBATCH_DAY": ("Fila dos trabalhos de até 1 dia", "Argumentos do sbatch. Precisa ter --partition=nome; acrescente --account ou --qos se o grid exigir."),
    "CLUSTER_SBATCH_DAYS": ("Fila dos trabalhos de vários dias", "O mesmo, para os poucos trabalhos que pedem 3 dias ou mais."),
    "CLUSTER_CONDA_ENV": ("Ambiente conda", "A instalação cria, com o compilador e as bibliotecas. Vazio: usa os do próprio grid."),
    "CLUSTER_CONDA_SETUP": ("Comando que liga o conda", "Por exemplo, module load miniconda. Vazio: o conda já está ligado."),
    "CLUSTER_JOB_SETUP": ("Comando no início de cada trabalho", "Por exemplo, um module load. Vazio: nenhum."),
    "CLUSTER_STAGER": ("Quem copia os arquivos", "own: a cópia do próprio repositório, que serve em qualquer grid. job-nanny: o programa do GridUnesp."),
    "CLUSTER_SCRATCH": ("Pasta de trabalho nas máquinas", "Um disco da própria máquina, quase sempre /tmp."),
}


def write_cluster(name, values):
    """Describe a grid, a new one or again."""
    check_cluster(name, values)
    try:
        if not cluster_path(name).exists() or cluster(name) != values:  # writing again would only drop the comments
            cluster_file.write(cluster_path(name), values)
    except cluster_file.ClusterError as problem:
        raise SettingsError(str(problem)) from problem


# ── The login ─────────────────────────────────────────────────────────────────────────────────


def _lines(path):
    """The login file as [(name or None, value or the whole line)]."""
    found = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        name, equals, value = line.partition("=")
        if not equals or line.lstrip().startswith("#"):
            found.append((None, line))
        else:
            value = value.strip()
            found.append((name.strip(), "".join(shlex.split(value)) if value[:1] in ("'", '"') else value))
    return found


def login(path=None):
    """{"user", "host": whose it is, "auth": password or key, "key", "password": whether there is one}. The password is not returned."""
    values = {n: v for n, v in _lines(Path(path or load()["login_file"])) if n}
    return {"user": values.get("GRIDUNESP_USER", ""), "host": values.get("GRIDUNESP_HOST") or UNSAID, "auth": values.get("GRIDUNESP_AUTH") or "password",
            "key": values.get("GRIDUNESP_KEY", ""), "password": bool(values.get("GRIDUNESP_PASSWORD"))}


def write_login(path, user, password="", auth="password", key="", host=None):
    """Write the login of the chosen grid (or of the machine host) so that only the author can read it.

    An empty password keeps the one that is there, unless it is another machine's.
    """
    path, host = Path(path), host or cluster()["CLUSTER_HOST"]
    if not re.fullmatch(r"[\w.@-]+", user):
        raise SettingsError("O nome de usuário não pode ficar vazio nem ter espaços ou símbolos.")
    if "\n" in password:
        raise SettingsError("A senha não pode ter quebra de linha.")
    old = _lines(path)
    kept = dict((n, v) for n, v in old if n)
    new = {"GRIDUNESP_HOST": host, "GRIDUNESP_USER": user}
    if auth == "key":
        if key and (not Path(key).is_file() or re.search(r"\s", key)):
            raise SettingsError(f"A chave {key} não existe, ou o caminho tem espaços.")
        new |= {"GRIDUNESP_AUTH": "key", **({"GRIDUNESP_KEY": key} if key else {})}
    else:
        if not password and kept.get("GRIDUNESP_PASSWORD") and login(path)["host"] != host:
            raise SettingsError(f"A senha guardada em {path} é de {login(path)['host']}, e este grid é {host}. Digite a senha deste, ou escolha outro arquivo.")
        password = password or kept.get("GRIDUNESP_PASSWORD", "")
        if not password:
            raise SettingsError("Falta a senha: este arquivo ainda não tem nenhuma.")
        new["GRIDUNESP_PASSWORD"] = password
    ours = ("GRIDUNESP_HOST", "GRIDUNESP_USER", "GRIDUNESP_PASSWORD", "GRIDUNESP_AUTH", "GRIDUNESP_KEY")
    lines = [v if n is None else f"{n}={shlex.quote(v)}" for n, v in old if n not in ours] + [f"{n}={shlex.quote(v)}" for n, v in new.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    temporary.replace(path)


def login_problem():
    """What is wrong with the login file, or "" (it does not connect)."""
    path = Path(load()["login_file"])
    if not path.is_file():
        return f"o arquivo {path} ainda não existe: preencha o acesso"
    found, host = login(path), cluster()["CLUSTER_HOST"]
    needed = [("usuário", found["user"])] + ([("senha", found["password"])] if found["auth"] == "password" else [])
    missing = [word for word, there in needed if not there]
    if missing:
        return f"falta {' e '.join(missing)} em {path}"
    if found["host"] != host:
        return f"o acesso em {path} é de {found['host']}, e o grid escolhido é {host}"
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        return f"outras contas desta máquina podem ler {path}: salve o acesso outra vez para corrigir"
    if any(n == "GRIDUNESP_REMOTE_DIR" for n, _ in _lines(path)):
        return f"apague a linha GRIDUNESP_REMOTE_DIR de {path}: ela faria os dois programas serem instalados na mesma pasta"
    return ""


# ── The Raspberry Pi ──────────────────────────────────────────────────────────────────────────


def write_raspberry(host, user, password="", key=False):
    """Write the login of the Raspberry Pi. key: enter with this account's ssh key; an empty password keeps the one of that same device."""
    now = raspberry_pi.read()
    if not key and not password:
        password = now["password"] if (host, user) == (now["host"], now["user"]) else ""
        if not password:
            raise SettingsError("Falta a senha do Raspberry Pi. Se ele entra sem senha, escolha a chave ssh.")
    try:
        raspberry_pi.write(host, user, "" if key else password)
    except raspberry_pi.PiError as problem:
        raise SettingsError(f"Raspberry Pi: {problem}") from problem


# ── The bases ─────────────────────────────────────────────────────────────────────────────────

BASES = (  # (name in the folder, what it is, what needs it, whether the thesis needs it on this machine)
    ("database.sqlite", "Base de Coretto", "figuras, tabelas e experimentos da tese", True),
    ("biomex.sqlite", "BIOMEX-DB", "experimentos e tabelas da tese", True),
    ("fsdDataset", "FSDD", "rodar o estudo preliminar nesta máquina", False),
    ("audioMNIST_8k", "AudioMNIST", "rodar o estudo preliminar nesta máquina", False),
    ("eegmmidb", "EEGMMIDB", "rodar o estudo preliminar nesta máquina", False),
    ("siena", "Siena", "rodar o estudo preliminar nesta máquina", False),
)


def link_databases(folder):
    """Make the fixed place of the bases point at the folder where they really are.

    The place is fixed because the profiles name it, on this machine and on the cluster alike
    (databases_dir.py); a link leaves every profile and script as it is.
    """
    folder = Path(folder)
    if DATABASES.exists():
        raise SettingsError(f"{DATABASES} já existe: não vou trocá-la por um atalho.")
    if not any((folder / name).exists() for name, *_ in BASES):
        raise SettingsError(f"{folder} não tem nenhuma das bases ({', '.join(name for name, *_ in BASES)}).")
    if DATABASES.is_symlink():  # a link to a place that is gone
        DATABASES.unlink()
    DATABASES.parent.mkdir(parents=True, exist_ok=True)
    DATABASES.symlink_to(folder, target_is_directory=True)


# ── In a terminal ─────────────────────────────────────────────────────────────────────────────


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, prog="run.sh config")
    parser.add_argument("--set", action="append", default=[], metavar="nome=valor")
    parser.add_argument("--login", action="store_true", help="pede usuário e senha e grava no arquivo de acesso")
    parser.add_argument("--test", action="store_true", help="tenta entrar no grid uma vez")
    parser.add_argument("--raspberry", action="store_true", help="pede o IP, o usuário e a senha do Raspberry Pi")
    parser.add_argument("--test-raspberry", action="store_true", help="tenta entrar no Raspberry Pi uma vez")
    parser.add_argument("--examine", action="store_true", help="pergunta ao grid o que ele tem e compara com a descrição dele")
    a = parser.parse_args()
    if a.set:
        save(**dict(item.partition("=")[::2] for item in a.set))
    if a.login:
        import getpass
        path, now = load()["login_file"], login()
        user = input(f"Usuário no grid [{now['user']}]: ").strip() or now["user"]
        password = getpass.getpass("Senha (Enter mantém a atual; um traço usa uma chave ssh): ")
        write_login(path, user, "", "key", input(f"Arquivo da chave [{now['key'] or 'a que o ssh escolher'}]: ").strip() or now["key"]
                    ) if password == "-" else write_login(path, user, password)
    if a.raspberry:
        import getpass
        now = raspberry_pi.read()
        host = input(f"IP do Raspberry Pi [{now['host']}]: ").strip() or now["host"]
        user = input(f"Usuário nele [{now['user']}]: ").strip() or now["user"]
        password = getpass.getpass("Senha (Enter mantém a atual; um traço usa a chave ssh): ")
        write_raspberry(host, user, "" if password == "-" else password, password == "-")
    apply()
    for name, value in load().items():
        print(f"{name:15} {value or '(automático)'}\n{'':15} {SETTINGS[name].help}")
    print(f"\n{cluster()['CLUSTER_NAME']} ({cluster()['CLUSTER_HOST']}): {login_problem() or 'acesso preenchido'}; grids descritos: {', '.join(clusters())}")
    print(f"Raspberry Pi: {raspberry_pi.problem() or 'acesso preenchido'}")
    for name, label, use, needed in BASES:
        there = (DATABASES / name).exists()
        print(f"{'✓' if there else '✗' if needed else '-'} {label}: {'' if there else 'não está em ' + str(DATABASES) + '; serve para '}{use}")
    if a.test:
        import grid
        grid.try_login()
        print("✓ o grid aceitou o acesso")
    if a.test_raspberry:
        import raspberry
        print(f"✓ o Raspberry Pi aceitou o acesso: {raspberry.try_access()}")
    if a.examine:
        import grid
        for good, text in grid.examine():
            print(f"{'✓' if good else '✗'} {text}")


if __name__ == "__main__":
    try:
        main()
    except (SettingsError, RuntimeError) as error:
        sys.exit(f"FALHOU: {error}")
