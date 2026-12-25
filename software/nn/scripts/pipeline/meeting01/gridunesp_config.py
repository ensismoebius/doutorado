"""gridunesp_config.py — shared SSH/connection config for GridUnesp.

Single source of truth for credentials and connection parameters, imported by
every LOCAL script that itself opens an SSH connection to GridUnesp:
gridunesp_tui.py, collect_ga_local.py, and the dashboard server's remote mode.
gridunesp_status_remote.py is deliberately NOT a consumer here -- it runs ON
the GridUnesp login node, inside a connection one of the scripts above already
established, so it never needs credentials of its own.

Reads from the .env file (same format as _gridunesp_env.sh) with environment
variable fallback.  File is chmod 600, git-ignored.  GRIDUNESP_ENV_FILE names another
file (the command centre's settings set it); both readers honour it.

A value may be quoted for the shell, because _gridunesp_env.sh sources the same file: a
password with a space, $, #, & or a quote is only the same password for both when it is.

Which cluster
-------------
CLUSTER_FILE names a description of ../cluster/ (default: gridunesp.env): address, port, conda. A login belongs
to one cluster: GRIDUNESP_HOST in the login file says which (without it: GridUnesp), and it is refused for another,
so that one cluster's password is never offered to another's machine.

Authentication
--------------
Two supported modes, chosen by GRIDUNESP_AUTH (password or key) or, without it, from whether a password is available:

* **password** — ``sshpass -e ssh ...`` with the password passed through the
  ``SSHPASS`` environment variable, never argv, so it does not appear in ``ps``
  output.  This matches ``_gridunesp_env.sh`` and ``gridunesp_tui.py``.
* **SSH key** — plain ``ssh -o BatchMode=yes`` with no password at all.  The
  password is then never required, prompted for, or stored.  GRIDUNESP_KEY
  names the key; without it ssh chooses (its agent, ~/.ssh/config).

Note that ``BatchMode=yes`` and password auth are mutually exclusive: BatchMode
suppresses every interactive prompt, so a password can never be typed.  The two
are therefore selected together, never mixed.
"""
from __future__ import annotations

import os
import shlex
import shutil
import stat
import sys
from dataclasses import dataclass
from typing import Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(_SCRIPT_DIR, ".env")

sys.path.insert(0, os.path.join(_SCRIPT_DIR, "..", "cluster"))
import cluster_file  # noqa: E402  (the path insert must run first)

GRIDUNESP = os.path.join(_SCRIPT_DIR, "..", "cluster", "gridunesp.env")
GRIDUNESP_HOST = "access.grid.unesp.br"  # whose login a file without GRIDUNESP_HOST is
# Remote checkout root (where the nn repo lives), relative to the login account's
# home directory.  Relative, not absolute and not "~"-prefixed: the remote
# command `cd`s into it, and os.path.join() composes result paths from it, and
# neither expands "~" the way an interactive shell would.
DEFAULT_REMOTE_DIR = "software/nn"


@dataclass(frozen=True)
class GridUnespConfig:
    user: str
    password: Optional[str] = None
    host: str = GRIDUNESP_HOST
    port: int = 22
    remote_dir: str = DEFAULT_REMOTE_DIR
    conda_env: str = "meeting01-build"
    conda_setup: str = "module load miniconda/24.4.0-libmamba"
    key: str = ""

    @property
    def ssh_target(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def uses_password(self) -> bool:
        return bool(self.password)

    def remote_activate(self) -> str:
        """Shell fragment that activates the remote conda env.

        This exact three-step form is required on GridUnesp and is not
        interchangeable with any shorter variant:

        * ``module load`` puts the conda *binary* on PATH — it does not install
          the ``conda activate`` shell function.
        * ``eval "$(conda shell.bash hook)"`` installs that function.  Without
          it every ``conda activate`` fails with
          ``CondaError: Run 'conda init' before 'conda activate'`` because the
          call falls through to the raw binary's ``activate`` subcommand.
        * Only then does ``conda activate`` work.

        A bare ``source activate`` / ``conda activate`` pair does NOT work:
        ``source activate`` names a file that does not exist, and the fallback
        ``conda activate`` hits the missing-hook error above — leaving the
        system python3 (3.6.8) in place.

        A cluster described without a conda environment uses its own python3.
        """
        steps = [self.conda_setup] if self.conda_setup else []
        if self.conda_env:
            steps += ['eval "$(conda shell.bash hook)"', f"conda activate {self.conda_env}"]
        return " && ".join(steps) or "true"

    def ssh_prefix(self) -> list[str]:
        """ssh and the options that authenticate it (password: sshpass reads SSHPASS from ssh_env())."""
        if self.uses_password:
            if shutil.which("sshpass") is None:
                raise RuntimeError(
                    "'sshpass' not found on PATH — needed to use the configured "
                    "GRIDUNESP_PASSWORD non-interactively. Install it: "
                    "'sudo apt install sshpass' or "
                    "'conda install -c conda-forge sshpass'. Alternatively set "
                    "GRIDUNESP_AUTH=key in .env and remove the password."
                )
            return ["sshpass", "-e", "ssh"]
        return ["ssh", "-o", "BatchMode=yes", *(["-i", self.key, "-o", "IdentitiesOnly=yes"] if self.key else [])]

    def ssh_argv(self, remote_cmd: str, port: Optional[int] = None) -> list[str]:
        """Build a non-interactive SSH argv list for subprocess.run().

        Returns a command that self-authenticates: ``sshpass -e ssh`` when a
        password is configured, otherwise ``ssh -o BatchMode=yes`` for key-based
        auth.  Pair it with :meth:`ssh_env` so ``sshpass -e`` has SSHPASS to read.
        """
        common = [
            "-o", "ConnectTimeout=15",
            "-p", str(port or self.port),
            self.ssh_target,
            remote_cmd,
        ]
        return [*self.ssh_prefix(), *common]

    def ssh_cmd(self, remote_cmd: str, port: Optional[int] = None) -> list[str]:
        """Backwards-compatible alias for :meth:`ssh_argv`."""
        return self.ssh_argv(remote_cmd, port)

    def ssh_env(self) -> dict[str, str]:
        """Environment for subprocess.run() carrying SSHPASS for ``sshpass -e``."""
        env = dict(os.environ)
        if self.password:
            env["SSHPASS"] = self.password
        return env


def env_file() -> str:
    """The file that holds the login: GRIDUNESP_ENV_FILE, or .env beside this script."""
    return os.environ.get("GRIDUNESP_ENV_FILE") or ENV_FILE


def _read_env_file() -> dict[str, str]:
    env: dict[str, str] = {}
    if not os.path.isfile(env_file()):
        return env
    with open(env_file(), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            v = v.strip()
            env[k.strip()] = "".join(shlex.split(v)) if v[:1] in ("'", '"') else v
    return env


def load_config() -> GridUnespConfig:
    """Load connection config from .env, environment variables, or a prompt.

    Only the *username* is mandatory.  A password is used when present
    (``sshpass`` path) and otherwise omitted entirely, letting SSH key
    authentication work with ``BatchMode=yes``.  Set ``GRIDUNESP_PASSWORD`` in
    .env to force password auth; leave it unset to use a key.
    """
    env = _read_env_file()

    def pick(key: str, default: Optional[str] = None) -> Optional[str]:
        return env.get(key) or os.environ.get(key) or default

    path = os.environ.get("CLUSTER_FILE") or GRIDUNESP
    try:
        cluster = cluster_file.read(path)
    except (cluster_file.ClusterError, OSError) as error:
        raise SystemExit(f"gridunesp_config: {error}") from error
    moved = [k for k in ("GRIDUNESP_PORT", "GRIDUNESP_CONDA_ENV", "GRIDUNESP_CONDA_MODULE") if pick(k)]
    if moved:
        raise SystemExit(f"gridunesp_config: {', '.join(moved)} moved to the cluster's description ({path}); remove from {env_file()}")
    whose = pick("GRIDUNESP_HOST", GRIDUNESP_HOST)
    if whose != cluster["CLUSTER_HOST"]:
        raise SystemExit(f"gridunesp_config: the login in {env_file()} is for {whose}, and {path} describes {cluster['CLUSTER_HOST']}. "
                         f"Point GRIDUNESP_ENV_FILE at that cluster's login, whose file has to say GRIDUNESP_HOST={cluster['CLUSTER_HOST']}.")

    user = pick("GRIDUNESP_USER")
    password = pick("GRIDUNESP_PASSWORD")
    auth, key = pick("GRIDUNESP_AUTH"), pick("GRIDUNESP_KEY", "") or ""
    if auth not in (None, "password", "key"):
        raise SystemExit(f"gridunesp_config: GRIDUNESP_AUTH={auth!r} in {env_file()} (password or key)")
    if auth == "key" and password:
        raise SystemExit(f"gridunesp_config: {env_file()} says GRIDUNESP_AUTH=key and has a password; keep one")
    remote_dir = pick("GRIDUNESP_REMOTE_DIR", DEFAULT_REMOTE_DIR) or DEFAULT_REMOTE_DIR
    connection = {"host": cluster["CLUSTER_HOST"], "port": int(cluster["CLUSTER_PORT"]), "remote_dir": remote_dir,
                  "conda_env": cluster["CLUSTER_CONDA_ENV"], "conda_setup": cluster["CLUSTER_CONDA_SETUP"]}

    if user and password:
        return GridUnespConfig(user=user, password=password, **connection)
    if user and auth == "key":
        return GridUnespConfig(user=user, key=key, **connection)

    # No password configured: either an SSH key is in play, or we need a username.
    if not user:
        if not sys.stdin.isatty():
            raise SystemExit(
                "gridunesp_config: GRIDUNESP_USER is unset and stdin is not a "
                "terminal, so there is nobody to prompt. Set GRIDUNESP_USER in "
                f"{env_file()} or the environment."
            )
        user = input(f"{cluster['CLUSTER_NAME']} username: ").strip()
        if not user:
            raise SystemExit("gridunesp_config: username cannot be empty")

    # Only persist a password if the user actually gave us one; a key-based
    # setup stores nothing at all.
    if not password and sys.stdin.isatty() and pick("GRIDUNESP_NO_PASSWORD_PROMPT") != "1":
        import getpass
        answer = getpass.getpass(
            f"{cluster['CLUSTER_NAME']} password (blank to use an SSH key instead): "
        ).strip()
        password = answer or None

    if password:
        fd = os.open(env_file(), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"GRIDUNESP_HOST={connection['host']}\nGRIDUNESP_USER={user}\nGRIDUNESP_PASSWORD={shlex.quote(password)}\n")
        os.chmod(env_file(), stat.S_IRUSR | stat.S_IWUSR)
        print(f"[gridunesp] saved credentials to {env_file()} (chmod 600, git-ignored)")
    else:
        print("[gridunesp] no password configured — using SSH key authentication",
              file=sys.stderr)

    return GridUnespConfig(user=user, password=password, key="" if password else key, **connection)
