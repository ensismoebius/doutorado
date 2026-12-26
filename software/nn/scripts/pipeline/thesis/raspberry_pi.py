"""The Raspberry Pi the models have to run on: its address, user and password, and how to reach it.

Read by 15_thesis_response_time.py and by the command centre, so both use the same login. It is kept out of the
repository, in a file only the author can read (LOGIN), one NAME=value per line, quoted as a shell would:

    PI_HOST=192.168.0.10      the address (IP or name)
    PI_USER=someone
    PI_PASSWORD='...'         left out: the ssh key of this account is used

The password reaches ssh through sshpass and its environment variable, never through the command line, where other
accounts of this machine could read it.
"""
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess

LOGIN = pathlib.Path(os.environ.get("RASPBERRY_PI_ENV_FILE") or pathlib.Path.home() / ".config/thesis-grid/raspberry-pi.env")
HOST = r"[A-Za-z0-9][A-Za-z0-9.:-]*"
USER = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"


class PiError(RuntimeError):
    """The device cannot be used; the message says why and what to do."""


def read(path=None):
    """{"host", "user", "password"} of the login file; "" for what is not there."""
    path, values = pathlib.Path(path or LOGIN), {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        name, equals, value = line.partition("=")
        if equals and not line.lstrip().startswith("#"):
            values[name.strip()] = "".join(shlex.split(value))
    return {k: values.get(f"PI_{k.upper()}", "") for k in ("host", "user", "password")}


def check(host, user):
    """Refuse an address or a user that ssh would misread."""
    if not re.fullmatch(HOST, host):
        raise PiError(f"o endereço {host!r} não serve: escreva o IP do Raspberry Pi, por exemplo 192.168.0.10")
    if not re.fullmatch(USER, user):
        raise PiError("o usuário do Raspberry Pi não pode ficar vazio nem ter espaços ou símbolos")


def write(host, user, password, path=None):
    """Write the login so that only the author can read it. password "": the ssh key of this account."""
    path = pathlib.Path(path or LOGIN)
    check(host, user)
    if "\n" in password:
        raise PiError("a senha não pode ter quebra de linha")
    lines = [f"PI_HOST={shlex.quote(host)}", f"PI_USER={shlex.quote(user)}", *([f"PI_PASSWORD={shlex.quote(password)}"] if password else [])]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    temporary.replace(path)


def problem():
    """What is missing before connecting, or ""."""
    if not LOGIN.is_file():
        return "o Raspberry Pi ainda não foi configurado: preencha o IP e o usuário"
    login = read()
    try:
        check(login["host"], login["user"])
    except PiError as error:
        return str(error)
    if stat.S_IMODE(LOGIN.stat().st_mode) & 0o077:
        return f"outras contas desta máquina podem ler {LOGIN}: salve o acesso outra vez para corrigir"
    if login["password"] and not shutil.which("sshpass"):
        return "falta o programa sshpass, que entrega a senha ao ssh: sudo pacman -S sshpass"
    return ""


class Pi:
    """The device of the login file, or <user>@<address> reached with this account's key."""

    def __init__(self, device=None):
        """Read the login; nothing connects yet."""
        if not device and problem():
            raise PiError(problem())
        login = read() if not device else dict(zip(("user", "host"), device.split("@", 1), strict=True), password="")
        check(login["host"], login["user"])
        self.address = f"{login['user']}@{login['host']}"
        options = ["-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", "-o", "StrictHostKeyChecking=accept-new"]
        self.options = options + ([] if login["password"] else ["-o", "BatchMode=yes"])
        self.before = ["sshpass", "-e"] if login["password"] else []
        self.environment = {**os.environ, **({"SSHPASS": login["password"]} if login["password"] else {})}

    def command(self, text):
        """The argument list that runs a shell command on the device."""
        return [*self.before, "ssh", *self.options, self.address, text]

    def _call(self, command):
        done = subprocess.run(command, text=True, capture_output=True, check=False, env=self.environment)
        if done.returncode == 5 and self.before:
            raise PiError(f"{self.address} recusou o usuário ou a senha")
        if done.returncode:
            raise PiError(f"{self.address}: {(done.stderr or done.stdout).strip()[-1500:] or f'código {done.returncode}'}")
        return done.stdout

    def run(self, text):
        """Run a shell command on the device and return what it wrote."""
        return self._call(self.command(text))

    def follow(self, text, line):
        """Run a long command and give each line it writes to line(), as it comes."""
        with subprocess.Popen(self.command(text), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.environment) as process:
            for written in process.stdout:
                line(written.rstrip("\n"))
            errors = process.stderr.read()
        if process.returncode:
            raise PiError(f"{self.address}: {errors.strip()[-1500:] or f'código {process.returncode}'}")

    def send(self, files, folder):
        """Copy files to a folder of the device."""
        self._call([*self.before, "scp", "-q", *self.options, *map(str, files), f"{self.address}:{folder}/"])

    def fetch(self, file, target):
        """Copy one file from the device; target is replaced only when all of it is here."""
        partial = pathlib.Path(f"{target}.partial")
        self._call([*self.before, "scp", "-q", *self.options, f"{self.address}:{file}", str(partial)])
        partial.replace(target)

    def state(self):
        """Model, clock, temperature and the power warning ("0x0": never since the start)."""
        out = self.run("tr -d '\\0' </proc/device-tree/model; echo; vcgencmd get_throttled; vcgencmd measure_temp; vcgencmd measure_clock arm; "
                       "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").splitlines()
        return {"model": out[0].strip(), "throttled": out[1].split("=")[1], "temperature": out[2].split("=")[1],
                "clock_hz": int(out[3].split("=")[1]), "governor": out[4]}


def slowed(throttled):
    """Whether the device was being slowed down at that moment: bits 0-3 (low voltage, capped, throttled, too hot)."""
    return bool(int(throttled, 16) & 0xF)
