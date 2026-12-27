"""Checks and installs the dependencies listed in dependencies.toml.

Uses only the Python standard library and >= 3.8 syntax so it can run on a bare system Python
and explain when that Python is too old. When stdout is not a terminal it emits plain progress
lines (one per item or 5-point step, no carriage returns).

Commands:
    dependencies.py --quiet     silent when all essential items are present; else exit 1
    dependencies.py --ensure    silent when all essential items are present; else install them
    dependencies.py             show the full dependency table
    dependencies.py --install   install missing essential items with progress bar
    dependencies.py --json      print {"ok": bool, "items": [...]} for the wizard
"""
import argparse
import ast
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOML_PATH = os.path.join(HERE, "dependencies.toml")
LOG_PATH = os.path.join(HERE, "out", "logs", "install.log")
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TERMINALS = ("kitty", "alacritty", "foot", "konsole", "gnome-terminal", "xterm")


# ── TOML loading (tomllib on 3.11+, tiny parser for 3.8-3.10) ────────────────


def _parse_simple_toml(text):
    """Minimal parser for the subset used in dependencies.toml."""
    items = []
    current = None
    in_packages = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "[[item]]":
            current = {}
            items.append(current)
            in_packages = False
            continue
        if line == "[item.packages]":
            if current is not None:
                current.setdefault("packages", {})
            in_packages = True
            continue
        if "=" not in line or current is None:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val in ("true", "false"):
            parsed = val == "true"
        else:
            parsed = ast.literal_eval(val)
        if in_packages:
            current["packages"][key] = parsed
        else:
            current[key] = parsed
    return {"item": items}


def load_manifest(path=TOML_PATH):
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        import tomllib
        data = tomllib.loads(raw.decode("utf-8"))
    except ImportError:
        data = _parse_simple_toml(raw.decode("utf-8"))
    return data["item"]


# ── Environment detection ────────────────────────────────────────────────────


def venv_dir():
    return os.path.join(os.path.expanduser("~"), ".venv")


def venv_python():
    return os.path.join(venv_dir(), "bin", "python")


def detect_distro():
    """Return ('arch' | 'debian' | 'fedora' | 'unknown', raw_id)."""
    path = "/etc/os-release"
    if not os.path.isfile(path):
        return "unknown", "unknown"
    values = {}
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                values[k] = v.strip().strip('"').lower()
    raw_id = values.get("ID", "")
    like = values.get("ID_LIKE", "").split()
    tokens = [raw_id] + like
    if any(t in ("arch", "manjaro", "endeavouros", "garuda") for t in tokens):
        return "arch", raw_id or "arch"
    if any(t in ("ubuntu", "debian", "linuxmint", "pop", "elementary") for t in tokens):
        return "debian", raw_id or "debian"
    if any(t in ("fedora", "rhel", "centos", "rocky", "almalinux") for t in tokens):
        return "fedora", raw_id or "fedora"
    return "unknown", raw_id or "unknown"


def _parse_version(text):
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if not match:
        return None
    return tuple(int(p) for p in match.groups() if p is not None)


def _version_ok(found, minimum):
    if not minimum:
        return True
    fv = _parse_version(found)
    mv = _parse_version(minimum)
    if fv is None or mv is None:
        return False
    width = max(len(fv), len(mv))
    fv = fv + (0,) * (width - len(fv))
    mv = mv + (0,) * (width - len(mv))
    return fv >= mv


def _run_quiet(argv, timeout=15):
    try:
        return subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(argv, 1, "", str(exc))


def _check_venv_status():
    """Return ('missing' | 'broken' | 'ok', detail)."""
    vdir = venv_dir()
    vpy = venv_python()
    if not os.path.exists(vdir):
        return "missing", ""
    if not os.path.isfile(vpy) or not os.access(vpy, os.X_OK):
        return "broken", "{} está incompleto ou sem executável".format(vdir)
    proc = _run_quiet([vpy, "-c", "import sys; print(sys.version.split()[0])"])
    if proc.returncode != 0:
        return "broken", "{} não consegue iniciar o Python".format(vdir)
    return "ok", proc.stdout.strip()


def _probe_python_modules(vpy, module_names):
    if not module_names:
        return {}
    code = (
        "import importlib.util, json, sys\n"
        "mods = json.loads(sys.argv[1])\n"
        "out = {}\n"
        "for m in mods:\n"
        "    out[m] = importlib.util.find_spec(m) is not None\n"
        "print(json.dumps(out))\n"
    )
    proc = _run_quiet([vpy, "-c", code, json.dumps(module_names)], timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(
            "Falha ao verificar pacotes em {}: {}".format(vpy, proc.stderr.strip() or proc.stdout.strip())
        )
    return json.loads(proc.stdout.strip())


def _probe_tex_files(tex_names):
    if not tex_names or shutil.which("kpsewhich") is None:
        return {}
    proc = _run_quiet(["kpsewhich"] + list(tex_names), timeout=20)
    found = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            found[os.path.basename(line)] = line
    return found


def _norm_pkg(name):
    return re.sub(r"[-_.]+", "-", name or "").lower()


def fix_command(item, distro):
    if item["kind"] == "python_module":
        pip_spec = item.get("pip") or item["check"]
        extra = " --index-url {}".format(TORCH_CPU_INDEX) if item.get("torch_cpu") else ""
        return "~/.venv/bin/pip install{} {}".format(extra, pip_spec)
    pkgs = item.get("packages", {}).get(distro, [])
    if not pkgs:
        return "instale '{}' usando o gerenciador de pacotes do seu sistema".format(item["label"])
    joined = " ".join(pkgs)
    if distro == "arch":
        return "sudo pacman -S --needed {}".format(joined)
    if distro == "debian":
        return "sudo apt-get update && sudo apt-get install -y {}".format(joined)
    if distro == "fedora":
        return "sudo dnf install -y {}".format(joined)
    return "instale os pacotes: {}".format(joined)


def check_all(items=None):
    """Check every item in dependencies.toml and return (ok_essential, results, distro)."""
    if items is None:
        items = load_manifest()
    distro, _ = detect_distro()
    vstatus, vdetail = _check_venv_status()
    vpy = venv_python()

    py_mods = [it["check"] for it in items if it["kind"] == "python_module"]
    py_found = {}
    if vstatus == "ok":
        py_found = _probe_python_modules(vpy, py_mods)

    tex_names = [it["check"] for it in items if it["kind"] == "tex"]
    tex_found = _probe_tex_files(tex_names)

    results = []
    for item in items:
        kind = item["kind"]
        check = item["check"]
        ok = False
        found = ""
        if kind == "python_version":
            exe = shutil.which(check)
            if exe:
                proc = _run_quiet([exe, "-c", "import sys; print(sys.version.split()[0])"])
                if proc.returncode == 0:
                    ver = proc.stdout.strip()
                    has_venv = _run_quiet([exe, "-c", "import venv, ensurepip"]).returncode == 0
                    if _version_ok(ver, item.get("min_version")) and has_venv:
                        ok = True
                        found = "{} ({})".format(exe, ver)
                    elif not has_venv:
                        found = "Python {} sem módulo venv/ensurepip".format(ver)
                    else:
                        found = "Python {} (precisa >= {})".format(ver, item.get("min_version", ""))
                else:
                    found = "falha ao executar {}".format(exe)
            else:
                found = "não encontrado"
        elif kind == "program":
            exe = shutil.which(check)
            if exe:
                min_v = item.get("min_version")
                if min_v:
                    proc = _run_quiet([exe, "--version"])
                    ver = (proc.stdout or proc.stderr).splitlines()[0].strip() if (proc.stdout or proc.stderr) else ""
                    if _version_ok(ver, min_v):
                        ok = True
                        found = ver or exe
                    else:
                        found = "{} (precisa >= {})".format(ver or exe, min_v)
                else:
                    ok = True
                    found = exe
            else:
                found = "não encontrado"
        elif kind == "pkg_config":
            if shutil.which("pkg-config") is None:
                found = "pkg-config não encontrado"
            else:
                proc = _run_quiet(["pkg-config", "--modversion", check])
                if proc.returncode == 0:
                    ok = True
                    found = proc.stdout.strip() or check
                else:
                    found = "não encontrado"
        elif kind == "file":
            candidates = [c.strip() for c in check.split("|") if c.strip()]
            hit = None
            for cand in candidates:
                matches = sorted(glob.glob(cand)) if any(ch in cand for ch in "*?[]") else ([cand] if os.path.exists(cand) else [])
                if matches:
                    hit = matches[0]
                    break
            if hit:
                ok = True
                found = hit
            else:
                found = "não encontrado"
        elif kind == "tex":
            if shutil.which("kpsewhich") is None:
                found = "kpsewhich não encontrado"
            elif check in tex_found:
                ok = True
                found = tex_found[check]
            else:
                found = "não encontrado"
        elif kind == "python_module":
            if vstatus == "missing":
                found = "ambiente ~/.venv ainda não existe"
            elif vstatus == "broken":
                found = "ambiente ~/.venv quebrado: {}".format(vdetail)
            elif py_found.get(check):
                ok = True
                found = vpy
            else:
                found = "não instalado em ~/.venv"
        else:
            raise RuntimeError("Tipo de verificação desconhecido para {}: {!r}".format(item["key"], kind))

        results.append({
            "key": item["key"],
            "label": item["label"],
            "why": item["why"],
            "essential": bool(item.get("essential", True)),
            "ok": ok,
            "found": found,
            "fix": "" if ok else fix_command(item, distro),
            "_item": item,
        })

    ok_essential = all(r["ok"] for r in results if r["essential"])
    return ok_essential, results, distro


# ── Progress bar ─────────────────────────────────────────────────────────────


class Progress:
    """Single monotonic 0..100% progress display for terminal and non-terminal output."""

    def __init__(self, stream=None, width=20):
        self.stream = stream if stream is not None else sys.stdout
        self.width = width
        self.is_tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.last_pct = -1
        self.last_step = ""
        self.last_bucket = -1

    def update(self, pct, label, index=None, total=None):
        pct = max(0, min(100, int(round(pct))))
        if pct < self.last_pct:
            pct = self.last_pct
        step = label if total is None else "{} ({} de {})".format(label, index, total)
        bucket = pct // 5
        if not self.is_tty and step == self.last_step and bucket == self.last_bucket and pct != 100:
            return
        self.last_pct = pct
        self.last_step = step
        self.last_bucket = bucket
        filled = int(round((pct / 100.0) * self.width))
        bar = "#" * filled + "." * (self.width - filled)
        line = "[{}] {:3d} %  {}".format(bar, pct, step)
        if self.is_tty:
            self.stream.write("\r" + line + "\033[K")
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def finish(self, label="Tudo pronto"):
        self.update(100, label)
        if self.is_tty:
            self.stream.write("\n")
            self.stream.flush()


# ── Logging & installer helpers ──────────────────────────────────────────────


def _open_log():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    return open(LOG_PATH, "a", encoding="utf-8", errors="replace")


def _tail_log(lines=30):
    if not os.path.isfile(LOG_PATH):
        return ""
    with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as handle:
        content = handle.read().splitlines()
    return "\n".join(content[-lines:])


def _sudo_prefix():
    if os.geteuid() == 0:
        return []
    return ["sudo"]


def _system_command(distro, packages):
    unique = []
    for pkg in packages:
        if pkg not in unique:
            unique.append(pkg)
    prefix = _sudo_prefix()
    if distro == "arch":
        return [prefix + ["pacman", "-S", "--needed", "--noconfirm"] + unique], unique
    if distro == "debian":
        return [
            prefix + ["apt-get", "update"],
            prefix + ["apt-get", "-o", "APT::Status-Fd=1", "install", "-y", "--no-install-recommends"] + unique,
        ], unique
    if distro == "fedora":
        return [prefix + ["dnf", "install", "-y"] + unique], unique
    return [], unique


def _stream_command(argv, log_handle, on_line=None, env=None):
    """Run argv, writing all output to log_handle and calling on_line(text)."""
    log_handle.write("\n$ {}\n".format(" ".join(argv)))
    log_handle.flush()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        env=env,
    )
    tail = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        log_handle.write(raw)
        log_handle.flush()
        text = raw.rstrip("\n")
        tail.append(text)
        if len(tail) > 100:
            tail.pop(0)
        if on_line is not None:
            on_line(text)
    rc = proc.wait()
    return rc, tail


class _SystemProgressParser:
    """Tracks real piped progress lines from apt (Status-Fd), pacman (LC_ALL=C), and dnf."""

    def __init__(self, distro):
        self.distro = distro
        self.total = 0
        self.downloaded = 0
        self.installed = 0
        self.dnf_seen = 0

    def feed(self, line):
        if self.distro == "debian":
            if line.startswith("dlstatus:"):
                parts = line.split(":", 3)
                if len(parts) >= 3:
                    try:
                        return min(0.5, (float(parts[2]) / 100.0) * 0.5)
                    except ValueError:
                        return None
            if line.startswith("pmstatus:"):
                parts = line.split(":", 3)
                if len(parts) >= 3:
                    try:
                        return 0.5 + min(0.5, (float(parts[2]) / 100.0) * 0.5)
                    except ValueError:
                        return None
            return None
        if self.distro == "arch":
            m = re.search(r"^Package\s*\((\d+)\)", line)
            if m:
                self.total = int(m.group(1))
                return 0.0
            if self.total > 0:
                if "downloading..." in line:
                    self.downloaded = min(self.total, self.downloaded + 1)
                    return (self.downloaded / float(self.total)) * 0.5
                if re.match(r"^(installing|upgrading|reinstalling)\s+\S+\.\.\.", line):
                    self.installed = min(self.total, self.installed + 1)
                    return 0.5 + (self.installed / float(self.total)) * 0.5
            return None
        if self.distro == "fedora":
            if re.match(r"^(Downloading|Installing|Upgrading|Verifying)\b", line):
                self.dnf_seen += 1
                return min(0.95, self.dnf_seen / (self.dnf_seen + 5.0))
            return None
        return None


def _parse_system_fraction(line, distro="arch"):
    parser = _SystemProgressParser(distro)
    return parser.feed(line)


def _step_weight(kind, payload):
    if kind == "sys":
        return 45.0
    if kind == "venv":
        return 3.0
    key = payload.get("key", "")
    if key == "py_torch":
        return 20.0
    if key == "py_pyside6":
        return 10.0
    if key == "py_torchvision":
        return 5.0
    if key in ("py_scipy", "py_matplotlib"):
        return 4.0
    return 1.0


def _check_pip_no_replace(vpy, pip_args, log_handle):
    """Use pip install --dry-run --report to refuse replacing any already-installed package."""
    fd, report_path = tempfile.mkstemp(prefix="deps-pip-report-", suffix=".json")
    os.close(fd)
    try:
        cmd = [vpy, "-m", "pip", "install", "--dry-run", "--report", report_path] + pip_args
        rc, tail = _stream_command(cmd, log_handle)
        if rc != 0:
            raise RuntimeError(
                "Não foi possível planejar a instalação Python (pip --dry-run falhou).\n"
                "Veja o log: {}".format(LOG_PATH)
            )
        with open(report_path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        installed_before = _installed_versions(vpy)
        replaced = []
        for entry in report.get("install", []):
            meta = entry.get("metadata") or {}
            name = _norm_pkg(meta.get("name") or "")
            new_ver = meta.get("version") or ""
            if name in installed_before and installed_before[name] != new_ver:
                replaced.append("{} ({} -> {})".format(name, installed_before[name], new_ver))
        if replaced:
            raise RuntimeError(
                "Recusei trocar a versão de pacotes já instalados em ~/.venv: {}. "
                "Nenhuma alteração foi feita.".format(", ".join(sorted(replaced)))
            )
    finally:
        if os.path.exists(report_path):
            os.remove(report_path)


def _installed_versions(vpy):
    code = (
        "import json\n"
        "from importlib import metadata\n"
        "out = {}\n"
        "for d in metadata.distributions():\n"
        "    name = (d.metadata['Name'] or '').lower().replace('_', '-')\n"
        "    if name:\n"
        "        out[name] = d.version\n"
        "print(json.dumps(out))\n"
    )
    proc = _run_quiet([vpy, "-c", code], timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(
            "Não foi possível ler as versões já instaladas em {}: {}".format(
                vpy, proc.stderr.strip() or proc.stdout.strip()
            )
        )
    try:
        raw = json.loads(proc.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            "Resposta inválida ao ler versões instaladas em {}: {}".format(vpy, exc)
        )
    return {_norm_pkg(k): v for k, v in raw.items()}


def _create_venv_if_missing(log_handle):
    vstatus, vdetail = _check_venv_status()
    if vstatus == "ok":
        return
    if vstatus == "broken":
        raise RuntimeError(
            "O ambiente compartilhado ~/.venv está quebrado ({}). "
            "Por segurança, ele nunca é apagado automaticamente. "
            "Para reparar manualmente: python3 -m venv --upgrade ~/.venv".format(vdetail)
        )
    sys_py = shutil.which("python3")
    if not sys_py:
        raise RuntimeError("python3 não encontrado para criar ~/.venv.")
    rc, _ = _stream_command([sys_py, "-m", "venv", venv_dir()], log_handle)
    if rc != 0:
        raise RuntimeError(
            "Falha ao criar o ambiente Python ~/.venv.\nLog: {}\n\nÚltimas linhas:\n{}".format(
                LOG_PATH, _tail_log(30)
            )
        )


def install_missing(items=None):
    """Install all missing essential dependencies with a monotonic progress bar."""
    if items is None:
        items = load_manifest()
    ok, results, distro = check_all(items)
    if ok:
        return True

    missing_sys = [r for r in results if r["essential"] and not r["ok"] and r["_item"]["kind"] != "python_module"]
    missing_py = [r for r in results if r["essential"] and not r["ok"] and r["_item"]["kind"] == "python_module"]

    if missing_sys and distro == "unknown":
        sys.stderr.write("Sistema operacional desconhecido: nada será instalado automaticamente.\n")
        sys.stderr.write("Itens essenciais faltando:\n")
        for r in missing_sys + missing_py:
            sys.stderr.write("  - {}: {}\n".format(r["label"], r["fix"]))
        return False

    sys_packages = []
    for r in missing_sys:
        for pkg in r["_item"].get("packages", {}).get(distro, []):
            if pkg not in sys_packages:
                sys_packages.append(pkg)

    steps = []
    if sys_packages:
        steps.append(("sys", "Pacotes do sistema"))
    if missing_py:
        vstatus, _ = _check_venv_status()
        if vstatus == "missing":
            steps.append(("venv", "Ambiente Python (~/.venv)"))
        elif vstatus == "broken":
            steps.append(("venv", "Verificando ~/.venv"))
        for r in missing_py:
            steps.append(("py", r))

    total = len(steps)
    weights = [_step_weight(k, p) for k, p in steps]
    total_weight = sum(weights) or 1.0
    progress = Progress()
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with _open_log() as log_handle:
        log_handle.write("\n=== Instalação iniciada ===\n")
        log_handle.flush()

        done_weight = 0.0
        for idx, (kind, payload) in enumerate(steps, 1):
            step_weight = weights[idx - 1]
            start_pct = (done_weight / total_weight) * 100.0
            span = (step_weight / total_weight) * 100.0
            done_weight += step_weight
            if kind == "sys":
                cmds, unique = _system_command(distro, sys_packages)
                sys.stdout.write("Pacotes do sistema a instalar:\n  {}\n".format(" ".join(unique)))
                for cmd in cmds:
                    sys.stdout.write("Comando: {}\n".format(" ".join(cmd)))
                sys.stdout.flush()
                progress.update(start_pct, payload, idx, total)
                env = dict(os.environ)
                env["LC_ALL"] = "C"
                if distro == "debian":
                    env["DEBIAN_FRONTEND"] = "noninteractive"
                for c_idx, cmd in enumerate(cmds):
                    if len(cmds) == 2 and distro == "debian":
                        base = start_pct if c_idx == 0 else start_pct + 0.1 * span
                        sub_span = 0.1 * span if c_idx == 0 else 0.9 * span
                    else:
                        base = start_pct + (c_idx / float(len(cmds))) * span
                        sub_span = span / float(len(cmds))
                    parser = _SystemProgressParser(distro)

                    def on_sys_line(line, _base=base, _sub=sub_span, _parser=parser):
                        frac = _parser.feed(line)
                        if frac is not None:
                            progress.update(_base + frac * _sub, payload, idx, total)

                    rc, tail = _stream_command(cmd, log_handle, on_line=on_sys_line, env=env)
                    if rc != 0:
                        joined = "\n".join(tail)
                        if distro == "arch" and ("404" in joined or "failed retrieving file" in joined.lower()):
                            sys.stderr.write(
                                "\nO repositório do Arch devolveu erro 404. "
                                "Atualize o sistema inteiro antes com: sudo pacman -Syu\n"
                            )
                        raise RuntimeError(
                            "Falha ao instalar pacotes do sistema ({}).\n"
                            "Log: {}\n\nÚltimas linhas:\n{}".format(
                                " ".join(cmd), LOG_PATH, _tail_log(30)
                            )
                        )
                progress.update(start_pct + span, payload, idx, total)
            elif kind == "venv":
                progress.update(start_pct, payload, idx, total)
                _create_venv_if_missing(log_handle)
                progress.update(start_pct + span, payload, idx, total)
            elif kind == "py":
                item = payload["_item"]
                label = payload["label"]
                vpy = venv_python()
                pip_spec = item.get("pip") or item["check"]
                pip_args = []
                if item.get("torch_cpu"):
                    pip_args += ["--index-url", TORCH_CPU_INDEX]
                pip_args.append(pip_spec)
                progress.update(start_pct, label, idx, total)
                _check_pip_no_replace(vpy, pip_args, log_handle)

                def on_pip_line(line, _start=start_pct, _span=span, _label=label, _idx=idx):
                    m = re.search(r"(\d+)%", line)
                    if m:
                        frac = min(1.0, int(m.group(1)) / 100.0)
                        progress.update(_start + frac * _span, _label, _idx, total)

                rc, _ = _stream_command(
                    [vpy, "-m", "pip", "install"] + pip_args,
                    log_handle,
                    on_line=on_pip_line,
                )
                if rc != 0:
                    raise RuntimeError(
                        "Falha ao instalar {}.\nLog: {}\n\nÚltimas linhas:\n{}".format(
                            label, LOG_PATH, _tail_log(30)
                        )
                    )
                progress.update(start_pct + span, label, idx, total)

    progress.finish("Dependências instaladas")

    ok_after, after, _ = check_all(items)
    if not ok_after:
        sys.stderr.write("Ainda faltam itens essenciais após a instalação:\n")
        for r in after:
            if r["essential"] and not r["ok"]:
                if "precisa >=" in r["found"]:
                    sys.stderr.write(
                        "  - {}: esta versão do sistema oferece {} — atualize para uma versão mais nova do sistema.\n".format(
                            r["label"], r["found"]
                        )
                    )
                else:
                    sys.stderr.write("  - {}: {}\n".format(r["label"], r["fix"]))
        return False
    return True


# ── Output modes ─────────────────────────────────────────────────────────────


def print_table(results):
    for r in results:
        status = "OK   " if r["ok"] else ("FALTA" if r["essential"] else "OPCIO")
        sys.stdout.write("[{}] {:34s} {}\n".format(status, r["label"], r["why"]))
        if not r["ok"]:
            sys.stdout.write("        {} — como instalar: {}\n".format(r["found"], r["fix"]))


def print_json(ok, results):
    payload = {
        "ok": ok,
        "items": [
            {
                "key": r["key"],
                "label": r["label"],
                "why": r["why"],
                "essential": r["essential"],
                "ok": r["ok"],
                "found": r["found"],
                "fix": r["fix"],
            }
            for r in results
        ],
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def find_terminal():
    for name in (os.environ.get("TERMINAL"),) + TERMINALS:
        if name and shutil.which(name):
            return name
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verifica e instala as dependências da central da tese.")
    parser.add_argument("--quiet", action="store_true", help="silencioso se tudo essencial estiver instalado")
    parser.add_argument("--ensure", action="store_true", help="verifica em silêncio e instala só se faltar algo")
    parser.add_argument("--install", action="store_true", help="instala os itens essenciais que faltarem")
    parser.add_argument("--json", action="store_true", help="saída em JSON para o assistente")
    args = parser.parse_args(argv)

    try:
        items = load_manifest()
        if args.json:
            ok, results, _ = check_all(items)
            print_json(ok, results)
            return 0 if ok else 1
        if args.quiet:
            ok, _, _ = check_all(items)
            return 0 if ok else 1
        if args.ensure:
            ok, _, _ = check_all(items)
            if ok:
                return 0
            return 0 if install_missing(items) else 1
        if args.install:
            return 0 if install_missing(items) else 1
        ok, results, _ = check_all(items)
        print_table(results)
        return 0 if ok else 1
    except RuntimeError as exc:
        sys.stderr.write("ERRO: {}\n".format(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
