#!/usr/bin/env bash
# The command centre of the thesis. No arguments: opens the window.
#   run.sh --list | --check | <group>:<target> ...   run commands here (engine.py --help)
#   run.sh deps [--install|--json]                   check or install dependencies (dependencies.py)
#   run.sh guide                                     the guided wizard (guide.py)
#   run.sh jobs <status|submit|...>                  the GridUnesp jobs (grid.py --help)
#   run.sh raspberry                                 the response time measured on the Raspberry Pi (raspberry.py)
#   run.sh config [--set|--login|--test]             the settings and the GridUnesp login (settings.py --help)
#   run.sh shortcut                                  add the window to the desktop's menu
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sys_py="$(command -v python3 || true)"
if [[ -z "$sys_py" ]]; then
  if [[ -r /etc/os-release ]] && grep -qiE '^(ID|ID_LIKE)=.*(ubuntu|debian)' /etc/os-release; then
    cmd=(apt-get update)
    cmd2=(apt-get install -y python3)
    hint="sudo apt-get update && sudo apt-get install -y python3"
  elif [[ -r /etc/os-release ]] && grep -qiE '^(ID|ID_LIKE)=.*arch' /etc/os-release; then
    cmd=()
    cmd2=(pacman -S --needed --noconfirm python)
    hint="sudo pacman -S --needed python"
  elif [[ -r /etc/os-release ]] && grep -qiE '^(ID|ID_LIKE)=.*fedora' /etc/os-release; then
    cmd=()
    cmd2=(dnf install -y python3)
    hint="sudo dnf install -y python3"
  else
    echo "run.sh: python3 não encontrado. Instale Python 3.11 ou mais novo." >&2
    exit 1
  fi
  if [[ "${1:-}" == "deps" && "${2:-}" != "--install" ]]; then
    echo "run.sh: python3 não encontrado. Instale com: $hint" >&2
    exit 1
  fi
  sudo_pfx=()
  [[ "$(id -u)" -eq 0 ]] || sudo_pfx=(sudo)
  echo "Python 3 não encontrado; instalando primeiro ($hint)..."
  [[ ${#cmd[@]} -eq 0 ]] || DEBIAN_FRONTEND=noninteractive "${sudo_pfx[@]}" "${cmd[@]}"
  DEBIAN_FRONTEND=noninteractive "${sudo_pfx[@]}" "${cmd2[@]}"
  sys_py="$(command -v python3 || true)"
  [[ -n "$sys_py" ]] || { echo "run.sh: python3 ainda ausente. Instale com: $hint" >&2; exit 1; }
fi

if [[ "${1:-}" == "deps" ]]; then
  shift
  exec "$sys_py" "$here/dependencies.py" "$@"
fi

open_in_terminal() {
  local term=""
  for candidate in "${TERMINAL:-}" kitty alacritty foot konsole gnome-terminal xterm; do
    if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null 2>&1; then
      term="$candidate"
      break
    fi
  done
  [[ -n "$term" ]] || { echo "run.sh: faltam dependências e nenhum terminal conhecido foi encontrado." >&2; exit 1; }
  case "$term" in
    gnome-terminal) exec "$term" -- bash -c '"$0" "$@"; echo; read -r -p "Pressione Enter para fechar..."' "$here/run.sh" "$@" ;;
    *)              exec "$term" -e bash -c '"$0" "$@"; echo; read -r -p "Pressione Enter para fechar..."' "$here/run.sh" "$@" ;;
  esac
}

if ! "$sys_py" "$here/dependencies.py" --quiet; then
  if [[ ! -t 1 && -z "${DEPS_IN_TERMINAL:-}" && ( -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ) ]]; then
    export DEPS_IN_TERMINAL=1
    open_in_terminal "$@"
  fi
  "$sys_py" "$here/dependencies.py" --ensure
fi

py="$HOME/.venv/bin/python"
[[ -x "$py" ]] || { echo "run.sh: $py is missing (the machine's one shared Python environment)" >&2; exit 1; }
case "${1:-}" in
  "")
    if [[ -n "${DEPS_IN_TERMINAL:-}" ]]; then
      setsid "$py" "$here/gui.py" >/dev/null 2>&1 </dev/null &
      echo "A central foi aberta em outra janela. Você já pode fechar este terminal."
      exit 0
    fi
    exec "$py" "$here/gui.py" ;;
  guide)     shift; exec "$py" "$here/guide.py" "$@" ;;
  jobs)      shift; exec "$py" "$here/grid.py" "$@" ;;
  raspberry) shift; exec "$py" "$here/raspberry.py" "$@" ;;
  config)    shift; exec "$py" "$here/settings.py" "$@" ;;
  parameters) shift; exec "$py" "$here/parameter_file.py" "$@" ;;
  shortcut)
    menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications/central-da-tese.desktop"
    mkdir -p "$(dirname "$menu")"
    printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=Central da tese' "Exec=\"$here/run.sh\"" 'Icon=applications-science' \
      'Categories=Science;Education;' > "$menu"
    echo "criado: $menu" ;;
  *)         exec "$py" "$here/engine.py" "$@" ;;
esac
