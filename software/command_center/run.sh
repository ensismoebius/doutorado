#!/usr/bin/env bash
# The command centre of the thesis. No arguments: opens the window.
#   run.sh --list | --check | <group>:<target> ...   run commands here (engine.py --help)
#   run.sh jobs <status|submit|...>                  the GridUnesp jobs (grid.py --help)
#   run.sh raspberry                                 the response time measured on the Raspberry Pi (raspberry.py)
#   run.sh config [--set|--login|--test]             the settings and the GridUnesp login (settings.py --help)
#   run.sh shortcut                                  add the window to the desktop's menu
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="$HOME/.venv/bin/python"
[[ -x "$py" ]] || { echo "run.sh: $py is missing (the machine's one shared Python environment)" >&2; exit 1; }
case "${1:-}" in
  "")   exec "$py" "$here/gui.py" ;;
  jobs) shift; exec "$py" "$here/grid.py" "$@" ;;
  raspberry) shift; exec "$py" "$here/raspberry.py" "$@" ;;
  config) shift; exec "$py" "$here/settings.py" "$@" ;;
  shortcut)
    menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications/central-da-tese.desktop"
    mkdir -p "$(dirname "$menu")"
    printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=Central da tese' "Exec=\"$here/run.sh\"" 'Icon=applications-science' \
      'Categories=Science;Education;' > "$menu"
    echo "criado: $menu" ;;
  *)    exec "$py" "$here/engine.py" "$@" ;;
esac
