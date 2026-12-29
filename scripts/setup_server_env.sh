#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${VENV_PATH:-$HOME/edgellm-server}"
python3 -m venv --system-site-packages "$VENV_PATH"
"$VENV_PATH/bin/python" -m pip install -r "$repo/environment/requirements-server.txt"
# Original successful binary was built with 3.1.0 headers, before 3.0.4 was installed.
"$VENV_PATH/bin/python" -m pip install pybind11==3.1.0
