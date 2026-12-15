#!/usr/bin/env bash
# Locate an existing environment; never install packages or create an environment.
set -euo pipefail
player_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Local, untracked settings contain paths only, never shell commands.
if [[ -z ${VLA_DATA_ROOT:-} && -f "$player_dir/.data-root" ]]; then
    VLA_DATA_ROOT="$(<"$player_dir/.data-root")"
fi
if [[ ${1:-} == --data-root ]]; then
    if [[ $# -lt 2 || ! -d $2 ]]; then
        echo "Usage: play.sh --data-root DIRECTORY [--tactile EPISODE | --review | PHUMA options]" >&2
        exit 2
    fi
    export VLA_DATA_ROOT="$(cd -- "$2" && pwd)"
    shift 2
fi
export VLA_DATA_ROOT="${VLA_DATA_ROOT:-$PWD}"
entry=player.py
imports='import numpy, mujoco, glfw, tkinter; from PIL import Image, ImageTk'
if [[ $# == 0 || ${1:-} == --review || ${1:-} == --tactile || ${1:-} == --humano ]]; then
    entry=review.py
    if [[ ${1:-} == --review ]]; then shift; fi
    if [[ -f "$player_dir/.deps-path" ]]; then
        deps="$(<"$player_dir/.deps-path")"
        if [[ -d "$deps" ]]; then
            export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
        fi
    fi
    imports+='; import pyarrow.parquet, indexed_gzip, cv2, scipy.spatial.transform'
fi
if [[ -n "${PHUMA_PYTHON:-}" ]]; then
    candidates=("$PHUMA_PYTHON")
else
    candidates=(
        "$player_dir/.viewer-xft/bin/python"
        "${VIRTUAL_ENV:-/nonexistent}/bin/python"
        "${CONDA_PREFIX:-/nonexistent}/bin/python"
        "$player_dir/.venv/bin/python"
        "$HOME/humanoid_robot/GR00T-WholeBodyControl/.venv_teleop/bin/python"
        "$HOME/GR00T-WholeBodyControl/.venv_sim/bin/python"
        "$HOME/GR00T-WholeBodyControl/.venv_teleop/bin/python"
        "$(command -v python3 || true)"
        "$HOME"/miniconda3/envs/*/bin/python
    )
fi
for candidate in "${candidates[@]}"; do
    [[ -x "$candidate" ]] || continue
    if "$candidate" -c "$imports" >/dev/null 2>&1; then
        echo "PHUMA Python: $candidate"
        exec "$candidate" "$player_dir/$entry" "$@"
    fi
done
echo "No compatible Python found for $entry. See requirements.txt and README.md." >&2
echo "Select an installed environment with PHUMA_PYTHON=/path/to/python bash $player_dir/play.sh" >&2
exit 1
