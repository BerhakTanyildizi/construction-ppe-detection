#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
# Python: SAHA_PYTHON, the active virtual environment, ./.venv, the conda env of the development machine, then python3.
PY="${SAHA_PYTHON:-}"
if [ -z "$PY" ] && [ -n "${VIRTUAL_ENV:-}" ]; then PY="$VIRTUAL_ENV/bin/python"; fi
if [ -z "$PY" ] && [ -x "$PWD/.venv/bin/python" ]; then PY="$PWD/.venv/bin/python"; fi
if [ -z "$PY" ]; then PY="$HOME/miniforge3/envs/deeplearning/bin/python"; fi
if [ ! -x "$PY" ]; then PY=python3; fi
export PYTHONPATH="$PWD/.deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/.local/ultralytics" MPLCONFIGDIR="$PWD/.local/mpl"
export YOLO_OFFLINE=true ULTRALYTICS_OFFLINE=true YOLO_AUTOINSTALL=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
if [ "$#" -eq 0 ]; then set -- -m saha.app; fi
exec "$PY" "$@"
