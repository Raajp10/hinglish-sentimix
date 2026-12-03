#!/bin/sh
# Launch the Gradio demo with a Python that has torch/transformers/gradio.
# Override with: PY=/path/to/python ./run_demo.sh
cd "$(dirname "$0")"
PY="${PY:-$HOME/.pyenv/versions/3.11.9/bin/python3}"
[ -x "$PY" ] || PY=python3
PYTHONUNBUFFERED=1 exec "$PY" -m demo.app "$@"
