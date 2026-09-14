#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${EVALINFRA_PYTHON:-}" ]]; then
  python="$EVALINFRA_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python="$PWD/.venv/bin/python"
else
  python="python3"
fi

if ! "$python" -c 'import sys; assert sys.version_info >= (3, 11); import streamlit, pandas, httpx, pydantic, yaml; assert int(pydantic.__version__.split(".")[0]) >= 2' >/dev/null 2>&1; then
  printf '%s\n' '缺少独立运行环境。请先授权/执行 uv sync --python 3.12，或设置 EVALINFRA_PYTHON 指向已有依赖的 Python。' >&2
  exit 1
fi
exec "$python" -m benchmark_eval_infra --workspace "${EVALINFRA_WORKSPACE:-.evalinfra}" serve --port "${PORT:-8765}"
