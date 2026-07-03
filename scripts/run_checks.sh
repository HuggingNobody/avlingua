#!/usr/bin/env bash
# 本地一键跑全部检查，等价于 CI 的 lint + test。
set -euo pipefail

echo "==> ruff check"
ruff check src tests

echo "==> ruff format --check"
ruff format --check src tests

echo "==> mypy"
mypy

echo "==> pytest"
pytest --cov=avlingua --cov-report=term-missing

echo "全部检查通过。"
