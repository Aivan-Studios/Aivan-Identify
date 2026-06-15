#!/bin/bash
# Build the dedicated Aivan-Identify .venv with the full GPU stack.
#
# Follows requirements.txt's documented install order, which a plain
# `pip install -r requirements.txt` cannot honor:
#   - torch / torchvision come from the operator's CUDA wheel index (cu128),
#     not PyPI, and are NOT pinned in requirements.txt (operator-CUDA policy).
#   - sixdrepnet installs with --no-deps: its opencv-python (non-headless) pin
#     would collide with our opencv-python-headless (same cv2 namespace), and
#     its pandas/matplotlib/scipy deps are unused on the predict path. The
#     "sixdrepnet requires opencv-python / pandas" pip warnings this produces
#     are EXPECTED and intentional.
#
# Verified reproducible on the operator's WSL2 + cu128 stack. Adjust the cu128
# index and torch/torchvision pins if the operator's CUDA toolkit line differs.
#
# Usage:  bash scripts/setup_venv.sh        (run from the repo root)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "### [1/5] create venv (python3 = $(python3 --version))"
python3 -m venv .venv
PIP=".venv/bin/pip"

echo "### [2/5] upgrade pip"
"$PIP" install --upgrade pip

echo "### [3/5] torch + torchvision (operator CUDA cu128 wheels)"
"$PIP" install torch==2.7.1 torchvision==0.22.1 \
    --extra-index-url https://download.pytorch.org/whl/cu128

echo "### [4/5] sixdrepnet --no-deps (opencv-python pin conflicts with headless)"
"$PIP" install --no-deps sixdrepnet==0.1.6

echo "### [5/5] remaining pins (sixdrepnet excluded to avoid the deps pull)"
REQS_NOSIX="$(mktemp)"
grep -v '^sixdrepnet' requirements.txt > "$REQS_NOSIX"
"$PIP" install -r "$REQS_NOSIX"
rm -f "$REQS_NOSIX"

echo
echo "Done. Verify with:"
echo "  .venv/bin/python -c \"import onnxruntime as ort; print(ort.get_available_providers())\""
echo "  .venv/bin/python run_identify.py --help"
