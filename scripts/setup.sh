#!/usr/bin/env bash
set -euo pipefail
python -m pip install --upgrade pip
pip install -r requirements.txt
echo "✅ Env ready. Put MovieLens files in data/ml-100k/ (u.data, u.item)"
