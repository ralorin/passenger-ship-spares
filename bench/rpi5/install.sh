#!/bin/sh
# Raspberry Pi OS (64-bit, Bookworm or later). Run from the root of the repository
# with network; afterwards the Pi can stay offline.
set -e
[ "$(uname -m)" = "aarch64" ] || { echo "a 64-bit system is needed" >&2; exit 1; }
sudo apt-get update
sudo apt-get install -y python3-venv
python3 -m venv .venv
. .venv/bin/activate
pip install --only-binary=:all: -r requirements.txt
python -m pytest -q
python -c "import numpy, scipy, platform; print(platform.machine(), numpy.__version__, scipy.__version__)"
