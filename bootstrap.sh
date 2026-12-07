#!/bin/zsh
# First run of Inkling.app (or by hand): Python + packages, then the model. Everything goes to ~/InklingData
# (outside iCloud-synced folders); delete that folder to uninstall. Safe to re-run: done steps are skipped.
set -e
E=${0:A:h}; D=${INKLING_DATA:-$HOME/InklingData}; UV_VERSION=0.13.12
export UV_PYTHON_INSTALL_DIR=$D/python UV_CACHE_DIR=$D/uv-cache
mkdir -p $D/bin
if [[ ! -x $D/bin/uv ]]; then
  echo "Installing uv $UV_VERSION (Python installer) ..."
  curl -fsSL https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz \
    | tar xz -C $D/bin --strip-components 1
fi
[[ -x $D/venv-mlx/bin/python ]] || $D/bin/uv venv --python 3.13 $D/venv-mlx
echo "Installing Python packages ..."
$D/bin/uv pip install --python $D/venv-mlx/bin/python -r $E/requirements.txt
exec $D/venv-mlx/bin/python $E/inkling.py setup
