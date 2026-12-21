#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>.resume.lock
flock -n 9 || { echo "Another resume command is running" >&2; exit 1; }
case "${1:-train}" in
  train|--check|--data-only) ;;
  *) echo 'Usage: bash resume.sh [--check|--data-only]' >&2; exit 2;;
esac
if [[ ! -f payload/state.tar.gz ]] || [[ $(wc -c < payload/state.tar.gz) -lt 1000000 ]] || [[ $(wc -c < payload/stage1.tar.gz) -lt 1000000 ]] || [[ $(wc -c < payload/stage2.tar.gz) -lt 1000000 ]]; then
  git -C .. lfs pull --include="resume_27b/payload/*" --exclude=""
fi
if [[ -n "${TRAIN_PYTHON:-}" ]]; then
  py="$TRAIN_PYTHON"
else
  py="$PWD/.venv/bin/python"
  if [[ ! -x "$py" ]]; then
    if command -v python3.12 >/dev/null; then
      python3.12 -m venv .venv
    elif command -v uv >/dev/null; then
      uv venv --seed --python 3.12 .venv
    else
      echo 'Install Python 3.12 with venv, or uv, then rerun.' >&2; exit 1
    fi
  fi
  if ! sha256sum -c --status .venv/requirements.sha256 2>/dev/null; then
    "$py" -m pip install -r requirements.txt
    sha256sum requirements.txt > .venv/requirements.sha256
  fi
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
"$py" -c "import sys; assert sys.version_info[:2]==(3,12) and sys.flags.optimize==0, 'Use Python 3.12 without -O'"
"$py" restore.py
if [[ "${1:-}" == --data-only ]]; then exec "$py" check.py --data-only; fi
"$py" fetch_base.py
export HF_HUB_OFFLINE=1
"$py" check.py
if [[ "${1:-}" == --check ]]; then exit 0; fi
"$py" - <<'PY'
import torch,shutil
if not torch.cuda.is_available():raise SystemExit('Training needs an NVIDIA CUDA GPU')
if shutil.disk_usage('.').free < 6*2**30:raise SystemExit('Keep at least 6 GiB free for training')
print('GPU:',torch.cuda.get_device_name(0))
PY
"$py" -u train27.py 2>&1 | tee -a work/train27.log
