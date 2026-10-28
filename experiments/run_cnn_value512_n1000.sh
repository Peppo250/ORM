#!/bin/bash
# value512, 1000 images per class. GLC runs for seeds 42, 1, 2 (CPU, one process at a time: RAM-limited, ~100 min each).
# The LSB-replace control (seed 42) already finished in the first attempt (corrected AUC 1.000, 1200 train / 600 test, 5928 s):
# see logs/exp17_cnn_value512n1000_seed42_lsb_control.log. That attempt was then stopped by the OS under memory pressure during the GLC run.
cd "$(dirname "$0")"
export GLC_TMP=/c/Users/Porchezhian/big_tmp TORCH_THREADS=18 BATCH=16 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=18 GLC_ONLY=1
PY=../.venv/Scripts/python
for SEED in 42 1 2; do
  SEED=$SEED $PY exp17_cnn_steganalysis.py value512n1000 > logs/exp17_cnn_value512n1000_seed${SEED}_glc.log 2>&1
  echo "EXIT seed${SEED} $?" >> logs/exp17_cnn_value512n1000_seed${SEED}_glc.log
done
