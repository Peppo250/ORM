#!/bin/bash
# value512, 1000 images per class, three seeds (42 with LSB-replace control, 1 and 2 GLC only). CPU, one process at a time (RAM-limited).
cd "$(dirname "$0")"
export GLC_TMP=/c/Users/Porchezhian/big_tmp TORCH_THREADS=18 BATCH=16 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=18
PY=../.venv/Scripts/python
SEED=42 $PY exp17_cnn_steganalysis.py value512n1000 > logs/exp17_cnn_value512n1000_seed42.log 2>&1; echo "EXIT seed42 $?" >> logs/exp17_cnn_value512n1000_seed42.log
SEED=1 GLC_ONLY=1 $PY exp17_cnn_steganalysis.py value512n1000 > logs/exp17_cnn_value512n1000_seed1.log 2>&1; echo "EXIT seed1 $?" >> logs/exp17_cnn_value512n1000_seed1.log
SEED=2 GLC_ONLY=1 $PY exp17_cnn_steganalysis.py value512n1000 > logs/exp17_cnn_value512n1000_seed2.log 2>&1; echo "EXIT seed2 $?" >> logs/exp17_cnn_value512n1000_seed2.log
