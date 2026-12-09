#!/usr/bin/env bash
# Full pipeline (after 01_download.py has finished). Run from final/:  bash run_all.sh
set -euo pipefail
export PYTHONIOENCODING=utf-8
PY=${PY:-./.venv/Scripts/python}

$PY 02_build_windows.py

# M1: pairwise logistic regression
$PY train_lr.py | tee results/train_lr.log

# M2/M3 + ablations (CPU; run in parallel, 8 threads each)
$PY train.py --arch cnn --tag cnn_d64   --epochs 40 --steps 300 --threads 8 > results/train_cnn_d64.log &
$PY train.py --arch mlp --tag mlp_d64   --epochs 40 --steps 300 --threads 8 > results/train_mlp_d64.log &
$PY train.py --arch cnn --tag cnn_nostretch --aug nostretch --epochs 40 --steps 300 --threads 8 > results/train_cnn_nostretch.log &
$PY train.py --arch cnn --tag cnn_d16  --dim 16  --epochs 40 --steps 300 --threads 8 > results/train_cnn_d16.log &
wait
$PY train.py --arch cnn --tag cnn_d128 --dim 128 --epochs 40 --steps 300 --threads 8 > results/train_cnn_d128.log &
$PY train.py --arch cnn --tag cnn_1ch  --in_ch 1 --epochs 40 --steps 300 --threads 8 > results/train_cnn_1ch.log &
wait

# Test A
$PY eval_auto.py --methods rule logreg mlp_d64 cnn_d64 cnn_nostretch cnn_d16 cnn_d128 cnn_1ch \
    --main cnn_d64 | tee results/testA.log

# Test B labelling set (then both annotators label labelset/label_tool.html)
$PY make_labelset.py --methods rule logreg mlp_d64 cnn_d64
# after labels_<netid>.csv are in labelset/:
#   $PY eval_human.py --main cnn_d64
