#!/usr/bin/env bash
# Reproduction runs for the BI project (reduced training budget).
#
#   bash run_experiments.sh <job> [<job> ...]
#
# Settings (environment variables):
#   EPOCHS=1000   training epochs per run (paper: 4000)
#   ACCUM=2       gradient accumulation steps: 2 on a 40/80 GB GPU (paper setting),
#                 8 on a 12 GB GPU (same effective batch of 16 instances, ~5-6 GB)
#   DEVICE=cuda
#   MAIN=10x5     name of the fully trained main model in trained_network/SD1/
#
# Training jobs:  ref wobr wobcb exp bopo tard c16 c32 c64
# Test jobs:      test_main test_diversity test_ablation test_csweep test_tard
# Report:         report
set -euo pipefail
cd "$(dirname "$0")"
[ -d data ] || unzip -q data.zip

EPOCHS=${EPOCHS:-1000}
ACCUM=${ACCUM:-2}
DEVICE=${DEVICE:-cuda}
MAIN=${MAIN:-10x5}
UPDATES=$((EPOCHS * ACCUM))
BENCH="Brandimarte Hurink_rdata Hurink_edata Hurink_vdata"
SD1="10x5 20x5 15x10 20x10 30x10 40x10"

COMMON="--device $DEVICE --data_source SD1 --model_source SD1 --n_j 10 --n_m 5"

# name -> model flags (used for both training and testing)
flags() {
  case "$1" in
    ref)   echo "" ;;                                      # PGMPO, same reduced budget
    wobr)  echo "--pairs all" ;;                           # Fig. 5: w/o best-reference
    wobcb) echo "--bit_inject actor" ;;                    # Fig. 5: w/o bit-conditioning block
    exp)   echo "--pref_model exp" ;;                      # Fig. 4c: exponential preference model
    bopo)  echo "--bit_inject none" ;;                     # Fig. 5: single policy, BOPO-style
    tard)  echo "--objective tardiness" ;;                 # Fig. 4a: total tardiness
    c16)   echo "--bit_dim 4 --num_envs 16" ;;             # Table 4
    c32)   echo "--bit_dim 5 --num_envs 32" ;;
    c64)   echo "--bit_dim 6 --num_envs 64" ;;
    *) echo "unknown model $1" >&2; exit 1 ;;
  esac
}

train() {   # $1 = short name
  local acc=$ACCUM
  # small populations fit in memory with the paper's accumulation of 2
  case "$1" in c16|c32) acc=2 ;; esac
  echo "=== train $1 ($EPOCHS epochs, accumulation $acc) ==="
  python train_model.py $COMMON --accmulation_step $acc --max_updates $((EPOCHS * acc)) --resume True \
         $(flags "$1") --model_suffix "$1"
}

test_bench() {   # $1 = short name
  python test_trained_model.py $COMMON --data_source BenchData --test_data $BENCH \
         --test_model "10x5+$1" $(flags "$1")
}

for job in "$@"; do
  case "$job" in
    ref|wobr|wobcb|exp|bopo|tard|c16|c32|c64) train "$job" ;;

    test_main)        # Table 2 + Table 3 for the fully trained main model
      python test_trained_model.py $COMMON --test_data $SD1 --test_model "$MAIN"
      python test_trained_model.py $COMMON --data_source BenchData --test_data $BENCH --test_model "$MAIN" ;;

    test_diversity)   # Fig. 4b: main model vs original DAN (PPO + entropy bonus)
      python test_trained_model.py $COMMON --test_data 10x5 --test_model "$MAIN" --diversity True
      python test_trained_model.py $COMMON --test_data 10x5 --test_backbone dan --diversity True ;;

    test_ablation)    # Fig. 5 (+ the reduced-budget PGMPO reference)
      for m in ref wobr wobcb bopo; do test_bench $m; done ;;

    test_csweep)      # Table 4 (C = 128 column is the reference model)
      for m in c16 c32 c64; do test_bench $m; done ;;

    test_tard)        # Fig. 4a: tardiness-trained PGMPO vs makespan-trained PGMPO, both scored on tardiness
      python test_trained_model.py $COMMON --test_data $SD1 --test_model "10x5+tard" --objective tardiness
      python test_trained_model.py $COMMON --test_data $SD1 --test_model "10x5+ref" --objective tardiness ;;

    report)
      python evaluate.py table2 --model "$MAIN"
      python evaluate.py bench --models "$MAIN"
      python evaluate.py diversity --models "$MAIN" DAN_10x5
      python evaluate.py bench --models 10x5+ref 10x5+wobcb 10x5+wobr 10x5+bopo || true
      python evaluate.py bench --models 10x5+c16 10x5+c32 10x5+c64 10x5+ref || true
      python evaluate.py tardiness --models 10x5+tard 10x5+ref || true
      python evaluate.py curves --logs "10x5+ref:$ACCUM" "10x5+exp:$ACCUM" || true ;;

    *) echo "unknown job: $job"; exit 1 ;;
  esac
done
