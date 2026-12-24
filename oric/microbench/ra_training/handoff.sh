#!/bin/bash
# When the 32-GPU sweep finishes, restart the 64-GPU sweep with 4 threads (finished layers are skipped).
cd "$(dirname "$0")"
L="layer_02 layer_03 layer_04 layer_05 layer_06 layer_07 layer_08 layer_09 layer_10 layer_11 layer_12 layer_13 layer_14 layer_15 layer_16 layer_17 layer_18"
L7="layer_02 layer_03 layer_04 layer_05 layer_06 layer_07 layer_08 layer_09 layer_10 layer_11 layer_12"
until [ "$(grep -c TRAIN_ROUNDS_DONE results_train_G32.log)" -ge 2 ]; do
  grep -qE "Traceback|Killed|MemoryError" results_train_G32.log && exit 1
  sleep 20
done
if [ "$(grep -c TRAIN_ROUNDS_DONE results_train_G64.log)" -ge 2 ]; then exit 0; fi
pkill -TERM -f "gpus 64 --threads 2" ; sleep 3
echo "[handoff] restarting the 64-GPU sweep with 4 threads" >> results_train_G64.log
/home/user/venvs/astra/bin/python train_rounds.py --layers $L --gpus 64 --threads 4 >> results_train_G64.log 2>&1 && \
/home/user/venvs/astra/bin/python train_rounds.py --model flame-moe-721m --layers $L7 --gpus 64 --threads 4 >> results_train_G64.log 2>&1
