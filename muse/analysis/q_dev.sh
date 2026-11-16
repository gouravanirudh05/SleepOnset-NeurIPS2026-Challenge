#!/bin/bash
# dev-family CV runs, one at a time (machine limits)
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate ni26-muse
cd ~/Desktop/Sleep/Sleep_Onset
O=~/Desktop/Sleep/data/muse_cv
B='"hidden": 128, "emb": 96, "reve": true, "dev": true, "stack_drop": 0.5, "p_drop": 0.3, "mirror": 0.5'
SLEEP_CLASSES=fine SLEEP_PHASE=1 python muse/cv_gru.py --name fp_reve_dev_sd_mir_s23 --seeds 2 3 --threads 8 --cfg "{$B}" --out $O > $O/log_fp_reve_dev_sd_mir_s23.txt 2>&1
SLEEP_PHASE=1 python muse/cv_gru.py --name lat_reve_dev_sd_mir_s23 --seeds 2 3 --threads 8 --cfg "{$B, \"head\": \"lattice\"}" --out $O > $O/log_lat_reve_dev_sd_mir_s23.txt 2>&1
SLEEP_CLASSES=fine SLEEP_PHASE=1 python muse/cv_gru.py --name fp_reve_dev_d40_sd_mir --threads 8 --cfg "{$B, \"drop\": 0.4}" --out $O > $O/log_fp_reve_dev_d40_sd_mir.txt 2>&1
SLEEP_PHASE=1 python muse/cv_gru.py --name lat_reve_dev_d40_sd_mir --threads 8 --cfg "{$B, \"drop\": 0.4, \"head\": \"lattice\"}" --out $O > $O/log_lat_reve_dev_d40_sd_mir.txt 2>&1
grep -h 'OOF' $O/log_fp_reve_dev_sd_mir_s23.txt $O/log_lat_reve_dev_sd_mir_s23.txt $O/log_fp_reve_dev_d40_sd_mir.txt $O/log_lat_reve_dev_d40_sd_mir.txt
