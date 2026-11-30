#!/bin/sh

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "0" "--algo_index" "1"\
	"--lower_bound" "0" "--upper_bound" "20" "--model_choose" "1"
