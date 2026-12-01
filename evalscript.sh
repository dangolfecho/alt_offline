#!/bin/sh

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "4" "--algo_index" "1"\
	"--lower_bound" "0" "--upper_bound" "20" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "4" "--algo_index" "1"\
	"--lower_bound" "20" "--upper_bound" "40" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "4" "--algo_index" "1"\
	"--lower_bound" "40" "--upper_bound" "60" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "4" "--algo_index" "1"\
	"--lower_bound" "60" "--upper_bound" "80" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "4" "--algo_index" "1"\
	"--lower_bound" "0" "--upper_bound" "80" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "5" "--algo_index" "1"\
	"--lower_bound" "0" "--upper_bound" "20" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "5" "--algo_index" "1"\
	"--lower_bound" "20" "--upper_bound" "40" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "5" "--algo_index" "1"\
	"--lower_bound" "40" "--upper_bound" "60" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "5" "--algo_index" "1"\
	"--lower_bound" "60" "--upper_bound" "80" "--model_choose" "1"

python online_finetuned_eval.py "--env_index" "0" \
	"--dataset_collect_index" "1" "--dataset_index" "5" "--algo_index" "1"\
	"--lower_bound" "0" "--upper_bound" "80" "--model_choose" "1"
