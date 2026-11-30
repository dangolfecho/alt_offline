#!/bin/sh

python online_finetuned_viz.py "--env_index" 0 "--dataset_collect_index" 1 \
"--dataset_index" 4 "--algo_index" 1 "--lower_bound" 0 "--upper_bound" 20 \
"--model_choose" 1
python online_finetuned_viz.py "--env_index" 0 "--dataset_collect_index" 1 \
"--dataset_index" 4 "--algo_index" 1 "--lower_bound" 20 "--upper_bound" 40 \
"--model_choose" 1
python online_finetuned_viz.py "--env_index" 0 "--dataset_collect_index" 1 \
"--dataset_index" 4 "--algo_index" 1 "--lower_bound" 40 "--upper_bound" 60 \
"--model_choose" 1
python online_finetuned_viz.py "--env_index" 0 "--dataset_collect_index" 1 \
"--dataset_index" 4 "--algo_index" 1 "--lower_bound" 60 "--upper_bound" 80 \
"--model_choose" 1
#python online_finetuned_viz.py "0" "1" "0" "1" "0" "20" "1"
#python online_finetuned_viz.py  "0" "1" "0" "1" "20" "40" "1"
#python online_finetuned_viz.py  "0" "1" "0" "1" "40" "60" "1"
#python online_finetuned_viz.py  "0" "1" "0" "1" "60" "80" "1"
#python online_finetuned_viz.py  "0" "1" "0" "1" "0" "80" "1"
#python online_finetuned_viz.py "0" "1" "0" "1" "0" "20" "2"
#python online_finetuned_viz.py  "0" "1" "0" "1" "20" "40" "2"
#python online_finetuned_viz.py  "0" "1" "0" "1" "40" "60" "2"
#python online_finetuned_viz.py  "0" "1" "0" "1" "60" "80" "2"
#python online_finetuned_viz.py  "0" "1" "0" "1" "0" "80" "2"
#python online_finetuned_viz.py "0" "1" "0" "1" "0" "20" "3"
#python online_finetuned_viz.py  "0" "1" "0" "1" "20" "40" "3"
#python online_finetuned_viz.py  "0" "1" "0" "1" "40" "60" "3"
#python online_finetuned_viz.py  "0" "1" "0" "1" "60" "80" "3"
#python online_finetuned_viz.py  "0" "1" "0" "1" "0" "80" "3"
