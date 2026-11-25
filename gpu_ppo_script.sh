#!/bin/sh

torchrun --nproc_per_node=2 ppo_train.py "--env_num" "0" "--dataset_algo_num" \
"14" "--dataset_type" "5" "--training_algo" "1" "--batch_size" "512"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "1" "1" "512"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "2" "1" "512"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "3" "1" "512"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "1" "1"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "2" "1"
#torchrun --nproc_per_node=2 ppo_train.py "0" "14" "3" "1"
#python -m torch.distributed.run train.py "0" "12"
#python -m torch.distributed.run train.py "0" "13"
#python -m torch.distributed.run train.py "0" "14"
