#!/bin/sh

python ppo_collect.py "--env_num" 0 "--algo_num" 14 "--multiplier" 3 \
"--magnitude" 10 "--lower_bound" 0 "--upper_bound" 20 "--adaptive_set" 1
python ppo_collect.py "--env_num" 0 "--algo_num" 14 "--multiplier" 2 \
"--magnitude" 10 "--lower_bound" 20 "--upper_bound" 40 "--adaptive_set" 1
python ppo_collect.py "--env_num" 0 "--algo_num" 14 "--multiplier" 1 \
"--magnitude" 10 "--lower_bound" 60 "--upper_bound" 80 "--adaptive_set" 1
#python ppo_collect.py 0 14 3 10 0 20
#python ppo_collect.py 0 14 2 10 20 40
#python ppo_collect.py 0 14 1 10 60 80
#python ppo_collect.py 0 14 3 100 0 20
#python ppo_collect.py 0 14 2 20 40
#python ppo_collect.py 0 14 1 60 80
