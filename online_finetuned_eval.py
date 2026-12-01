import d3rlpy
from d3rlpy.metrics.utility import evaluate_qlearning_with_environment
import argparse
import gymnasium as gym
import PyFlyt.gym_envs
import pandas as pd
import numpy as np

DEFAULT_NAME = "PPO_CQL"
DEFAULT_NUM = int(2e6)
DEFAULT_ENV_INDEX = 0
DEFAULT_DATASET_COLLECT_INDEX = 0
DEFAULT_DATASET_INDEX = 0
DEFAULT_ALGO_INDEX = 0
DEFAULT_LOWER_BOUND = 0
DEFAULT_UPPER_BOUND = 0
DEFAULT_MODEL_CHOOSE = 1
DEFAULT_SAVE = 1
DEFAULT_VIZ = 0
DEFAULT_TZ = 50.0

envs = ["PyFlyt/QuadX-Hover-v4", "PyFlyt/QuadX-Pole-Balance-v4",
        "PyFlyt/QuadX-Ball-In-Cup-v4", "PyFlyt/QuadX-Pole-Waypoints-v4",
        "PyFlyt/QuadX-Waypoints-v4", "PyFlyt/Fixedwing-Waypoints-v3", "PyFlyt/Rocket-Landing-v4"]

#dataset-14-x-y-vz_algo.pt

dataset_collect_map = {
    0: 'SAC',
    1: 'PPO',
}

dataset_map = {
    0: "dataset-14-0-20-v3",
    1: "dataset-14-20-40-v2",
    2: "dataset-14-60-80-v1",
    3: "dataset-14-combined-v0",
    4: "dataset-14-combined-1Mnew-v0",
    5: "dataset-14-combined-10Mnew-v0",
    }

algo_map = {
    0: "CQL",
    1: "IQL",
}

def get_model(algo_index, env, batch_size, save_path):
    if(algo_index == 0):
        model = d3rlpy.algos.CQLConfig(batch_size=batch_size).create()
        model.build_with_env(env)
        model.load_model(save_path)
    elif(algo_index == 1):
        model = d3rlpy.algos.IQLConfig(batch_size=batch_size).create()
        model.build_with_env(env)
        model.load_model(save_path)
    return model

def main(
        env_index=DEFAULT_ENV_INDEX,
        dataset_collect_index=DEFAULT_DATASET_COLLECT_INDEX,
        dataset_index=DEFAULT_DATASET_INDEX,
        algo_index=DEFAULT_ALGO_INDEX,
        lower_bound=DEFAULT_LOWER_BOUND,
        upper_bound=DEFAULT_UPPER_BOUND,
        model_choose=DEFAULT_MODEL_CHOOSE,
        save_results=DEFAULT_SAVE,
        viz=DEFAULT_VIZ,
        test_z=DEFAULT_TZ,
        ):
    pack_name, ac_name = envs[env_index].split('/')
    #iter_num = DEFAULT_NUM
    #save_path = f'backup/plot_cache/{}/model_' 
    #save_path = f'backup/online_finetuning/IQL_dataset-14-combined-v0_{model_choose}M.pt'
    print(dataset_collect_map[dataset_collect_index])
    print(ac_name)
    print(dataset_map[dataset_index])
    print(algo_map[algo_index])
    save_path = f'models/{dataset_collect_map[dataset_collect_index]}_{ac_name}/{dataset_map[dataset_index]}_{algo_map[algo_index]}_512.pt'
    print(save_path)
    adaptive_train_flag = True
    pos_orn_flag = 1
    flag = 0
    mode = 2
    lower_bound *= (3.14/180)
    upper_bound *= (3.14/180)
    flight_dome_size = 150
    reward_flag = 0
    Z = float(test_z)
    start_pos_dict = {"x": 0.0, "y": 0.0, "z": Z} 
    start_orn_dict = {"r": 0.0, "p": 0.0, "y": 0.0} 
    goal_state_dict = {"x": 0.0, "y": 0.0, "z": Z} 
    sparse_reward = 0
    if(viz):
        N_TRIALS = 5
        env = gym.make(envs[0],
                adaptive_train_flag=adaptive_train_flag,
                pos_orn_flag=pos_orn_flag,
                flag=flag,
                mode=mode,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                flight_dome_size=flight_dome_size,
                sparse_reward=sparse_reward,
                max_duration_seconds=10,
                start_pos_dict=start_pos_dict,
                start_orn_dict=start_orn_dict,
                goal_state_dict=goal_state_dict,
                render_mode='human',
                )
    else:
        N_TRIALS = 1000
        env = gym.make(envs[0],
                adaptive_train_flag=adaptive_train_flag,
                pos_orn_flag=pos_orn_flag,
                flag=flag,
                mode=mode,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                flight_dome_size=flight_dome_size,
                sparse_reward=sparse_reward,
                max_duration_seconds=10,
                start_pos_dict=start_pos_dict,
                start_orn_dict=start_orn_dict,
                goal_state_dict=goal_state_dict,
                )
    print(save_path)
    batch_size=512
    model = get_model(algo_index, env, batch_size, save_path)
    mean_episode_return = evaluate_qlearning_with_environment(model, env,
            n_trials=N_TRIALS, return_rewards_list=True)
    df = pd.DataFrame(mean_episode_return)
    fname =
    f'rewards/IQL_{dataset_map[dataset_index]}test_on_{lower_bound}_{upper_bound}_Z{Z}.csv'
    fname_txt =
    f'rewards/IQL_{dataset_map[dataset_index]}test_on_{lower_bound}_{upper_bound}_Z{Z}.txt'
    if(save_results):
        df.to_csv(fname, header=['Reward'], index_label='Iter_Num')
        with open(fname_txt, 'w') as fp:
            fp.write(str(df.mean()))
    env.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='online_finetuned_eval.py',
        description='evaluates trained models')
    parser.add_argument('--env_index', type=int,
        default=DEFAULT_ENV_INDEX,
        help='getting env details from envs array')
    parser.add_argument('--dataset_collect_index', type=int,
        default=DEFAULT_DATASET_COLLECT_INDEX,
        help='getting dataset collect algo')
    parser.add_argument('--dataset_index', type=int,
        default=DEFAULT_DATASET_INDEX,
        help='getting model name from dataset name')
    parser.add_argument('--algo_index', type=int,
        default=DEFAULT_ALGO_INDEX,
        help='getting model name from training algo name')
    parser.add_argument('--lower_bound', type=int,
        default=DEFAULT_LOWER_BOUND,
        help='lower bound')
    parser.add_argument('--upper_bound', type=int,
        default=DEFAULT_UPPER_BOUND,
        help='upper bound')
    parser.add_argument('--model_choose', type=int,
            default=DEFAULT_MODEL_CHOOSE,
            help='which model')
    parser.add_argument('--save_results', type=int,
            default=DEFAULT_SAVE,
            help='to save or not 1 means save')
    parser.add_argument('--viz', type=int,
            default=DEFAULT_VIZ,
            help='1 to viz, 0 to not viz')
    parser.add_argument('--test_z', type=int,
            default=DEFAULT_TZ,
            help='Z setting')
    ARGS = parser.parse_args()
    main(**vars(ARGS))

'''
modify d3rlpy to return episode wise reward list 

'''
