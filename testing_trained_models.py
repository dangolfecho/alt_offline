import argparse
import gymnasium as gym
import PyFlyt.gym_envs
import numpy as np
import os
import gc
import csv
from datetime import datetime
import pandas as pd

from stable_baselines3 import A2C, DDPG, DQN, SAC, TD3, PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3.common.evaluation import evaluate_policy

from PyFlyt.gym_envs.quadx_envs.quadx_pole_waypoints_env import QuadXPoleWaypointsEnv
from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import QuadXWaypointsEnv
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env import FixedwingWaypointsEnv
from PyFlyt.gym_envs import FlattenWaypointEnv

from tqdm import tqdm

DEFAULT_ENV = 0
DEFAULT_ALGO = 0
DEFAULT_NAME = "0"

envs = ["PyFlyt/QuadX-Hover-v4", "PyFlyt/QuadX-Pole-Balance-v4",
        "PyFlyt/QuadX-Ball-In-Cup-v4", "PyFlyt/QuadX-Pole-Waypoints-v4",
        "PyFlyt/QuadX-Waypoints-v4", "PyFlyt/Fixedwing-Waypoints-v3", "PyFlyt/Rocket-Landing-v4"]

algos = ['a2c', 'ddpg', 'sac', 'td3', 'ppo']
def get_model_saved(algo_str, env_test, model_name, n_iters):
    #save_path = f'backup/plot_cache/{model_name}/model_{n_iters}.d3'
    save_path = f'../alt_drones/results/dense/QuadX-Hover-v4/{algo_str}.zip'
    print(save_path)
    if(algo_str == 'a2c'):
        return A2C.load(save_path, env_test)
    elif(algo_str == 'ddpg'):
        return DDPG.load(save_path, env_test)
    elif(algo_str == 'dqn'):
        return DQN.load(save_path, env_test)
    elif(algo_str == 'sac'):
        return SAC.load(save_path, env_test)
    elif(algo_str == 'td3'):
        return TD3.load(save_path, env_test)
    elif(algo_str == 'ppo'):
        return PPO.load(save_path, env_test)

def read_schedule(path):
    sch_list = []
    with open(path, "r") as fp:
        for line in fp:
            parts = line.split()
            for i in range(8):
                parts[i] = float(parts[i])
            sch_list.append(parts)
    return sch_list

def give_str(num):
    if num < 0:
        return 'm'+str(-num)
    return str(num)

def save_data(algo_str, env_str, data, model_name):
    df = pd.DataFrame(data)
    p_name, env_name = env_str.split('/')
    f_name = f"cfiles/{model_name}.csv"
    df.to_csv(f_name, index=False, header=['Iterations', 'Mean episode rewards', 'Std episode rewards'])

def test(algo_str, env_str, n_iters, model_name):
    pack_name, env_name= env_str.split('/')
    '''
    env_test = make_vec_env(env_str, n_envs=24, vec_env_cls=SubprocVecEnv,
            env_kwargs={'render_mode': 'rgb_array'}, 
            vec_env_kwargs=dict(start_method='fork'),)
    '''
    adaptive_train_flag = adaptive_set
    pos_orn_flag = 1
    flag = 0
    mode = 2
    lower_bound *= (3.14/180)
    upper_bound *= (3.14/180)
    flight_dome_size = 150
    reward_flag = 0
    Z = 10.0
    start_pos_dict = {"x": 0.0, "y": 0.0, "z": Z} 
    start_orn_dict = {"r": 0.0, "p": 0.0, "y": 0.0} 
    goal_state_dict = {"x": 0.0, "y": 0.0, "z": Z} 
    sparse_reward = 0
    return gym.make(env_str,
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
    
def get_model(env, env_str, algorithm_str):
    pack_name, env_name = env_str.split('/')
    env_test = test(env_str, )
    '''
    env_test = gym.make(env_str, render_mode='rgb_array',
            start_pos=start_pos,
            start_orn=start_orn)
    '''
    if(str(type(env_test.observation_space)) == "<class 'gymnasium.spaces.dict.Dict'>"):
        env_test = gym.make(env_str, render_mode='rgb_array', Z=10,
                adaptive_train_flag=False,)
        context_length = 4
        env_test = FlattenWaypointEnv(env_test, context_length)
    model = get_model_saved(algo_str, env_test, model_name, n_iters)
    #vec_env = model.get_env()
    mean_ep_rewards, std_ep_rewards = evaluate_policy(model, env_test,
            n_eval_episodes=3, deterministic=True,
            render=True,
            return_episode_rewards = False,)
    env_test.close()
    return (mean_ep_rewards, std_ep_rewards)
    '''
    obs = vec_env.reset()
    for i in range(200):
        action, states = model.predict(obs)
        obs, rewards, dones, info = vec_env.step(action)
    '''

def main(env_num=DEFAULT_ENV, algo_num=DEFAULT_ALGO, mname=DEFAULT_NAME):
    data = []
    for i in range(int(1e5), int(2e6)+1, int(1e5)):
        mean_ep_rewards, std_ep_rewards = test(algos[algo_num], envs[env_num],
                i, mname)
        data.append([i, mean_ep_rewards, std_ep_rewards])
        print(i, mean_ep_rewards, std_ep_rewards)
        break
    #save_data(algos[algo_num], envs[env_num], data, mname)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
            prog='testing_trained_models.py',
            description='checks robustness of trained drones to changes in\
                    starting position')
    parser.add_argument('env_num', type=int, default=DEFAULT_ENV, help='which environment to train')
    parser.add_argument('algo_num', type=int, default=DEFAULT_ALGO, help='which\
            trained model to use')
    parser.add_argument('mname', type=str, default=DEFAULT_NAME, help='name of\
        file which contains models')
    ARGS = parser.parse_args()
    main(**vars(ARGS))

'''
modify gym_envs/quadx_envs/quadx_hover_env.py to take start position and
orientation as arguments


'''
