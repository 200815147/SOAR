import datetime
import heapq
import pdb
from itertools import cycle
from typing import List

import gymnasium as gym
import numpy as np
import pandas as pd
from cprint import *
from gymnasium import spaces

from common_args import LOGLEVEL, Event, RobotState, env_attr
from sku_manager import SkuManager
from utils import (encode, filter_intervals_by_length, insert_and_propagate,
                   load_layout, split_by_gap)


class DOARSEnv(gym.Env):
    def __init__(self, config: dict = None):
        super().__init__()
        self.config = config
        layout_path = config["layout"]
        layout = load_layout(layout_path)
        self.distance_matrix = config["distance_matrix"]
        self.n_robots = len(layout["robots"])
        if config["n_robots"]:
            self.n_robots = config["n_robots"]
        self.n_workstations = len(layout["workstations"])
        self.n_shelves = len(layout["shelves"])
        self.n_vacancies = self.n_shelves
        self.n_sku_types = layout["n_sku_types"]
        self.x_max = layout["x_max"]
        self.y_max = layout["y_max"]
        self.layout = layout
        self.print_env_info = config["print_env_info"]
        self.seed_pool = cycle(range(config["seed_l"], config["seed_r"] + 1))
        self.stage = config["stage"]
        self.seed_iter = iter(self.seed_pool)
        self.instance_idx = -1
        self.last_info = None
        self.last_obs = None
        self.max_len = self.config.get('max_len', 200)
        self.dataset_type = self.config.get('dataset_type', 'real')
        self.use_norm = self.config.get('use_norm', True)
        self.dispatch_heuristic = self.config.get('dispatch_heuristic', 'least_workload')
        self.soft_allocate = self.config.get('soft_allocate', False)
        self.n_cand = self.config.get('n_cand', 10)
        self.soft_limit = self.config.get('soft_limit', 50)
        self.soft_reward_coef = self.config.get('soft_reward_coef', 0.1)
        self.filter_by_v = self.soft_allocate
        self.p = self.config.get('p', None)
        self.max_n_orders = 1000
        self.eps = 1e-4
        self.filter_k = self.config.get('filter_k', 50)
        self.current_time = 0
        self.current_frame = 0
        self.total_orders_end_time = 0
        if self.dataset_type in ['real', 'real_daily']:
            orders_df = pd.read_csv(f'dataset/preprocessed/preprocessed_origin_order.csv')
            orders_df['generate_time'] = pd.to_datetime(orders_df['generate_time'])
            start_date = self.config.get('start_date', '0417')
            end_date = self.config.get('end_date', '0517')
            start_date = pd.to_datetime(f'2024-{start_date[:2]}-{start_date[2:]}')
            end_date = pd.to_datetime(f'2024-{end_date[:2]}-{end_date[2:]}')
            self.orders_df = orders_df[(orders_df['generate_time'] >= start_date) & (orders_df['generate_time'] <= end_date)].copy()

        self.C_shelf = self.config.get('C_shelf', 5)
        self.C_sku = self.config.get('C_sku', 2)
        self.shelf_n_req_scale = self.config.get('shelf_n_req_scale', 10)
        self.workstation_n_req_scale = self.config.get('workstation_n_req_scale', 100)
        self.workstation_queue_time_scale = self.config.get('workstation_queue_time_scale', 100)
        self.cost_scale = self.config.get('cost_scale', 50)
        self.shelf_v_scale = self.config.get('shelf_v_scale', 20)
        self.workstation_v_scale = self.config.get('workstation_v_scale', 50)
        self.soft_orders_cnt_scale = self.config.get('soft_orders_cnt_scale', 10)
        self.num_orders_rest_scale = self.config.get('num_orders_rest_scale', 500)
        self.num_completed_soft_orders_scale = self.config.get('num_completed_soft_orders_scale', 1000)
        self.num_completed_requests_scale = self.config.get('num_completed_requests_scale', 1000)
        self.workstation_load_scale = self.config.get('workstation_load_scale', 200)

        self.batch_size = self.config.get('batch_size', 50)
        self.batch_buffer = []
        self.solver_time_limit = self.config.get('solver_time_limit', 10)
        self.batch_wait_time = 60
        
        self.use_bias = self.config.get('use_bias', False)
        self.L = (self.n_robots + self.filter_k) + self.n_workstations + self.n_robots + 1
        INF = 2**15 - 1
        self.observation_space = spaces.Dict(
            {
                "robots": spaces.Dict(
                    {
                        "state": spaces.MultiDiscrete([env_attr.n_robot_state] * self.n_robots),
                        "coord": spaces.Box(0, max(self.x_max, self.y_max), shape=(self.n_robots, 2), dtype=np.float32),
                        "shelf": spaces.MultiDiscrete([self.n_shelves + 1] * self.n_robots)
                    }
                ),
                "workstations": spaces.Dict(
                    {
                        "coord": spaces.Box(0, max(self.x_max, self.y_max), shape=(self.n_workstations, 2), dtype=np.float32),
                        "num_requests": spaces.Box(0, INF, shape=(self.n_workstations,), dtype=np.float32),
                        "distance": spaces.Box(0, self.x_max + self.y_max, shape=(self.n_workstations,), dtype=np.float32),
                        "current_queue_time": spaces.Box(0, INF, shape=(self.n_workstations,), dtype=np.float32),
                        "cost": spaces.Box(0, INF, shape=(self.n_workstations,), dtype=np.float32),
                        "load": spaces.Box(0, INF, shape=(self.n_workstations,), dtype=np.float32),
                    }
                ),
                "shelves": spaces.Dict(
                    {
                        "state": spaces.MultiDiscrete(
                            [self.n_robots + self.n_shelves] * self.n_shelves
                        ),
                        "num_requests": spaces.Box(0, INF, shape=(self.n_shelves + 1,), dtype=np.float32),
                    }
                ),
                "vacancies": spaces.Dict(
                    {
                        "state": spaces.MultiDiscrete(
                            [self.n_shelves * 3 + 1] * self.n_shelves
                        ),
                        "coord": spaces.Box(0, max(self.x_max, self.y_max), shape=(self.n_shelves, 2), dtype=np.float32),
                        "distance": spaces.Box(0, self.x_max + self.y_max, shape=(self.n_shelves,), dtype=np.float32),
                    }
                ),
                "global": spaces.Dict(
                    {
                        "next_robot": spaces.Discrete(self.n_robots),
                        "action_mask": spaces.MultiBinary(self.n_shelves + self.n_workstations),
                        "selected_idx": spaces.MultiDiscrete([self.n_vacancies + 1] * self.n_vacancies),
                        "len": spaces.Discrete(self.n_vacancies + 1),
                        "num_orders_rest": spaces.Box(0, INF, shape=(), dtype=np.float32),
                        "num_completed_soft_orders": spaces.Box(0, INF, shape=(), dtype=np.float32),
                        "num_completed_requests": spaces.Box(0, INF, shape=(), dtype=np.float32),
                        "robot_first_action": spaces.Box(low=-1, high=self.n_shelves + self.n_workstations, shape=(), dtype=np.int32),
                        "robot_last_action": spaces.Box(low=-1, high=self.n_shelves + self.n_workstations, shape=(), dtype=np.int32),
                        "heuristic_scores": spaces.Box(-INF, INF, shape=(self.n_shelves + self.n_workstations,), dtype=np.float32)
                    }
                ),
            }
        )
        self.action_space = spaces.Discrete(self.n_shelves + self.n_workstations)

        self.robot_offset = 1
        self.workstation_offset = self.robot_offset + self.n_robots
        self.vacancy_offset = self.workstation_offset + self.n_workstations
        self.will_pick_offset = self.n_shelves
        self.will_return_offset = self.n_shelves * 2
        self.empty_vacancy = self.n_shelves * 3

        self.robot_state_buffer = np.empty((self.n_robots), dtype=np.int32)

        self.workstation_num_requests_buffer = np.empty((self.n_workstations), dtype=np.float32)
        self.workstation_coord_buffer = np.empty((self.n_workstations, 2), dtype=np.float32)
        self.workstation_current_queue_time_buffer = np.empty((self.n_workstations), dtype=np.float32)
        self.workstation_pos_id = np.empty((self.n_workstations), dtype=np.int32)
        self.workstation_load_buffer = np.empty((self.n_workstations), dtype=np.float32)

        self.shelf_num_requests_buffer = np.empty((self.n_shelves + 1), dtype=np.float32)
        self.shelf_state_buffer = np.empty((self.n_shelves), dtype=np.int32)
        self.shelf_pos_id_buffer = np.empty((self.n_shelves,), dtype=np.int32)
        self.shelf_num_requests_buffer[-1] = 0

        self.vacancy_state_buffer = np.empty((self.n_shelves), dtype=np.int32)
        self.vacancy_coord_buffer = np.empty((self.n_shelves, 2), dtype=np.float32)
        self.vacancy_pos_id = np.empty((self.n_vacancies), dtype=np.int32)

        self.robots_action_record = [[] for _ in range(self.n_robots)]

        if self.soft_allocate:
            self.observation_space["workstations"]["v"] = spaces.Box(0, INF, shape=(self.n_workstations,), dtype=np.float32)
            self.observation_space["shelves"]["v"] = spaces.Box(0, INF, shape=(self.n_shelves + 1,), dtype=np.float32)
            self.observation_space["shelves"]["soft_orders_cnt"] = spaces.Box(0, INF, shape=(self.n_shelves + 1,), dtype=np.float32)
            self.workstation_v_buffer = np.empty((self.n_workstations), dtype=np.float32)
            self.shelf_v_buffer = np.empty((self.n_shelves + 1), dtype=np.float32)
            self.shelf_soft_orders_cnt_buffer = np.empty((self.n_shelves + 1), dtype=np.float32)
            self.shelf_v_buffer[-1] = 0
            self.shelf_soft_orders_cnt_buffer[-1] = 0

        self.w1 = self.config.get('jotp_w1', 1)
        self.w2 = self.config.get('jotp_w2', 1)

        if self.use_bias:
            self.observation_space["global"]["attn_mask_distance"] = spaces.Box(0, self.x_max + self.y_max, shape=(self.L, self.L), dtype=np.float32)
            self.observation_space["global"]["attn_mask_v"] = spaces.Box(0, INF, shape=(self.L, self.L), dtype=np.float32)

        self.total_skus = np.zeros((self.n_sku_types), dtype=np.int32)
        shelves = self.layout.get("shelves", None)
        for i in range(self.n_shelves):
            for k, v in shelves[i]["inventory"]:
                self.total_skus[k] += v
        self.num_orders = self.config.get("order_num_r")
        if self.dataset_type == 'real':
            self.sku_type_np = self.orders_df["sku_id"].to_numpy()
            self.num_np = self.orders_df["num"].to_numpy()
            self.generate_time_np = (self.orders_df["generate_time"].astype('int64') // 10**9).to_numpy()
            self.order_id_np = self.orders_df["pick_order_id"].to_numpy()
            self.gap = self.config.get("gap", 300)
            self.intervals = split_by_gap(self.generate_time_np, self.gap)
            self.intervals = filter_intervals_by_length(self.intervals, self.num_orders)
            self.start_points = []
            for l, r in self.intervals:
                self.start_points.extend(list(range(l, r - self.num_orders + 1)))
        elif self.dataset_type == 'real_daily':
            self.orders_df['date_str'] = self.orders_df['generate_time'].dt.strftime('%Y-%m-%d')
            self.unique_dates = sorted(self.orders_df['date_str'].unique())
        else:
            self.alpha = self.config.get("alpha", 2)
            self.max_details_num = self.config.get("max_details_num", 4)
            self.max_sku_num = self.config.get("max_sku_num", 4)

    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def reset(self, *, seed=None, options=None):
        if options == "reset_obs":
            self.last_obs = None
        if self.stage != "train" and self.last_obs is not None:
            return self.last_obs, self.last_info
        self.current_seed = -1
        if seed is None:
            seed = next(self.seed_iter)
            self.current_seed = seed
        self.seed(seed)
        self.instance_idx += 1
        self.log(f"Reset environment. idx={self.instance_idx}, seed={seed}, stage={self.stage}")
        self.current_frame = 0
        self.current_time = 0
        self.makespan = 0
        self.distance = 0
        self.hit_count = 0
        self.events_queue = []
        self.map_id = np.zeros((self.x_max, self.y_max), dtype=np.int32)
        self.pickup_mask = np.zeros((self.n_vacancies), dtype=np.int32)
        self.requests = []
        self.shelf_total_requests = np.zeros((self.n_shelves), dtype=np.int32)
        self.vacancies_with_requests = set()
        self.empty_vacancies_set = set()
        self.orders_v = [[] for _ in range(self.max_n_orders)]
        self.num_completed_orders = 0
        self.total_reward = 0
        self.total_end_time = 0
        self.num_completed_soft_orders = 0
        self.num_completed_requests = 0
        self.end_T = np.zeros((self.n_robots,), dtype=np.float64)
        if self.soft_allocate:
            self.v_matrix = np.zeros((self.n_shelves, self.n_workstations), dtype=np.float64)
        self.robots_action_record = [[] for _ in range(self.n_robots)]

        self.robots = [
            {
                "coord": (0, 0), 
                "state": RobotState.RETURN, 
                "target": None, 
                "shelf": self.n_shelves, 
                "end_time": 0, 
                "queue_time": 0,
                "orders": [],
                "is_next_pickup": True
            } for r in range(self.n_robots)
        ]
        self.end_robots = 0
        robots = self.layout.get("robots", None)
        assert len(robots) >= self.n_robots, "n_robots wrong."
        for i in range(self.n_robots):
            heapq.heappush(self.events_queue, (0, Event.DECIDE, i))
            self.robots[i]["coord"] = tuple(robots[i])
            self.map_id[self.robots[i]["coord"][0]][self.robots[i]["coord"][1]] = i + self.robot_offset
            self.robot_state_buffer[i] = self.robots[i]["state"].value

        workstations = self.layout.get("workstations", None)
        assert len(workstations) == self.n_workstations, "n_workstations wrong."
        self.workstations = []
        for i in range(self.n_workstations):
            self.workstations.append(
                {
                    "coord": workstations[i], 
                    'num_requests': 0, 
                    'orders': dict(), 
                    'requests': [[] for _ in range(self.n_shelves)],
                    'current_queue_time': 0,
                    'queue': [],
                    'end_time': 0,
                    'load': 0
                }
            )
            self.workstation_coord_buffer[i][0] = workstations[i][0]
            self.workstation_coord_buffer[i][1] = workstations[i][1]
            if self.use_norm:
                self.workstation_coord_buffer[i][0] /= self.x_max
                self.workstation_coord_buffer[i][1] /= self.y_max
            self.workstation_pos_id[i] = encode(workstations[i][0], workstations[i][1], self.y_max)
            self.map_id[workstations[i][0]][workstations[i][1]] = i + self.workstation_offset
            self.workstation_num_requests_buffer[i] = 0
            self.workstation_current_queue_time_buffer[i] = 0
            self.workstation_load_buffer[i] = 0
            if self.soft_allocate:
                self.workstations[-1]['v'] = 0
                self.workstation_v_buffer[i] = 0

        total_skus = self.total_skus.copy()
        shelves = self.layout.get("shelves", None)
        assert len(shelves) == self.n_shelves, "n_shelves wrong."
        self.shelves = []
        self.vacancies = []
        self.sku_index = [set() for _ in range(self.n_sku_types)]
        for i in range(self.n_shelves):
            self.shelves.append(
                {
                    'num_requests': 0,
                    'state': self.n_robots + i,
                    'requests': [[] for _ in range(self.n_workstations)],
                    'intervals': [],
                    'request_time': []
                }
            )
            sku_manager = SkuManager(self.max_len, self.n_sku_types, shelves[i]['inventory'])
            self.shelves[-1]['inventory'] = sku_manager
            for k, _ in shelves[i]['inventory']:
                self.sku_index[k].add(i)
            self.shelf_num_requests_buffer[i] = 0
            self.shelf_state_buffer[i] = self.n_robots + i
            self.vacancy_coord_buffer[i][0] = shelves[i]['coord'][0]
            self.vacancy_coord_buffer[i][1] = shelves[i]['coord'][1]
            self.vacancy_state_buffer[i] = i
            if self.use_norm:
                self.vacancy_coord_buffer[i][0] /= self.x_max
                self.vacancy_coord_buffer[i][1] /= self.y_max
            self.vacancy_pos_id[i] = encode(shelves[i]['coord'][0], shelves[i]['coord'][1], self.y_max)
            self.vacancies.append({"coord": shelves[i]["coord"], "state": i})
            self.map_id[shelves[i]["coord"][0]][shelves[i]["coord"][1]] = i + self.vacancy_offset
            if self.soft_allocate:
                self.shelves[-1]['v'] = 0
                self.shelves[-1]['soft_orders'] = set()
                self.shelf_v_buffer[i] = 0
                self.shelf_soft_orders_cnt_buffer[i] = 0
            self.shelf_pos_id_buffer[i] = self.vacancy_pos_id[i]

        self.orders = []
        max_end_time = 0
        current_orders_num = 0
        if self.dataset_type == "real":
            total_orders_num = self.num_orders
            avg_detail = 1.68
            start = self.np_random.choice(self.start_points, size=1, replace=False)[0]
            offset = self.generate_time_np[start]
            i = start
            while i <= start + self.num_orders - 1:
                j = i
                while j <= start + self.num_orders - 1 and self.order_id_np[j] == self.order_id_np[i]:
                    j += 1
                order_details = SkuManager(self.max_len, self.n_sku_types)
                while i < j:
                    sku_type = self.sku_type_np[i]
                    num = self.num_np[i]
                    total_skus[sku_type] -= num
                    order_details.add(sku_type, num)
                    assert total_skus[sku_type] >= 0, f"sku {sku_type} insufficient."
                    i += 1
                appear_time = self.generate_time_np[i - 1] - offset
                max_end_time = max(max_end_time, appear_time)
                self.orders.append((appear_time, order_details, current_orders_num))
                current_orders_num += 1
                self.log(
                    f"Generate order {current_orders_num}: time={appear_time} details={order_details}",
                    LOGLEVEL.INFO,
                )
        elif self.dataset_type == 'real_daily':
            date_idx = self.instance_idx % len(self.unique_dates)
            target_date = self.unique_dates[date_idx]
            daily_df = self.orders_df[self.orders_df['date_str'] == target_date]
            
            sku_type_np = daily_df["sku_id"].to_numpy()
            num_np = daily_df["num"].to_numpy()
            generate_time_np = (daily_df["generate_time"].astype('int64') // 10**9).to_numpy()
            order_id_np = daily_df["pick_order_id"].to_numpy()
            
            offset = generate_time_np[0]
            i = 0
            n = len(daily_df)
            
            while i < n:
                j = i
                while j < n and order_id_np[j] == order_id_np[i]:
                    j += 1
                order_details = SkuManager(self.max_len, self.n_sku_types)
                while i < j:
                    sku_type = sku_type_np[i]
                    num = num_np[i]
                    total_skus[sku_type] -= num
                    order_details.add(sku_type, num)
                    assert total_skus[sku_type] >= 0, f"sku {sku_type} insufficient."
                    i += 1
                appear_time = generate_time_np[i - 1] - offset
                max_end_time = max(max_end_time, appear_time)
                self.orders.append((appear_time, order_details, current_orders_num))
                current_orders_num += 1
                self.log(
                    f"Generate order {current_orders_num}: time={appear_time} details={order_details}",
                    LOGLEVEL.INFO,
                )
        else:
            total_orders_num = self.num_orders
            wave_size = self.config.get("wave_size", 50)
            wave_time = self.config.get("wave_time", 60)
            wave_nums = (total_orders_num + wave_size - 1) // wave_size
            self.details_num = np.minimum(self.np_random.pareto(self.alpha, total_orders_num) + 1, self.max_details_num).astype(np.int32)
            total_details_num = np.sum(self.details_num)
            self.sku_num = np.minimum(self.np_random.pareto(self.alpha, total_details_num) + 1, self.max_sku_num).astype(np.int32)
            ptr = 0
            for i in range(total_orders_num):
                appear_time = self.np_random.integers(
                    0, wave_nums - 1, endpoint=True
                ) * wave_time + self.np_random.integers(-3, 3, endpoint=True)
                appear_time = max(appear_time, 0)
                max_end_time = max(max_end_time, appear_time)
                for j in range(self.details_num[i]):
                    nonzero_idx = np.nonzero(total_skus)[0]
                    if len(nonzero_idx) == 0:
                        break
                    sku_type = self.np_random.choice(nonzero_idx)
                    num = self.sku_num[ptr]
                    ptr += 1
                    total_skus[sku_type] -= min(num, total_skus[sku_type])
                    if j == 0:
                        order_details = SkuManager(self.max_len, self.n_sku_types)
                    order_details.add(sku_type, num)
                self.orders.append((appear_time, order_details, current_orders_num))
                current_orders_num += 1
                self.log(
                    f"Generate order {current_orders_num}: time={appear_time} details={order_details}",
                    LOGLEVEL.INFO,
                )
        self.log(
            f"Generated instance: {self.instance_idx}. Total: {len(self.orders)}. Time span: {self.orders[-1][0] - self.orders[0][0]}."
        )
        self.total_orders_end_time += max_end_time
        self.orders_cnt = 0
        self.orders_total_time = 0
        for i, (time, _, _) in enumerate(self.orders):
            heapq.heappush(self.events_queue, (time, Event.ORDER, i))
        
        obs = self._get_obs()
        return obs, {"num_orders": len(self.orders), "time_span": self.orders[-1][0] - self.orders[0][0], "timestamp": self.current_time}

    def modify_dispatch_heuristic(self, dispatch_heuristic):
        self.dispatch_heuristic = dispatch_heuristic

    def _update_pickup_mask(self, x):
        if x >= 0:
            state = self.vacancies[x]['state']
            if state == self.empty_vacancy:
                self.pickup_mask[x] = 0
                self.empty_vacancies_set.add(x)
                self.vacancies_with_requests.discard(x)
            elif 0 <= state < self.n_shelves:
                shelf_id = state
                self.empty_vacancies_set.discard(x)
                valid = (self.soft_allocate and self.shelves[shelf_id]['v'] > self.eps) or\
                      (self.shelves[shelf_id]['num_requests'] > 0)
                if valid:
                    self.pickup_mask[x] = 1
                    self.vacancies_with_requests.add(x)
                else:
                    self.pickup_mask[x] = 0
                    self.vacancies_with_requests.discard(x)
            else:
                self.pickup_mask[x] = 0
                self.empty_vacancies_set.discard(x)
                self.vacancies_with_requests.discard(x)

    def _update_all(self, v):
        for i in np.flatnonzero(self.pickup_mask == v):
            self._update_pickup_mask(i)

    def _decode_action(self, action):
        if action < self.n_vacancies:
            return self.vacancies[action]["coord"]
        else:
            return self.workstations[action - self.n_vacancies]["coord"]
        
    def _update_current_time(self, time):
        if self.current_time < time:
            d = time - self.current_time
            for id, workstation in enumerate(self.workstations):
                if workstation['current_queue_time'] > 0:
                    workstation['current_queue_time'] -= d
                    self.workstation_current_queue_time_buffer[id] = workstation['current_queue_time']
                    assert workstation['current_queue_time'] >= 0
                while workstation['queue'] and workstation['queue'][-1][1] <= time:
                    workstation['queue'].pop()
            for robot in self.robots:
                cx, cy = robot['coord']
                if robot['target'] is None:
                    continue
                tx, ty = robot['target']
                t = d
                dx = min(np.abs(cx - tx), t)
                if cx <= tx:
                    cx += dx
                else:
                    cx -= dx
                t -= dx
                dy = min(np.abs(cy - ty), t)
                if cy <= ty:
                    cy += dy
                else:
                    cy -= dy
                t -= dy
                robot['coord'] = (cx, cy)
                if robot['shelf'] != self.n_shelves:
                    sid = robot['shelf']
                    self.shelf_pos_id_buffer[sid] = encode(cx, cy, self.y_max)
                if robot['state'] == RobotState.DELIVER:
                    robot['queue_time'] -= d
                    assert robot['queue_time'] >= 0
            self.current_time = time

    def scaled_p_norm_reward(self):
        if self.p >= 100:
            return np.max(self.end_T)
        elif self.p == 1:
            return np.sum(self.end_T)
        else:
            return np.sum((self.end_T / self.n_robots) ** self.p) ** (1.0 / self.p)

    def step(self, action):
        if self.stage != "train" and self.last_obs is not None:
            return self.last_obs, self.last_info["reward"], True, False, self.last_info

        time, priority, robot_id = heapq.heappop(self.events_queue)
        assert priority in [Event.DECIDE], f"Event invalid. Event: {str(priority)}"
        self._update_current_time(time)
        self.current_frame += 1
        assert self.current_frame < env_attr.max_frame, "Endless."

        self.robots_action_record[robot_id].append(int(action))

        robot = self.robots[robot_id]
        target_x, target_y = self._decode_action(action)
        reward = 0
        robot_x, robot_y = robot["coord"]
        dis = self.distance_matrix[encode(robot_x, robot_y, self.y_max)][encode(target_x, target_y, self.y_max)]
        queue_penalty = 0
        finish_priority = None
        if robot["state"] == RobotState.RETURN:
            finish_priority = Event.FINISH_PICK
            vacancy_id = self.map_id[target_x][target_y] - self.vacancy_offset
            shelf_id = self.vacancies[vacancy_id]["state"]
            assert 0 <= vacancy_id < self.n_shelves, f"Robot {robot_id} target invalid (phase: 0)."
            assert 0 <= shelf_id < self.n_shelves, f"No shelf on ({target_x}, {target_y}) (phase: 0)."
            assert robot["shelf"] == self.n_shelves, f"Robot {robot_id} already carries shelf (phase: 0)."
            vacancy = self.vacancies[vacancy_id]
            vacancy["state"] = self.will_pick_offset + shelf_id
            self.vacancy_state_buffer[vacancy_id] = vacancy["state"]
            self._update_pickup_mask(vacancy_id)
            robot['is_next_pickup'] = False
            if self.p is not None:
                reward += self.scaled_p_norm_reward()
                self.end_T[robot_id] = self.current_time + dis
                reward -= self.scaled_p_norm_reward()
            self.log(f"Robot {robot_id} decides to pick shelf {shelf_id}.", LOGLEVEL.INFO)
            if self.soft_allocate:
                num_completed_soft_orders = 0
                for order_id in self.shelves[shelf_id]['soft_orders']:
                    new_orders_v = []
                    for order_shelf_id, order_workstation_id, v in self.orders_v[order_id]:
                        if order_shelf_id == shelf_id:
                            new_orders_v.append((order_shelf_id, order_workstation_id, v))
                            continue
                        self._update_v(order_shelf_id, order_workstation_id, -v)
                        shelf = self.shelves[order_shelf_id]
                        if shelf['v'] <= self.eps and shelf['state'] >= self.n_robots:
                            self._update_pickup_mask(shelf['state'] - self.n_robots)
                        shelf['soft_orders'].discard(order_id)
                        self.shelf_soft_orders_cnt_buffer[order_shelf_id] -= 1
                    self.orders_v[order_id] = new_orders_v
                    num_completed_soft_orders += 1
                self.num_completed_soft_orders += num_completed_soft_orders

        elif robot["state"] == RobotState.PICK:
            self.hit_count += 1
            finish_priority = Event.FINISH_DELIVER
            workstation_id = self.map_id[target_x][target_y] - self.workstation_offset
            assert 0 <= workstation_id < self.n_workstations, f"Robot {robot_id} target invalid (phase: 1)."
            shelf_id = robot["shelf"]

            if self.soft_allocate:
                processed_orders = set()
                for order_id in self.shelves[shelf_id]['soft_orders']:
                    if self.workstations[workstation_id]['load'] > self.soft_limit and len(processed_orders) > 0:
                        break
                    processed_orders.add(order_id)

                    for order_shelf_id, order_workstation_id, v in self.orders_v[order_id]:
                        self._update_v(order_shelf_id, order_workstation_id, -v)
                        shelf = self.shelves[order_shelf_id]
                        if shelf['v'] <= self.eps and shelf['state'] >= self.n_robots:
                            self._update_pickup_mask(shelf['state'] - self.n_robots)
                        if order_shelf_id != shelf_id:
                            shelf['soft_orders'].discard(order_id)
                            self.shelf_soft_orders_cnt_buffer[order_shelf_id] -= 1
                    order_details = self.orders[order_id][1]
                    result, total, _, sku_remove = SkuManager.reduce_common(order_details, self.shelves[shelf_id]['inventory'])
                    for k in sku_remove:
                        self.sku_index[k].discard(shelf_id)
                    for sku_type, sku_num in result:
                        self._create_request(sku_type, sku_num, order_id, shelf_id, workstation_id)
                    self._select_shelves_min_distance(workstation_id, order_details, order_id)
                
                self.shelves[shelf_id]['soft_orders'] -= processed_orders
                self.shelf_soft_orders_cnt_buffer[shelf_id] -= len(processed_orders)

            shelf = self.shelves[shelf_id]
            workstation = self.workstations[workstation_id]
            num_process_sku = 0
            for request_id in shelf['requests'][workstation_id]:
                sku_type, sku_num, order_id, _, _ = self.requests[request_id]
                num_process_sku += sku_num
            process_time = self._process_time_for_qty(num_process_sku)
            l = self.current_time + dis
            r = l + process_time
            if l < r:
                workstation['queue'], delay, start = insert_and_propagate(workstation['queue'], (l, r))
                queue_penalty = start - l + process_time + delay
                if self.p is not None:
                    reward += self.scaled_p_norm_reward()
                    for _, right, r_id in workstation['queue']:
                        self.end_T[r_id] = right
                    reward -= self.scaled_p_norm_reward()
            robot['is_next_pickup'] = False
            self.log(
                f"Robot {robot_id} decides to deliver shelf {shelf_id} to workstation {workstation_id}.", LOGLEVEL.INFO
            )
        elif robot["state"] == RobotState.QUEUE:
            finish_priority = Event.FINISH_RETURN
            shelf_id = robot["shelf"]
            vacancy_id = self.map_id[target_x][target_y] - self.vacancy_offset
            assert 0 <= shelf_id < self.n_shelves, f"Robot {robot_id} carry invalid shelf (phase: 2)."
            assert 0 <= vacancy_id < self.n_vacancies, f"Robot {robot_id} target invalid (phase: 2)."
            vacancy = self.vacancies[vacancy_id]
            vacancy["state"] = shelf_id + self.will_return_offset
            self.vacancy_state_buffer[vacancy_id] = vacancy["state"]
            self._update_pickup_mask(vacancy_id)
            robot['is_next_pickup'] = True
            if self.p is not None:
                reward += self.scaled_p_norm_reward()
                self.end_T[robot_id] = self.current_time + dis
                reward -= self.scaled_p_norm_reward()
            self.log(f"Robot {robot_id} decides to return shelf {shelf_id} to ({target_x}, {target_y}).", LOGLEVEL.INFO)
        elif robot["state"] == RobotState.END:
            dis = 0
        else:
            raise ValueError(f"Robot {robot_id} state error. Robot state: {str(robot['state'])}")

        finish_time = self.current_time + dis
        robot["target"] = (target_x, target_y)
        if (finish_priority == Event.FINISH_RETURN and self.num_completed_orders == len(self.orders)) or\
            robot["state"] == RobotState.END:
            if finish_priority == Event.FINISH_RETURN:
                heapq.heappush(self.events_queue, (finish_time, finish_priority, robot_id))
                robot["end_time"] = finish_time
            self.total_end_time += robot["end_time"]
            robot["state"] = RobotState.END
            self.robot_state_buffer[robot_id] = robot["state"].value
            self.end_robots += 1
        else:
            heapq.heappush(self.events_queue, (finish_time, finish_priority, robot_id))
            should_push_decide = True
            if finish_priority == Event.FINISH_DELIVER:
                should_push_decide = False
            if should_push_decide:
                heapq.heappush(self.events_queue, (finish_time, Event.DECIDE, robot_id))

        if self.p is None:
            reward -= (dis + queue_penalty)
        self.total_reward += reward
        self.makespan = max(self.makespan, finish_time)
        self.distance += dis
        if robot["state"] != RobotState.END:
            self.log(
                f"Robot {robot_id} will take action ({robot_x}, {robot_y}) -> ({target_x}, {target_y}), reward={reward}",
                LOGLEVEL.INFO,
            )
        done = self.end_robots == self.n_robots
        obs = self._get_obs()
        info = {"distance": dis, "timestamp": self.current_time}
        if done:
            info["makespan"] = self.makespan
            info["distance"] = self.distance
            info["reward"] = self.total_reward
            info["seed"] = self.current_seed
            info["hit_count"] = self.hit_count
            assert self.orders_total_time > 0
            assert self.shelf_num_requests_buffer.sum() == 0 and self.workstation_num_requests_buffer.sum() == 0, f'seed: {self.current_seed}'
            info["orders_completed_time"] = self.orders_total_time / len(self.orders)
            self.last_obs = obs
            self.last_info = info
        return obs, reward, done, False, info

    def _allocate_workstation(self, order_id):
        if self.dispatch_heuristic == 'random':
            return self.np_random.integers(0, self.n_workstations, endpoint=False)
        elif self.dispatch_heuristic == 'least_workload':
            min_load = float('inf')
            selected_id = -1
            for i in range(self.n_workstations):
                load = self.workstations[i]['load']
                if load < min_load:
                    min_load = load
                    selected_id = i
            return selected_id
        elif self.dispatch_heuristic == 'fcfs':
            return order_id % self.n_workstations
        else: 
            min_queue = float('inf')
            selected_id = -1
            for i in range(self.n_workstations):
                if self.workstations[i]['load'] == 0:
                    queue_len = 0
                elif self.workstations[i]['queue'] == []:
                    queue_len = self.current_time
                else:
                    queue_len = self.workstations[i]['queue'][0][1]
                if queue_len < min_queue:
                    min_queue = queue_len
                    selected_id = i
            return selected_id
        
    def _update_v(self, shelf_id, workstation_id, value):
        shelf = self.shelves[shelf_id]
        workstation = self.workstations[workstation_id]
        shelf['v'] += value
        workstation['v'] += value
        self.shelf_v_buffer[shelf_id] += value
        self.workstation_v_buffer[workstation_id] += value
        self.v_matrix[shelf_id][workstation_id] += value
        if shelf['state'] >= self.n_robots:
            self._update_pickup_mask(shelf['state'] - self.n_robots)

    def _soft_allocate(self, order_details, order_id):
        candidates = list(self._candidate_shelves_for_order(order_details))
        if not candidates:
            return []
            
        match_skus = np.zeros((self.n_shelves), dtype=np.int32)
        for shelf_id in candidates:
            match_skus[shelf_id] = SkuManager.reduce_common(order_details, self.shelves[shelf_id]['inventory'], False)[1]

        cand_arr = np.array(candidates, dtype=np.int32)
        cand_matches = match_skus[cand_arr]
        cand_pos_ids = np.array([self._shelf_pos_id(sid) for sid in candidates], dtype=np.int32)

        shelves_set = set()
        
        k = min(len(candidates), self.n_cand)

        for workstation_id in range(self.n_workstations):
            workstation_pos_id = self.workstation_pos_id[workstation_id]
            dists = self.distance_matrix[cand_pos_ids, workstation_pos_id]
            
            v_values = cand_matches / np.maximum(dists, 1.0)

            if k == len(candidates):
                top_k_indices = np.arange(k)
            else:
                top_k_indices = np.argpartition(-v_values, k-1)[:k]

            for idx in top_k_indices:
                shelf_id = candidates[idx]
                v = v_values[idx]
                self._update_v(shelf_id, workstation_id, v)
                self.orders_v[order_id].append((shelf_id, workstation_id, v))
                self.shelves[shelf_id]['soft_orders'].add(order_id)
                self.shelf_soft_orders_cnt_buffer[shelf_id] += 1
                shelves_set.add(shelf_id)
            
        return list(shelves_set)

    def get_next_robot(self):
        while self.events_queue and self.events_queue[0][1] in [
            Event.ORDER, Event.FINISH_PICK, Event.FINISH_DELIVER,
            Event.FINISH_RETURN, Event.FINISH_QUEUE
        ]:
            self._update_current_time(self.events_queue[0][0])
            if self.events_queue[0][1] == Event.ORDER:
                order_time, _, order_id = heapq.heappop(self.events_queue)
                order_details = self.orders[order_id][1]
                self.orders_cnt += 1
                self.orders_total_time -= order_time
                shelves_list = None
                
                if self.soft_allocate:
                    shelves_list = self._soft_allocate(order_details, order_id)
                else: 
                    workstation_id = self._allocate_workstation(order_id)
                    shelves_list, n_reqs = self._select_shelves_min_distance(workstation_id, order_details, order_id)
                if shelves_list is not None:
                    for shelf_id in shelves_list:
                        self._update_pickup_mask(self.shelves[shelf_id]['state'] - self.n_robots)
            else:
                time, priority, robot_id = heapq.heappop(self.events_queue)
                robot = self.robots[robot_id]
                robot_x, robot_y = robot["coord"]
                if priority == Event.FINISH_PICK:
                    current_vacancy_id = self.map_id[robot_x][robot_y] - self.vacancy_offset
                    assert 0 <= current_vacancy_id < self.n_vacancies
                    current_vacancy = self.vacancies[current_vacancy_id]
                    assert self.will_pick_offset <= current_vacancy["state"] < self.n_shelves + self.will_pick_offset
                    shelf_id = current_vacancy["state"] - self.will_pick_offset
                    self.log(f"Robot {robot_id} picked shelf {shelf_id}.", LOGLEVEL.INFO)
                    shelf = self.shelves[shelf_id]
                    shelf["state"] = robot_id
                    self.shelf_state_buffer[shelf_id] = shelf["state"]
                    self.shelf_pos_id_buffer[shelf_id] = encode(robot_x, robot_y, self.y_max)
                    robot["shelf"] = shelf_id
                    current_vacancy["state"] = self.empty_vacancy
                    self.vacancy_state_buffer[current_vacancy_id] = current_vacancy["state"]
                    self._update_pickup_mask(current_vacancy_id)
                    robot['state'] = RobotState.PICK
                    self.robot_state_buffer[robot_id] = robot['state'].value
                elif priority == Event.FINISH_DELIVER:
                    robot['state'] = RobotState.DELIVER
                    self.robot_state_buffer[robot_id] = robot['state'].value
                    workstation_id = self.map_id[robot_x][robot_y] - self.workstation_offset
                    workstation = self.workstations[workstation_id]
                    shelf_id = robot['shelf']
                    shelf = self.shelves[shelf_id]
                    self.log(f"Robot {robot_id} delivered shelf {shelf_id} to workstation {workstation_id}.", LOGLEVEL.INFO)
                    num_process_sku = 0
                    for request_id in shelf['requests'][workstation_id]:
                        sku_type, sku_num, order_id, _, _ = self.requests[request_id]
                        num_process_sku += sku_num
                        self._update_num_requests(-1, shelf_id, workstation_id)
                        self.num_completed_requests += 1
                        robot['orders'].append(order_id)
                        workstation['load'] -= sku_num
                        self.workstation_load_buffer[workstation_id] -= sku_num
                    shelf['requests'][workstation_id] = []
                    workstation['requests'][shelf_id] = []
                    process_time = self._process_time_for_qty(num_process_sku)
                    workstation['current_queue_time'] += process_time
                    robot['queue_time'] = workstation['current_queue_time']
                    self.workstation_current_queue_time_buffer[workstation_id] = workstation['current_queue_time']
                    heapq.heappush(self.events_queue, (self.current_time + robot['queue_time'], Event.FINISH_QUEUE, robot_id))
                elif priority == Event.FINISH_RETURN:
                    current_vacancy_id = self.map_id[robot_x][robot_y] - self.vacancy_offset
                    assert 0 <= current_vacancy_id < self.n_shelves
                    current_vacancy = self.vacancies[current_vacancy_id]
                    current_vacancy["state"] -= self.will_return_offset
                    shelf_id = current_vacancy["state"]
                    shelf = self.shelves[shelf_id]
                    shelf["state"] = self.n_robots + current_vacancy_id
                    self.shelf_state_buffer[shelf_id] = shelf["state"]
                    self.shelf_pos_id_buffer[shelf_id] = self.vacancy_pos_id[current_vacancy_id]
                    robot["shelf"] = self.n_shelves
                    self.log(f"Robot {robot_id} returned shelf {shelf_id} to ({robot_x}, {robot_y}).", LOGLEVEL.INFO)
                    self.vacancy_state_buffer[current_vacancy_id] = current_vacancy["state"]
                    self._update_pickup_mask(current_vacancy_id)
                    assert 0 <= current_vacancy["state"] < self.n_shelves
                    robot['end_time'] = time
                    robot['state'] = RobotState.RETURN
                    self.robot_state_buffer[robot_id] = robot['state'].value
                elif priority == Event.FINISH_QUEUE:
                    robot['state'] = RobotState.QUEUE
                    shelf_id = robot['shelf']
                    shelf = self.shelves[shelf_id]
                    if shelf['num_requests'] > 0:
                        robot['state'] = RobotState.PICK
                    self.robot_state_buffer[robot_id] = robot['state'].value
                    heapq.heappush(self.events_queue, (self.current_time, Event.DECIDE, robot_id))
                    workstation_id = self.map_id[robot_x][robot_y] - self.workstation_offset
                    assert 0 <= workstation_id < self.n_workstations
                    workstation = self.workstations[workstation_id]
                    for order_id in robot['orders']:
                        workstation['orders'][order_id][0] -= 1
                        workstation['orders'][order_id][1] = max(workstation['orders'][order_id][1], self.current_time)
                        if workstation['orders'][order_id][0] == 0:
                            self.orders_total_time += workstation['orders'][order_id][1]
                            del workstation['orders'][order_id]
                            self.num_completed_orders += 1
                            self.log(f"Order {order_id} completed at time {self.current_time}.", LOGLEVEL.INFO)
                    robot['orders'] = []
                    workstation['end_time'] = time
        return self.events_queue[0][2] if self.events_queue else 0
    
    def _norm(self, obs):
        obs['vacancies']['distance'] /= (self.x_max + self.y_max)
        obs['workstations']['distance'] /= (self.x_max + self.y_max)
        obs['robots']['coord'][:, 0] /= self.x_max
        obs['robots']['coord'][:, 1] /= self.y_max

        obs['shelves']['num_requests'] /= self.shelf_n_req_scale
        obs['workstations']['num_requests'] /= self.workstation_n_req_scale
        obs['workstations']['current_queue_time'] /= self.workstation_queue_time_scale
        obs['workstations']['cost'] /= self.cost_scale
        obs['workstations']['load'] /= self.workstation_load_scale
        obs['global']['num_orders_rest'] /= self.num_orders_rest_scale
        obs['global']['num_completed_soft_orders'] /= self.num_completed_soft_orders_scale
        obs['global']['num_completed_requests'] /= self.num_completed_requests_scale

        if self.soft_allocate:
            obs['workstations']['v'] /= self.workstation_v_scale
            obs['shelves']['v'] /= self.shelf_v_scale
            obs['shelves']['soft_orders_cnt'] /= self.soft_orders_cnt_scale
        
        if self.use_bias:
            obs['global']['attn_mask_distance'] /= (self.x_max + self.y_max)
            obs['global']['attn_mask_v'] /= self.shelf_v_scale

    def _get_obs(self):
        next_robot = self.get_next_robot()
        robot_x, robot_y = self.robots[next_robot]["coord"]
        robots_obs = {
            "state": self.robot_state_buffer,
            "coord": np.array([robot["coord"] for robot in self.robots], dtype=np.float32),
            "shelf": np.array([robot["shelf"] for robot in self.robots], dtype=np.int32),
        }

        workstations_obs = {
            "coord": self.workstation_coord_buffer, 
            "num_requests": self.workstation_num_requests_buffer.copy(),
            "current_queue_time": self.workstation_current_queue_time_buffer.copy(),
            "load": self.workstation_load_buffer.copy(),
        }
        if self.soft_allocate:
            workstations_obs["v"] = self.workstation_v_buffer.copy()
        workstations_obs["distance"] = self.distance_matrix\
            [encode(robot_x, robot_y, self.y_max)][self.workstation_pos_id].astype(np.float32)
        workstations_obs["cost"] = np.zeros((self.n_workstations,), dtype=np.float32)
        shelf_id = robots_obs["shelf"][next_robot]
        if shelf_id != self.n_shelves:
            shelf = self.shelves[shelf_id]
            for i in range(self.n_workstations):
                dis = np.abs(workstations_obs["coord"][i][0] - robot_x) + np.abs(workstations_obs["coord"][i][1] - robot_y)
                num_process_sku = 0
                for request_id in shelf['requests'][i]:
                    sku_type, sku_num, order_id, _, _ = self.requests[request_id]
                    num_process_sku += sku_num
                process_time = self._process_time_for_qty(num_process_sku)
                l = self.current_time + dis
                r = l + process_time
                if l < r:
                    _, delay, start = insert_and_propagate(self.workstations[i]['queue'], (l, r))
                    workstations_obs["cost"][i] = start - l + process_time + delay

        shelves_obs = {
            "state": self.shelf_state_buffer,
            "num_requests": self.shelf_num_requests_buffer.copy(),
        }
        if self.soft_allocate:
            shelves_obs["v"] = self.shelf_v_buffer.copy()
            shelves_obs["soft_orders_cnt"] = self.shelf_soft_orders_cnt_buffer.copy()

        vacancies_obs = {
            "state": self.vacancy_state_buffer,
            "coord": self.vacancy_coord_buffer,
        }
        vacancies_obs["distance"] = self.distance_matrix\
            [encode(robot_x, robot_y, self.y_max)][self.vacancy_pos_id].astype(np.float32)

        action_mask = np.zeros((self.n_shelves + self.n_workstations), dtype=np.int32)
        if not self.events_queue:
            pass
        elif self.robots[next_robot]["state"] == RobotState.RETURN:
            action_mask[:self.n_vacancies] = self.pickup_mask
            if not np.any(action_mask):
                reschedule_robots = []
                reschedule_events = []
                unchanged_events = []
                while self.events_queue and self.events_queue[0][1] not in [Event.ORDER, Event.FINISH_RETURN]:
                    time, priority, robot_id = heapq.heappop(self.events_queue)
                    if priority == Event.DECIDE and self.robots[robot_id]['is_next_pickup']:
                        reschedule_robots.append(robot_id)
                        reschedule_events.append((time, priority, robot_id))
                    else:
                        unchanged_events.append((time, priority, robot_id))
                next_time = None
                if self.events_queue:
                    next_time = self.events_queue[0][0]
                for event in unchanged_events:
                    heapq.heappush(self.events_queue, event)
                if next_time:
                    self.log(
                        f"No shelf needed. Reschedule robots {reschedule_robots} in time {next_time}.",
                        log_level=LOGLEVEL.WARN,
                    )
                    for origin_time, priority, robot_id in reschedule_events:
                        heapq.heappush(self.events_queue, (next_time, Event.DECIDE, robot_id))
                else:
                    self.log(f"Finished. Robots {reschedule_robots} end in time {time}.", log_level=LOGLEVEL.WARN)
                    for _, _, robot_id in reschedule_events:
                        self.robots[robot_id]["state"] = RobotState.END
                        heapq.heappush(self.events_queue, (time, Event.DECIDE, robot_id))
                return self._get_obs()
                
        elif self.robots[next_robot]['state'] in [RobotState.PICK, RobotState.QUEUE]:
            shelf_id = self.robots[next_robot]['shelf']
            for i in range(self.n_workstations):
                if len(self.shelves[shelf_id]['requests'][i]) != 0:
                    action_mask[self.n_vacancies + i] = 1
            if not np.any(action_mask) and self.soft_allocate and self.robots[next_robot]['state'] == RobotState.PICK:
                for i in range(self.n_workstations):
                    if self.v_matrix[shelf_id][i] > self.eps:
                        action_mask[self.n_vacancies + i] = 1
            if not np.any(action_mask):
                if self.robots[next_robot]['state'] == RobotState.PICK:
                    self.robots[next_robot]['state'] = RobotState.QUEUE
                    self.robot_state_buffer[next_robot] = RobotState.QUEUE.value
                
        if self.robots[next_robot]["state"] == RobotState.QUEUE:
            if not np.any(action_mask):
                shelf_id = self.robots[next_robot]['shelf']
                action_mask[:self.n_vacancies] = (vacancies_obs["state"] == self.empty_vacancy).astype(np.int32)
            else:
                self.robots[next_robot]["state"] = RobotState.PICK

        obs = {
            "robots": robots_obs,
            "workstations": workstations_obs,
            "shelves": shelves_obs,
            "vacancies": vacancies_obs,
            "global": {
                "next_robot": next_robot,
                "action_mask": action_mask,
                "num_orders_rest": len(self.orders) - self.num_completed_orders,
                "num_completed_soft_orders": self.num_completed_soft_orders,
                "num_completed_requests": self.num_completed_requests,
                "robot_first_action": self.robots_action_record[next_robot][0] if self.robots_action_record[next_robot] else -1,
                "robot_last_action": self.robots_action_record[next_robot][-1] if self.robots_action_record[next_robot] else -1,
            },
        }
        heuristic_scores = np.zeros((self.n_shelves + self.n_workstations,), dtype=np.float32)
        selected_idx = np.zeros((self.n_vacancies), dtype=np.int32)
        length = 0
        for i in self.empty_vacancies_set:
            selected_idx[length] = i
            heuristic_scores[i] = -np.log(vacancies_obs['distance'][i] + self.eps)
            length += 1
        if self.vacancies_with_requests:
            if self.soft_allocate and self.filter_by_v:
                it = []
                for i in self.vacancies_with_requests:
                    assert 0 <= self.vacancies[i]['state'] < self.n_shelves
                    shelf_id = self.vacancies[i]['state']
                    v = self.shelves[shelf_id]['v']
                    it.append((i, (-v, float(vacancies_obs['distance'][i]))))
            else:
                it = ((i, float(vacancies_obs['distance'][i])) for i in self.vacancies_with_requests)
            nearest = heapq.nsmallest(min(self.filter_k, len(self.vacancies_with_requests)), it, key=lambda x: x[1])
            for vid, _ in nearest:
                selected_idx[length] = vid
                if self.soft_allocate:
                    shelf_id = self.vacancies[vid]['state']
                    heuristic_scores[vid] = np.log(self.shelves[shelf_id]['v'] + self.eps)
                length += 1
        obs['global']['selected_idx'] = selected_idx
        obs['global']['len'] = length
        heuristic_scores[-self.n_workstations:] = -np.log(self.workstation_load_buffer + self.eps)
        obs['global']['heuristic_scores'] = heuristic_scores
        if self.use_norm:
            self._norm(obs)
        return obs

    def log(self, msg, log_level=LOGLEVEL.INFO):
        if self.print_env_info:
            real_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            prefix = f"[{real_time}] [{self.current_frame}] [{self.current_time}]"
            if log_level == LOGLEVEL.INFO:
                cprint.info(prefix + " " + msg)
            elif log_level == LOGLEVEL.WARN:
                cprint.warn(prefix + " " + msg)

    def _update_num_requests(self, sgn, shelf_id, workstation_id):
        self.shelves[shelf_id]['num_requests'] += sgn
        self.shelf_num_requests_buffer[shelf_id] += sgn
        self.workstations[workstation_id]['num_requests'] += sgn
        self.workstation_num_requests_buffer[workstation_id] += sgn
        if self.shelves[shelf_id]['state'] >= self.n_robots:
            vacancy_id = self.shelves[shelf_id]['state'] - self.n_robots
            if 0 <= vacancy_id < self.n_vacancies:
                self._update_pickup_mask(vacancy_id)
    
    def _create_request(self, sku_type: int, num: int, order_id: int, shelf_id: int, workstation_id: int):
        request_id = len(self.requests)
        self.requests.append((sku_type, num, order_id, shelf_id, workstation_id))
        self.shelves[shelf_id]['requests'][workstation_id].append(request_id)
        self.workstations[workstation_id]['requests'][shelf_id].append(request_id)
        self._update_num_requests(1, shelf_id, workstation_id)
        if order_id not in self.workstations[workstation_id]["orders"]:
            self.workstations[workstation_id]["orders"][order_id] = [1, 0]
        else:
            self.workstations[workstation_id]["orders"][order_id][0] += 1
        self.workstations[workstation_id]['load'] += num
        self.workstation_load_buffer[workstation_id] += num
        self.log(f'Created request {request_id}: sku {sku_type}, num {num}, order {order_id}, shelf {shelf_id}, workstation {workstation_id}.', LOGLEVEL.INFO)

    def _select_shelves_min_distance(self, workstation_id: int, order_details: SkuManager, order_id: int):
        remaining = {sku: num for sku, num in order_details.items() if num > 0}
        if not remaining:
            return [], {}
        workstation_pos_id = self.workstation_pos_id[workstation_id]
        candidates = self._candidate_shelves_for_order(order_details)

        selected = []
        allocation = {}

        while any(v > 0 for v in remaining.values()):
            best_shelf = None
            best_score = float('inf')

            for s in list(candidates):
                shelf = self.shelves[s]
                contrib = 0
                for sku, need in remaining.items():
                    if need <= 0:
                        continue
                    avail = shelf['inventory'][sku]
                    contrib += min(avail, need)
                if contrib == 0:
                    candidates.discard(s)
                    continue
                shelf_pos_id = self._shelf_pos_id(s)
                dist = self.distance_matrix[shelf_pos_id][workstation_pos_id]
                score = dist / contrib
                if score < best_score:
                    best_score = score
                    best_shelf = s

            shelf = self.shelves[best_shelf]
            alloc_list = []
            for sku in list(remaining.keys()):
                need = remaining[sku]
                if need <= 0:
                    continue
                avail = shelf['inventory'][sku]
                use = min(avail, need)
                if use > 0:
                    alloc_list.append((sku, use))
                    remaining[sku] -= use
            if alloc_list:
                selected.append(best_shelf)
                allocation[best_shelf] = alloc_list
            candidates.discard(best_shelf)
            to_remove = set()
            for s in list(candidates):
                shelf = self.shelves[s]
                can = False
                for sku, need in remaining.items():
                    if need > 0 and shelf['inventory'][sku] > 0:
                        can = True
                        break
                if not can:
                    to_remove.add(s)
            candidates -= to_remove

        n_reqs = 0
        for shelf_id, alloc_list in allocation.items():
            for sku, qty in alloc_list:
                self._take_sku_from_shelf(shelf_id, sku, qty)
                self._create_request(sku, qty, order_id, shelf_id, workstation_id)
                n_reqs += 1
        
        return selected, n_reqs

    def _shelf_pos_id(self, shelf_id: int) -> int:
        return int(self.shelf_pos_id_buffer[shelf_id])

    def _process_time_for_qty(self, qty: int) -> int:
        return qty * self.C_sku + self.C_shelf

    def _candidate_shelves_for_order(self, order_details: SkuManager) -> List[int]:
        needed_skus = {sku for sku, num in order_details.items() if num > 0}
        candidates = set()
        for sku in needed_skus:
            candidates |= self.sku_index[sku]
        return candidates

    def _take_sku_from_shelf(self, shelf_id: int, sku_type: int, qty: int):
        shelf = self.shelves[shelf_id]
        avail = shelf['inventory'][sku_type]
        shelf['inventory'].add(sku_type, -qty)
        if avail == qty:
            self.sku_index[sku_type].discard(shelf_id)