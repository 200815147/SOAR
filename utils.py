import json
import os
from typing import List, Tuple

import networkx
import numpy as np
import torch


def split_by_gap(a, gap):
    arr = np.asarray(a)
    n = arr.size
    if n == 0:
        return []
    if n == 1:
        return [(0, 0)]
    diffs = np.diff(arr)
    cuts = np.nonzero(diffs >= gap)[0]
    starts = np.concatenate(([0], cuts + 1))
    ends = np.concatenate((cuts, [n - 1]))
    return list(zip(starts.tolist(), ends.tolist()))

def filter_intervals_by_length(intervals, min_len):
    if min_len <= 0:
        return list(intervals)
    out = []
    for it in intervals:
        s, e = it
        if e - s + 1 >= min_len:
            out.append((s, e))
    return out


def insert_and_propagate(intervals: List[Tuple[int,int,int]],
                         new_interval: Tuple[int,int,int],
                         place_new_before_equal_start: bool = True
                        ) -> Tuple[List[Tuple[int,int,int]], int, int]:
    if len(new_interval) == 2:
        l_new, r_new = new_interval
        new_id = -1
    else:
        l_new, r_new, new_id = new_interval

    if r_new <= l_new:
        raise ValueError("new_interval must have r > l")

    requests = []
    for item in intervals:
        if len(item) == 2:
            l, r = item
            orig_id = -1  # 未提供 id 时标记为 -1
        else:
            l, r, orig_id = item
        if r <= l:
            raise ValueError(f"existing interval {item} has r <= l")
        requests.append((l, r - l, True, r, orig_id))

    # new interval (is_existing=False)
    requests.append((l_new, r_new - l_new, False, r_new, new_id))

    # sort by (start, tie-breaker)
    def key_fn(req):
        start, _, is_existing, _, _ = req
        tie = 1 if (is_existing and place_new_before_equal_start) else 0
        if not place_new_before_equal_start:
            tie = 0 if is_existing else 1
        return (start, tie)
    requests.sort(key=key_fn)

    scheduled = []  # list of (start, end, is_existing, original_end, original_id)
    prev_end = -10**30
    total_delay = 0
    new_start = None

    for start_req, dur, is_existing, orig_end, orig_id in requests:
        start = start_req if start_req > prev_end else prev_end
        end = start + dur
        if is_existing:
            total_delay += (end - orig_end)
        if not is_existing:
            new_start = start
        scheduled.append((start, end, is_existing, orig_end, orig_id))
        prev_end = end

    new_intervals = [(s, e, orig_id) for (s, e, _, _, orig_id) in scheduled]
    return new_intervals[::-1], total_delay, new_start

def encode(x, y, y_max):
    return x * y_max + y

def decode(action, y_max):
    return action // y_max, action % y_max

def preprocess_shortest_paths(layout, layout_name):
    distance_matrix_path = f'dataset/preprocessed/{layout_name}_distance_matrix.npy'
    if not os.path.exists(distance_matrix_path):
        G = networkx.Graph()
        x_max = layout['x_max']
        y_max = layout['y_max']
        distance_matrix = np.zeros((x_max * y_max, x_max * y_max), dtype=np.int32)
        for x1 in range(x_max):
            for y1 in range(y_max):
                for x2 in range(x1, x_max):
                    for y2 in range(y_max):
                        p = encode(x1, y1, y_max)
                        q = encode(x2, y2, y_max)
                        distance_matrix[p][q] = distance_matrix[q][p] = np.abs(x1 - x2) + np.abs(y1 - y2)
        np.save(distance_matrix_path, distance_matrix)
    else:
        distance_matrix = np.load(distance_matrix_path)
    return distance_matrix


def get_index_dict(x, index):
    if isinstance(x, dict):
        return {k: get_index_dict(v, index) for k, v in x.items()}
    else:
        return x[index]
    
def stack_nested_dicts(dicts):
    if not dicts:
        raise ValueError("输入列表不能为空")

    # 检查所有 dict 结构一致
    keys = dicts[0].keys()
    for d in dicts:
        if d.keys() != keys:
            raise ValueError("所有 dict 必须具有相同的顶层 keys")

    out = {}
    for k in keys:
        vals = [d[k] for d in dicts]
        first = vals[0]
        if isinstance(first, torch.Tensor):
            # 所有元素都必须是 Tensor，且形状相同
            out[k] = torch.stack(vals, dim=0).flatten(0, 1)
        elif isinstance(first, dict):
            out[k] = stack_nested_dicts(vals)
        else:
            raise TypeError(f"不支持的类型：{type(first)}，key = {k}")
    return out


def dict_to_batch_tensor(x, dtype, device=None):
    if isinstance(x, dict):
        return {
            k: dict_to_batch_tensor(v, device=device, dtype=torch.int64 if k in
                                    ['state', 'shelf', 'next_robot', 'action_mask', 'inventory', 'selected_idx', 'len'] else dtype) for k, v in x.items()}
    elif isinstance(x, (list, tuple)):
        raise ValueError
    else:
        if isinstance(x, torch.Tensor):
            raise ValueError
        else:
            t = torch.as_tensor(x, dtype=dtype)
        if device is not None:
            t = t.to(device)
        return t

def gen_syn_layout(o):
    json_dict = {}
    x_max = 100
    y_max = 80
    json_dict['x_max'] = x_max
    json_dict['y_max'] = y_max
    json_dict['shelves'] = []
    json_dict['workstations'] = []
    json_dict['robots'] = []
    json_dict['n_sku_types'] = 500
    y_list = []
    for i in range(8):
        start = i * 8 + 1
        y_list.extend(list(range(start, start + 5)))
    for i in range(4 + 6, x_max - 5 - 5, 4):
        for x in [i, i + 1]:
            for y in y_list:
                offset = 5
                shelf = {
                    'coord': [x, y + offset],
                    'inventory': []
                }
                for j in range(json_dict['n_sku_types']):
                    if np.random.randint(0, o) != 0:
                        continue
                    if np.random.randint(0, 9) != 0:
                        shelf['inventory'].append([j, np.random.randint(1, 10)])
                    else:
                        shelf['inventory'].append([j, np.random.randint(1, 200)])
                json_dict['shelves'].append(shelf)
    for x in [0, x_max - 1]:
        for y in range(4, y_max, 10):
            json_dict['workstations'].append([x, y])
    for x in range(15, 35 * 2):
        json_dict['robots'].append([x, 0])
    for x in range(2, x_max - 2, 15):
        json_dict['workstations'].append([x, y_max - 1])
    with open(f'layouts/syn.json', 'w') as f:
        json.dump(json_dict, f)

def load_layout(path):
    with open(f'layouts/{path}.json', 'r', encoding='utf-8') as f:
        layout = json.load(f)
    return layout
