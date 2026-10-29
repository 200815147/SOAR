# SOAR: Real-Time Joint Optimization of Order Allocation and Robot Scheduling in Robotic Mobile Fulfillment Systems

This repository contains the official implementation of the paper **"SOAR: Real-Time Joint Optimization of Order Allocation and Robot Scheduling in Robotic Mobile Fulfillment Systems"**, accepted as an **Oral** paper at the [KDD 2026 Applied Data Science (ADS) Track](https://kdd2026.kdd.org/).

**Paper:** [ACM Digital Library](https://doi.org/10.1145/3770855.3818484) | [Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=ttn-35AAAAAJ&citation_for_view=ttn-35AAAAAJ:zYLM7Y9cAGgC)

## 📖 Introduction

Robotic Mobile Fulfillment Systems (RMFS) are widely adopted in modern warehousing. Optimizing operations in such systems is challenging due to the dynamic nature of orders and the complex interactions between agents.

**SOAR** proposes a real-time joint optimization framework that coordinates **Order Allocation** and **Robot Scheduling** to maximize system throughput and efficiency. We leverage a **Heterogeneous Graph Transformer (HGT)** to model the complex interactions between robots, workstations, and storage shelves/vacancies, enabling the agent to make informed decisions in a dynamic environment.

## 🏗️ Framework

The SOAR framework utilizes a heterogeneous graph neural network to encode the state of the warehouse. The architecture consists of an HGT-based encoder and a policy head that outputs decisions for robot scheduling and storage allocation.

![Framework](framework.png)

## 📊 Custom Dataset Construction

To train or evaluate SOAR on a custom dataset, you need to prepare two files: a **Layout Configuration** (JSON) and an **Order Sequence** (CSV).

### 1. Layout Configuration (`.json`)
This file defines the physical structure of the warehouse, including the locations of shelves, workstations, and robots, as well as the initial inventory.

Example (`layouts/example.json`):
```json
{
  "x_max": 7,                  // Width of the warehouse map
  "y_max": 7,                  // Height of the warehouse map
  "n_sku_types": 4,           // Total number of unique SKU types
  "shelves": [
    { 
      "coord": [1, 1],         // Coordinate [x, y] of the shelf
      "inventory": [[0, 5], [1, 8]]  // List of [sku_id, quantity] pairs
    },
    ...
  ],
  "workstations": [[0, 0], [6, 0], ...], // Coordinates of workstations
  "robots": [[3, 3], [3, 3]]            // Initial coordinates of robots
}
```

### 2. Order Sequence (`.csv`)
This file contains the sequence of orders to be processed. Each row represents a specific SKU requirement within a larger order.

Example (`dataset/preprocessed/example_order.csv`):
```csv
pick_order_id,pick_order_detail_id,num,generate_time,sku_id
13120160,23910748,1,2024-04-17 07:13:06,0
13125109,23918430,2,2024-04-17 15:03:10,1
...
```

**Columns:**
- `pick_order_id`: Unique identifier for the customer order (orders with the same ID should be processed together).
- `pick_order_detail_id`: (Optional) Unique ID for the specific line item.
- `num`: Quantity of the SKU required.
- `generate_time`: Timestamp when the order enters the system (format: `YYYY-MM-DD HH:MM:SS`).
- `sku_id`: ID of the SKU (must correspond to `n_sku_types` and inventory in the layout JSON).

## 🚀 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/200815147/SOAR.git
   cd SOAR
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Usage

### Training

To train the SOAR agent using PPO, run the `train.py` script. You can specify the layout, number of environments, and other hyperparameters.

```bash
python train.py --layout example --num-steps 128 --local-num-envs 8
```

Key Arguments:
- `--layout`: The warehouse layout to use (e.g., `example`, `syn`).
- `--model`: Model architecture (default: `hgt`).
- `--total-timesteps`: Total number of training steps.
- `--cuda`: Enable CUDA acceleration.

### Evaluation

To evaluate a trained model, use the `--only-eval` flag:

```bash
python train.py --only-eval --checkpoint-path output/checkpoints/your_model.pt
```

### Pre-trained Checkpoints

Pre-trained SOAR checkpoints are included in this repository under `checkpoints/`. Clone the repository with [Git LFS](https://git-lfs.com/) installed to download the checkpoint files, then pass the matching path through `--checkpoint-path`.

| Setting | Checkpoints |
| --- | --- |
| Synthetic layouts | `syn-small.pt`, `syn-mid.pt`, `syn-large.pt` |
| Real-world layouts | `real-small.pt`, `real-mid.pt`, `real-large.pt` |

For example:

```bash
python train.py --only-eval --checkpoint-path checkpoints/real-small.pt
```

## 📚 Citation

If you find SOAR useful in your research, please cite:

```bibtex
@inproceedings{10.1145/3770855.3818484,
author = {Tang, Yibang and Yang, Yifan and Wang, Jingyuan and Chen, Junhua and Zhao, Zhen},
title = {SOAR: Real-Time Joint Optimization of Order Allocation and Robot Scheduling in Robotic Mobile Fulfillment Systems},
year = {2026},
isbn = {9798400722592},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3770855.3818484},
doi = {10.1145/3770855.3818484},
booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
pages = {8065–8076},
numpages = {12},
keywords = {robotic mobile fulfillment systems, deep reinforcement learning, joint optimization, order allocation, robot scheduling},
location = {Republic of Korea},
series = {KDD '26}
}
```

## 📂 Project Structure

```
soar/
├── algorithms/         # Implementation of HGT and RL algorithms
├── dataset/            # Dataset and preprocessing scripts
├── layouts/            # Warehouse layout configurations (JSON)
├── doars_env.py        # RMFS Environment implementation (Gymnasium)
├── train.py            # Main training and evaluation script
├── common_args.py      # Common arguments and definitions
├── requirements.txt    # Python dependencies
└── utils.py            # Utility functions
```
