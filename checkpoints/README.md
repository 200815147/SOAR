# SOAR Pre-trained Checkpoints

This repository hosts the pre-trained model weights for [SOAR](https://github.com/200815147/SOAR): *Real-Time Joint Optimization of Order Allocation and Robot Scheduling in Robotic Mobile Fulfillment Systems* (KDD 2026 ADS Track Oral).

| Setting | Checkpoints |
| --- | --- |
| Synthetic layouts | `syn-small.pt`, `syn-mid.pt`, `syn-large.pt` |
| Real-world layouts | `real-small.pt`, `real-mid.pt`, `real-large.pt` |

Download the checkpoint appropriate for your experiment and evaluate it from the main SOAR repository:

```bash
python train.py --only-eval --checkpoint-path checkpoints/real-small.pt
```

Please cite the SOAR paper when using these weights. The full citation is available in the [main repository README](https://github.com/200815147/SOAR#-citation).
