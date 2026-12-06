# Experiment 4: Finding & Fixing the Crashes

**Where we came from:** In [Experiment 3](experiment_3.md), even with fixed spatial slots and good prediction accuracy, the car still crashed ~88% of the time.  
**In Experiment 4**, we replayed those crashes to find the root causes and added simple **safety rules** that dropped highway crashes from **97% to 0%**.

- **World Model Checkpoint:** `checkpoints/experiment_4/MLPx/best.pt`
- **Safety Guard Code:** `src/cooperative_driving/planner/safety.py`

---

## Why We Ran This

Why does a world model with >80% accuracy crash almost every time when driving on its own? And can simple safety checks fix it without making the car drive too slowly?

---

## What We Found When We Replayed the Crashes

Watching 20 crashes step by step revealed three simple bugs:

1. **Runaway Speed:** Because higher speeds give higher rewards (up to 30 m/s) and there was no speed limit, the planner kept hitting `FASTER` until the car exceeded **50 m/s**—way too fast to stop in time.
2. **Missing Own-Car Memory:** The world model could see the car's current speed, **but not** its target speed or target lane. Without knowing if it was already trying to speed up or change lanes, its predictions drifted.
3. **Over-Optimism:** Right before a crash, the planner often assumed it could recover in steps 2 or 3 and chose `IDLE` instead of braking.

---

## The Fix: 4 Simple Safety Rules (`safety.py`)

We added a lightweight safety filter that checks the planner's chosen move before the car executes it:

1. **30 m/s Speed Limit (`--max-target-speed 30`):** Blocks `FASTER` once target speed reaches 30 m/s.
2. **Stay on the Road:** Blocks turning left from the leftmost lane or right from the rightmost lane.
3. **Emergency Braking (`--safety-guard`):** Forces `SLOWER` if the car ahead is closer than 8 meters or less than 3 seconds away.
4. **Safe Lane Changes (`--lane-change-guard`):** Blocks a lane change if there isn't 8 meters of room in the target lane, or if the car is still finishing its previous turn.

---

## Model Architectures

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM4`)** | Trained | **116** (55 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **55** next state + **1** reward | `kinematics_v1` (566k balanced examples) |
| **Request Policy (`DQN3`)** | Reused (Exp. 3) | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `spatial_v1` (transferred onto `WM4` + guard) |

---

## Results Across 100 Fresh Highway Trips

| Setup | Crashes | Finished Trip | Average Speed | Clean Lane Changes |
| :--- | :---: | :---: | :---: | :---: |
| **No Safety Rules (Raw Planner)** | 97 / 100 | 3% | 32.0 m/s | — |
| **+ Speed Limit & Braking Rule** | 6 / 100 | 94% | 27.3 m/s | 257 commands |
| **+ All 4 Safety Rules** | **0 / 100** | **100%** | **27.4 m/s** | **165 settled** |
| *Hand-Written Rule Baseline* | 0 / 100 | 100% | 26.8 m/s | — |

---

## Training Graphs & Video

### World Model Training Loss (`WM4`)
Trained on 566,000 examples balanced equally across all 5 driving moves:
![Experiment 4 World Model Training](training_graphs/experiment_4_mlpx_training.png)

### Policy Comparison (With Safety Rules On)
Comparing `DQN3`, `Ask Nobody`, `Random`, and `Ask Everyone` across 100 safe trips:
![Experiment 4 Guarded Policy Transfer Comparison](policy_graphs/experiment_4_transfer_comparison.png)

### Driving Video (Seed 120)
Driving all 100 steps on highway seed **120** with **0 crashes**:

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_4_guarded_policy.mp4" type="video/mp4">Experiment 4 Guarded Policy Video</video>

---

## What We Learned & Next Step

1. **Crashes dropped from 97% to 0%:** Simple safety rules completely stopped highway collisions while keeping full cruising speed (`27.4 m/s`).
2. **Normal highways don't require questions:** With safety rules on, `Ask Nobody` scored `37.00` with `0` crashes. `DQN3` asked 16.1 times per trip for almost no gain (`+0.05` driving reward) and lost points to message fees.
3. **We needed a harder test:** To prove when communication truly helps, we needed scenes where another car hides a dangerous move until the last second.

**Next:** In [Experiment 5](experiment_5.md), we built "twin" cut-in tests and gave the world model the car's own target speed and lane.
