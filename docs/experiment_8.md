# Experiment 8: Testing Extra Live Practice (Double-DQN)

**Where we came from:** In [Experiment 7](experiment_7.md), copying a simulator teacher produced our best policy (`DQN7`), cutting cut-in crashes by 40%.  
**In Experiment 8**, we took `DQN7` and let it practice live for 1,000 more episodes using **Double-DQN** to see if extra online training could improve it even further.

- **Request Policy Checkpoint:** `checkpoints/experiment_8/RequestDQN/best.pt`
- **Initialized From:** `checkpoints/experiment_7/best.pt` (Experiment 7)
- **Frozen World Model:** `checkpoints/experiment_5/MLPx/intent_stage_best.pt`

---

## Why We Ran This

`DQN7` learned purely by copying offline teacher examples. Would letting it interact live on the road with **Double-DQN**—where one network picks the best next question and a separate target network scores how valuable it really is—make it even safer or quieter on open highways?

---

## How It Was Set Up

| Part | Setting |
| :--- | :--- |
| **Policy Network** | `RequestDDQN` (`src/cooperative_driving/policies/request_ddqn.py`) |
| **Starting Weights** | `checkpoints/experiment_7/best.pt` |
| **Frozen World Model** | `checkpoints/experiment_5/MLPx/intent_stage_best.pt` |
| **Live Practice** | 1,000 mixed normal-highway and twin cut-in episodes |
| **Exploration** | Starts at `20%` random exploration and decays to `5%` |
| **Question Cost** | `0.05` per question |
| **Driving Controls** | 3-step planner + full safety rules + `--comfort-ttc 6` |

### Model Architectures

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM5`)** | Frozen (Exp. 5) | **118** (57 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **57** next state + **1** reward | `intent_stage_best.pt` reused without retraining |
| **Request Policy (`RequestDDQN`)** | Fine-tuned (from `DQN7`) | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `ego_control_v1` + `spatial_v1` (Double-DQN TD target) |

---

## Results

### 1. Training Stability Over 1,000 Episodes

| Training Window | Mean Score | Prediction Error (TD Loss) | Questions / Ep | Crash Rate |
| :--- | :---: | :---: | :---: | :---: |
| **First 100 Episodes** | 19.094 | 0.4643 | 9.82 | 4.0% |
| **Last 100 Episodes** | 18.980 | **0.2223** | 10.55 | 4.0% |

Training stayed steady and prediction error dropped by more than half.

### 2. Side-by-Side Comparison: Experiments 6, 7, and 8 (Same Seeds)

| Scenario | Policy | Net Score | Driving Reward | Questions Asked | Crashes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **400 Twin Cut-In Tests** | Experiment 6 (`DQN6`) | 2.582 | 2.632 | 1.02 / test | 24 (6.00%) |
| **400 Twin Cut-In Tests** | **Experiment 7 (`DQN7` — Best)** | **2.635** | **2.673** | **0.75 / test** | **16 (4.00%)** |
| **400 Twin Cut-In Tests** | Experiment 8 (`Double-DQN`) | 2.558 | 2.644 | 1.72 / test | 17 (4.25%) |
| **100 Normal Trips** | Experiment 6 (`DQN6`) | 35.540 | 36.259 | 14.38 / trip | 0 (0.00%) |
| **100 Normal Trips** | **Experiment 7 (`DQN7` — Best)** | **35.941** | 36.208 | **5.35 / trip** | **0 (0.00%)** |
| **100 Normal Trips** | Experiment 8 (`Double-DQN`) | 35.346 | **36.309** | 19.26 / trip | **0 (0.00%)** |

---

## Training Graphs & Video

### Double-DQN Training Curves
![Experiment 8 Double-DQN training curves](training_graphs/experiment_8_dqn_training.png)

![Experiment 8 Double-DQN training by scenario](training_graphs/experiment_8_dqn_by_scenario.png)

### Driving Video (Seed 120)
Driving all 100 steps on highway seed **120** with **0 crashes** (`90.836` driving reward, `82` questions):

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_8_policy.mp4" type="video/mp4">Experiment 8 DDQN policy — seed 120</video>

---

## What We Learned

1. **Double-DQN training was stable:** Error dropped smoothly and normal highway driving stayed 100% crash-free (`0 / 100`).
2. **Safety matched Exp. 7, but it asked too much:** `Double-DQN` cut crashes well below `DQN6` (`24 → 17`), nearly tying `DQN7` (`16`), **but** it drifted back to asking more than twice as often (`1.72` vs. `0.75` in cut-ins; `19.26` vs. `5.35` on normal roads).
3. **Experiment 7 stays our best model:** Because extra questions cost points, [Experiment 7](experiment_7.md) remains the highest-scoring, best-balanced policy overall.

---

## Reproduce & Artifacts

```bash
# Train Experiment 8 Double-DQN
.venv/bin/python -m scripts.training.train_request_dqn \
  --experiment 8 --episodes 1000 --seed 0 --td-target double-dqn \
  --init-checkpoint checkpoints/experiment_7/best.pt --initial-epsilon 0.20 \
  --mlpx-checkpoint checkpoints/experiment_5/MLPx/intent_stage_best.pt \
  --scenario-mix mixed --request-state-encoding ego_control_v1 \
  --safety-guard --lane-change-guard --max-target-speed 30 \
  --comfort-ttc 6 --batched-planner --save-every 50

# Evaluate on paired-intent scenes
.venv/bin/python -m scripts.evaluation.evaluate_request_dqn \
  --experiment 8 --episodes 200 --seed 1700000 --scenario paired-intent \
  --policies dqn --planning-horizon 3 \
  --safety-guard --lane-change-guard --max-target-speed 30 \
  --comfort-ttc 6 --batched-planner
```

- **Checkpoint:** `checkpoints/experiment_8/RequestDQN/best.pt`
- **Training & Evaluation Logs:** `results/experiment_8/`
