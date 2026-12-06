# Experiment 6: Penalizing Unnecessary Questions

**Where we came from:** In [Experiment 5](experiment_5.md), `DQN5` proved it could prevent a few cut-in crashes, **but** it asked `33.3` times per highway trip—wasting points on questions that didn't change anything.  
**In Experiment 6**, we penalized useless questions during training and added a smoother lane-change controller.

- **Request Policy Checkpoint:** `checkpoints/experiment_6/RequestDQN/best.pt`
- **Frozen World Model:** `checkpoints/experiment_5/MLPx/intent_stage_best.pt`

---

## Why We Ran This

Can we teach the request policy to stay quiet unless a neighbor's answer actually changes what our car does next—and can we make highway lane changes smoother at the same time?

---

## What We Changed

1. **Penalty for Pointless Questions (Training Only):**  
   During training, we check what move the planner picks **with** the neighbor's answer versus **without** it. If the answer doesn't change the car's move at all, that question gets an extra **`0.10` penalty**. *(At test time, the car still only sees public road positions.)*
2. **Smoother Lane-Change Controller (`--comfort-ttc 6`):**  
   Adds an early 6-second warning zone so the car smoothly changes into an open lane instead of waiting to brake hard, plus short cooldowns (5 steps between lane changes, 3 steps after braking) to stop back-and-forth lane weaving.

---

## How It Was Set Up

| Part | Setting |
| :--- | :--- |
| **Frozen World Model** | `checkpoints/experiment_5/MLPx/intent_stage_best.pt` |
| **Training Episodes** | 1,000 (500 normal highways + 500 twin cut-in scenes) |
| **Question Cost** | `0.05` per question |
| **Useless-Question Penalty** | `0.10` extra penalty during training if the answer changes nothing |
| **Look-Ahead & Safety** | 3-step planner with full safety rules |

### Model Architectures

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM5`)** | Frozen (Exp. 5) | **118** (57 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **57** next state + **1** reward | `intent_stage_best.pt` reused without retraining |
| **Request Policy (`DQN6`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `ego_control_v1` + `spatial_v1` (with redundancy penalty) |

---

## Results

### 1. `DQN6` vs. `DQN5` & `Ask Nobody` (Same Fresh Seeds)

| Traffic Set | Policy | Net Score | Driving Reward | Questions Asked | Crashes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **100 Normal Trips** | Ask Nobody | **36.566** | 36.566 | 0.00 / trip | 0 / 100 |
| **100 Normal Trips** | `DQN5` | 34.943 | — | 33.31 / trip | 0 / 100 |
| **100 Normal Trips** | **`DQN6`** | 35.801 | **36.645** | **16.88 / trip** | 0 / 100 |
| **200 Twin Cut-In Tests** | Ask Nobody | **2.643** | 2.643 | 0.00 / test | 14 / 200 |
| **200 Twin Cut-In Tests** | `DQN5` | 2.563 | — | 1.88 / test | 10 / 200 |
| **200 Twin Cut-In Tests** | **`DQN6`** | 2.597 | **2.649** | **1.04 / test** | **9 / 200** |

### 2. Smoother Lane-Change Controller (100 Normal Trips)

| Metric | Original Guard | Smooth Controller (`--comfort-ttc 6`) |
| :--- | :---: | :---: |
| **Clean Lane Changes** | 171 | **240** (+40%) |
| **Questions / Trip** | 16.88 | **13.17** |
| **Net Score** | **35.801** | 35.748 |
| **Crashes** | **0 / 100** | **0 / 100** |

---

## Training Graphs & Video

### Request Policy Training Curves
![Experiment 6 DQN training](training_graphs/experiment_6_dqn_training.png)

![Experiment 6 training by traffic source](training_graphs/experiment_6_dqn_by_scenario.png)

### Policy Comparison
![Experiment 6 policy comparison](policy_graphs/experiment_6_dqn_comparison.png)

### Driving Video (Seed 120)
Driving all 100 steps on highway seed **120** with the smooth controller (`90.661` driving reward, `52` questions, `0` crashes):

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_6_policy.mp4" type="video/mp4">Experiment 6 DQN policy video</video>

---

## What We Learned & Next Step

1. **Questions dropped by ~50%:** Compared to `DQN5`, the redundancy penalty cut questions roughly in half on both highways (`33.31 → 16.88`) and cut-in tests (`1.88 → 1.04`).
2. **40% more clean lane changes:** The smooth controller increased completed lane changes from `171` to `240` with zero crashes.
3. **Still asked too much on safe roads:** Because `DQN6` still asked ~17 times on safe highways, `Ask Nobody` still scored higher overall. Trial-and-error RL alone wasn't learning *when* to stay silent.

**Next:** In [Experiment 7](experiment_7.md), we replaced trial-and-error guessing with a simulator teacher that shows `DQN` exactly when a question pays off.
