# Experiment 5: Twin Cut-In Tests & a Smarter World Model

**Where we came from:** In [Experiment 4](experiment_4.md), safety rules stopped normal highway crashes (`97% → 0%`), which meant normal traffic no longer needed messages. We also found the world model was missing the car's own target speed and lane.  
**In Experiment 5**, we built **"twin" cut-in tests** where communication genuinely saves the car from crashing, upgraded the world model (`WM5`), and trained `DQN5` across mixed traffic.

- **World Model Checkpoints:** `checkpoints/experiment_5/MLPx/best.pt` & `intent_stage_best.pt`
- **Request Policy Checkpoint:** `checkpoints/experiment_5/RequestDQN/best.pt`
- **Challenge Environment:** `src/cooperative_driving/environments/intent_scenarios.py`

---

## Why We Ran This

When two neighboring drivers look completely identical from the outside—one planning to stay in its lane and the other about to swerve right in front of us—can asking for hidden intent prevent crashes that kinematics alone cannot?

---

## How the "Twin" Cut-In Tests Work

For every test seed, we create two parallel worlds that look **identical** at the start:
- **World A (Neighbor Stays):** The nearby car keeps driving straight.
- **World B (Neighbor Cuts In):** The nearby car suddenly swerves into our lane.

The only way to tell them apart early is by **asking** that car, which reveals its true `target_lane`.

---

## Upgrading the World Model (`WM5`)

To fix the "missing memory" bug from Experiment 4, we expanded the car's state from 55 to **57 values** by adding our car's own target speed and target lane (**118 total inputs** with action + messages, and **57 next-state + 1 reward outputs**).

We trained two 50-epoch models on 144,945 examples:
1. **Standard `WM5` (`best.pt`):** Lowest overall validation error (`0.0056` MSE).
2. **Stage-Balanced `WM5` (`intent_stage_best.pt`):** Gave extra weight to early ambiguous decisions so the planner actively reacts when a neighbor sends an intent warning.

### Model Architectures Trained

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM5`)** | Trained | **118** (57 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **57** next state + **1** reward | `kinematics_ego_control_v1` (+ target speed & lane) |
| **Request Policy (`DQN5`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `ego_control_v1` + `spatial_v1` (masked) |

---

## Results

### 1. Proving Intent Messages Help (100 Twin Scenes / 200 Tests)

| Setup / Policy | Questions / Test | Crashes / 200 | Net Score (After Cost) | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Blind Speed-Up Rule** | 0.0 | 16 | 2.61 | Crashes when the neighbor cuts in |
| **Always-Brake Rule** | 0.0 | **0** | 2.13 | Safe, but way too slow |
| **Message-Aware Rule** | 1.0 | **0** | 2.45 | **Stopped all 16 crashes** using intent replies |
| **WM5 Planner (No Messages)** | 0.0 | 12 | 2.62 | Crashes when blind to the cut-in |
| **WM5 Planner (With Messages)** | 1.0 | **6** | 2.60 | **Cut crashes in half (12 → 6)** with intent messages |
| **Selective Simulator Oracle** | **0.16** | **0** | **2.71** | Best score by asking in only **16%** of scenes |

### 2. Learned Policy (`DQN5`) on Experiment 5 Test Seeds

When we trained `DQN5` to decide on its own when to ask (using frozen `intent_stage_best.pt` and the safety rules):

| Traffic Set | Policy | Net Score | Questions Asked | Crashes |
| :--- | :--- | :---: | :---: | :---: |
| **100 Normal Highway Trips** | Ask Nobody | **36.441** | 0.00 / trip | 1 / 100 |
| **100 Normal Highway Trips** | `DQN5` | 34.840 | 33.26 / trip | 1 / 100 |
| **200 Twin Cut-In Tests** | Ask Nobody | **2.580** | 0.00 / test | 20 / 200 |
| **200 Twin Cut-In Tests** | `DQN5` | 2.500 | 1.73 / test | **18 / 200** |

---

## Training Graphs & Video

### Stage-Balanced World Model Loss Curves
![Experiment 5 Stage-Balanced World Model Training](training_graphs/experiment_5_mlpx_stage_training.png)

### Information Value Across Twin Scenes
![Experiment 5 Information Value Benchmark](scenario_graphs/experiment_5_information_value.png)

### Request Policy (`DQN5`) Training
![Experiment 5 DQN Training](training_graphs/experiment_5_dqn_training.png)

### Policy Comparison
![Experiment 5 Policy Comparison](policy_graphs/experiment_5_dqn_comparison.png)

### Driving Video (Seed 120)
Driving all 100 steps on highway seed **120** with live intent previews and safety rules active:

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_5_policy.mp4" type="video/mp4">Experiment 5 Policy Video</video>

---

## What We Learned & Next Step

1. **Intent messages really do prevent crashes:** Giving `WM5` genuine neighbor intent cut controlled crashes in half (`12 → 6`).
2. **Only ~16% of scenes actually need a question:** The simulator oracle showed that asking in the critical 16% of scenes beats staying silent (`2.71` vs. `2.62`).
3. **`DQN5` asked way too often:** Asking `33.3` times on normal highways wasted too many points on message fees.

**Next:** In [Experiment 6](experiment_6.md), we added a training penalty to stop `DQN` from asking pointless questions.
