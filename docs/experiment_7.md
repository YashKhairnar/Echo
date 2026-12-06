# Experiment 7: Learning from a Simulator Teacher

**Where we came from:** In [Experiment 6](experiment_6.md), penalizing useless questions cut messages in half, **but** trial-and-error RL still missed dangerous cut-ins and asked too often on safe highways.  
**In Experiment 7**, we built a **simulator teacher** (`request_oracle.py`) that peeks into the real future to show `DQN7` exactly when asking prevents a crash—cutting cut-in collisions by **40%**.

- **Request Policy Checkpoint:** `checkpoints/experiment_7/best.pt`
- **Frozen World Model:** `checkpoints/experiment_5/MLPx/intent_stage_best.pt`
- **Teacher Script:** `scripts/policy/request_oracle.py`

---

## Why We Ran This

Since useful questions only happen in a small fraction of driving moments (~6% of steps), standard RL struggles to spot them amid noisy rewards.

If a simulator teacher tests every possible question in a copy of the road and tells `DQN7` which option actually gave the highest score after paying the `0.05` cost, can `DQN7` learn to ask selectively and beat every baseline?

---

## How the Simulator Teacher Works

```text
Current Road Scene
         │
         ▼
[Test Each Option in a Copy of the Road]
         │
   ├── Try "Ask Nobody" ──> Plan & Drive 5 Steps ──> Score
   ├── Try Ask Spot 0   ──> Plan & Drive 5 Steps ──> Score - 0.05 Cost
   ├── Try Ask Spot 1   ──> Plan & Drive 5 Steps ──> Score - 0.05 Cost
   └── ...
         │
         ▼
[Pick the Best Option]
• Did asking beat "Ask Nobody" after paying the 0.05 cost?
  ├── YES ──> Label = "Ask this car"
  └── NO  ──> Label = "Ask Nobody"
         │
         ▼
Train DQN7 by Copying the Teacher's Labels (Class-Balanced Imitation)
```

1. **Test every choice:** At each step, the teacher simulates asking nobody vs. asking each visible neighbor for 5 steps ahead.
2. **Default to silence:** If asking doesn't clearly beat `Ask Nobody` after subtracting the `0.05` fee, the label is **Ask Nobody**.
3. **Balance rare asks:** Because asking is rare (~6% of steps), we weight "ask" examples higher during training so `DQN7` doesn't ignore them.

### Model Architectures

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM5`)** | Frozen (Exp. 5) | **118** (57 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **57** next state + **1** reward | `intent_stage_best.pt` reused without retraining |
| **Request Policy (`DQN7`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** logits / scores | `ego_control_v1` + `spatial_v1` (weighted behavior cloning) |

---

## Results

### 1. Large-Scale Cut-In Test (1,000 Twin Scenes / 2,000 Tests)

| Policy | Cut-In Crashes | Crash Rate | Questions / Test | Net Score | Mean Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ask Nobody (Silent)** | 179 | 8.95% | **0.00** | 2.616 | 27.3 m/s |
| **Experiment 6 (`DQN6`)** | 124 | 6.20% | 0.97 | 2.575 | 27.0 m/s |
| **Experiment 7 (`DQN7`)** | **75** | **3.75%** | **0.75** | **2.631** | **27.0 m/s** |

On the 200 Experiment 6 test trials (seeds `1300000–1300099`), the privileged oracle itself had `3` crashes (`1.5%`, `0.17` requests, `2.718` score), `DQN7` matched those **`3` crashes**, and `DQN6` had `9`.

### 2. Matched-Budget Test: Does *Whom* You Ask Matter? (200 Tests)

We tested whether `DQN7` actually picks the *right neighbor* rather than just getting lucky with timing. Under a strict budget of **1 question per test**, `Random slot*` asked at the exact same 143 moments as `DQN7`, but picked a random visible neighbor instead:

| Policy | Budget / Test | Questions | Crashes / 200 | Driving Reward | Net Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Silent** | 0 | 0.000 | 15 | 2.622 | 2.622 |
| **Ask All Visible** | Uncapped | 8.195 | 12 | 2.559 | 2.149 |
| **Random** | 3 | 2.965 | 7 | 2.635 | 2.486 |
| **`DQN7`** | 3 | 0.795 | **2** | **2.700** | 2.660 |
| **Random slot\*** *(same timing as DQN7)* | 1 | 0.715 | 10 | 2.648 | 2.613 |
| **`DQN7`** | 1 | 0.715 | **2** | **2.699** | **2.663** |

At identical question usage (`0.715`), choosing the right neighbor cut crashes from **10 down to 2**.

![Driving reward and collision rate against mean requests for caps of one, two and three](policy_graphs/tradeoff.png)

![Net return as the price of a request varies for fixed policies](policy_graphs/cost_sensitivity.png)

### 3. Normal Highway Trips (100 Episodes, 40 Steps Each)

| Controller | Policy | Net Score | Questions / Trip | Crashes | Mean Speed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Original guard | Ask Nobody | **36.566** | 0.00 | 0 / 100 | 27.49 m/s |
| Original guard | `DQN6` | 35.801 | 16.88 | 0 / 100 | 27.53 m/s |
| Original guard | **`DQN7`** | 36.390 | **4.88** | 0 / 100 | 27.52 m/s |
| `--comfort-ttc 6` | Ask Nobody | **36.391** | 0.00 | 0 / 100 | 27.41 m/s |
| `--comfort-ttc 6` | `DQN6` | 35.748 | 13.17 | 0 / 100 | 27.40 m/s |
| `--comfort-ttc 6` | **`DQN7`** | 36.118 | **4.93** | 0 / 100 | 27.36 m/s |

On normal highways, `DQN7` cut questions by **71%** vs. `DQN6` (`16.88 → 4.88`). Ask nobody still edges ahead slightly on points because no crash is prevented on predictable open roads.

---

## Driving Videos

### 1. Normal Highway Driving (Seed 120)
Completing all 100 steps on seed **120** with 0 crashes (`90.661` driving reward, `69` questions):

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_policy.mp4" type="video/mp4">Experiment 7 Ordinary Driving</video>

### 2. Cut-In Comparisons
When a neighbor suddenly swerves into our lane, silent policies accelerate and crash, while `DQN7` asks early, sees the intent, and brakes safely:

| Scenario | Blind (Ask Nobody) | Learned Policy (Experiment 7) |
| :--- | :--- | :--- |
| **Seed 1300051** | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_6_intent_1300051_merge.mp4" type="video/mp4">DQN6 asks nobody, crash at step 2</video> (DQN6, which asks nobody here) | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_intent_1300051_merge_dqn.mp4" type="video/mp4">Safe Braking</video> |
| **Seed 1300005** | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_intent_1300005_merge_none.mp4" type="video/mp4">Blind Crash</video> | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_intent_1300005_merge_dqn.mp4" type="video/mp4">Safe Braking</video> |
| **Seed 1300061** | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_intent_1300061_merge_none.mp4" type="video/mp4">Blind Crash</video> | <video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_7_intent_1300061_merge_dqn.mp4" type="video/mp4">Safe Braking</video> |

---

## What We Learned & Next Step

1. **40% fewer crashes than `DQN6` (and 58% fewer than staying silent):** Across 2,000 cut-in tests, crashes fell from `179` (silent) and `124` (`DQN6`) down to **`75`**.
2. **First learned policy to beat silence in cut-in net score:** Even after paying `0.05` per question, `DQN7` scored **`2.631`** vs. `2.616` for staying silent.
3. **Asking the *right* neighbor matters:** Matching the exact same timing with a random neighbor crashed 5× as often (`10` vs. `2`).

**Next:** In [Experiment 8](experiment_8.md), we tested whether letting `DQN7` practice live with Double-DQN could improve it even more.

---

## Reproduce Budget Benchmarks

```bash
.venv/bin/python -m scripts.evaluation.evaluate_request_budget
.venv/bin/python -m scripts.evaluation.analyze_request_budget
```
