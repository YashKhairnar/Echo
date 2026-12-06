# Experiment 1: Building the First Working Loop

**Experiment 1** was our first end-to-end prototype. It connected the highway simulator, a neural world model (`WM1`) that predicts what happens next, and a communication policy (`DQN1`) that decides when to ask another car for help.

- **World Model Checkpoint:** `checkpoints/experiment_1/MLPx/best.pt`
- **Request Policy Checkpoint:** `checkpoints/experiment_1/RequestDQN/best.pt`

---

## Why We Ran This

Before trying to optimize communication, we needed to answer one basic question: can a self-driving car ask nearby vehicles for information, imagine a few steps into the future with a neural network, and pick its driving moves in a closed loop?

---

## How It Was Set Up

| Part | Setting | Plain-English Meaning |
| :--- | :--- | :--- |
| **Highway Road** | `CustomEnv` | 4 lanes, 1 car we control, 9 background cars |
| **Training Data** | 26,597 steps | Examples of random driving and simple questions |
| **World Model (`WM1`)** | 116 in / 55 out | Predicts the next road positions and reward |
| **Look-Ahead** | 3 steps | Tests all 5³ = 125 possible 3-step move sequences |
| **Request Policy (`DQN1`)** | 1,000 episodes | Learns whom to ask; each question costs `0.05` points |

### Model Architectures Trained

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM1`)** | Trained | **116** (55 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **55** next state + **1** reward | `kinematics_v1` (list-ordered messages) |
| **Request Policy (`DQN1`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `compressed_v0` (encounter-order actions) |

---

## Results (200 Highway Trips)

| Component / Policy | Metric | Result | Takeaway |
| :--- | :--- | :---: | :--- |
| **World Model (3 vs. 5 steps)** | Reward Prediction Error | **0.34** vs. 0.64 | Looking 3 steps ahead is much more accurate than 5 |
| **Ask Nobody (Baseline)** | Score / Crashes | 13.070 / 99.0% | Without safety rules, almost every trip crashed |
| **DQN1 (1,000 episodes)** | Score / Crashes | **14.955** / **92.0%** | Asked 5.04 times/trip; slightly better than silence, still unsafe |

---

## Training Graphs

### World Model Training Loss
The world model learned to predict next-step car positions and rewards smoothly:
![Experiment 1 World Model Training](training_graphs/mlpx_training_losses.png)

### Request Policy Training
Scores improved late in training, though crashes remained common:
![Experiment 1 DQN Training](training_graphs/request_dqn_training.png)

---

## Driving Video (Seed 120)

On highway seed **120**, our car asks nearby vehicles for help, **but** crashes after 6 steps because it has no speed limit or braking rules yet:

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_1_policy.mp4" type="video/mp4">Experiment 1 Policy Video</video>

---

## What We Learned & Next Step

1. **The loop works:** The simulator, world model, and request policy successfully ran together from end to end.
2. **3-step planning wins:** Looking 3 steps ahead had almost half the prediction error of 5 steps (`0.34` vs. `0.64`), so we made 3 steps our standard.
3. **Why it still crashed (>90%):** The planner had no speed cap or safety rules, so it kept accelerating into slower cars ahead.
4. **A subtle bug in messages:** Messages were listed in whatever order cars appeared, rather than fixed spots around our car.

**Next:** In [Experiment 2](experiment_2.md), we collected 3× more data and let nearby cars share previews of their next planned move.
