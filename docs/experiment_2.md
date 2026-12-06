# Experiment 2: More Data & Intent Previews

**Where we came from:** In [Experiment 1](experiment_1.md), the loop worked, but the car crashed 92% of the time and didn't have rich intent messages.  
**In Experiment 2**, we collected over **80,000 driving examples** (more than 3× larger) and let nearby cars share a preview of their next planned move when asked.

- **World Model Checkpoint:** `checkpoints/experiment_2/MLPx/best.pt`
- **Request Policy Checkpoint:** `checkpoints/experiment_2/RequestDQN/best.pt`

---

## Why We Ran This

If we give the world model much more training data and let nearby cars reveal what they are about to do (lane target, speed, acceleration), will the car drive more safely?

---

## How It Was Set Up

| Part | Setting | Plain-English Meaning |
| :--- | :--- | :--- |
| **Training Data** | 80,000+ steps | More examples from both informed driving and random exploration |
| **Intent Previews** | `preview_next_action()` | Nearby cars peek at their next move without changing the road |
| **World Model (`WM2`)** | 116 in / 55 out | Same network trained on the larger dataset |
| **Request Policy (`DQN2`)** | 1,000 episodes | Trained to choose whom to ask at `0.05` cost per question |

### Model Architectures Trained

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM2`)** | Trained | **116** (55 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **55** next state + **1** reward | `kinematics_v1` (with intent previews) |
| **Request Policy (`DQN2`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `compressed_v0` (trained on frozen `WM2`) |

---

## Results (200 Highway Trips)

| Component / Policy | Metric | Result | Takeaway |
| :--- | :--- | :---: | :--- |
| **World Model (`WM2`)** | Best Test Loss (Epoch 42) | `0.004263` | 223,375 transitions; sharper single-step predictions |
| **WM2 (3-Step Look-Ahead)** | Action Match (29 states) | **96.55%** no-msg / 68.97% all-msg | Incomplete rollouts excluded |
| **Ask Nobody (Baseline)** | Score / Crashes | 11.973 / **93.0%** | Still no speed cap or braking rules |
| **DQN2 (1,000 episodes)** | Score / Crashes | **12.326** / 94.5% | More data lowered loss, but didn't stop crashes |

---

## Training Graphs

### World Model Training Loss
With more examples, the world model converged more smoothly:
![Experiment 2 World Model Training](training_graphs/experiment_2_mlpx_training.png)

### Request Policy Training
Training loss stabilized and average return reached `13.82`, though crashes remained high:
![Experiment 2 DQN Training](training_graphs/experiment_2_dqn_training.png)

---

## Driving Video (Seed 120)

On highway seed **120**, our car actively asks neighbors for previews, **but** still crashes after 10 steps because nothing stops it from accelerating too fast:

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_2_policy.mp4" type="video/mp4">Experiment 2 Policy Video — seed 120</video>

---

## What We Learned & Next Step

1. **Intent previews work:** Cars could safely report their planned lane and acceleration without disturbing the simulation.
2. **Better predictions don't automatically mean safer driving:** Even with lower prediction error, the car still crashed ~94% of the time.
3. **Messages were still out of order:** Neighbor replies were still indexed by variable car IDs instead of fixed positions around our car.

**Next:** In [Experiment 3](experiment_3.md), we locked messages into 8 fixed spots around the car so the world model always knew *where* a message came from.
