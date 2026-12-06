# Experiment 3: Locking Messages into Fixed Road Positions

**Where we came from:** In [Experiment 2](experiment_2.md), messages shifted around depending on car IDs, making it hard for the world model to match a message to a car on the road.  
**In Experiment 3**, we organized all neighbor messages into **8 fixed spots** around our car and prevented the policy from asking empty road space.

- **World Model Checkpoint:** `checkpoints/experiment_3/MLPx/best.pt`
- **Request Policy Checkpoint:** `checkpoints/experiment_3/RequestDQN/best.pt`

---

## Why We Ran This

If every message slot always corresponds to a fixed position around our car (`Left-Front`, `Same-Lane-Front`, etc.), and empty spots are hidden from the policy, will the world model understand traffic much better?

---

## The 8 Fixed Neighbor Spots

The car tracks up to 8 neighbors within 60 meters, plus a 9th option to ask nobody:

```text
       LEFT LANE              SAME LANE             RIGHT LANE
┌─────────────────────┐┌─────────────────────┐┌─────────────────────┐
│  0: Left-Front      ││  3: Same-Lane-Front ││  5: Right-Front     │
├─────────────────────┤├─────────────────────┤├─────────────────────┤
│  1: Left-Beside     ││      [ EGO CAR ]    ││  6: Right-Beside    │
├─────────────────────┤├─────────────────────┤├─────────────────────┤
│  2: Left-Rear       ││  4: Same-Lane-Rear  ││  7: Right-Rear      │
└─────────────────────┘└─────────────────────┘└─────────────────────┘
                             [ 8: Ask Nobody ]
```

*If a spot has no car, the policy is blocked from picking it.*

---

## Model Architectures Trained

| Model | Status | Input | Hidden Layers | Output | Encoding / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World Model (`WM3`)** | Trained | **116** (55 state + 5 action + 56 msg) | `256 → 256 → 128` (ReLU) | **55** next state + **1** reward | `kinematics_v1` (8 fixed spatial message slots) |
| **Request Policy (`DQN3`)** | Trained | **45** (5 ego + 8×5 neighbors) | `128 → 128` (ReLU) | **9** Q-values | `spatial_v1` (slots 0–7 + Ask Nobody, masked) |

---

## Results (200 Highway Trips)

| Component / Policy | Metric | Result | Takeaway |
| :--- | :--- | :---: | :--- |
| **World Model (`WM3`)** | Best Test Loss (Epoch 25) | `0.004056` | Trained on 263,375 examples with fixed spots |
| **WM3 (3-Step Look-Ahead)** | Action Match (299 states) | 81.61% no-msg / **81.94%** all-msg | Strong 3-step agreement on a much larger test set |
| **Ask Nobody (Baseline)** | Crash Rate | 88.5% | Still no safety rules |
| **DQN3 (1,000 episodes)** | Score / Crashes | **15.585** / **88.0%** | Asked 7.02 times/trip (kept as `best.pt`) |
| **DQN3 (2,000 ep resume)** | Score / Crashes | 15.142 / 90.5% | Extra training made performance worse |

---

## Training Graphs

### World Model Training Loss
Clean, steady convergence on the 263k dataset:
![Experiment 3 World Model Training](training_graphs/experiment_3_mlpx_training.png)

### Request Policy Training
Reward and training loss over 1,000 episodes:
![Experiment 3 DQN Training](training_graphs/experiment_3_dqn_training.png)

---

## Driving Video (Seed 120)

On highway seed **120**, the car uses the new spatial slots properly, **but** still crashes after 6 steps because it has no safety guardrails yet:

<video controls preload="metadata" style="max-width:100%; border-radius:8px;"><source src="images/dqn_experiment_3_policy.mp4" type="video/mp4">Experiment 3 Policy Video</video>

---

## What We Learned & Next Step

1. **Fixed spots work:** Organizing messages by road position gave us a clean, reliable baseline (`WM3` and `DQN3`) used across later experiments.
2. **Normal highways don't need messages (yet):** With an 88% crash rate for `DQN3` vs. 88.5% for `Ask Nobody`, something fundamental was still causing the car to crash regardless of communication.

**Next:** In [Experiment 4](experiment_4.md), we replayed the crashes step by step to find out *why* the car kept crashing and fixed it.
