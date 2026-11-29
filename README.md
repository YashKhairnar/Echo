# Echo

**Echo** is a cooperative autonomous driving research project for studying when a self-driving car should pay to ask nearby vehicles about their driving intentions. It is intended to study and experiment with communication-aware driving policies.

## What the Project Includes

- **Simulate hidden driver intent:** Run 4-lane highway scenarios where nearby cars can suddenly cut in or yield without signaling through speed or position alone.
- **Learn when and whom to ask:** Train a **Request DQN** policy to query nearby vehicles only when the answer changes driving safety enough to justify the communication cost.
- **Plan 3 steps ahead:** Simulate future trajectories and rewards conditioned on received messages using the **MLPx** neural world model.
- **Apply deterministic safety guards:** Pair the learned planner with a **Safety Guard** that caps speed at 30 m/s, enforces dynamic stopping distances, and blocks unsafe lane changes.
- **Benchmark and visualize:** Evaluate policies on matched stay-vs.-cut-in scenarios and watch live rollouts or export MP4 videos with message and safety overlays.

## Demo: Experiment 8 Double-DQN

A 100-step highway rollout of the Experiment 8 Double-DQN policy (`RequestDDQN`) with 0 crashes (reward `90.836`, 82 queries):

[![Watch the Experiment 8 Double-DQN driving video](docs/images/dqn_experiment_8_policy_poster.png)](docs/images/dqn_experiment_8_policy.mp4)

[Watch the Experiment 8 Double-DQN driving video (MP4)](docs/images/dqn_experiment_8_policy.mp4)

## Run & Documentation

Run the trained policy locally with live overlays:

```bash
.venv/bin/python -m scripts.evaluation.render_request_dqn \
  --experiment 8 \
  --dqn-checkpoint checkpoints/experiment_8/RequestDQN/best.pt \
  --mlpx-checkpoint checkpoints/experiment_5/MLPx/intent_stage_best.pt \
  --episodes 1 --seed 120 --duration 100 \
  --planning-horizon 3 --safety-guard --max-target-speed 30 \
  --lane-change-guard --comfort-ttc 6 --batched-planner
```

- **Full guides & experiment results:** [Echo Documentation (GitHub Pages)](https://yashkhairnar.github.io/Echo/)
- **Version & experiment history:** [`CHANGELOG.md`](CHANGELOG.md)

## Requirements

| Requirement | Version | Role |
| :--- | :--- | :--- |
| **Python** | 3.11+ (tested on 3.14.6) | Core runtime |
| **highway-env** | `1.12.1` | Highway simulation environment |
| **gymnasium** | `1.4.0` | RL environment API |
| **torch** | `2.15.0` | World model and request-policy networks |
| **numpy** | `2.5.4` | State vectors and numerical math |
| **pandas** | `3.1.0` | Dataset and evaluation logs |
| **matplotlib** | `3.11.2` | Training and benchmark plots |
| **scikit-learn** | `1.9.1` | Data splits and metrics |
| **pygame-ce** | `2.5.8` | Live rendering and overlays |
| **ffmpeg** | System binary *(optional)* | MP4 video export |

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/YashKhairnar/Echo.git
   cd Echo
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the unit tests to verify your setup:**

   ```bash
   .venv/bin/python -m unittest discover tests
   ```
