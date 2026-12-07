# Echo

**Echo** is a cooperative autonomous driving research project studying when a self-driving car should pay to query nearby vehicles for their hidden driving intent.

- **Documentation:** [Echo Docs (GitHub Pages)](https://yashkhairnar.github.io/Echo/)
- **Presentation:** [Project Slide Deck](https://yashkhairnar.github.io/Echo/presentation.html)
- **Version & Experiment History:** [`CHANGELOG.md`](CHANGELOG.md)

## Demo: Experiment 8 Double-DQN

A 100-step highway rollout of the Experiment 8 Double-DQN policy (`RequestDDQN`) with **0 crashes** (reward `90.836`, 82 queries):

[![Watch the Experiment 8 Double-DQN driving video](docs/images/dqn_experiment_8_policy_poster.png)](docs/images/dqn_experiment_8_policy.mp4)

[Watch the Experiment 8 Double-DQN driving video (MP4)](docs/images/dqn_experiment_8_policy.mp4)

## Key Results

- **Deterministic safety guardrails:** Four pre-execution checks ([`safety.py`](src/cooperative_driving/planner/safety.py)) eliminated routine highway crashes (**97% → 0%** across 100 fresh seeds).
- **Selective intent querying (`DQN7`):** Distilling a 5-step look-ahead simulator oracle cut ambiguous cut-in collisions by **40%** vs. `DQN6` (**75 vs. 124** across 2,000 paired trials; **3.75%** vs. **8.95%** silent, `p = 9.9e-32`).
- **Whom you ask matters:** At identical request timing and budget (`0.715` requests/trial), `DQN7` reduced collisions **5×** compared to random neighbor selection (**2 vs. 10 crashes**).

## What the Project Includes

- **Hidden-intent simulation:** 4-lane highway and matched stay-vs.-cut-in scenarios where neighbor intentions cannot be inferred from speed or position alone.
- **Selective request policies (`RequestDQN` / `RequestDDQN`):** Query one of 8 ego-centric spatial neighbor slots (or abstain) only when the answer improves safety enough to justify the query cost.
- **Neural world-model planning (`MLPx` + `MCPPlanner`):** 3-step trajectory rollouts and reward prediction conditioned on ego actions and received neighbor messages.
- **Deterministic safety & comfort guards:** A `30 m/s` speed cap, road-boundary checks, speed-scaled emergency braking, and destination lane-gap verification.
- **Benchmarking & visualization:** Matched-budget evaluation scripts and MP4 rollout exports with live message and safety overlays.

## Architecture & Code Map

The codebase is organized into three layers:

| Layer | What it contains | Primary files |
| :--- | :--- | :--- |
| **Environment** | Highway simulation, traffic behavior, observations, actions, rewards, and matched cut-in benchmarks | [`src/cooperative_driving/environments/customEnv.py`](src/cooperative_driving/environments/customEnv.py) (`CustomEnv`); [`src/cooperative_driving/environments/intent_scenarios.py`](src/cooperative_driving/environments/intent_scenarios.py) |
| **Agent & Planner** | Request policies, 3-step neural planner, deterministic safety controls, and smooth controller | [`src/cooperative_driving/policies/request_dqn.py`](src/cooperative_driving/policies/request_dqn.py) (`RequestDQN`); [`src/cooperative_driving/policies/request_ddqn.py`](src/cooperative_driving/policies/request_ddqn.py) (`RequestDDQN`); [`src/cooperative_driving/planner/MCP.py`](src/cooperative_driving/planner/MCP.py) (`MCPPlanner`); [`src/cooperative_driving/planner/controller.py`](src/cooperative_driving/planner/controller.py); [`src/cooperative_driving/planner/safety.py`](src/cooperative_driving/planner/safety.py) |
| **World Model** | Learned 118-input neural world model predicting next 57-dim state and reward | [`src/cooperative_driving/models/MLPx/mlpx.py`](src/cooperative_driving/models/MLPx/mlpx.py) (`MLPxWorldModel`) |

```text
CustomEnv
  └─ RequestDQN / RequestDDQN  ── selects communication requests (Slots 0–7 or Ask Nobody)
       └─ MCPPlanner + MLPxWorldModel  ── evaluates 3-step rollouts per driving action
            └─ safety.py / controller.py  ── enforces physical and comfort guards
```

### Trained Model Artifacts

| Model | Role | Checkpoint |
| :--- | :--- | :--- |
| **Exp. 5 `MLPx` intent-stage** | Predicts the next 57-value state and reward from state, ego action, and neighbor messages | `checkpoints/experiment_5/MLPx/intent_stage_best.pt` |
| **Exp. 7 oracle-taught `DQN7`** | Best-balanced selective request policy (trained via weighted behavior cloning from simulator oracle) | `checkpoints/experiment_7/best.pt` |
| **Exp. 8 Double-DQN `DQN8`** | Live Double-DQN fine-tuning initialized from `DQN7` (`RequestDDQN`) | `checkpoints/experiment_8/RequestDQN/best.pt` |

> **Note:** Checkpoints under `checkpoints/experiment_{1..8}/` are local trained artifacts ignored by Git, while all model and agent implementations live under [`src/`](src/).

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

4. **Verify your setup with the unit tests:**

   ```bash
   .venv/bin/python -m unittest discover tests
   ```

## Run & Visualize

Run a trained policy locally with live message and safety overlays:

```bash
.venv/bin/python -m scripts.evaluation.render_request_dqn \
  --experiment 8 \
  --dqn-checkpoint checkpoints/experiment_8/RequestDQN/best.pt \
  --mlpx-checkpoint checkpoints/experiment_5/MLPx/intent_stage_best.pt \
  --episodes 1 --seed 120 --duration 100 \
  --planning-horizon 3 --safety-guard --max-target-speed 30 \
  --lane-change-guard --comfort-ttc 6 --batched-planner
```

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
