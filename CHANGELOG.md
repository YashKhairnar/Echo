# Changelog

All notable milestones, architectural updates, and experiment iterations in **Echo** are documented here. For detailed per-experiment graphs, benchmarks, and videos, see the [Experiments Hub](docs/experiments.md) and [Project Progress Log](docs/progress_log.md).

---

## Experiment 8 — Double-DQN Fine-Tuning (`dfbaa08`)
- Added selectable DQN / Double-DQN TD targets with masked online action selection and target-network evaluation.
- Added weight-only checkpoint initialization from Experiment 7 (`checkpoints/experiment_7/best.pt`).
- Completed a 1,000-episode online mixed-scenario fine-tuning run using the frozen Experiment 5 MLPx world model.
- Evaluated across 400 paired-intent trials (4.25% crash rate) and 100 ordinary highway episodes (0% crashes); Experiment 7 remains the best-balanced policy due to lower request frequency.

## Experiment 7 — Oracle-Taught Request Policy (`28547f3`, `1526234`)
- Introduced a privileged simulation oracle (`scripts/policy/request_oracle.py`) that forks parallel rollouts to determine when a communication request changes the driving outcome enough to justify the 0.05 cost.
- Collected ~10,000 oracle demonstration labels and trained the Request DQN via class-balanced behavior cloning.
- Cut paired-intent cut-in crashes by **40%** compared to DQN6 (from 124/2,000 down to 75/2,000) while reducing requests (0.75 vs. 0.97 per trial) and improving net return (2.631 vs. 2.575).
- Standardized ordinary-road evaluation to 40-step episodes, cutting highway requests by 71% vs. DQN6 (4.88 vs. 16.88 per episode) with 0/100 crashes.

## Experiment 6 — Selective Request Learning & Smooth Control (`a4fb486`)
- Added a training-only counterfactual teacher penalty (+0.10) when a received message does not change the planner's selected driving action.
- Introduced an optional proactive smooth controller (`--comfort-ttc 6`) with lane-change (5-step) and post-braking acceleration (3-step) cooldowns.
- Roughly halved highway requests compared to DQN5 (33.31 → 16.88 per episode) and reduced paired-intent crashes from 10/200 to 9/200.

## Experiment 5 — Matched-Intent Challenge Scenarios & 118-Input MLPx
- Created matched-intent paired scenarios (`src/cooperative_driving/environments/intent_scenarios.py`) where neighbors have identical external kinematics at the decision point but diverge into stay vs. cut-in trajectories.
- Expanded the state representation from 55 to **57 values** (adding ego `target_speed` and `target_lane`) and MLPx from 116 to **118 inputs**.
- Trained a stage-balanced world model (`intent_stage_best.pt`) on 144,945 transitions, cutting challenge crashes in half when intent messages are provided (12/200 → 6/200).

## Experiment 4 — Planner Crash Forensics & Executive Safety Guards
- Diagnosed why raw neural planning crashed >90% of the time despite low MSE loss: runaway target speed (>50 m/s), missing ego controller memory, and continuation optimism.
- Implemented deterministic executive safety guards (`src/cooperative_driving/planner/safety.py`) with a 30 m/s speed cap, road-boundary masking, emergency front braking, and destination-lane gap checks.
- Reduced closed-loop highway crash rates from **97% down to 0%** across 100 fresh validation seeds.

## Experiment 3 — Spatial Slot Realignment (`3f2e7bf`)
- Fixed neighbor message indexing so all messages map consistently to 8 fixed ego-centric spatial slots (`Left-Front`, `Left-Beside`, `Left-Rear`, `Same-Front`, `Same-Rear`, `Right-Front`, `Right-Beside`, `Right-Rear`) plus Action 8 (`Ask Nobody`).
- Scaled dataset to 263,375 transitions and added dynamic action masking for empty spatial slots.

## Experiment 2 — Data Scaling & Intent Previews (`6313270`)
- Scaled counterfactual data collection to 80k–223k transitions across multi-episode runs.
- Added non-mutating neighbor intent previews (`behavior_type`, `target_lane`, `target_speed`, `acceleration`, `steering`, `crashed`) and request/response overlays in the renderer.

## Experiment 1 — Baseline Closed-Loop Pipeline
- Built the initial end-to-end integration of `CustomEnv` (4-lane HighwayEnv), the 3-layer `MLPx` neural world model (116 inputs / 55 outputs), the Monte Carlo `MCPPlanner`, and `RequestDQN`.
- Trained on 26,597 transitions and established the **3-step planning horizon** ($5^3 = 125$ trajectories) as the standard after showing much lower rollout error than 5 steps.
