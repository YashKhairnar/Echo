# Echo Documentation

**Echo** studies **communication-efficient cooperative driving**: an autonomous ego vehicle learns **when and whom to ask** for hidden driver intent, balancing communication costs against driving safety and efficiency.

---

## How Echo Works

1. **Observe Surroundings:** The ego vehicle tracks up to 8 spatial neighbor slots within a 60-meter radius on a 4-lane highway.
2. **Select Communication:** The **Request DQN** decides whether to query a neighbor for their hidden intent (target lane, acceleration) or ask nobody to save cost.
3. **Simulate Futures:** The **MLPx World Model** simulates 3-step action trajectories ($5^3 = 125$ candidate paths) conditioned on received messages.
4. **Execute Safely:** The **Model-Predictive Planner** selects the highest-reward action, filtered by an executive safety guard (30 m/s speed cap, dynamic braking, and lane-clearance checks).

---

## Key Takeaways

- **Highway Cruising Doesn't Require Messages:** Standard open-highway traffic is predictable from position and speed alone. Asking nobody achieves **0% crashes** with zero communication overhead.
- **Intent Messages Prevent Ambiguous Collisions:** In sudden cut-in scenarios where driver intentions are hidden until the last second, intent messages **cut crashes in half**.
- **Safety Guards Prevent Catastrophic Failure:** Pairing the neural planner with physical safety guards dropped crashes from **97% to 0%**.
- **Oracle Teaching Yields the Best Request Policy:** In Experiment 7, training the Request DQN from a privileged simulation oracle slashed cut-in crashes by **40% (124 → 75)** while asking 23% fewer questions than DQN6.

---

## Explore the Documentation

- **[Experiments 1–8 Breakdown](experiments.md)** — How Echo evolved across all 8 milestones
- **[Experiment 7: Oracle-Taught Requests](experiment_7.md)** — Our best-performing cooperative policy
- **[Planner & Safety Guards](planner.md)** — 3-step model-predictive control and safety rules
- **[MLPx World Model](mlpx.md)** — Neural architecture and 118-value input representation
- **[Request DQN Policy](dqn_policy.md)** — Spatial action masking and reward trade-offs
- **[Intent Scenarios](intent_scenarios.md)** — Twin stay-vs.-cut-in benchmarks
- **[Visual Rendering](rendering.md)** — Live Pygame visualizer and MP4 video export
- **[Training Runbook](training.md)** — Step-by-step commands for data collection, training, and evaluation
- **[Interactive Timeline](timeline.md)** — Chronological project timeline
- **[Dataset Dashboard](dataset_dashboard.html)** — Dataset statistics and distributions
