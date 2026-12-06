# Experiments: How Echo Evolved

Echo was built across **eight experiments**, each one solving a concrete problem uncovered by the one before it. Together, they tell the story of how we went from an early prototype that crashed almost every time to a policy that knows **when** to ask nearby cars for help and **cuts cut-in collisions by 40%**.

Click any experiment below to view its setup, training graphs, and driving videos.

---

## The Story: Step by Step

```text
[1. First Loop] ─► [2. More Data] ─► [3. Fixed Slots] ─► [4. Safety Rules (97% → 0% crashes)]
                                                                        │
[8. Live Practice] ◄─ [7. Oracle Teacher (Best)] ◄─ [6. Fewer Asks] ◄─ [5. Twin Cut-In Tests]
```

### 1. [Experiment 1: Building the First Working Loop](experiment_1.html)
- **What we did:** We connected the highway simulator, a world model that predicts what happens next, and a policy that decides which car to ask.
- **What we learned:** Looking 3 steps ahead worked much better than looking 5 steps ahead (`0.34` vs. `0.64` reward error). However, the car still crashed **92%** of the time, and neighbor messages weren't organized by road position.

### 2. [Experiment 2: Collecting More Data & Intent Previews](experiment_2.html)
- **What we did:** We collected over 80,000 driving examples and let nearby cars share a preview of their next planned move when asked.
- **What we learned:** Single-step predictions got sharper (`0.004263` loss), **but** the car still crashed **94.5%** of the time. Simply adding more data didn't make driving safe—and messages still shifted around depending on car IDs.

### 3. [Experiment 3: Locking Messages into Fixed Road Positions](experiment_3.html)
- **What we did:** We organized nearby cars into 8 fixed spots around our vehicle (front, beside, and behind in the left, current, and right lanes) and hid empty spots so the car wouldn't ask empty space.
- **What we learned:** The world model's 3-step accuracy jumped to **81.9%**. Even so, the car still crashed **88%** of the time—and on normal highways, asking nobody performed just as well because regular traffic was already easy to read.

### 4. [Experiment 4: Finding & Fixing the Crashes](experiment_4.html)
- **What we did:** We replayed the crashes to find out why the car kept colliding. We discovered it was accelerating past 50 m/s and forgetting its own target speed. So we added simple safety rules: a 30 m/s speed limit, emergency braking, and lane-gap checks.
- **What we learned:** Highway crashes dropped overnight from **97% to 0%**. Now that normal driving was safe, we needed harder test scenes where hidden driver intentions actually matter.

### 5. [Experiment 5: Twin Cut-In Tests & a Smarter World Model](experiment_5.html)
- **What we did:** We built "twin" cut-in tests where two scenes look completely identical at first, except in one the neighbor stays in its lane and in the other it suddenly cuts in front of us. We also gave the world model the car's own target speed and lane (`118` inputs total).
- **What we learned:** Sharing hidden intent **cut crashes in half (12 → 6)** in controlled tests. However, when we trained a policy (`DQN5`) to ask on its own, it asked way too often (`33.3` times per highway trip) and wasted points on message fees.

### 6. [Experiment 6: Penalizing Unnecessary Questions](experiment_6.html)
- **What we did:** During training, we added an extra penalty (`0.10`) whenever a car's answer didn't actually change our driving move, and we smoothed out lane changes (`--comfort-ttc 6`).
- **What we learned:** Unnecessary questions dropped roughly in half (`33.3 → 16.9` on highways; `1.88 → 1.04` in cut-ins), and smooth completed lane changes rose by 40% (`171 → 240`). Still, the car asked too often on safe open roads.

### 7. [Experiment 7: Learning from a Simulator Teacher](experiment_7.html) *(Best Overall)*
- **What we did:** Instead of learning purely by trial and error, we built a simulator teacher that peeks 5 steps into the real future to see whether asking a question genuinely prevents a crash. Then we trained `DQN7` to copy the teacher's choices.
- **What we learned:** Across 2,000 cut-in tests, `DQN7` **cut crashes by 40% compared to Experiment 6 (124 → 75)** and **58% compared to staying silent (179 → 75)**, while asking fewer questions (`0.75` per trial) and achieving the highest overall score (**2.631**).

### 8. [Experiment 8: Testing Extra Live Practice (Double-DQN)](experiment_8.html)
- **What we did:** We took Experiment 7's policy and let it practice live for 1,000 more episodes using Double-DQN to see if extra online training could improve it even further.
- **What we learned:** Driving stayed just as safe (`0%` highway crashes, `4.25%` cut-in crashes), **but** the policy drifted back to asking more than twice as often. Because those extra questions cost points, **Experiment 7 remains our best model**.

---

## Side-by-Side Comparison: Experiments 6, 7, and 8

All three policies were tested on the exact same scenarios, world model, safety rules, and `0.05` cost per question:

| Scenario | Policy | Net Score | Questions Asked | Crashes |
| :--- | :--- | :---: | :---: | :---: |
| **400 Twin Cut-In Tests** | Experiment 6 (`DQN6`) | 2.582 | 1.02 / test | 24 (6.00%) |
| **400 Twin Cut-In Tests** | **Experiment 7 (`DQN7` — Best)** | **2.635** | **0.75 / test** | **16 (4.00%)** |
| **400 Twin Cut-In Tests** | Experiment 8 (`Double-DQN`) | 2.558 | 1.72 / test | 17 (4.25%) |
| **100 Normal Highway Trips** | Experiment 6 (`DQN6`) | 35.540 | 14.38 / trip | 0 (0.00%) |
| **100 Normal Highway Trips** | **Experiment 7 (`DQN7` — Best)** | **35.941** | **5.35 / trip** | **0 (0.00%)** |
| **100 Normal Highway Trips** | Experiment 8 (`Double-DQN`) | 35.346 | 19.26 / trip | 0 (0.00%) |

---

## Key Takeaway

- **Recommended Policy:** Use **Experiment 7** (`checkpoints/experiment_7/best.pt`) with the safety rules turned on (`--safety-guard --max-target-speed 30 --lane-change-guard`).
- **When Asking Pays Off:** On predictable open highways, **asking nobody** is slightly ahead on points (`0` crashes, `0` message cost). When a nearby car's next move is ambiguous, **Experiment 7** cuts cut-in collisions from ~9% down to **3.75%**.
