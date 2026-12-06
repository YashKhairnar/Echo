# Project Timeline

Teaching a car when to ask other cars for information, and whom. Click any milestone to expand its details.

<style>
  .echo-timeline {
    --tl-bg: transparent; --tl-text: #1f2328; --tl-muted: #59636e; --tl-line: #d0d7de;
    --tl-card: #f8f9fa; --tl-card-hover: #eef1f4; --tl-band: #eef2f7;
    --tl-good: #1a7f37; --tl-part: #9a6700; --tl-bad: #cf222e; --tl-neutral: #6e7781;
    --tl-turn-bg: #fff8e5; --tl-turn-line: #d4a72c; --tl-now-bg: #f0f7ff; --tl-now-line: #0969da;
    margin-top: 12px;
  }
  [data-bs-theme="dark"] .echo-timeline {
    --tl-text: #e6edf3; --tl-muted: #9198a1; --tl-line: #30363d;
    --tl-card: #161b22; --tl-card-hover: #1c2129; --tl-band: #161b22;
    --tl-good: #3fb950; --tl-part: #d29922; --tl-bad: #f85149; --tl-neutral: #8b949e;
    --tl-turn-bg: #2b2111; --tl-turn-line: #d29922; --tl-now-bg: #0c2d4f; --tl-now-line: #4493f8;
  }
  [data-bs-theme="dark"] .echo-timeline .tl-dot { border-color: #212529; }
  [data-bs-theme="dark"] .echo-timeline .tl-chip { background: #0d1117; }
  .echo-timeline .tl-toolbar { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center; margin: 16px 0 12px; }
  .echo-timeline .tl-legend { display: flex; gap: 16px; color: var(--tl-muted); font-size: 13px; flex-wrap: wrap; }
  .echo-timeline .tl-legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
  .echo-timeline .tl-legend .good::before { background: var(--tl-good); }
  .echo-timeline .tl-legend .part::before { background: var(--tl-part); }
  .echo-timeline .tl-legend .bad::before { background: var(--tl-bad); }
  .echo-timeline button.tl-toggle-all {
    margin-left: auto; font: inherit; font-size: 13px; color: var(--tl-text); background: var(--tl-card);
    border: 1px solid var(--tl-line); border-radius: 6px; padding: 4px 12px; cursor: pointer;
  }
  .echo-timeline button.tl-toggle-all:hover { background: var(--tl-card-hover); }
  .echo-timeline .tl-phase { margin: 24px 0 10px; padding: 7px 14px; background: var(--tl-band); border-radius: 6px; font-weight: 700; font-size: 14px; letter-spacing: .2px; }
  .echo-timeline .tl-phase small { font-weight: 400; color: var(--tl-muted); }
  .echo-timeline ol.tl-list { list-style: none; margin: 0; padding: 0; position: relative; }
  .echo-timeline ol.tl-list::before { content: ""; position: absolute; left: 87px; top: 0; bottom: 0; width: 3px; background: var(--tl-line); }
  .echo-timeline ol.tl-list > li { display: grid; grid-template-columns: 72px 32px 1fr; align-items: start; margin: 10px 0; }
  .echo-timeline .tl-date { text-align: right; padding-right: 8px; padding-top: 14px; font-size: 13px; font-weight: 600; color: var(--tl-muted); }
  .echo-timeline .tl-dot { width: 16px; height: 16px; border-radius: 50%; margin: 17px 0 0 8px; border: 3px solid #fff; position: relative; z-index: 1; }
  .echo-timeline .tl-dot.good { background: var(--tl-good); }
  .echo-timeline .tl-dot.part { background: var(--tl-part); }
  .echo-timeline .tl-dot.bad { background: var(--tl-bad); }
  .echo-timeline .tl-dot.neutral { background: var(--tl-neutral); }
  .echo-timeline details { background: var(--tl-card); border: 1px solid var(--tl-line); border-radius: 8px; }
  .echo-timeline details.turn { background: var(--tl-turn-bg); border-color: var(--tl-turn-line); }
  .echo-timeline details.now { background: var(--tl-now-bg); border: 2px solid var(--tl-now-line); }
  .echo-timeline summary { list-style: none; cursor: pointer; padding: 10px 36px 10px 14px; position: relative; border-radius: 8px; }
  .echo-timeline summary::-webkit-details-marker { display: none; }
  .echo-timeline summary:hover { background: var(--tl-card-hover); }
  .echo-timeline details.turn summary:hover, .echo-timeline details.now summary:hover { background: transparent; }
  .echo-timeline summary::after { content: "+"; position: absolute; right: 14px; top: 10px; color: var(--tl-muted); font-size: 18px; line-height: 1.2; }
  .echo-timeline details[open] summary::after { content: "–"; }
  .echo-timeline .tl-title { font-weight: 700; }
  .echo-timeline .tl-badge { display: inline-block; margin-left: 8px; padding: 1px 9px; border-radius: 10px; background: var(--tl-now-line); color: #fff; font-size: 11px; font-weight: 700; vertical-align: 1px; }
  .echo-timeline .tl-line2 { display: block; color: var(--tl-muted); font-size: 13.5px; margin-top: 2px; }
  .echo-timeline .result { font-weight: 600; }
  .echo-timeline .result.good { color: var(--tl-good); }
  .echo-timeline .result.part { color: var(--tl-part); }
  .echo-timeline .result.bad { color: var(--tl-bad); }
  .echo-timeline .tl-body { padding: 4px 14px 14px; font-size: 14px; }
  .echo-timeline .tl-body dl { margin: 0; display: grid; grid-template-columns: 120px 1fr; gap: 6px 12px; }
  .echo-timeline .tl-body dt { color: var(--tl-muted); font-weight: 600; }
  .echo-timeline .tl-body dd { margin: 0; }
  .echo-timeline .tl-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .echo-timeline .tl-chip { background: #fff; border: 1px solid var(--tl-line); border-radius: 12px; padding: 1px 10px; font-size: 12.5px; }
  @media (max-width: 560px) {
    .echo-timeline ol.tl-list::before { left: 11px; }
    .echo-timeline ol.tl-list > li { grid-template-columns: 24px 1fr; }
    .echo-timeline .tl-date { grid-column: 2; text-align: left; padding: 0 0 2px; order: -1; }
    .echo-timeline .tl-dot { grid-column: 1; grid-row: 2; margin: 14px 0 0 2px; }
    .echo-timeline details { grid-column: 2; grid-row: 2; }
    .echo-timeline .tl-body dl { grid-template-columns: 1fr; gap: 2px; }
  }
</style>

<div class="echo-timeline">
  <div class="tl-toolbar">
    <div class="tl-legend"><span class="good">worked</span><span class="part">partly</span><span class="bad">didn't work</span></div>
    <button class="tl-toggle-all" type="button" aria-pressed="false">Expand all</button>
  </div>

  <div class="tl-phase">PHASE 1 · Highway with normal traffic <small>· Nov 5 – Nov 14</small></div>
  <ol class="tl-list">
    <li><div class="tl-date">Nov 5</div><div class="tl-dot neutral"></div>
      <details><summary><span class="tl-title">Set up the world</span>
        <span class="tl-line2">Custom highway, stable car IDs, messages, first world model (MLP)</span></summary>
        <div class="tl-body"><dl>
          <dt>What we built</dt><dd>A custom HighwayEnv with one ego car and ten neighbours, stable vehicle IDs, intent fields, a message format, a random-policy data collector, and the first MLP world model.</dd>
          <dt>Why</dt><dd>Everything later needs a world where cars can be identified and asked.</dd>
        </dl></div></details></li>

    <li><div class="tl-date">Nov 12</div><div class="tl-dot part"></div>
      <details><summary><span class="tl-title">Early DQN: ask one car per step</span>
        <span class="tl-line2">5-step planner + request DQN, 2,000 episodes · <span class="result part">reward rose, but no baseline</span></span></summary>
        <div class="tl-body"><dl>
          <dt>What changed</dt><dd>The DQN became a request policy: ask one visible car or nobody, with a cost per question. A 5-step planner used the MLP to drive.</dd>
          <dt>Result</dt><dd>Average reward rose from 6.42 to 8.67 after resuming training to 2,000 episodes, and the communication cost fell.</dd>
          <dt>Lesson</dt><dd>Without comparing against "ask nobody" on the same seeds, we couldn't tell whether asking helped at all.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">reward 6.42 → 8.67</span><span class="tl-chip">2,000 episodes</span></div></div></details></li>

    <li><div class="tl-date">Nov 12</div><div class="tl-dot part"></div>
      <details><summary><span class="tl-title">Multi-request test (MLPx + DQNx)</span>
        <span class="tl-line2">One ask / don't-ask choice per visible car · <span class="result part">tended to ask nobody</span></span></summary>
        <div class="tl-body"><dl>
          <dt>What changed</dt><dd>MLPx, a world model that reads messages from several cars, and DQNx, which decides separately for each visible car whether to ask.</dd>
          <dt>Result</dt><dd>At a cost of 0.1 per car, the policy drifted towards asking nobody.</dd>
          <dt>Lesson</dt><dd>Evaluation needs a no-request baseline to show whether messages are worth their cost.</dd>
        </dl></div></details></li>

    <li><div class="tl-date">Nov 13</div><div class="tl-dot bad"></div>
      <details><summary><span class="tl-title">Time-to-collision messages</span>
        <span class="tl-line2">Messages kept apart from what the car sees · <span class="result bad">same as asking nobody</span></span></summary>
        <div class="tl-body"><dl>
          <dt>What changed</dt><dd>Observations only hold position and speed; messages carry intent, target lane and time to collision.</dd>
          <dt>Result</dt><dd>On the same seeds, the trained DQNx and "ask nobody" both scored 5.54; asking everyone scored −0.53.</dd>
          <dt>Lesson</dt><dd>Communication got cheaper, but there was still no measurable benefit from it.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">DQNx 5.54</span><span class="tl-chip">ask nobody 5.54</span><span class="tl-chip">ask everyone −0.53</span></div></div></details></li>

    <li><div class="tl-date">Nov 14</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Check the world model against reality</span>
        <span class="tl-line2">Imagined vs real outcomes · <span class="result good">planning 3 steps works much better than 5</span></span></summary>
        <div class="tl-body"><dl>
          <dt>What we did</dt><dd>Compared MLPx's imagined outcomes with real environment rollouts from the same state and action.</dd>
          <dt>Result</dt><dd>Planning 5 steps ahead picked the right move only 23% of the time; 3 steps: 67%.</dd>
          <dt>Lesson</dt><dd>Imagination errors pile up, so the planner switched to 3 steps.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">5 steps: 23%</span><span class="tl-chip">3 steps: 67%</span></div></div></details></li>

    <li><div class="tl-date">Nov 15</div><div class="tl-dot part"></div>
      <details class="turn"><summary><span class="tl-title">Turning point: why did asking never help?</span>
        <span class="tl-line2">Messages said nothing the car couldn't already see, and nothing forced a risky choice</span></summary>
        <div class="tl-body"><dl>
          <dt>Diagnosis</dt><dd>The messages (current acceleration, time to collision) could mostly be worked out from what the car already observes. And on an open highway the car never <em>has</em> to make a decision that depends on them.</dd>
          <dt>Decision</dt><dd>Build a scenario where the information is truly hidden and actually changes the best move.</dd>
        </dl></div></details></li>
  </ol>

  <div class="tl-phase">PHASE 2 · Forced merge with hidden yielding / aggressive drivers <small>· Nov 15 – Nov 17</small></div>
  <ol class="tl-list">
    <li><div class="tl-date">Nov 15</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Merge scenario + information check</span>
        <span class="tl-line2">Hand-written rules, no learning · <span class="result good">asking the rear car: 4.64 → 7.35</span></span></summary>
        <div class="tl-body"><dl>
          <dt>The scenario</dt><dd>A stalled car blocks the ego's lane, so it must merge into a line of 9 cars. Each is secretly yielding (lets you in) or aggressive (speeds up and closes the gap).</dd>
          <dt>Hidden?</dt><dd>A classifier guessing driver type from what the ego sees: 51.4%, exactly chance.</dd>
          <dt>Useful?</dt><dd>Without asking: gamble (5.17, 52% crashes) or wait for a safe gap (4.64). Asking the rear car: 7.35 with 0% crashes.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">classifier 51.4% = chance</span><span class="tl-chip">information worth +2.7</span><span class="tl-chip">300 seeds</span></div></div></details></li>

    <li><div class="tl-date">Nov 16</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">MLPx v5 & Request DQN (validation selection)</span>
        <span class="tl-line2">3-step crash prediction + target-lane practice · <span class="result good">DQN 7.09 vs ask nobody 5.79, crashes 1–4%</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Breakthrough</dt><dd>Predicting crashes within 3 steps + pairing each car with its own message made the planner fully responsive to intent. Validation selection lifted 3-run DQN average from 6.53 to 7.09.</dd>
          <dt>Limit</dt><dd>In cost sweeps, DQN learned an all-or-nothing habit—asking ~18 times/episode or never.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">DQN 7.09</span><span class="tl-chip">ask nobody 5.79</span><span class="tl-chip">crashes 1–4%</span></div></div></details></li>

    <li><div class="tl-date">Nov 17</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Value-of-information rule: ask only if it changes the move</span>
        <span class="tl-line2">The planner imagines both answers, no training · <span class="result good">8.52 at cost 0.05, beats DQN at every cost</span></span></summary>
        <div class="tl-body"><dl>
          <dt>How it works</dt><dd>For each car in the target lane, the planner imagines both answers ("yielding" and "aggressive") and asks only if the answer improves the move enough to beat the message cost.</dd>
          <dt>Result</dt><dd>At cost 0.05: 8.52 against 8.47 for the hand-written rule, smoothly scaling down requests from 16.4 to 2.7 as cost rises.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">8.52 at cost 0.05</span><span class="tl-chip">rear rule 8.47</span><span class="tl-chip">DQN 7.09</span></div></div></details></li>
  </ol>

  <div class="tl-phase">PHASE 3 · Four-lane informed world-model pipeline (Exp. 1–3) <small>· Nov 19</small></div>
  <ol class="tl-list">
    <li><div class="tl-date">Nov 19</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Experiment 1: four-lane intent-aware world model & Request DQN</span>
        <span class="tl-line2">26,597 transitions, 116-input MLPx + 3-step planner · <span class="result part">return 14.955, 92% crashes</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Result</dt><dd>Proved end-to-end closed-loop pipeline; 3-step rollout beat 5-step (0.34 vs. 0.64 reward MAE), but unguarded crashes stayed >90%.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">26,597 transitions</span><span class="tl-chip">return 14.955</span><span class="tl-chip">92% crashes</span></div></div></details></li>

    <li><div class="tl-date">Nov 19</div><div class="tl-dot part"></div>
      <details><summary><span class="tl-title">Experiment 2: scale data (223k transitions) & intent previews</span>
        <span class="tl-line2">Non-mutating neighbor previews · <span class="result part">test loss 0.004263, crashes stayed 94.5%</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Lesson</dt><dd>More data improved single-step loss, but didn't stop unguarded collisions or fix shifting message order.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">223,375 transitions</span><span class="tl-chip">96.55% 3-step match</span></div></div></details></li>

    <li><div class="tl-date">Nov 19</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Experiment 3: fixed 8 spatial slots & action masking</span>
        <span class="tl-line2">263,375 transitions · frozen WM3 + spatial DQN3 · <span class="result good">81.9% 3-step match, 15.585 return</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Fixes</dt><dd>Mapped messages to 8 fixed ego-centric spatial slots (0–7) + Ask Nobody (8) with dynamic masking of empty slots.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">263,375 transitions</span><span class="tl-chip">return 15.585</span><span class="tl-chip">88% crashes</span></div></div></details></li>
  </ol>

  <div class="tl-phase">PHASE 4 · Safety, hidden intent & oracle-taught requests (Exp. 4–8) <small>· Nov 19 – Nov 25</small></div>
  <ol class="tl-list">
    <li><div class="tl-date">Nov 19</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Experiment 4: crash forensics & safety guard</span>
        <span class="tl-line2">30 m/s cap, braking checks, & lane-change clearance · <span class="result good">97% crashes → 0%</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Fix</dt><dd>Deterministic safety guard capped target speed at 30 m/s, enforced braking clearance/TTC, and checked destination-lane gaps.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">97% → 0% crashes</span><span class="tl-chip">27.4 m/s speed</span></div></div></details></li>

    <li><div class="tl-date">Nov 20</div><div class="tl-dot part"></div>
      <details><summary><span class="tl-title">Experiment 5: twin cut-in tests & 118-input WM5</span>
        <span class="tl-line2">Identical public state, stay vs. cut-in future · <span class="result part">WM crashes cut 12 → 6, DQN5 asks too often</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Result</dt><dd>Stage-balanced 118-input WM5 cut controlled crashes in half (12 → 6), while DQN5 sent 33.3 requests/ep on normal highways.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">144,945 transitions</span><span class="tl-chip">118 inputs</span><span class="tl-chip">12 → 6 crashes</span></div></div></details></li>

    <li><div class="tl-date">Nov 20</div><div class="tl-dot good"></div>
      <details><summary><span class="tl-title">Experiment 6: penalize redundant requests & smooth controller</span>
        <span class="tl-line2">0.10 penalty when reply changes no action · <span class="result good">50% fewer asks, +40% lane changes</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Result</dt><dd>Cut highway requests from 33.31 to 16.88 and cut-in crashes from 10 to 9; smooth controller (`--comfort-ttc 6`) boosted completed lane changes 171 → 240.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">1,000 episodes</span><span class="tl-chip">240 lane changes</span></div></div></details></li>

    <li><div class="tl-date">Nov 22</div><div class="tl-dot good"></div>
      <details class="now" open><summary><span class="tl-title">Experiment 7: oracle-taught request policy (DQN7)</span><span class="tl-badge">BEST</span>
        <span class="line2 tl-line2">Class-balanced imitation of privileged simulator oracle · <span class="result good">40% fewer cut-in crashes (124 → 75), highest net return</span></span></summary>
        <div class="tl-body"><dl>
          <dt>2,000 trials</dt><dd>Cut-in crashes dropped from 179 (Silent, 8.95%) and 124 (DQN6, 6.20%) down to <strong>75 (3.75%)</strong> at 0.75 requests/trial, earning 2.631 net return.</dd>
          <dt>Matched budget</dt><dd>At cap 1 (0.715 req/trial), DQN7 had 2 crashes vs. 10 for timing-matched random neighbor selection.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">75 / 2000 crashes (3.75%)</span><span class="tl-chip">0.75 req/trial</span><span class="tl-chip">net 2.631</span></div></div></details></li>

    <li><div class="tl-date">Nov 25</div><div class="tl-dot part"></div>
      <details><summary><span class="tl-title">Experiment 8: Double-DQN live fine-tuning</span>
        <span class="tl-line2">1,000 online episodes initialized from DQN7 · <span class="result part">0% highway crashes, asked 2× more often</span></span></summary>
        <div class="tl-body"><dl>
          <dt>Result</dt><dd>Matched Exp. 7's cut-in safety (17 vs. 16/400 crashes) but asked 1.72 vs. 0.75 times/trial, so Experiment 7 remains the best-balanced model.</dd>
        </dl><div class="tl-chips"><span class="tl-chip">17 / 400 crashes</span><span class="tl-chip">1.72 req/trial</span></div></div></details></li>
  </ol>
</div>

<script>
  (function () {
    const root = document.querySelector(".echo-timeline");
    if (!root) return;
    const button = root.querySelector(".tl-toggle-all");
    const items = [...root.querySelectorAll("details")];
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-pressed") !== "true";
      items.forEach((d) => { d.open = open; });
      button.setAttribute("aria-pressed", String(open));
      button.textContent = open ? "Collapse all" : "Expand all";
    });
  })();
</script>
