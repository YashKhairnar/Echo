"""Run the DQN7 paired-intent budget benchmark from the repository root."""
import csv
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.evaluation.evaluate_request_dqn import evaluate_policy, load_request_policy, MLPxWorldModel


def main():
    torch.set_num_threads(1)
    out = Path('results/experiment_7/evaluation/request_budget')
    out.mkdir(parents=True, exist_ok=True)
    model = MLPxWorldModel.load('checkpoints/experiment_5/MLPx/intent_stage_best.pt')
    policy = load_request_policy('checkpoints/experiment_7/best.pt')
    args = SimpleNamespace(seed=1800000, episodes=100, scenario='paired-intent',
                           planning_horizon=3, visibility=60., side_window=10.,
                           safety_guard=True, min_clearance=8., min_ttc=3.,
                           lane_change_guard=True, max_target_speed=30., comfort_ttc=6.,
                           batched_planner=True, communication_cost=.05)
    signatures = {}
    summaries = []
    trials = []
    for name in ('none', 'all', 'dqn', 'random', 'random_slot'):
        for cap in ([None] if name in ('all', 'none') else [1, 2, 3]):
            args.request_cap = float('inf') if cap is None else cap
            rows = evaluate_policy(name, policy, model, args)
            for row in rows:
                key = row['seed'], row['hidden_mode']
                assert signatures.setdefault(key, row['initial_scene_sha256']) == row['initial_scene_sha256']
                assert row['requests'] <= args.request_cap
                row['cap'] = cap
            trials.extend(rows)
            summaries.append(dict(policy=name, cap=cap, trials=len(rows),
                                  **{k: np.mean([r[k] for r in rows]) for k in
                                     ('requests', 'driving_reward', 'return', 'crashed', 'steps', 'completed_lane_changes')}))
    for filename, records in [('trials.csv', trials), ('summary.csv', summaries)]:
        with (out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.8), constrained_layout=True)
    for ax, key, label in zip(axes, ['driving_reward', 'crashed'], ['Mean driving reward', 'Collision rate (%)']):
        for name, title in [('dqn','DQN7'), ('random','Random'), ('random_slot','DQN7 timing, random slot'),
                            ('all','Full'), ('none','Silent')]:
            points = [r for r in summaries if r['policy'] == name]
            ax.plot([r['requests'] for r in points], [r[key] * (100 if key == 'crashed' else 1)
                    for r in points], 'o-', label=title)
        ax.set(xlabel='Mean requests per trial', ylabel=label)
    axes[0].legend(fontsize=8, ncol=2, loc='best')
    fig.savefig(out / 'tradeoff.png', dpi=180)


if __name__ == '__main__':
    main()
