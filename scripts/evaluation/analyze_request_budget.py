"""Compare DQN7 with randomized communication at equal expected message usage."""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    folder = Path('results/experiment_7/evaluation/request_budget')
    with (folder / 'trials.csv').open() as stream:
        trials = list(csv.DictReader(stream))
    metrics = ('requests', 'driving_reward', 'crashed')

    def scenes(policy, cap):
        rows = sorted((r for r in trials if r['policy'] == policy and r['cap'] == cap),
                      key=lambda r: (int(r['seed']), r['hidden_mode']))
        return np.array([[float(r[k]) for k in metrics] for r in rows]).reshape(-1, 2, 3).mean(axis=1)

    silent = scenes('none', '')
    rng = np.random.default_rng(364)
    samples = rng.integers(len(silent), size=(5000, len(silent)))
    records = []
    for cap in ('1', '2', '3'):
        learned, random = scenes('dqn', cap), scenes('random', cap)

        def compare(dqn, baseline, none):
            # A coin at episode start chooses capped random or silence. Integrate
            # over the coin exactly, calibrating its probability to DQN7 usage.
            probability = dqn[..., :1] / baseline[..., :1]
            assert np.all((probability >= 0) & (probability <= 1))
            mixed = none + probability * (baseline - none)
            return mixed, dqn - mixed

        mixed, delta = compare(learned.mean(0), random.mean(0), silent.mean(0))
        _, draws = compare(*(a[samples].mean(1) for a in (learned, random, silent)))
        for i in (1, 2):
            low, high = np.quantile(draws[:, i], [.025, .975])
            records.append(dict(cap=cap, mean_requests=mixed[0], metric=metrics[i],
                                dqn=learned.mean(0)[i], random_mix=mixed[i],
                                difference=delta[i], ci_low=low, ci_high=high))
    with (folder / 'matched_usage.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

    # Sensitivity to message price for the frozen policies, without retraining.
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    costs = np.array([0., .025, .05, .1, .2])
    for policy, cap, label in [('none', '', 'Silent'), ('all', '', 'Full'),
                               ('random', '3', 'Random'), ('dqn', '3', 'DQN7'),
                               ('random_slot', '3', 'DQN7 timing, random slot')]:
        requests, reward, _ = scenes(policy, cap).mean(0)
        ax.plot(costs, reward - requests * costs, marker='o', label=label)
    ax.set(xlabel='Cost per request', ylabel='Mean net return', title='Fixed-policy cost sensitivity')
    ax.legend(fontsize=8)
    fig.savefig(folder / 'cost_sensitivity.png', dpi=180)


if __name__ == '__main__':
    main()
