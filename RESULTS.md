# Results

## The short version

Double DQN did what it was designed to do: it reduced optimistic value estimates. That effect was consistent across games and seeds. What it did **not** do was consistently improve the policy's return.

Dueling DQN was much more task-dependent. The four variants learned at about the same rate on Breakout. On Asterix and Seaquest, DQN and Double sometimes found stronger policies late in training, while the Dueling variants tended to plateau. Double+Dueling was therefore not a reliable overall winner.

## Results by hypothesis

| Hypothesis | Result | Takeaway |
|---|---|---|
| Double reduces overestimation | Supported | Double lowered mean Q-bias in 39 of 40 matched-seed comparisons. |
| Dueling improves sample efficiency | Not supported consistently | Similar on Breakout; worse on Asterix and Seaquest. |
| Dueling helps more with redundant actions | Inconclusive | Full-action Breakout did not show a clear advantage over the minimal action set. |
| Double and Dueling are complementary | Not supported consistently | The combination helped on minimal-action Breakout but hurt on Asterix and Seaquest. |

### Double changed value estimates more than performance

Compared with DQN, Double reduced average measured Q-bias by about 21% on Asterix, 43% on full-action Breakout, 42% on minimal-action Breakout, and 36% on Seaquest. The same pattern mostly held when Double was added to Dueling.

Those reductions did not translate into consistent return gains. This suggests that overestimation was not the main performance bottleneck in these small MinAtar tasks. It also reminds us that our bias metric is a prediction error against one realized return, not direct access to the unknown true optimal value.

### Dueling's effect appeared late and depended on the game

The algorithms behaved similarly early in training. The main separation appeared later:

- On Breakout, all four variants remained close.
- On Asterix, several DQN and Double seeds improved sharply late in training; the Dueling variants stayed lower and more consistent.
- On Seaquest, individual seeds varied widely, but Double+Dueling remained consistently low.
- On minimal-action Breakout, Double+Dueling had the strongest mean result, although the five seeds still varied substantially.

So the useful conclusion is not that Dueling “doesn't work.” It is that its benefit was not robust across these games under one shared hyperparameter setting.

### The action-set test did not isolate redundancy cleanly

We expected Dueling to help more when Breakout exposed six actions instead of its minimal three. The observed difference was small and inconsistent across seeds.

This ablation also changes exploration and the size of the output layer, not just redundancy. A stronger follow-up would duplicate the same underlying actions evenly, so redundancy changes while the distribution over real environment actions stays fixed.

## What to show in a 15-minute presentation

### 1. Overall learning behavior

![Training learning curves](figures/v1/learning_curves.png)

**Caption:** Mean training return across five seeds. Breakout is similar across variants; the main Dueling shortfall appears late on Asterix and Seaquest. Shading shows a 95% confidence interval across seeds.

### 2. The clearest positive result

![Paired Q-bias effects](figures/v1/paired_q_bias.png)

**Caption:** Each dot compares two runs with the same seed. Negative values mean that adding Double reduced measured Q-bias. This is the most consistent result in the project.

### 3. The action-redundancy test

![Breakout action-set ablation](figures/v1/action_ablation.png)

**Caption:** Sample efficiency on Breakout using all six actions or the minimal three. The expected extra benefit for Dueling with redundant actions is not clearly visible.

## What belongs in backup slides

- `per_seed_learning_curves.png`: shows which results are driven by individual seeds.
- `training_phases.png`: shows that most differences emerge late.
- `paired_auc.png`: direct matched-seed sample-efficiency comparisons.
- `bias_performance.png`: shows that reducing bias did not reliably improve AUC.
- `statistical_tests.csv`: bootstrap intervals and exact paired tests.
- `win_rates.png` and `correlation_heatmaps.png`: useful diagnostics, but too detailed for the main story.

## Limits

- Five seeds are enough to reveal large, consistent effects but not small performance differences.
- With five paired observations, even a perfectly consistent result cannot reach a two-sided exact p-value below 0.0625.
- The Q-bias metric compares predictions with realized Monte Carlo returns; it is not the true error relative to \(Q^*\).
- The full-versus-minimal action comparison changes more than redundancy alone.

The clean conclusion is: **Double reliably reduced measured overestimation, while the performance effects of Double and Dueling were game-dependent and uncertain.**
