# cs1840-final-project-dqn

Comparing vanilla, Double, Dueling, and Double+Dueling DQN on MinAtar: sample efficiency, overestimation bias, stability, and final performance. CS1840 (Harvard) final project.

## Research question

How do two modifications of DQN, the Double DQN target and the Dueling network architecture, affect sample efficiency, value-overestimation bias, training stability, and final performance?

**Hypotheses**

1. Double DQN reduces value overestimation.
2. Dueling DQN improves sample efficiency.
3. Dueling helps more when many actions are redundant (full vs. minimal action set).
4. Double and Dueling are complementary when combined.

## What we found

We revisited Breakout with ten seeds per variant and a revised evaluation protocol. [V2 results and figures](V2.md)

We completed all 80 planned runs: four algorithms, three games, five seeds, plus the Breakout action-set ablation.

- **Double DQN clearly reduced measured Q-bias.** It lowered bias in 39 of 40 matched-seed comparisons, but the lower bias did not consistently improve return.
- **Dueling DQN did not consistently learn faster.** It was roughly tied on Breakout and worse late in training on Asterix and Seaquest.
- **The action-redundancy hypothesis was inconclusive.** Using all six Breakout actions did not reveal a clear Dueling advantage over the minimal three-action set.
- **Double+Dueling was not consistently the best variant.** It did well on minimal-action Breakout, but underperformed on Asterix and Seaquest.

The performance comparisons use only five seeds, so we treat small differences as suggestive rather than definitive. See [RESULTS.md](RESULTS.md) for the short interpretation and recommended presentation figures.

## Setup

```bash
git clone https://github.com/michelarab/cs1840-final-project-dqn.git
cd cs1840-final-project-dqn
python3 -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python -m pytest tests                                 # sanity checks, ~15 s
```

The network is small, so a GPU doesn't help. A run takes about 5 minutes per 1M environment steps on one CPU core; run several in parallel, one per core.

## Running

```bash
python dqn.py --env breakout                       # vanilla DQN
python dqn.py --env breakout --double              # Double DQN
python dqn.py --env breakout --dueling             # Dueling DQN
python dqn.py --env breakout --double --dueling    # Double + Dueling
```

Useful options:

| Option | Meaning |
|---|---|
| `--env {breakout,asterix,seaquest}` | MinAtar game |
| `--seed N` | random seed (same seed → identical run) |
| `--minimal_actions` | use the game's minimal action set (Breakout 3, Asterix 5, Seaquest 6) instead of all 6 |
| `--total_timesteps N` | training length in environment steps (default 1M) |
| `--results_dir DIR` | where runs are saved (default `./results`) |
| `--quiet` | print less |

`python dqn.py --help` lists every hyperparameter.

### Running the full experiment grid

`run_grid.py` runs many configurations in parallel, one per CPU core. Runs that already finished are skipped, so an interrupted grid can be restarted with the same command. Extra options (like `--total_timesteps`) are passed through to `dqn.py`.

```bash
python run_grid.py --grid main --dry-run                       # list the 60 runs: 4 variants x 3 games x 5 seeds
python run_grid.py --grid main --workers 8                     # run them (set --workers to the number of cores)
python run_grid.py --grid actions --workers 8                  # 20 runs: Breakout with the minimal action set
python run_grid.py --grid pilot --workers 2                    # 6 quick runs to check everything learns
```

To split a grid across machines, give each machine a different shard, then commit each machine's `results/` folder:

```bash
python run_grid.py --grid main --workers 8 --shard 0/3         # machine A  (B uses 1/3, C uses 2/3)
```

On a remote machine (e.g. Open OnDemand), start it in the background so it keeps running after you close the tab:

```bash
nohup python run_grid.py --grid main --workers $(nproc) > grid.log 2>&1 &
tail -f grid.log                                               # watch progress (Ctrl-C stops watching, not the runs)
```

### Making the figures

```bash
python make_figures.py                                         # reads ./results, writes ./figures
```

This reproduces the main figures and the supporting analysis under `figures/`. For a short presentation, start with `learning_curves.png`, `paired_q_bias.png`, and `action_ablation.png`. The other plots and CSVs are supporting diagnostics. See [RESULTS.md](RESULTS.md) for captions and a guide to what is worth presenting.

## Output

Each run gets its own folder, `results/<game>_<full|minimal>/<variant>/seed<N>/`, for example `results/breakout_full/double_dueling/seed3/`:

| File | Contents |
|---|---|
| `config.json` | every setting used, for reproducibility |
| `episodes.csv` | return and length of each training episode |
| `train.csv` | TD loss, mean Q, ε and speed, every 1k steps |
| `eval.csv` | evaluation return and overestimation bias, every 20k steps |
| `q_net.pt` | final network weights (not committed to git) |
| `DONE` | written when the run finishes |

## Experimental design

- **Only the two flags differ between variants.** Same network trunk, hyperparameters, and training budget.
  - `--double`: the online network picks the next action and the target network scores it, instead of the target network doing both. Taking a max over noisy estimates is biased upward; decoupling selection from evaluation reduces that bias.
  - `--dueling`: the last layer is split into a state value V(s) and advantages A(s, a), with Q = V + A − mean(A). V is updated on every step regardless of which action was taken, which should help when many actions have similar values. It adds only 85 parameters.
- **Network and hyperparameters** (from the CS1840 DQN pset's MinAtar settings): flatten → 120 → 84 → output, Adam (lr 2.5e-4), MSE loss, batch 128, replay memory 100k, γ = 0.99, ε from 1.0 to 0.01 over the first 10% of training (100k steps), 1M steps per run, learning starts after 5k steps, one update every 10 steps, target network copied every 1k steps. MinAtar defaults: sticky actions p = 0.1, difficulty ramping on.
- **Overestimation bias.** The committed v1 results used 10 evaluation episodes with ε = 0.01 every 20k steps. New runs default to 20 greedy episodes using the same fixed evaluation seeds for every variant. At each visited state we compare predicted Q(s, a) with the discounted return that actually followed: bias = mean(Q − G), positive = overestimation. For an episode cut off at the evaluation limit, the unreliable tail is excluded from the bias calculation.
- **Action redundancy.** MinAtar exposes 6 actions in every game, but Breakout only needs 3 and Asterix 5; Seaquest uses all 6, so it serves as a control.
- **Completed grid.** 4 variants × 3 games × 5 seeds, plus Breakout with the minimal action set (4 variants × 5 seeds): 80 runs total.
- **Metrics.** Learning curves (mean ± 95% CI over seeds), area under the curve (sample efficiency), final return, spread across seeds (stability), and Q-bias over training.

## Code layout

| File | Purpose |
|---|---|
| `dqn.py` | network (with optional dueling head), Double/vanilla TD target, training loop |
| `evaluate.py` | evaluation episodes and the overestimation-bias measurement |
| `buffers.py` | replay memory |
| `utils.py` | command-line options, seeding, run folders, MinAtar setup, ε schedule |
| `run_grid.py` | runs a grid of experiments in parallel; resumable and splittable across machines |
| `make_figures.py` | turns finished runs into every figure and `summary.csv` |
| `plotting.py` | plot helpers: mean over seeds with 95% CI, one line per variant; bar charts |
| `RESULTS.md` | concise interpretation and recommended presentation figures |
| `tests/` | sanity checks (`python -m pytest tests`) |

## Status

- [x] Training pipeline with `--double` / `--dueling` / `--minimal_actions`
- [x] Evaluation with overestimation-bias measurement
- [x] Sanity tests
- [x] Script to launch the full grid in parallel
- [x] Script to produce all figures and the summary table
- [x] Pilot and full 80-run experiment grid
- [x] Paired-seed and supporting statistical analysis
- [ ] Slides

## Credits and references

- Training code adapted from [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT License), as provided in the CS1840 DQN pset; the replay buffer is CleanRL's (originally from Stable-Baselines3, MIT License).
- Mnih et al. (2015), *Human-level control through deep reinforcement learning*.
- van Hasselt, Guez & Silver (2016), *Deep Reinforcement Learning with Double Q-learning*.
- Wang et al. (2016), *Dueling Network Architectures for Deep Reinforcement Learning*.
- Young & Tian (2019), *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*.
