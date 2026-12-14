# pitchxt

[![tests](https://github.com/Jamessshhh/pitchxt/actions/workflows/tests.yml/badge.svg)](https://github.com/Jamessshhh/pitchxt/actions/workflows/tests.yml)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.12-blue)

**Can one frame of football tracking data tell you whether a team is about to shoot, and do you need a physics-inspired model or a neural network to find out?**

I compared three approaches on open tracking data: a transparent pitch-control × expected-threat score, gradient-boosted trees on simple geometry features, and a graph attention network over the 22 players and the ball. Everything is evaluated by cross-validation across matches, against strong baselines, with paired confidence intervals, and with several checks designed to break my own results. [`docs/pitfalls.md`](docs/pitfalls.md) lists the mistakes I made along the way and how each was caught.

## In brief

Task: from one tracking frame, rank which team is about to shoot within 5, 10 or 15 seconds. Nine matches (two Metrica sample games, seven Bundesliga matches from the DFL open data; 219 shots), cross-validated by match. Numbers are AUC at 10 s unless stated.

1. **A transparent pitch-control score works, modestly.** The published Spearman model × xT scores 0.82, only +0.016 better than a one-line "how far forward is the team" baseline. Giving the model a longer motion look-ahead (about 5 s, found by search) raises it to 0.87.
2. **A standard ML model does better.** Gradient-boosted trees on 39 simple geometry features score 0.891, +0.024 over the look-ahead score, and adding the pitch-control scores to the trees changes nothing.
3. **The neural network adds a small, consistent edge.** Four training seeds give 0.9025 ± 0.002, about +0.011 over the trees: five times the seed-to-seed spread, but comparable to the evaluation uncertainty. In the top 2% of predictions the network and the trees are equally precise (29% vs 30% real shots, about 10× chance); the network's one clear advantage is better probability estimates (Brier skill 0.13 vs 0.10).
4. **It is not just field position.** With the ball already in the attacking third, expected threat at the ball falls to chance (AUC 0.57) while the trees and network still reach 0.84.
5. **The checks hold.** The network's score is unchanged without the ball's velocity, and unchanged on a split that keeps every team on one side (one club played in five of the seven Bundesliga matches).
6. **Broadcast tracking needs care.** On 20 A-League matches tracked from broadcast video, camera framing leaks information (one model scored *better* the fewer players it could see), so I only trust comparisons on well-tracked frames.

![Learned models vs hand-built scores](docs/gnn_auc.png)

*AUC with 95% intervals, out-of-fold for the trees and the network (cross-validated by match). The hand-built scores were tuned on these same matches, which if anything favours them.*

## Data

| Source | Matches | Tracking | Used for |
|---|---|---|---|
| [Metrica sample data](https://github.com/metrica-sports/sample-data) | 2 | optical, 25 fps | training and cross-validation |
| [DFL open data](https://doi.org/10.1038/s41597-025-04505-y) | 7 (Bundesliga) | optical, 25 fps | training and cross-validation |
| [SkillCorner open data](https://github.com/SkillCorner/opendata) | 20 (A-League) | broadcast, 10 fps | external check |
| [StatsBomb open data](https://github.com/statsbomb/open-data) | 64 (World Cup 2022) | events only | fitting expected threat |

## Results

### The hand-built scores

For every second of the nine matches, and for each team, I asked whether that team shot within the next 5, 10 or 15 seconds, and scored each indicator by AUC (0.5 is chance), with 95% intervals from a block bootstrap over 60-second windows.

![Validation](docs/validation_auc.png)

| Score | Shot within 5 s | Shot within 10 s | Shot within 15 s |
|---|---|---|---|
| xT at the ball's location | 0.875 (0.862–0.888) | 0.791 (0.772–0.810) | 0.727 (0.704–0.750) |
| Team depth (own minus opponent) | 0.877 (0.856–0.896) | 0.804 (0.774–0.830) | 0.747 (0.712–0.780) |
| Threat share, Voronoi control × xT | 0.875 (0.856–0.893) | 0.805 (0.778–0.830) | 0.750 (0.718–0.782) |
| Threat share, Spearman (published parameters) | 0.887 (0.870–0.903) | 0.821 (0.794–0.845) | 0.764 (0.732–0.795) |
| **Threat share, Spearman with 5 s look-ahead** | **0.917** (0.907–0.926) | **0.868** (0.852–0.882) | **0.811** (0.790–0.831) |

*Team depth is the mean distance of a team's players up the pitch relative to the opponent's: a deliberately simple baseline with no pitch control.*

Paired comparison at 10 s (difference in AUC on the same resampled windows):

| Comparison | Difference | 95% interval |
|---|---|---|
| Spearman with look-ahead vs published Spearman | +0.047 | +0.034 to +0.060 |
| Spearman with look-ahead vs team depth | +0.063 | +0.047 to +0.081 |
| Published Spearman vs team depth | +0.016 | +0.009 to +0.025 |
| Published Spearman vs xT at the ball | +0.030 | +0.014 to +0.044 |
| Voronoi vs xT at the ball | +0.014 | −0.003 to +0.030 |

**How the look-ahead was found.** One parameter of Spearman's model ("reaction time") does two jobs: it delays every player's arrival and projects each player forward along their velocity. Searching it with match-level cross-validation (parameters chosen on six matches, judged on three) showed the data want a long projection, which I call the *look-ahead*, and ignore the delay. AUC at 10 s peaks at a 5 s look-ahead (0.865) and falls beyond it. All three folds chose 5 s, and the held-out gain over the published parameters was +0.047 (+0.034 to +0.060).

![Look-ahead grid](docs/tuning_lookahead.png)

A 5 s look-ahead is not a reaction time: it means each player is extrapolated five seconds along their velocity. I treat it as an extension of the model, not a measurement. It was tuned on these matches and for the 10 s horizon, and its advantage is weaker on independent data at 5 s (see the external check).

### Learned models

**Gradient-boosted trees** use 39 engineered features per frame and team (ball position, distance and angle to goal, team depth, players near the ball, defensive-line position, and so on) with fixed settings. A **graph attention network** (about 100,000 parameters) sees each frame as a graph with a node per player and one for the ball (position, velocity, team), with attention between every pair that also sees relative position, distance and relative velocity. It ignores player order and absent players, and is trained with a mirror-image augmentation. Neither uses pitch control. Both use the same folds as the tuning above and are scored on identical frames; every number is out-of-fold. Protocol fixed in advance: 12 epochs, no hyperparameter tuning on any test fold.

| Score | Shot within 5 s | Shot within 10 s | Shot within 15 s |
|---|---|---|---|
| Spearman with 5 s look-ahead | 0.917 (0.907–0.926) | 0.868 (0.852–0.882) | 0.811 (0.790–0.831) |
| Trees on geometry | 0.941 (0.932–0.949) | 0.891 (0.875–0.904) | 0.832 (0.812–0.850) |
| Trees on geometry + hand-built scores | 0.941 (0.931–0.948) | 0.890 (0.874–0.903) | 0.832 (0.813–0.850) |
| Graph attention network (seed 0) | 0.949 (0.941–0.956) | 0.900 (0.887–0.912) | 0.837 (0.820–0.855) |

| Paired comparison at 10 s | Difference | 95% interval |
|---|---|---|
| Trees vs Spearman with look-ahead | +0.024 | +0.012 to +0.034 |
| Network vs Spearman with look-ahead | +0.032 | +0.023 to +0.042 |
| Network vs trees | +0.008 | −0.000 to +0.016 |
| Network vs trees + hand-built scores | +0.009 | +0.002 to +0.017 |

**Stability across seeds** (network, identical folds and frames, 10 s):

| Seed | 0 | 1 | 2 | 3 | Average of the four |
|---|---|---|---|---|---|
| AUC | 0.8998 | 0.9046 | 0.9028 | 0.9027 | 0.9041 |
| vs look-ahead model | +0.032 | +0.037 | +0.035 | +0.035 | +0.037 |

The mean is 0.9025 with a standard deviation of 0.002, and every seed beats the look-ahead model with an interval clear of zero. Seed 0, used in the tables above, is the lowest of the four, so the network's lead over the trees is slightly larger on average (about +0.011).

**Where the network's advantage comes from.** I retrained it with inputs removed (same folds, same frames):

| Network input | AUC at 10 s | vs Spearman with look-ahead |
|---|---|---|
| Full input | 0.900 (0.887–0.912) | +0.032 (+0.023 to +0.042) |
| No ball velocity | 0.900 (0.888–0.912) | +0.033 (+0.024 to +0.042) |
| Positions only (no velocities) | 0.868 (0.850–0.884) | +0.001 (−0.012 to +0.012) |

The ball's velocity, which no hand-built score uses, contributes nothing. A learned function of where everyone stands already matches the hand-built score that uses player velocities, and adding the players' velocities gives a further +0.032 (+0.023 to +0.042).

### Beyond AUC

Shots are rare (3.0% of frames), so I also looked at the top of the ranking and at probability quality (10 s horizon):

| Score | AUC | Average precision | Precision in top 2% | Lift in top 2% |
|---|---|---|---|---|
| xT at the ball | 0.791 | 0.083 | 0.089 | 3.0× |
| Team depth | 0.804 | 0.132 | 0.209 | 7.1× |
| Spearman, published | 0.821 | 0.134 | 0.210 | 7.1× |
| Spearman with look-ahead | 0.868 | 0.149 | 0.201 | 6.8× |
| Trees on geometry | 0.891 | 0.216 | 0.299 | 10.1× |
| Graph attention network | 0.900 | 0.219 | 0.292 | 9.9× |

*Chance level for average precision is the base rate, 0.030.*

- At the very top of the ranking the hand-built look-ahead score is no better than plain team depth (precision 0.201 vs 0.209), so its AUC advantage comes from ordering the bulk of the frames. Trees and the network are indistinguishable there.
- Brier skill (a proper score for probability forecasts; 0 is no better than the base rate): network 0.131, trees 0.100. The network's average prediction (2.9%) matches the true rate (3.0%), the trees' is lower (2.4%). I did not compute intervals for this, and the trees' settings are untuned, so I treat it as a hint.

![Calibration](docs/calibration.png)

### Is it just field position?

AUC by where the ball is, in each team's attacking direction (10 s):

| Ball position | Frames | Positive | xT at ball | Team depth | Spearman, look-ahead | Trees | Network |
|---|---|---|---|---|---|---|---|
| Middle third | 26,251 | 429 | 0.643 | 0.588 | 0.780 | 0.810 | 0.831 |
| Attacking third | 15,864 | 1,244 | **0.570** | 0.712 | 0.776 | 0.839 | 0.843 |

(The defensive third has only 39 positive frames and is omitted.) In the attacking third, where 73% of all positive frames are, the ball's location carries almost no signal, yet the models still discriminate well. There, trees beat the look-ahead score by +0.063 AUC (+0.042 to +0.084) and the network is indistinguishable from the trees (+0.005, −0.005 to +0.016).

### Robustness checks

- **Teams on both sides of the split.** Fortuna Düsseldorf played in five of the seven Bundesliga matches, so my first folds did put one club in both training and test. On a split that keeps every team on one side (all five Düsseldorf matches together, the two anonymised Metrica games together), the network scores 0.901 against 0.900, a difference of +0.001 (−0.002 to +0.005), and still beats the look-ahead score by +0.033 (+0.025 to +0.041).
- **Negative controls.** Fake tracking unrelated to the shots gives chance-level AUC for every model.
- **Ablations** above, and the strong baselines, are part of the checks as well.

### External check on broadcast tracking

I also scored the hand-built scores and the network on 20 A-League matches (526 shots) from SkillCorner, which played no part in tuning or training. This is a harder setting: broadcast-derived tracking at 10 fps in which off-screen players are *extrapolated*, a different league, and a shot defined as a possession that ends in a shot. I did not evaluate the trees there.

**Poorly tracked frames cannot be interpreted.** Which players are visible reflects where the camera points, which carries information about where the action is that has nothing to do with football. The network scored *higher* when fewer players were visible (0.93 with 8–11 players detected, 0.86 with 20 or more), and it kept doing so when I rebuilt everything from only the players actually seen. So comparisons are restricted to frames with at least 16 of 22 players actually detected (53,230 frames, 1,968 positive at 10 s):

| Score, frames with at least 16 players detected | Shot within 5 s | Shot within 10 s |
|---|---|---|
| xT at the ball | 0.915 | 0.834 |
| Team depth | 0.918 | 0.843 |
| Spearman, published | 0.915 | 0.847 |
| Spearman with 5 s look-ahead | 0.919 | 0.861 |
| Graph network (trained on the nine matches above) | 0.949 | 0.889 |

| Paired difference (95% interval) | Shot within 5 s | Shot within 10 s |
|---|---|---|
| Look-ahead vs published Spearman | +0.004 (−0.001 to +0.010) | +0.015 (+0.007 to +0.022) |
| Graph network vs look-ahead | +0.030 (+0.022 to +0.037) | +0.027 (+0.019 to +0.036) |

The network's lead over the look-ahead score (+0.027 to +0.030) is almost the same as on the optical data (+0.032). The look-ahead's own advantage holds at the 10 s horizon it was tuned on but disappears at 5 s on these independent frames.

## What I would and would not conclude

- Simple geometry features carry most of the predictive signal. A transparent pitch-control score captures a good part of it; a standard tree model captures more; a neural network adds a small further edge in AUC and in probability quality, but nothing at the top of the ranking.
- If you want predictions, use trees on engineered features. If you want an interpretable picture of who controls dangerous space, the pitch-control score is the one to look at, but it is not the most predictive.
- I would not claim that the network is better than trees by a margin that matters, that the look-ahead generalises across horizons, or anything causal about football.

## How it works

1. **xT** (`xt.py`): a Markov-chain model after Karun Singh, fitted on ~54,000 open-play passes, carries and shots from the 2022 World Cup on a 16×12 grid. Cell goal rates are shrunk toward the overall rate. None of the validation matches are in the training data.
2. **Pitch control** (`pitch_control.py`): Spearman's time-to-intercept model, vectorised in NumPy, with a separate look-ahead parameter. A full surface takes about 0.04 s.
3. **Value of space** (`value.py`): control × xT per cell, in each team's own attacking direction; *threat share* is the home team's share of the total.
4. **Data sources** (`tracking.py`, `dfl.py`, `skillcorner.py`, `matches.py`): everything is converted to one table (metres, centre-origin, home attacking toward +x). The attacking direction is inferred per match from the goalkeeper's position.
5. **Validation** (`validate.py`, `external.py`, `metrics.py`): frames sampled once per second while the ball is in play; the label is whether the team shoots within the next N seconds; intervals come from resampling 60-second blocks.
6. **Tuning** (`tune.py`), **trees** (`features.py`, `gbm.py`), **network** (`gnn_data.py`, `gnn.py`), **team-level splits** (`teams.py`, `folds.py`).

## Limitations

- Nine matches and 219 shots: enough to separate the models, not enough to measure small differences precisely. Five of the seven Bundesliga matches involve one club.
- The trees and the network use fixed, untuned settings and one fold assignment; the seeds vary only the network's training.
- The look-ahead parameter was tuned on the evaluation matches and for one horizon.
- My velocity estimates use a short window that includes up to roughly 0.1–0.3 s of later frames. The effect should be small at these horizons, but I have not tested it with backward-looking velocities.
- Broadcast tracking: off-screen players are extrapolated and camera framing leaks information, so only well-tracked frames are used; shots are defined differently across sources, so absolute AUCs are not comparable between them.
- Predictive association at the frame level, not a causal claim.
- xT is fitted on men's World Cup matches; pitch dimensions for the Metrica data are assumed (106 × 68 m); Metrica sample game 3 is not supported.
- The interactive explorer still uses the published parameters.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

git clone --depth 1 https://github.com/metrica-sports/sample-data.git data/raw/metrica

pytest -q
python scripts/make_figures.py                # regenerates everything in docs/
python -m streamlit run app/streamlit_app.py  # interactive explorer
python scripts/validate_all.py                # hand-built scores on every available match
python scripts/tune_grid.py lookahead         # parameter grid with cross-validation
```

### Optional: trees and the network (needs scikit-learn and PyTorch)

```bash
pip install -r requirements-gnn.txt
python scripts/gnn_ablation.py                # network cross-validation, ablations, saves predictions
python scripts/gbm_baseline.py                # trees on engineered features
python scripts/extra_metrics.py               # average precision, calibration, field-position check
python scripts/team_split_check.py            # team overlap between folds, and a team-disjoint split
python scripts/gnn_seeds.py                   # stability across random seeds
```

### Optional: DFL data

The DFL files are large and not included. For each match, download its three XML files into `data/raw/dfl/`; for example, for match `J03WPY`:

```bash
mkdir -p data/raw/dfl && cd data/raw/dfl
BASE=https://huggingface.co/datasets/pysport/idsse-data/resolve/main
curl -L -C - -O $BASE/DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WPY.xml
curl -L -C - -O $BASE/DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WPY.xml
curl -L -C - -O $BASE/DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WPY.xml
cd ../../..
```

The seven match ids are `J03WMX`, `J03WN1`, `J03WPY`, `J03WOH`, `J03WQQ`, `J03WOY` and `J03WR9` (the first two use competition code `DFL-COM-000001`, the rest `DFL-COM-000002`).

### Optional: SkillCorner data (external check)

The tracking files are Git LFS objects (about 1.8 GB), so a plain `git clone` is not enough:

```bash
brew install git-lfs && git lfs install
git clone --depth 1 https://github.com/SkillCorner/opendata.git data/raw/skillcorner
cd data/raw/skillcorner && git lfs pull && cd ../../..

python scripts/external_test.py                 # hand-built scores on the SkillCorner matches
python scripts/gnn_external.py                  # train the network, test it on SkillCorner
python scripts/well_tracked_comparison.py       # all scores where tracking is good
```

## Layout

```
src/pitchxt/     xt, pitch_control, value, tracking, dfl, skillcorner, matches, validate, external,
                 tune, features, gbm, gnn_data, gnn, metrics, teams, folds, plots
app/             interactive explorer (Streamlit)
scripts/         one script per experiment (see "Run it")
tests/           unit tests; the PyTorch and scikit-learn tests skip themselves if those are missing
docs/            figures and pitfalls.md (mistakes made and how they were caught)
```

## References and data

- Spearman, W. (2018). *Beyond Expected Goals*. MIT Sloan Sports Analytics Conference.
- Fernández, J. and Bornn, L. (2018). *Wide Open Spaces*. MIT Sloan Sports Analytics Conference.
- Singh, K. (2019). *Introducing Expected Threat (xT)*.
- Laurie Shaw's *Friends of Tracking* tutorials were a helpful reference for working with Metrica data.
- Event data: [StatsBomb open data](https://github.com/statsbomb/open-data). Tracking and event data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data).
- Tracking and event data from the Deutsche Fußball Liga (DFL), released under CC BY 4.0: Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025). *An integrated dataset of spatiotemporal and event data in elite soccer*. Scientific Data, 12(1), 195. https://doi.org/10.1038/s41597-025-04505-y. Loaded with [kloppy](https://github.com/PySport/kloppy).
- Broadcast tracking and dynamic events for 20 A-League matches: [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT licence).

Licensed under the MIT licence (see `LICENSE`).