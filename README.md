# pitchxt

**Who controls the dangerous space on a football pitch, and does it predict shots?**

`pitchxt` combines two public ideas in football analytics, then tests the combination against simpler baselines on real tracking data, and finally compares it with a learned model:

- **Expected threat (xT)** says how valuable it is for a team to have the ball in each part of the pitch.
- **Pitch control** (Spearman, 2018) says how likely each team is to win the ball in each part of the pitch, given where every player is and how fast they are moving.

Multiplying the two gives the **value of controlled space**: the dangerous areas a team actually holds at a given moment.

![Value of controlled space](docs/value_of_space.png)

*One frame from Metrica sample game 1, computed with the published Spearman parameters. The away team (right panel) controls the space in front of the home goal, which is where threat is highest. Threat share for this frame is 0.23 in favour of the away side.*

## Result

Does a single frame of tracking data say anything about whether a team is about to shoot? For every second of nine matches (two Metrica sample games and seven Bundesliga matches from the DFL open dataset, 219 shots in total), and for each team, I asked whether that team took a shot in the next 5, 10 or 15 seconds. Five hand-built indicators are scored by AUC (0.5 is chance, 1.0 is perfect), with 95% intervals from a block bootstrap over 60-second windows.

![Validation](docs/validation_auc.png)

*Error bars are separate 95% intervals for each score, so they overlap. The paired comparisons below are the more sensitive test.*

| Score | Shot within 5 s | Shot within 10 s | Shot within 15 s |
|---|---|---|---|
| xT at the ball's location | 0.875 (0.862–0.888) | 0.791 (0.772–0.810) | 0.727 (0.704–0.750) |
| Team depth (own minus opponent) | 0.877 (0.856–0.896) | 0.804 (0.774–0.830) | 0.747 (0.712–0.780) |
| Threat share, Voronoi control × xT | 0.875 (0.856–0.893) | 0.805 (0.778–0.830) | 0.750 (0.718–0.782) |
| Threat share, Spearman (published parameters) | 0.887 (0.870–0.903) | 0.821 (0.794–0.845) | 0.764 (0.732–0.795) |
| **Threat share, Spearman with 5 s look-ahead** | **0.917** (0.907–0.926) | **0.868** (0.852–0.882) | **0.811** (0.790–0.831) |

*Team depth is the mean distance of a team's players up the pitch, relative to the opponent's: a deliberately simple baseline with no pitch control at all.*

Paired comparison at 10 s (difference in AUC on the same resampled windows):

| Comparison | Difference | 95% interval |
|---|---|---|
| Spearman with look-ahead vs team depth | +0.063 | +0.047 to +0.081 |
| Spearman with look-ahead vs published Spearman | +0.047 | +0.034 to +0.060 |
| Spearman with look-ahead vs xT at the ball | +0.077 | +0.062 to +0.089 |
| Published Spearman vs team depth | +0.016 | +0.009 to +0.025 |
| Published Spearman vs Voronoi | +0.015 | +0.012 to +0.019 |
| Published Spearman vs xT at the ball | +0.030 | +0.014 to +0.044 |
| Voronoi vs xT at the ball | +0.014 | −0.003 to +0.030 |

The two data sources agree on the ranking, and the look-ahead model is best of the hand-built scores in both at every horizon. Note that the look-ahead parameter was tuned on these matches (see below), so these are not out-of-sample numbers for that model.

![Threat share over game 1](docs/threat_share_game1.png)

*Home threat share through Metrica game 1 (published parameters). Red triangles are home shots, blue are away shots; shots tend to follow spells when the shooting team holds the dangerous space.*

## What the tuning found

Spearman's model has parameters that were set by hand in the original paper. I searched them with match-level cross-validation on the nine matches: parameters are chosen on six matches and judged on the three held out, rotating through all nine.

- Ball speed does not matter at all above about 15 m/s.
- In the published model, one parameter ("reaction time") does two jobs: it delays every player's arrival, and it projects each player forward along their current velocity. Giving each its own parameter showed the data want the **projection**, which I call the *look-ahead*, to be much longer, while the delay hardly matters.
- AUC at 10 s, with a 0.3 s delay, rises with look-ahead (0.797 at 0 s, 0.816 at 0.7 s, the published value, 0.843 at 2 s, 0.863 at 4 s), **peaks at 5 s (0.865)** and falls again (0.859 at 8 s, 0.849 at 10 s). All three cross-validation folds chose 5 s, and the held-out gain over the published parameters was +0.047 (95% interval +0.034 to +0.060).

![Look-ahead grid](docs/tuning_lookahead.png)

*In-sample AUC at 10 s over look-ahead and reaction delay, nine matches.*

A 5 s look-ahead is not a reaction time. It means each player is extrapolated five seconds along their current velocity, so the model weights where players are heading more than where they stand. I therefore treat this as an extension of Spearman's model, not as a measurement of how fast players react. The parameter was tuned for the 10 s horizon, and its advantage is weaker at 5 s on independent data (see the external test).

## A learned alternative: a graph attention network

Is the hand-built score leaving information on the table? I trained a small graph attention network (about 100,000 parameters) that sees the same frame but no pitch control and no xT. Each frame becomes a graph with a node per player and one for the ball (position, velocity, team), and attention between every pair of nodes that also sees their relative position, distance and relative velocity. It does not depend on the order of the players, ignores absent players, and is trained with a mirror-image augmentation. The label is the same: a shot within 10 s.

**Protocol, fixed in advance:** 12 epochs, one seed, no hyperparameter tuning. Cross-validation by match with the same folds as the parameter tuning above, and scored on exactly the same frames as the hand-built scores, so every number below is out-of-fold.

![Graph network vs hand-built scores](docs/gnn_auc.png)

| Score (out-of-fold for the network) | Shot within 5 s | Shot within 10 s | Shot within 15 s |
|---|---|---|---|
| Team depth | 0.877 (0.856–0.896) | 0.804 (0.774–0.830) | 0.747 (0.712–0.780) |
| Spearman, published parameters | 0.887 (0.870–0.903) | 0.821 (0.794–0.845) | 0.764 (0.732–0.795) |
| Spearman with 5 s look-ahead | 0.917 (0.907–0.926) | 0.868 (0.852–0.882) | 0.811 (0.790–0.831) |
| **Graph attention network** | **0.949** (0.941–0.956) | **0.900** (0.887–0.912) | **0.837** (0.820–0.855) |

At 10 s the network beats the look-ahead model by **+0.032 (+0.023 to +0.042)**, the published Spearman model by +0.079 (+0.061 to +0.099) and team depth by +0.095 (+0.074 to +0.119). If anything the comparison favours the hand-built score, because its one tuned parameter was chosen on these matches while the network never saw its test matches.

**Where does the advantage come from?** I retrained the network with parts of the input removed (same folds, same frames):

| Network input | AUC at 10 s | vs Spearman with look-ahead |
|---|---|---|
| Full input | 0.900 (0.887–0.912) | +0.032 (+0.023 to +0.042) |
| No ball velocity | 0.900 (0.888–0.912) | +0.033 (+0.024 to +0.042) |
| Positions only (no velocities at all) | 0.868 (0.850–0.884) | +0.001 (−0.012 to +0.012) |

- The ball's velocity, which none of the hand-built scores use, contributes nothing (full vs without it: −0.001, interval −0.003 to +0.002).
- A learned function of *where everyone stands* already matches the hand-built score that uses player velocities (0.868 each), and beats the published Spearman model (+0.047, interval +0.030 to +0.068) and team depth (+0.064, +0.042 to +0.086).
- Adding the players' velocities to the learned model gives a further +0.032 (+0.023 to +0.042).

**How I read it:** the hand-built look-ahead score is about as good as a learned function of static positions, and a learned model that also uses player motion does a clear step better. The gain is moderate (about +0.03 AUC), not dramatic. It is a single training run, on nine matches, with a match-level split that does not rule out the same teams appearing in training and test matches.

## External test on broadcast tracking

I also scored the models on the 20 A-League matches (526 shots) in the SkillCorner open data, which played no part in tuning or training. This is a harder setting: broadcast-derived tracking at 10 fps, where players who are off screen are *extrapolated*, a different league, and a shot defined as a possession that ends in a shot.

**Poorly tracked frames cannot be interpreted.** In broadcast data, which players are visible reflects where the camera is pointing, which carries information about where the action is that has nothing to do with football. The network scored *higher* when fewer players were visible (0.93 with 8–11 players detected, 0.86 with 20 or more), which a score based only on football cannot do, and it kept doing so when I rebuilt everything from only the players actually seen on screen. Simple scores were distorted too: team depth computed on visible players alone outperformed xT at the ball. Hand-built pitch control cannot be evaluated on visible players alone, since it needs all 22. So the comparison below is restricted to frames where at least 16 of 22 players were actually detected (53,230 frames, 1,968 positive at 10 s), where these effects matter least.

| Score, frames with at least 16 players detected | Shot within 5 s | Shot within 10 s |
|---|---|---|
| xT at the ball's location | 0.915 | 0.834 |
| Team depth | 0.918 | 0.843 |
| Spearman, published parameters | 0.915 | 0.847 |
| Spearman with 5 s look-ahead | 0.919 | 0.861 |
| Graph attention network (trained on the nine matches above) | 0.949 | 0.889 |

| Paired difference (95% interval) | Shot within 5 s | Shot within 10 s |
|---|---|---|
| Look-ahead vs published Spearman | +0.004 (−0.001 to +0.010) | +0.015 (+0.007 to +0.022) |
| Look-ahead vs team depth | +0.002 (−0.006 to +0.010) | +0.018 (+0.008 to +0.028) |
| Graph network vs look-ahead | +0.030 (+0.022 to +0.037) | +0.027 (+0.019 to +0.036) |
| Graph network vs team depth | +0.031 (+0.024 to +0.040) | +0.045 (+0.034 to +0.058) |

- **The learned advantage replicates:** the network's lead over the look-ahead model on independent broadcast data (+0.027 to +0.030) is almost the same as on the optical data (+0.032).
- **The look-ahead's advantage is horizon-dependent.** It holds at 10 s, the horizon it was tuned on (+0.015), but at 5 s it is no better than the published parameters or team depth on these independent frames.
- With at least 20 players detected (7,044 frames, only 151 positive at 10 s) the picture is the same but the intervals are wide, and the network's lead over the look-ahead model at 10 s (+0.015, −0.010 to +0.040) is not distinguishable from zero.

<details>
<summary>All frames, including poorly tracked ones (treat with caution)</summary>

| Score, all sampled frames | Shot within 5 s | Shot within 10 s | Shot within 15 s |
|---|---|---|---|
| xT at the ball's location | 0.882 | 0.807 | 0.747 |
| Team depth | 0.877 | 0.811 | 0.761 |
| Voronoi control × xT | 0.869 | 0.809 | 0.762 |
| Spearman, published parameters | 0.880 | 0.821 | 0.774 |
| Spearman with 5 s look-ahead | 0.908 | 0.862 | 0.811 |
| Graph attention network | 0.955 | 0.905 | 0.849 |

These include frames where most players are extrapolated and the network's score is inflated by camera-framing effects, as described above.
</details>

## How it works

1. **xT** (`xt.py`): a Markov-chain model after Karun Singh, fitted on ~54,000 open-play passes, carries and shots from the 2022 World Cup (StatsBomb open data) on a 16×12 grid. Cell goal rates are shrunk toward the overall rate so cells with few shots stay stable. Penalties and set-piece restarts are excluded. None of the validation matches are in the xT training data.
2. **Pitch control** (`pitch_control.py`): Spearman's time-to-intercept model, vectorised in NumPy. Each player's arrival time depends on their position, velocity, a reaction delay and a 5 m/s top speed, and control is integrated over time until the probabilities sum to one. The published defaults are a 0.7 s reaction time that also sets the look-ahead; the extension sets the look-ahead separately (5 s, with a 0.3 s delay). A full 50×32 surface takes about 0.04 s.
3. **Value of space** (`value.py`): control × xT per cell, measured in each team's own attacking direction. *Threat share* is the home team's value divided by the sum of both teams' values.
4. **Data sources** (`tracking.py`, `dfl.py`, `skillcorner.py`, `matches.py`): Metrica sample games, DFL matches (optical tracking, 25 fps, loaded through kloppy) and SkillCorner matches (broadcast tracking, 10 fps) are converted to one common table: metres, centre-origin, home attacking toward +x. The attacking direction is inferred per match from the goalkeeper's position and checked against the match metadata where it exists.
5. **Validation** (`validate.py`, `external.py`): frames are sampled once per second while the ball is in play; for each team, the label is whether it shoots within the next N seconds. Confidence intervals come from resampling 60-second blocks, because neighbouring frames are not independent.
6. **Tuning** (`tune.py`): random and grid searches over the Spearman parameters with match-level cross-validation, plus simple team-movement baselines.
7. **Graph network** (`gnn_data.py`, `gnn.py`): frames turned into fixed-size graphs, a small attention network in PyTorch, match-level cross-validation and input ablations.

## Status and next steps

Done: xT model, pitch control, validation against four baselines on nine matches, cross-validated parameter search, a learned graph network with ablations, an external test on 20 broadcast matches, interactive explorer.

Next:

1. Check the network's stability: several random seeds, and a split that keeps each team in either training or test, not both.
2. Make the explorer show the look-ahead model and the network.
3. Test on more optical-tracking data, which the broadcast data cannot substitute for.

## Limitations

- Nine matches and 219 shots for training and cross-validation: enough to separate the models, not enough to say precisely how large each improvement is.
- The network is a single training run with fixed settings. The match-level split does not exclude the same teams appearing in training and test matches.
- The look-ahead parameter was tuned on the nine matches and tuned for the 10 s horizon; its independent evidence is weaker than the network's.
- SkillCorner tracking is broadcast-derived: off-screen players are extrapolated and camera framing leaks information, so only frames with at least 16 players detected are used for comparisons, and frames where the ball is not tracked (about a quarter) are skipped.
- Shots are defined differently in the three sources (event data for Metrica and DFL, a possession ending in a shot for SkillCorner), and the ball-in-play mask differs, so absolute AUCs are not comparable across sources.
- This is predictive association at the frame level, not a causal claim, and the network is far less interpretable than the hand-built scores.
- xT is fitted on men's World Cup matches and applied to Bundesliga, A-League and Metrica games, so absolute values may not transfer.
- Pitch dimensions for the Metrica data are assumed to be 106 × 68 m. The DFL and SkillCorner loaders use the true size, and the pitch-control grid still uses the 106 × 68 convention, a sub-metre edge effect.
- The explorer app still uses the published parameters.
- Metrica sample game 3 uses a different file format and is not supported yet.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

git clone --depth 1 https://github.com/metrica-sports/sample-data.git data/raw/metrica

pytest -q
python scripts/make_figures.py                # regenerates everything in docs/
python -m streamlit run app/streamlit_app.py  # interactive explorer
python scripts/validate_all.py                # validation on every available match
python scripts/tune_grid.py lookahead         # parameter grid with cross-validation
python scripts/check_baselines.py             # what pitch control adds beyond simple features
```

### Optional: the graph network (needs PyTorch)

```bash
pip install -r requirements-gnn.txt
python scripts/gnn_cv.py                      # cross-validated network vs the hand-built scores
python scripts/gnn_ablation.py                # which inputs matter (writes the out-of-fold predictions)
```

### Optional: DFL data

The DFL files are large and not included in the repo. For each match, download its three XML files into `data/raw/dfl/`. For example, for match `J03WPY`:

```bash
mkdir -p data/raw/dfl && cd data/raw/dfl
BASE=https://huggingface.co/datasets/pysport/idsse-data/resolve/main
curl -L -C - -O $BASE/DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WPY.xml
curl -L -C - -O $BASE/DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WPY.xml
curl -L -C - -O $BASE/DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WPY.xml
cd ../../..

python scripts/check_dfl.py J03WPY   # sanity checks and a pitch-control picture
```

The seven match ids are `J03WMX`, `J03WN1`, `J03WPY`, `J03WOH`, `J03WQQ`, `J03WOY` and `J03WR9` (the first two use competition code `DFL-COM-000001`, the rest `DFL-COM-000002`). Anything not downloaded is simply skipped.

### Optional: SkillCorner data (external test)

The tracking files are Git LFS objects (about 1.8 GB for all 20 matches), so a plain `git clone` is not enough:

```bash
brew install git-lfs && git lfs install
git clone --depth 1 https://github.com/SkillCorner/opendata.git data/raw/skillcorner
cd data/raw/skillcorner && git lfs pull && cd ../../..

python scripts/check_skillcorner.py             # sanity checks on one match
python scripts/external_test.py                 # hand-built scores on all frames
python scripts/gnn_external.py                  # train the network, test it on SkillCorner
python scripts/well_tracked_comparison.py       # all scores where tracking is good
```

## Layout

```
src/pitchxt/
  pitch.py          pitch drawing (StatsBomb units and metres)
  plots.py          chart helpers for the figures
  data.py           StatsBomb loader with caching
  xt.py             expected threat model
  tracking.py       Metrica tracking loader, velocities, direction handling
  pitch_control.py  Spearman model (with look-ahead option) and Voronoi baseline
  value.py          control × xT and threat share
  events.py         Metrica event loader
  dfl.py            DFL/Sportec open-data loader (via kloppy)
  skillcorner.py    SkillCorner open-data loader
  matches.py        one entry point for loading Metrica and DFL matches
  validate.py       shot-prediction validation and bootstrap tests
  external.py       external test on SkillCorner and tracking-quality breakdowns
  tune.py           parameter search, cross-validation, simple baselines
  gnn_data.py       frames to fixed-size graph arrays (no PyTorch)
  gnn.py            graph attention network, training, cross-validation
app/streamlit_app.py    interactive explorer
scripts/
  make_figures.py            regenerates the figures in docs/
  validate_all.py            validation on every available match
  external_test.py           hand-built scores on the SkillCorner matches
  external_quality.py        results by tracking quality
  well_tracked_comparison.py all scores on well-tracked SkillCorner frames
  detected_only_test.py      diagnostic: only players actually seen on screen
  tune_grid.py               parameter grids with cross-validation
  tune_spearman.py           random parameter search with cross-validation
  check_baselines.py         pitch control vs simple team-movement features
  gnn_cv.py                  cross-validated graph network vs hand-built scores
  gnn_ablation.py            graph network with inputs removed
  gnn_external.py            graph network tested on SkillCorner
  check_dfl.py               sanity checks for the DFL loader
  check_skillcorner.py       sanity checks for the SkillCorner loader
tests/
```

## References and data

- Spearman, W. (2018). *Beyond Expected Goals*. MIT Sloan Sports Analytics Conference.
- Fernández, J. and Bornn, L. (2018). *Wide Open Spaces*. MIT Sloan Sports Analytics Conference.
- Singh, K. (2019). *Introducing Expected Threat (xT)*.
- Laurie Shaw's *Friends of Tracking* tutorials were a helpful reference for working with Metrica data.
- Event data: [StatsBomb open data](https://github.com/statsbomb/open-data). Tracking and event data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data).
- Tracking and event data from the Deutsche Fußball Liga (DFL), released under CC BY 4.0: Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025). *An integrated dataset of spatiotemporal and event data in elite soccer*. Scientific Data, 12(1), 195. https://doi.org/10.1038/s41597-025-04505-y. Loaded with [kloppy](https://github.com/PySport/kloppy).
- Broadcast tracking and dynamic events for 20 A-League matches: [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT licence).