# Lessons and pitfalls

Things that went wrong, or nearly did, how each was caught, and what changed as a result. I think this is the most useful page in the repository.

## Data and alignment

- **The attacking direction differs between games.** I first assumed every match had the home team attacking left to right in the first half. In Metrica game 2 it is the other way round, and a baseline that should have scored well came out at chance (AUC 0.48). The direction is now inferred from the goalkeeper's position in each match and, for SkillCorner, checked against the match metadata.
- **Events and tracking must be on the same clock.** For each shot I checked the distance between its recorded location and the ball's tracked position over offsets of up to ±3 s. For SkillCorner it is smallest, 2.6 m, at an offset of zero.
- **Git LFS and truncated downloads.** A plain `git clone` of the SkillCorner data gives 133-byte pointer files instead of tracking data, and a half-downloaded XML file fails with a confusing parse error. Both are now detected and reported with a clear message.
- **pytest collects any file ending in `_test.py`**, including scripts. Tests are now restricted to the `tests/` folder.

## Modelling

- **A parameter that did two jobs.** Spearman's "reaction time" both delays each player and projects them forward along their velocity. Tuning it drove it to 2 s and still rising, which is physically meaningless. Splitting it into a delay and a *look-ahead* showed the data want a long look-ahead (5 s) and ignore the delay. I report this as an extension, not as a reaction time.
- **Always check whether the optimum is on the edge of the search.** Twice the best setting sat on the boundary of the grid; extending the grid found the real peak.
- **Small samples in xT cells.** Cells near the goal line had a handful of shots and absurd goal rates. Shrinking each cell toward the overall rate fixed it.

## Evaluation

- **A weak baseline flatters a model.** My first baseline was xT at the ball's location. A one-line "how far forward is the team" baseline turned out to be stronger, and against it the published pitch-control model's advantage shrank from "clear" to +0.016 AUC.
- **Tuning on the evaluation data.** The look-ahead parameter was chosen on the nine matches it was then scored on. Cross-validation by match suggested this wasn't inflating the result, but an independent dataset showed it is horizon-dependent: its advantage vanishes at the 5 s horizon.
- **Strong baselines can erase the story.** Gradient-boosted trees on 39 simple features beat the hand-built score and matched the neural network, and adding the hand-built scores to the trees changed nothing. The headline I had in mind ("the learned model beats the hand-built one") became "most of what the learned model gains is available to a standard model".
- **Controls and ablations.** Fake tracking unrelated to the shots produced chance-level AUCs for every model. Removing the ball's velocity from the network changed nothing, so the comparison with the hand-built scores was fair. A split that keeps teams apart (one club played in five of the seven Bundesliga matches) gave the same score as the original folds.

## Broadcast tracking

- **Camera framing leaks information.** On the SkillCorner broadcast data, one model scored *better* the fewer players were visible, which a football-only signal cannot do. My first explanation (extrapolated positions interpolated from the future) was not confirmed, and my first diagnostic (rerunning with only the players actually seen) was itself flawed for pitch control, which needs all 22 players. What survived is the conservative rule: compare models only on frames where at least 16 of 22 players were actually detected.
- **Check your own diagnostics.** Several of my checks needed fixing before they meant anything; every number in the README comes from a check I trust.