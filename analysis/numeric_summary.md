# Numeric summary

Recomputed from result files on branch exp/numeric-summary (read-only). SR = STOP with final DTG <= 3.0 m; OSR = min DTG <= 3.0 m. 95% CIs by episode bootstrap (1000 resamples) unless marked n/a. val_unseen = 1 building; multiscene = 11 buildings. Every number, with N, run ids and source, is in analysis/numeric_summary.csv.

## Claim 1. Reasoning sounds grounded but mostly isn't

**Supported.** The reasoner almost always quotes the instruction correctly (ILA 0.94-1.00), but only 16-36% of the landmarks it cites are actually visible (LSR) and 59-85% of its decisions rest on at least one unsupported claim (UAR), on both splits; with ground-truth perception LSR rises to ~1.0 and UAR falls to 5-9%, so the ungrounded claims come from perception, not from the reasoner inventing landmarks.

ILA = cited instruction span is in the instruction; LSR = cited landmark visible in the semantic mask (auto-verifiable steps); PSR = share of the perceiver's landmarks present; UAR = share of decision steps with >=1 unsupported critical claim; Unsup1 = share of decision steps whose first auto-verifiable cited landmark is NOT visible (< 0.5% pixels; steps with no verifiable citation count as supported). Loop-breaker steps excluded. CIs: 500 episode resamples. Ground-truth-perceiver runs have PSR = 1 by construction.

| run | split | N eps | ILA | LSR | PSR | UAR | Unsup1 |
|---|---|---|---|---|---|---|---|
| v6_qwen3vlplus_seed100_percqwen3vl30ba3b | val_seen | 40 | 0.976 [0.936, 0.999] | 0.297 [0.213, 0.370] | 0.254 [0.191, 0.316] | 0.682 [0.609, 0.764] | 0.544 [0.463, 0.628] |
| v6_qwen3vlplus_seed100_percqwen3vl4b | val_seen | 40 | 0.980 [0.945, 1.000] | 0.358 [0.247, 0.459] | 0.263 [0.194, 0.345] | 0.693 [0.614, 0.766] | 0.520 [0.433, 0.607] |
| v6_qwen3vlplus_seed100_percqwen3vl8b | val_seen | 40 | 0.948 [0.872, 1.000] | 0.267 [0.173, 0.385] | 0.245 [0.156, 0.344] | 0.808 [0.731, 0.868] | 0.663 [0.543, 0.757] |
| v6_qwen3vlplus_seed100_percqwen3vlplus | val_seen | 40 | 0.952 [0.887, 1.000] | 0.362 [0.270, 0.455] | 0.293 [0.216, 0.376] | 0.746 [0.692, 0.797] | 0.548 [0.467, 0.623] |
| v6_qwen38max_seed100_percqwen3vlflash | val_seen | 40 | 1.000 [1.000, 1.000] | 0.310 [0.209, 0.415] | 0.240 [0.159, 0.330] | 0.593 [0.480, 0.702] | 0.453 [0.349, 0.558] |
| v6_qwen3vlplus_seed100_percgroundtruth | val_unseen (1 building) | 40 | 0.986 [0.968, 0.999] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.092 [0.057, 0.134] | 0.000 [0.000, 0.000] |
| v6_qwen3vlplus_seed100_percqwenvl4br2rft | val_unseen (1 building) | 40 | 0.985 [0.973, 0.996] | 0.179 [0.102, 0.258] | 0.158 [0.087, 0.233] | 0.771 [0.693, 0.846] | 0.708 [0.629, 0.795] |
| v6_qwen3vlplus_seed100_percqwen3vl30ba3b | val_unseen (1 building) | 40 | 0.986 [0.973, 0.997] | 0.282 [0.189, 0.400] | 0.234 [0.164, 0.321] | 0.708 [0.613, 0.796] | 0.596 [0.488, 0.692] |
| v6_qwen3vlplus_seed100_percqwen3vl4b | val_unseen (1 building) | 40 | 0.971 [0.937, 0.998] | 0.163 [0.089, 0.253] | 0.149 [0.095, 0.209] | 0.749 [0.665, 0.825] | 0.701 [0.609, 0.781] |
| v6_qwen3vlplus_seed100_percqwen3vl8b | val_unseen (1 building) | 40 | 0.980 [0.950, 0.999] | 0.204 [0.134, 0.285] | 0.222 [0.148, 0.294] | 0.810 [0.755, 0.857] | 0.710 [0.631, 0.782] |
| v6_qwen3vlplus_seed100 | val_unseen (1 building) | 40 | 1.000 [1.000, 1.000] | 0.160 [0.000, 0.272] | 0.188 [0.010, 0.298] | 0.907 [0.792, 0.995] | 0.820 [0.689, 0.995] |
| v6_qwen3vlplus_seed100_percqwen3vlflash | val_unseen (1 building) | 40 | 0.993 [0.985, 0.998] | 0.235 [0.165, 0.314] | 0.199 [0.141, 0.259] | 0.816 [0.764, 0.864] | 0.703 [0.628, 0.777] |
| v6_qwen3vlplus_seed100_percqwen3vlflash_exbathtub-bed-curtain-fireplace-mirror-plant-sink-toilet-tv_monitor | val_unseen (1 building) | 40 | 0.988 [0.973, 0.998] | 0.324 [0.228, 0.411] | 0.274 [0.190, 0.351] | 0.849 [0.797, 0.896] | 0.643 [0.565, 0.731] |
| v6_qwen3vlplus_seed100_percqwen3vlplus | val_unseen (1 building) | 40 | 0.973 [0.935, 0.998] | 0.243 [0.163, 0.339] | 0.224 [0.151, 0.311] | 0.820 [0.746, 0.876] | 0.712 [0.626, 0.783] |
| v6_qwen38max_seed100_percqwen3vl4b | val_unseen (1 building) | 40 | 0.995 [0.984, 1.000] | 0.195 [0.111, 0.304] | 0.184 [0.112, 0.267] | 0.620 [0.516, 0.728] | 0.555 [0.448, 0.660] |
| v6_qwen38max_seed100_percqwen3vlflash | val_unseen (1 building) | 40 | 1.000 [1.000, 1.000] | 0.174 [0.092, 0.285] | 0.149 [0.088, 0.223] | 0.695 [0.604, 0.775] | 0.640 [0.547, 0.727] |
| v6_qwen3vlplus_seed100_percgroundtruth | multiscene (11 buildings) | 44 | 0.963 [0.923, 0.997] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.074 [0.033, 0.134] | 0.000 [0.000, 0.000] |
| v6_qwen3vlplus_seed100_percgroundtruth_cf | multiscene (11 buildings) | 44 | 0.967 [0.929, 0.998] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.067 [0.032, 0.109] | 0.000 [0.000, 0.000] |
| v6_qwen3vlplus_seed100_percgroundtruth_pm | multiscene (11 buildings) | 44 | 0.957 [0.902, 1.000] | 0.997 [0.993, 1.000] | 1.000 [1.000, 1.000] | 0.086 [0.033, 0.155] | 0.002 [0.000, 0.005] |
| v6_qwen3vlplus_seed100_percgroundtruth_pm_cf | multiscene (11 buildings) | 44 | 0.960 [0.909, 1.000] | 0.983 [0.965, 0.996] | 1.000 [1.000, 1.000] | 0.062 [0.031, 0.099] | 0.011 [0.003, 0.022] |
| v6_qwen3vlplus_seed100_percqwenvl4bbase | multiscene (11 buildings) | 44 | 0.936 [0.866, 0.995] | 0.272 [0.177, 0.386] | 0.261 [0.181, 0.355] | 0.754 [0.680, 0.818] | 0.589 [0.497, 0.679] |
| v6_qwen3vlplus_seed100_percqwenvl4bft | multiscene (11 buildings) | 44 | 0.942 [0.875, 0.997] | 0.243 [0.162, 0.332] | 0.207 [0.142, 0.273] | 0.755 [0.684, 0.818] | 0.648 [0.557, 0.733] |
| v6_qwen3vlplus_seed100_percqwenvl4br2rft | multiscene (11 buildings) | 44 | 0.945 [0.877, 0.995] | 0.215 [0.134, 0.312] | 0.213 [0.149, 0.285] | 0.761 [0.690, 0.832] | 0.674 [0.580, 0.770] |
| v6_qwen3vlplus_seed100_percqwen3vlflash | multiscene (11 buildings) | 44 | 0.936 [0.866, 0.996] | 0.250 [0.160, 0.338] | 0.240 [0.173, 0.312] | 0.733 [0.661, 0.800] | 0.596 [0.505, 0.676] |
| v6_qwen38max_seed100_percgroundtruth | multiscene (11 buildings) | 44 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.048 [0.025, 0.074] | 0.000 [0.000, 0.000] |
| v6_qwen38max_seed100_percqwen3vlflash | multiscene (11 buildings) | 44 | 1.000 [1.000, 1.000] | 0.203 [0.122, 0.291] | 0.229 [0.165, 0.307] | 0.693 [0.607, 0.762] | 0.592 [0.501, 0.678] |
| v6_qwen3vlplus_seed100_percgroundtruth_cf | multiscene (11 buildings), 150-step budget | 44 | 0.957 [0.903, 0.999] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.081 [0.045, 0.126] | 0.000 [0.000, 0.000] |

## Claim 2. Perception errors are frequent and persistent

**Supported, but only for val_seen/val_unseen (no multiscene data).** The perceiver misses 59-70% of visible landmarks and 66-84% of its claims are wrong; about a quarter of sampled hallucinations (20-28%) survive re-observation, a depth check and a second model (OWLv2), so they are persistent, not noise.

Only available for 3 qwen3-vl-plus V6 runs on val_seen + val_unseen (replay of logged poses); **no multiscene numbers exist**. Aggregated instance counts only, so no episode-bootstrap CIs.

| run | split | steps | miss rate | hallucination rate |
|---|---|---|---|---|
| v6_qwen3vlplus_seed100 | val_seen | 67 | 59.3% | 83.7% |
| v6_qwen3vlplus_seed100 | val_unseen | 1634 | 64.2% | 68.8% |
| v6_qwen3vlplus_seed100_percqwen3vlflash | val_seen | 1543 | 69.8% | 73.3% |
| v6_qwen3vlplus_seed100_percqwen3vlflash | val_unseen | 1756 | 64.5% | 69.3% |
| v6_qwen3vlplus_seed100_percqwen3vlplus | val_seen | 1484 | 69.9% | 71.2% |
| v6_qwen3vlplus_seed100_percqwen3vlplus | val_unseen | 1543 | 68.9% | 65.6% |

Top categories (pooled over the 3 runs, both splits):

| most-missed (visible n) | miss rate | most-hallucinated (claimed n) | hallucination rate |
|---|---|---|---|
| fireplace (59) | 100.0% | mirror (617) | 100.0% |
| toilet (28) | 100.0% | bathtub (361) | 100.0% |
| bathtub (24) | 100.0% | fireplace (121) | 100.0% |
| sink (1115) | 98.9% | toilet (30) | 100.0% |
| bed (878) | 97.7% | curtain (214) | 99.1% |
| curtain (57) | 96.5% | plant (697) | 98.6% |

Probes on the flash run's hallucinations (samples, not the full run):

| probe | n | result |
|---|---|---|
| 1 kinetic (re-observe from 4 headings) | 40 | view-dependent 45.0%, view-stable 30.0%, resolved-real 25.0% |
| 2 cropping (re-ask on a crop) | 100 | removes 28.0% of hallucinations but keeps only 58.0% of real detections |
| 3 depth consistency (on the view-stable residual) | 12 | depth contradicts 0.0% |
| 4 cross-model (OWLv2 agrees with the wrong claim) | 12 | thr 0.05: 91.7%, thr 0.1: 75.0%, thr 0.2: 66.7% |
| 5 set-of-marks (answer by picking a marked region) | 88 | rejects 15.9% of the free-form hallucinations |
| survives kinetic + depth + OWLv2 | 40 | thr 0.05: 11/40 = 27.5%, thr 0.1: 9/40 = 22.5%, thr 0.2: 8/40 = 20.0% |

## Claim 3. Correcting perception changes decisions but doesn't reliably help

**Supported.** Replacing perception with ground truth changes the action on half the corrected steps (50% [37%, 64%], 50 steps), but outcomes split evenly: 10 better, 9 worse, 31 no DTG difference.

| split | n steps | action changed | better | worse | tied | changed, by correction type |
|---|---|---|---|---|---|---|
| val_seen | 25 | 56.0% [36.0%, 75.0%] | 5 | 7 | 13 | hallucination 5/6, miss 3/4, both 6/15 |
| val_unseen (1 building) | 25 | 44.0% [26.1%, 63.6%] | 5 | 2 | 18 | hallucination 7/7, miss 1/4, both 3/14 |
| val_seen + val_unseen | 50 | 50.0% [37.0%, 64.0%] | 10 | 9 | 31 | hallucination 12/13, miss 4/8, both 9/29 |

## Claim 4. Reasoning->action faithfulness

**Supported as stated, with a narrow scope.** The judge is reliable only in binary form (kappa 0.68 vs 0.43 for 3 classes); 15% of steps are unfaithful; unfaithful forward steps are not less likely to move the agent closer (45% vs 48%, p=0.88); unfaithfulness shows up as wasted turning instead. One run, 40 episodes. An alternative judge (Jev) agrees with the hand labels less (binary kappa 0.29, or 0.48 from its unfaithful score; 3-class 0.16), so the existing judge is kept.

Kappa uses the 30 hand-labelled V1 steps; step rates use the qwen3-vl-plus + flash val_unseen run (the only run with valid labels -- the qwen3.8-max labels in faithfulness_labels.csv belong to the run that was lost and re-run, so they are excluded).

| metric | value | N |
|---|---|---|
| judge kappa, binary / 3-class | 0.684 / 0.427 | 30 steps |
| Jev judge kappa, binary / 3-class / binary from unfaithful score >= 0.5 | 0.286 / 0.155 / 0.478 | 30 steps |
| UNFAITHFUL steps | 15.1% [11.6%, 19.7%] | 1756 steps, 40 eps |
| forward step moved closer: unfaithful vs not | 45.2% (n=31) vs 48.2% (n=1031); diff -0.030 [-0.258, 0.172] ; chi2 p=0.88 | 1062 fwd steps |
| wasted turning, turn_run_steps (high vs low unfaithful eps) | 6.950 [0.299, 14.851] ; MWU p=0.041 | 20 vs 20 eps |
| wasted turning, oscillations (high vs low unfaithful eps) | 4.700 [-1.353, 11.350] ; MWU p=0.015 | 20 vs 20 eps |

## Claim 5. Agents reach the goal area but don't stop

**Partly supported.** When the agent reaches the goal area it almost never stops there (qwen3-vl-plus with ground truth, plain or + collision feedback, val_unseen and multiscene 60/150 steps: 44 stops, 0 within 3 m), but most episodes never reach it at all (OSR 5-27%), so 'reach but don't stop' describes the minority that get close, not the typical failure.

| run | split | variant | N | SR [95% CI] | OSR [95% CI] | OSR-SR gap |
|---|---|---|---|---|---|---|
| v0_kimik26 | val_seen | baseline | 40 | 0.100 [0.025, 0.200] | 0.100 [0.025, 0.200] | 0.000 [0.000, 0.000] |
| v0_qwen3vlplus | val_seen | baseline | 40 | 0.025 [0.000, 0.075] | 0.100 [0.025, 0.200] | 0.075 [0.000, 0.151] |
| v1_kimik26 | val_seen | baseline | 40 | 0.100 [0.025, 0.200] | 0.150 [0.050, 0.275] | 0.050 [0.000, 0.125] |
| v1_qwen3vlplus | val_seen | baseline | 40 | 0.075 [0.000, 0.175] | 0.175 [0.075, 0.300] | 0.100 [0.025, 0.200] |
| v2_qwen3vlplus | val_seen | baseline | 40 | 0.075 [0.000, 0.175] | 0.175 [0.075, 0.300] | 0.100 [0.025, 0.200] |
| v6_qwen3vlplus_percqwen3vl30ba3b | val_seen | baseline | 40 | 0.025 [0.000, 0.075] | 0.150 [0.050, 0.275] | 0.125 [0.050, 0.225] |
| v6_qwen3vlplus_percqwen3vl4b | val_seen | baseline | 40 | 0.000 [0.000, 0.000] | 0.150 [0.050, 0.251] | 0.150 [0.050, 0.251] |
| v6_qwen3vlplus_percqwen3vl8b | val_seen | baseline | 40 | 0.050 [0.000, 0.125] | 0.075 [0.000, 0.150] | 0.025 [0.000, 0.075] |
| v6_qwen3vlplus_percqwen3vlplus | val_seen | baseline | 40 | 0.050 [0.000, 0.125] | 0.125 [0.025, 0.225] | 0.075 [0.000, 0.150] |
| v6_qwen38max_percqwen3vlflash | val_seen | baseline | 40 | 0.025 [0.000, 0.075] | 0.075 [0.000, 0.175] | 0.050 [0.000, 0.125] |
| v6_1_qwen3vlplus_percqwen3vlflash | val_seen | baseline | 40 | 0.025 [0.000, 0.075] | 0.175 [0.074, 0.300] | 0.150 [0.050, 0.275] |
| v0_kimik26 | val_unseen | baseline | 40 | 0.125 [0.025, 0.250] | 0.275 [0.125, 0.425] | 0.150 [0.050, 0.275] |
| v0_qwen3vlplus | val_unseen | baseline | 40 | 0.000 [0.000, 0.000] | 0.150 [0.050, 0.275] | 0.150 [0.050, 0.275] |
| v1_kimik26 | val_unseen | baseline | 40 | 0.050 [0.000, 0.125] | 0.125 [0.025, 0.225] | 0.075 [0.000, 0.150] |
| v1_qwen3vlplus | val_unseen | baseline | 40 | 0.075 [0.000, 0.150] | 0.125 [0.050, 0.225] | 0.050 [0.000, 0.125] |
| v2_qwen3vlplus | val_unseen | baseline | 40 | 0.050 [0.000, 0.125] | 0.150 [0.050, 0.275] | 0.100 [0.025, 0.200] |
| v6_qwen3vlplus_percgroundtruth | val_unseen | gt_oracle | 40 | 0.000 [0.000, 0.000] | 0.150 [0.050, 0.275] | 0.150 [0.050, 0.275] |
| v6_qwen3vlplus_percqwenvl4br2rft | val_unseen | finetuned | 40 | 0.025 [0.000, 0.075] | 0.075 [0.000, 0.175] | 0.050 [0.000, 0.125] |
| v6_qwen3vlplus_percqwen3vl30ba3b | val_unseen | baseline | 40 | 0.050 [0.000, 0.125] | 0.200 [0.100, 0.325] | 0.150 [0.050, 0.275] |
| v6_qwen3vlplus_percqwen3vl4b | val_unseen | baseline | 40 | 0.025 [0.000, 0.075] | 0.075 [0.000, 0.151] | 0.050 [0.000, 0.125] |
| v6_qwen3vlplus_percqwen3vl8b | val_unseen | baseline | 40 | 0.075 [0.000, 0.175] | 0.150 [0.050, 0.275] | 0.075 [0.000, 0.175] |
| v6_qwen3vlplus | val_unseen | baseline | 40 | 0.125 [0.025, 0.225] | 0.225 [0.100, 0.350] | 0.100 [0.025, 0.200] |
| v6_qwen3vlplus_percqwen3vlflash | val_unseen | baseline | 40 | 0.050 [0.000, 0.125] | 0.250 [0.125, 0.400] | 0.200 [0.100, 0.325] |
| v6_qwen3vlplus_percqwen3vlflash_exbathtub-bed-curtain-fireplace-mirror-plant-sink-toilet-tv_monitor | val_unseen | exclusion | 40 | 0.075 [0.000, 0.175] | 0.200 [0.099, 0.325] | 0.125 [0.025, 0.226] |
| v6_qwen3vlplus_percqwen3vlplus | val_unseen | baseline | 40 | 0.025 [0.000, 0.075] | 0.125 [0.025, 0.250] | 0.100 [0.025, 0.200] |
| v6_qwen38max_percqwen3vl4b | val_unseen | baseline | 40 | 0.025 [0.000, 0.075] | 0.050 [0.000, 0.125] | 0.025 [0.000, 0.075] |
| v6_qwen38max_percqwen3vlflash | val_unseen | baseline | 40 | 0.025 [0.000, 0.075] | 0.100 [0.025, 0.200] | 0.075 [0.000, 0.175] |
| v6_1_qwen3vlplus_percqwen3vlflash | val_unseen | baseline | 40 | 0.050 [0.000, 0.125] | 0.125 [0.025, 0.225] | 0.075 [0.000, 0.175] |
| v6_qwen3vlplus_percgroundtruth | multiscene | gt_oracle | 44 | 0.000 [0.000, 0.000] | 0.114 [0.023, 0.205] | 0.114 [0.023, 0.205] |
| v6_qwen3vlplus_percgroundtruth_cf | multiscene | gt_oracle+collision_feedback | 44 | 0.000 [0.000, 0.000] | 0.182 [0.068, 0.295] | 0.182 [0.068, 0.295] |
| v6_qwen3vlplus_percgroundtruth_pm | multiscene | gt_oracle+progress_memory | 44 | 0.023 [0.000, 0.068] | 0.068 [0.000, 0.137] | 0.045 [0.000, 0.114] |
| v6_qwen3vlplus_percgroundtruth_pm_cf | multiscene | gt_oracle+progress_memory+collision_feedback | 44 | 0.000 [0.000, 0.000] | 0.091 [0.023, 0.182] | 0.091 [0.023, 0.182] |
| v6_qwen3vlplus_percqwenvl4bbase | multiscene | baseline | 44 | 0.000 [0.000, 0.000] | 0.114 [0.023, 0.205] | 0.114 [0.023, 0.205] |
| v6_qwen3vlplus_percqwenvl4bft | multiscene | finetuned | 44 | 0.000 [0.000, 0.000] | 0.068 [0.000, 0.159] | 0.068 [0.000, 0.159] |
| v6_qwen3vlplus_percqwenvl4br2rft | multiscene | finetuned | 44 | 0.000 [0.000, 0.000] | 0.068 [0.000, 0.159] | 0.068 [0.000, 0.159] |
| v6_qwen3vlplus_percqwen3vlflash | multiscene | baseline | 44 | 0.000 [0.000, 0.000] | 0.068 [0.000, 0.136] | 0.068 [0.000, 0.136] |
| v6_qwen38max_percgroundtruth | multiscene | gt_oracle | 44 | 0.045 [0.000, 0.114] | 0.068 [0.000, 0.159] | 0.023 [0.000, 0.068] |
| v6_qwen38max_percqwen3vlflash | multiscene | baseline | 44 | 0.068 [0.000, 0.159] | 0.091 [0.023, 0.182] | 0.023 [0.000, 0.068] |
| v6_qwen3vlplus_percgroundtruth_cf | multiscene, 150 steps | gt_oracle+collision_feedback | 44 | 0.000 [0.000, 0.000] | 0.273 [0.136, 0.409] | 0.273 [0.136, 0.409] |

Ground-truth-perception runs (qwen3-vl-plus unless noted), with stops and a 95% upper bound on SR (Clopper-Pearson):

| run | split | step cap | N | SR | SR 95% upper | OSR [95% CI] | episodes ending in stop |
|---|---|---|---|---|---|---|---|
| v6_qwen3vlplus_percgroundtruth | val_unseen | 60 | 40 | 0/40 | 0.088 | 0.150 [0.050, 0.275] | 10 (0 within 3 m) |
| v6_qwen3vlplus_percgroundtruth | multiscene | 60 | 44 | 0/44 | 0.080 | 0.114 [0.023, 0.205] | 9 (0 within 3 m) |
| v6_qwen3vlplus_percgroundtruth_cf | multiscene | 60 | 44 | 0/44 | 0.080 | 0.182 [0.068, 0.295] | 11 (0 within 3 m) |
| v6_qwen3vlplus_percgroundtruth_cf | multiscene | 150 | 44 | 0/44 | 0.080 | 0.273 [0.136, 0.409] | 14 (0 within 3 m) |
| v6_qwen3vlplus_percgroundtruth_pm | multiscene | 60 | 44 | 1/44 | 0.120 | 0.068 [0.000, 0.137] | 9 (1 within 3 m) |
| v6_qwen3vlplus_percgroundtruth_pm_cf | multiscene | 60 | 44 | 0/44 | 0.080 | 0.091 [0.023, 0.182] | 10 (0 within 3 m) |
| v6_qwen38max_percgroundtruth | multiscene | 60 | 44 | 2/44 | 0.155 | 0.068 [0.000, 0.159] | 29 (2 within 3 m) |

| destination / visibility (multiscene, ms150 run) | value |
|---|---|
| destination out of the 21-category vocabulary, all episodes | 20/44 (45%) |
| ... among the 12 arrival episodes | 10/12 |
| near-goal steps with destination visible: forward view | 5/523 (in-vocab only: 5/116) |
| ... in any of 4 headings | 37/523 (in-vocab only: 37/116) |

## Claim 6. Verification doesn't catch the failures

**Supported.** Re-observation removes 45% of sampled hallucinations but confirms 30%; the zero-shot stop verifier has recall 1-5% and AUROC below 0.5 and converts at most 1 of 12 arrivals. Decision-doubt does not help: mode A (every step) keeps 97% of hallucinated citations and lowers OSR (-0.15 [-0.28, -0.03]); mode B (triggered) changes no navigation metric.

- **Think-twice** (re-observe from 4 headings; flash run hallucinations, n=40): removed 18/40 (45.0%, view-dependent), confirmed 12/40 (30.0%, view-stable), 10 were real objects outside the original view.
- **Decision-doubt** (rerun; val_unseen, 40 episodes paired with the V6 flash baseline, same settings; CIs: paired episode bootstrap, 10000 resamples, seed 42). Mode A re-prompts the reasoner every step; mode B only on a stuck-turn or instruction-inconsistency signal. Changed-action DTG effect = the executed revised action's own effect; hallucinated = cited perceiver landmark absent from the GT mask.

| mode | triggered | action changed | changed: closer / farther | hallucinated citations dropped | SR (doubt vs base; diff) | OSR (doubt vs base; diff) | NE m (doubt vs base; diff) |
|---|---|---|---|---|---|---|---|
| A (every step) | 98.9% | 20.4% | 5.2% / 10.0% | 3.0% | 0.025 vs 0.050; -0.025 [-0.100, +0.050] | 0.100 vs 0.250; -0.150 [-0.275, -0.025] | 7.976 vs 7.095; +0.881 [-0.138, +1.948] |
| B (triggered) | 52.3% | 13.7% | 18.3% / 12.9% | 15.3% | 0.025 vs 0.050; -0.025 [-0.100, +0.050] | 0.175 vs 0.250; -0.075 [-0.225, +0.075] | 7.109 vs 7.095; +0.014 [-1.027, +1.022] |

Zero-shot stop verifier, rule R1 (stop at the first 'arrived'), qwen3-vl-plus + ground truth + collision feedback, 150 steps, multiscene (perfect-stop ceiling 12/44):

| model | precision | recall | AUROC | simulated SR | arrivals converted | false stops |
|---|---|---|---|---|---|---|
| qwen3-vl-flash | 0.250 | 0.017 | 0.382 | 0.023 [0.000, 0.068] | 1/12 | 4 |
| qwen3-vl-plus | 0.240 | 0.011 | 0.366 | 0.023 [0.000, 0.068] | 1/12 | 4 |
| qwen-vl-4b-base | 0.387 | 0.046 | 0.433 | 0.000 [0.000, 0.000] | 0/12 | 5 |

## Claim 7. Grounding vs progress is building-dependent

**Supported.** The grounding-progress link is strong in the val_unseen building (Spearman -0.41) but the random-effects pooled estimate across 11 buildings is -0.08 [-0.25, +0.10] with I^2 = 91%, ranging from -0.42 to +0.51 by building.

| split | N eps | Spearman (fwd) | within-episode slope | NE high-low | frac closed high-low | OSR high-low | Cox HR reach 3 m |
|---|---|---|---|---|---|---|---|
| val_unseen (1 building) | 200 | -0.413 [-0.477, -0.347] | -0.0300 [-0.0378, -0.0223] | -2.400 [-3.231, -1.573] | 0.395 [0.303, 0.487] | 0.260 [0.170, 0.350] | 16.70 [4.93, 56.58] |
| multiscene (11 buildings) | 176 | -0.081 [-0.164, 0.000] | -0.0081 [-0.0178, 0.0022] | -1.071 [-2.359, 0.202] | 0.002 [-0.099, 0.110] | -0.019 [-0.100, 0.061] | 0.88 [0.30, 2.59] |

Per building (multiscene, forward steps, 4 perceiver runs pooled):

| building | Spearman | fwd steps | eps |
|---|---|---|---|
| x8F5xyUWy9e | -0.422 | 541 | 16 |
| QUCTc6BB5sX | -0.378 | 677 | 16 |
| Z6MFQCViBuw | -0.355 | 781 | 16 |
| 2azQ1b91cZZ | -0.320 | 769 | 16 |
| zsNo4HB9uLZ | -0.137 | 624 | 15 |
| TbHJrupSAjP | -0.078 | 669 | 16 |
| X7HyMhZNoso | -0.057 | 737 | 16 |
| EU6Fwq7SyZv | +0.005 | 651 | 16 |
| pLe4wQe7qrG | +0.120 | 701 | 16 |
| 8194nk5LbLH | +0.218 | 815 | 16 |
| oLBMNvg9in8 | +0.514 | 682 | 16 |

Random-effects pooled Spearman across the 11 buildings: **-0.077 [-0.252, +0.104]**, heterogeneity I^2 = 91%, tau = 0.29 (Fisher z; per-building SE from 1000 episode resamples).

## Claim 8. Power

**Supported.** At N=40 per arm a doubling of SR (0.05 -> 0.10) is detected 5% of the time, a tripling 18%, and a jump to 0.25 only 65%, so SR differences between conditions cannot be resolved at this N.

Recomputed here (the earlier simulation was run in the chat and never saved): two independent arms of N=40, baseline SR 0.05, Fisher exact test, two-sided alpha 0.05, 2000 simulations, seed 0.

| true SR change | probability of detecting it (p<0.05) |
|---|---|
| 0.05 -> 0.10 | 0.05 |
| 0.05 -> 0.15 | 0.18 |
| 0.05 -> 0.25 | 0.65 |

## Claim 9. Heading information helps, but zero-shot reasoners mostly ignore it

**Supported as an oracle diagnostic.** Giving qwen3-vl-plus an oracle route direction plus a rule to follow it raises OSR from 4/44 to 11/44 (McNemar p=0.039) and closes more distance (+0.19 [+0.05, +0.36]), with SR 0/44 -> 3/44 (p=0.25); but it follows turn cues only ~13% of the time, so the gain is capped by cue compliance, not cue accuracy (~88% agreement with the expert; the base 4B followed it 0-7% in smoke tests).

ORACLE DIAGNOSTIC (upper bound, not deployable): each step the prompt gets 'Route direction (from the map): ahead|left|right|behind' (next shortest-path waypoint >= 0.5 m along the path vs the heading, ahead within 30 deg, behind beyond 150 deg) plus a rule to act on it (run tag _rc2). qwen3-vl-plus, 44 paired multiscene episodes, otherwise identical settings (ground truth, region line, progress memory, 150 steps, rotation-break 13). The base 4B was smoke-tested only (2 episodes; its 44-episode run failed with HTTP 502 on every call and is quarantined in outputs/_invalid/).

| metric | with cue + rule | without | paired test |
|---|---|---|---|
| SR | 3/44 | 0/44 | McNemar exact: cue-only 3, no-cue-only 0, p=0.25 |
| OSR | 11/44 | 4/44 | McNemar exact: cue-only 8, no-cue-only 1, p=0.0391 |
| final distance (m) | 7.627 | 9.281 | diff -1.654 [-3.077, -0.473], Wilcoxon p=0.0642 |
| fraction of distance closed | 0.100 | -0.090 | diff +0.190 [+0.054, +0.356], Wilcoxon p=0.0619 |

Cue correctness: matches the expert's next action on 87.5% of steps (left/right/behind 97-99%; 'ahead' 13%, because the expert corrects any error over 7.5 deg). Cue following (qwen3-vl-plus, with rule): 22% of 5051 steps; on turn cues (left/right/behind) it follows 13% and moves forward 85%. 8/44 episodes follow the cue on >= 50% of steps, and they hold 3 of the 3 successes (correlational). Forward moves blocked (< 5 cm): 69%.

Smoke tests (episodes 1289, 179), cue-following rate:

| run | steps following the cue |
|---|---|
| base 4B, cue only (_rc) | 0/300 (0%) |
| base 4B, cue + rule (_rc2) | 18/257 (7%) |
| qwen3-vl-plus, cue + rule (_rc2) | 3/156 (2%) |

## Flags

Values that differ from earlier reported numbers:

- C8 power_SR_0.05_to_0.15 (any): now 0.1825 -- DIFFERS from earlier 0.190

Other flags (scope, provenance, claims the numbers only partly support):

- C1 includes the legacy run v6_qwen3vlplus_seed100 (val_unseen), which has incomplete step logs (its LSR CI [0.00, 0.27] reflects that) and is excluded from C7; treat its row with caution.
- C2 per-category and per-run perception rates exist only for val_seen/val_unseen (3 runs, pooled categories); no multiscene perception-error numbers exist, and CIs are n/a (aggregated counts, clustering ignored).
- C6 think-twice: 45.0% of the 40 sampled cases are view-dependent. Earlier notes said '~60% of hallucinations are viewpoint-catchable' -- that is 18/30 after excluding the 10 cases that were real objects just outside the view. Same data, different denominator; state which one is used.
- C6 decision-doubt: one run per mode and an older baseline run; two mode A runs differed (NE 7.73 vs 7.98, 22.0% vs 20.7% revised; only the second is kept), so the OSR drop is suggestive. Mode B fired on 52% of steps, 98% via the instruction-inconsistency signal.
- C5 is only partly supported by the numbers (see the Claim 5 sentence).
- C4 Jev comparison: 30 steps (kappa CIs roughly +/-0.2, n/a here), and Jev got only the label definitions, while the existing judge also had general guidance ('do not rationalize'); Jev almost never answers UNDERDETERMINED (1/30).
- C9 is an ORACLE diagnostic (map information a deployed agent would not have), one model (qwen3-vl-plus) at N=44; the base 4B has smoke tests only (2 episodes). The cue-following/success link is correlational.
- C8 power: 0.18 vs 0.19 earlier for 0.05 -> 0.15 is Monte Carlo noise (SE ~0.009 at 2000 simulations); the earlier simulation was never saved, so this recomputation is now the reference.
