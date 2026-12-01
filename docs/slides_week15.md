# Week 15 slides (for the meeting with Dr. Saydjari)

Draft, Nov 29; slides 11–12 updated Nov 30 (early stopping, cell size). Paste into the running deck (dark theme). One slide per `##`. Figures are in `figures/`. Order follows the
cards (card 1, then card 2) as listed by the user. Numbers come from STATUS.md (Week 15) and the choices log.

**For the divider slide (the user adds it). Tasks:**
- No wavelength input, and a months-held-out test
- Parameter counts
- Card input test on Kelsall
- Difference-image medians across the whole sky
- The 4 orange lines
- A network trained on the change only
- Point size

---

## 1. Task 1: Do we need wavelength?
- **Type:** table slide
- **Title:** Do we need wavelength?
- **Figure:** none
- **Caption:** Dropping λ makes us 1.5× worse and puts us behind SPHEREx's zodi, but holding out whole months doesn't hurt, so the network isn't memorizing time.
- **Table:**

| metric (measured sky, \|b\| > 15°, median \|Δ\|) | with λ | no λ | Change |
|---|---|---|---|
| random held-out patches | 1.20% | 1.77% | 1.5× worse |
| whole months held out | 1.01% | 1.59% | 1.6× worse |
| SPHEREx zodi + b (baseline) | 1.47% | 1.47% | — |

- **Notes:** Cross-validated on the measured sky (arrays 673/674). No λ with MSE loss: 1.90%. Months held out come out slightly *better* than random patches, so there's no sign of memorizing time.

## 2. Task 2: How many parameters?
- **Type:** table slide
- **Title:** How many parameters do we have?
- **Figure:** none
- **Caption:** The MLP has 64n + 6849 parameters for n inputs, so all our models sit between about 7,100 and 7,750.
- **Table** (each Dense layer = weights + biases; check by hand):

| layer | weights | biases | parameters |
|---|---|---|---|
| n → 64 | 64n | 64 | 64n + 64 |
| 64 → 64 | 4,096 | 64 | 4,160 |
| 64 → 32 | 2,048 | 32 | 2,080 |
| 32 → 16 | 512 | 16 | 528 |
| 16 → 1 | 16 | 1 | 17 |
| **total** | | | **64n + 6,849** |

- **Second table (examples):**

| model | n | extra | total |
|---|---|---|---|
| card inputs (arm A) | 4 | — | 7,105 |
| arm B (+ Earth velocity) | 7 | — | 7,297 |
| full registry (arm F, full sky) | 14 | — | 7,745 |
| best simulated model | 12 | band layer 15 | 7,632 |
| real-data best, with λ | 13 | band layer 15 | 7,696 |

- **Notes:** 7,696 = 64·13 + 6,849 + 15; the 15 are the band layer's parameters. The band layer needs x̂, ŷ, so the change-only runs use the plain MLP.

## 3. Task 4: Difference-image medians over time
- **Type:** figure slide
- **Title:** How far is ZODI off, exposure by exposure?
- **Figure:** `figures/11212026_fullsky_diffmed_time.png` (panel labels kept; no notitle copy)
- **Caption:** Each dot is one exposure's median of the zodi-cleaned difference image (stars and flags masked, 3σ clip); ZODI is off by only ~0.002 MJy/sr typically, with a dip to −0.003 around MJD 61050–61100.
- **Notes:** Whole sky: 243,868 exposures, 97.6 billion pixels. Empirical / ZODI = 0.982–1.034 (1–99%); the spread of median(d) is 0.0020 MJy/sr, about 0.4% of zodi.

## 4. Task 4: Where does it change?
- **Type:** figure slide
- **Title:** Where does ZODI miss the change?
- **Figure:** `figures/11212026_fullsky_diffmed_maps.png` (panel labels kept; no notitle copy)
- **Caption:** Mollweide maps of the spread over time of the difference-image median per partition: it's largest along the ecliptic, where ZODI misses part of zodi's change in time, and in the Galactic plane, where it's stars.
- **Notes:** 63,893 of 64,854 partitions usable; the rest are in the masked Galactic plane. Median empirical/ZODI over time is within ~1% everywhere.

## 5. Task 5: The 4 orange lines
- **Type:** figure slide
- **Title:** What are the 4 orange lines?
- **Figure:** `figures/11042026_talltable_nep.png` (in-image title; no notitle copy)
- **Caption:** At the north ecliptic pole each orange line is the SPHEREx zodi model at one of the 4 wavelengths the pole is seen at, so the 4 lines are 4 wavelengths, not 4 different models.
- **Notes:** ZODI scales with λ as about λ^6.1 (brighter at longer wavelength): the 4 lines differ by ~13% top to bottom (0.556 vs 0.490 MJy/sr at the peak), as expected for the NEP's 4.90–5.00 μm span; across the full 4.9–5.1 μm the rise is ~28%.

## 6. Task 6: The setup
- **Type:** big-title slide
- **Title (4 lines):** Can we predict / the sky's change / without borrowing / an absolute ruler?
- **Figure (right):** `figures/11172026_nep_diffimg_montage.png` (difference images at the NEP: what "the change" looks like)
- **Caption:** We train only on how each 6.9′ cell changes between visits (stars and flags masked, no λ input, no absolute zodi level), hold out whole 30-day blocks, and score ZODI the same way.
- **Notes:** 1.48M rows from every 32nd partition (92,654 cells), 5 folds × 2 seeds, 300 epochs. Each pixel is scaled to 5 μm with (5/λ)^6.1, a slope measured from the masked data (ZODI implies 6.11).

## 7. Task 6: The fair comparison
- **Type:** figure + table
- **Title:** How do we compare to ZODI?
- **Figure:** `figures/11292026_task6_folds_notitle.png`
- **Caption:** Each point is one held-out fold: arm B beats ZODI/1.165 (≈ Kelsall) in every fold, but only by ~7%; most of the 32% we first reported came from ZODI's ×1.165 scale.
- **Table** (robust rms of the change on 1.36M held-out visits, MJy/sr):

| comparison | ZODI version | arm B | Change |
|---|---|---|---|
| vs ZODI/1.165 (≈ Kelsall) | 0.0103 | 0.0096 | −7% (B closer on 53% of visits) |
| vs ZODI × fitted scale (0.91) | 0.0104 | 0.0096 | −8% (53%) |
| vs ZODI as published | 0.0140 | 0.0096 | −32% (61%) |
| arm A (card inputs) vs ZODI/1.165 | 0.0103 | 0.0220 | 2.1× worse |

- **Notes:** Weeks 13–14 found the measured change matches Kelsall at ×~1.0 (NEP amplitude 0.148 measured vs 0.144), so ZODI as published overstates every change by ~16%. The fitted scale is 0.91 in every fold. Per fold, B is closer than fitted ZODI on 49.5–55% of visits; fold 3 is a tie.

## 8. Task 6: Why the card's model loses
- **Type:** big-title slide
- **Title (3 lines):** Dot products alone / can't tell leading / from trailing
- **Figure:** none (the round 49 Kelsall map is on slide 13)
- **Caption:** The card's inputs (n·S, n·z, S·z, S·S) don't change under a mirror flip through the plane of Ŝ and ẑ, so arm A can't tell ahead of Earth from behind and loses to every ZODI, while arm B wins only by adding Earth's velocity direction, which the card excluded.
- **Notes:** n·v̂_E puts the handedness back: ahead of Earth vs behind Earth. Arm A also overfits; its test error is lowest at epoch 50.

## 9. Task 6: Where on the sky?
- **Type:** figure slide
- **Title:** Where do we beat ZODI?
- **Figure:** `figures/11292026_task6_maps.png` (panel titles name each map; use this one, not the notitle copy)
- **Caption:** Mollweide maps in ecliptic coordinates: against ZODI as published we win in 83% of 6° patches, but against ZODI/1.165 only in 61%, and we lose near the ecliptic at some longitudes.
- **Notes:** The patches where we lose are near the ecliptic (λ ≈ 150–200° and 330–360°) and 40–72° from the Galactic plane, so they aren't stars. Grey = fewer than 50 test visits.

## 10. Task 6: Is the missing λ hurting us?
- **Type:** figure slide
- **Title:** Is leaving out λ hurting us?
- **Figure:** `figures/11292026_task6_lambda_notitle.png`
- **Caption:** Left: residual vs wavelength. Every model rises by +0.02 MJy/sr past 5.0 μm, so that comes from the data, not our scaling; right: residual vs time, where ZODI drifts and we stay flat.
- **Notes:** The tall table has pixels out to 5.025 μm, past the nominal D6 edge of 5.01 μm: 17.6% of visits have median λ above 5.00 μm and 6% above 5.01. ZODI/1.165 drifts from +0.005 to −0.004 MJy/sr over the mission; arm B stays mostly within ±0.002 and never beyond ±0.006 (−0.006 near MJD 60805, −0.004 near 61040, +0.004 at the end).

## 11. Task 6: The full-sky full model
- **Type:** figure + table
- **Title:** What does the whole sky give us?
- **Figure:** `figures/11302026_fullsky_Fv_maps.png` (Mollweide, ecliptic; panel titles name each map, so use this one, not the notitle copy)
- **Caption:** Error maps for our model and both ZODIs (left) and where we win (right): with all 14 inputs, the whole sky and early stopping, we beat ZODI/1.165 by 20% and win in 86% of 6° sky bins.
- **Table** (robust rms of the change on 43.6M held-out visits, MJy/sr; mean of 10 runs):

| comparison | ZODI version | full model (arm F) | Change |
|---|---|---|---|
| vs ZODI/1.165 (≈ Kelsall) | 0.0102 | 0.0081 | −20% (F closer on 59% of visits) |
| vs ZODI as published | 0.0137 | 0.0081 | −41% (F closer on 66% of visits) |

Arm A (card only): see slide 13, round 49 on simulated Kelsall.

- **Notes:** Array 3057, maps from job 3604. The 14 inputs have no δ̂ (the tall table has no SPHEREx orbit) and no λ. Each run keeps the epoch with the lowest error on validation days (days 14–16 of every training block, never tested) and stops after 10 epochs with no gain; the 10-epoch schedule was picked over 30 epochs on validation error alone, so the test blocks played no part in any choice. Best epochs were 3–10; the earlier 100-epoch runs without validation overtrained (−9%). F wins all 10 runs (F/(ZODI/1.165) 0.76–0.86, fold 3 weakest). F loses to ZODI/1.165 in 245 of 1,773 sky bins, only 7% of them within 12° of the ecliptic.

## 12. Task 6: Does a bigger cell help?
- **Type:** figure + table
- **Title:** Does a bigger cell help?
- **Figure:** `figures/11302026_cellsize_noise_notitle.png`
- **Caption:** Residual variance against 1/(pixels per cell) for our model (blue) and ZODI/1.165 (orange) at 6.9′ and 13.7′ cells: quadrupling the cell area leaves our 20% margin unchanged, because pixel noise is under 10% of the error.
- **Table** (mean of 10 runs each, same split, early stopping and 10-epoch schedule; robust rms, MJy/sr):

| cell size | arm F | ZODI/1.165 | F / (ZODI/1.165) | pixel-noise share of F's variance | floor √b, F |
|---|---|---|---|---|---|
| 6.9′ (level 9) | 0.00814 | 0.01020 | 0.798 | 9% | 0.0073 |
| 13.7′ (level 8) | 0.00799 | 0.01007 | 0.794 | 4% | 0.0075 |

- **Notes:** The 13.7′ table was re-extracted from the pixels (one median per level-8 cell, not a median of level-9 medians): 15.1M rows, 751,735 cells, median 6,103 pixels per cell vs 2,316 (2.6×, not 4×, because of masking). Jobs 3083 (extraction), 3252 (table), 3253 (runs), 3605 (figure). The lines are fits of var = a/n + b, weighted least squares in variance with each bin weighted by its number of visits; about 40% of visits fall in the two bins with the most pixels, so those bins set b. That is why the middle points (1/n ≈ 10⁻³–10⁻²) sit 10–30% above the lines, most for ZODI/1.165 at 13.7′: the variance keeps falling with more pixels faster than a/n allows, because cells with many kept pixels lie in quieter parts of the sky. So pixels per cell also tracks sky position, and the noise share is approximate; the main result, the unchanged ratio, does not depend on the fit. Fold 3, the weakest at 6.9′ (0.85), is not the weakest at 13.7′ (0.80). We keep 6.9′ cells for the 4× finer resolution.

## 13. Task 3: The card's inputs on Kelsall
- **Type:** figure slide
- **Title:** What can the card's inputs do on Kelsall?
- **Figure:** `figures/11212026_r49_earth2d_moll.png` (in-image title; no notitle copy)
- **Caption:** On simulated Kelsall with withheld months, the card-only model is off by 1.23% vs 0.0135% with all inputs (91× worse), so about 1% of the zodi sky depends on direction (ahead of vs behind Earth).
- **Notes:** Round 49. The no-angle model: behind Earth −1.0%, ahead +0.8%, and it varies a lot between shifts. The "literal" reading (pointing vector + S·z) was a misreading of the card: 7.8%.

## 14. Task 7: Point size
- **Type:** figure slide (reuse slide 5's figure) or text only
- **Title:** How big is each point?
- **Caption:** Each tall-table point is one HEALPix level-9 cell, 6.9′ across; the NEP time plot takes medians over a 0.9° level-6 patch.

## 15. Open questions
- **Type:** big-title slide (no figure)
- **Title:** What should we do next?
- **Caption / lines:**
  - Is beating ZODI/1.165 by 20% on the full sky acceptable when it needs V_Earth, which the card excluded?
  - Should we get SPHEREx's orbit from a public ephemeris so we can add δ̂ (Earthshine)?
  - May λ come back as an input?
- **Notes:** Without δ̂ the full model can't see Earthshine directly. With λ, task 1's model was 1.5× better.

## Backup A. Task 6: Every fold
- **Type:** table slide (backup)
- **Title:** Every fold, both seeds
- **Caption:** Each row is arm F (full model, whole sky) scored on that fold's held-out 30-day blocks: it beats ZODI/1.165 in all 10 runs, by 14–24%, with fold 3 the weakest.
- **Table** (robust rms of the change on held-out visits, MJy/sr):

| fold | seed | arm F | ZODI/1.165 | ZODI | F/(ZODI/1.165) | F closer than ZODI/1.165 |
|---|---|---|---|---|---|---|
| 0 | 42 | 0.00828 | 0.01042 | 0.01439 | 0.795 | 59.1% |
| 0 | 43 | 0.00823 | 0.01042 | 0.01439 | 0.790 | 59.4% |
| 1 | 42 | 0.00796 | 0.01001 | 0.01333 | 0.796 | 58.7% |
| 1 | 43 | 0.00805 | 0.01001 | 0.01333 | 0.805 | 58.3% |
| 2 | 42 | 0.00783 | 0.01009 | 0.01380 | 0.776 | 59.6% |
| 2 | 43 | 0.00795 | 0.01009 | 0.01380 | 0.787 | 59.1% |
| 3 | 42 | 0.00884 | 0.01029 | 0.01341 | 0.859 | 55.4% |
| 3 | 43 | 0.00862 | 0.01029 | 0.01341 | 0.837 | 56.3% |
| 4 | 42 | 0.00776 | 0.01016 | 0.01364 | 0.763 | 60.7% |
| 4 | 43 | 0.00787 | 0.01016 | 0.01364 | 0.775 | 60.0% |
| **mean** | | **0.00814** | **0.01020** | **0.01372** | **0.798** | **58.6%** |

- **Notes:** ZODI's numbers are the same for both seeds of a fold (same held-out visits). F is closer than ZODI as published on 62.0–67.7% of visits (mean 66.1%). Runs: array 3057.

## Backup B. Task 6: Arm F vs ZODI's change
- **Type:** figure slide (backup)
- **Title:** How close is our change to ZODI's?
- **Figure:** `figures/12012026_F_vs_zodi_notitle.png`
- **Caption:** Left: measured change (dots), arm F (blue) and ZODI (orange) at three cells on held-out visits; right: arm F's change vs ZODI/1.165's on all 43.6M held-out visits, which track each other closely (r = 0.96) and differ by 0.0078 MJy/sr rms against a 0.035 MJy/sr spread in the change.
- **Notes:** Each curve is the model's prediction plus its per-cell offset fitted on training visits, exactly as scored. Every visit is predicted by the run whose training left out its 30-day block (seed 42, 5 folds). Cells are the ones with the most held-out visits in each zone: NEP (903 visits; F 0.0045 vs ZODI/1.165 0.0059 MJy/sr rms against the measured change), ecliptic (34 visits; 0.019 vs 0.018, a near tie), mid-latitude (31 visits; 0.011 vs 0.014).

## Backup C. Task 6: Where arm F and ZODI disagree
- **Type:** figure slide (backup; next to the per-fold table)
- **Title:** Where do we disagree with ZODI?
- **Figure:** `figures/12012026_F_vs_zodi_map.png` (panel titles name each map, so use this one, not the notitle copy)
- **Caption:** Robust rms of the difference between arm F's change and ZODI's per 6° bin (left, middle) and where F is closer to the data (right): the two disagree most near the ecliptic and where the Galactic plane crosses it, and there F is usually the one closer to the data.
- **Notes:** Held-out visits, seed 42, 5 folds; bins with ≥ 50 visits (1,773). Robust rms about zero (1.4826 × median |difference|), so a bias counts as disagreement. vs ZODI/1.165: median 0.0097, 95th percentile 0.028 MJy/sr (plain rms: 0.014 and 0.052, pulled up by a few large visits); vs ZODI as published: 0.017 and 0.055. The top 5% (89 bins) lie within 12° of the ecliptic in 62% of cases (13% of all bins) and within 15° of the Galactic plane in 45% (23% of all bins); most are at ecliptic longitude 75–140°, plus 273–297° (both Galactic-plane crossings). F is closer to the data than ZODI/1.165 on a median 70% of visits in those bins, against 58% over all bins; only 2 hot bins favour ZODI (λ 93–99°, β +15° to +51°).

## Backup D. Task 6: Visit by visit
- **Type:** table slide (backup; next to Backup B)
- **Title:** Visit by visit: arm F vs ZODI
- **Caption:** The change on single held-out visits at the three cells of Backup B: arm F and ZODI both follow the measured change through the year, at the NEP and on the ecliptic and at mid-latitude.
- **Table** (change in MJy/sr, scaled to 5 μm; each model includes its per-cell offset fitted on training visits; λ = median wavelength of the cell's pixels in that visit):

| location | MJD | λ (μm) | measured change | SPHEREx ZODI | ≈ Kelsall (ZODI/1.165) | arm F |
|---|---|---|---|---|---|---|
| NEP | 60791.65 | 4.905 | 0.0251 | 0.0292 | 0.0237 | 0.0119 |
| NEP | 60862.57 | 4.999 | −0.0463 | −0.0475 | −0.0417 | −0.0391 |
| NEP | 60936.89 | 4.908 | −0.0306 | −0.0414 | −0.0359 | −0.0339 |
| NEP | 61005.76 | 4.901 | 0.0404 | 0.0371 | 0.0309 | 0.0417 |
| NEP | 61075.35 | 5.023 | 0.1075 | 0.0927 | 0.0791 | 0.0874 |
| NEP | 61146.76 | 5.006 | 0.0251 | 0.0337 | 0.0281 | 0.0328 |
| NEP | 61218.11 | 5.007 | −0.0338 | −0.0413 | −0.0359 | −0.0370 |
| NEP | 61289.46 | 4.997 | −0.0458 | −0.0484 | −0.0424 | −0.0460 |
| ecliptic | 60888.13 | 4.970 | −0.0949 | −0.1083 | −0.0885 | −0.0793 |
| ecliptic | 60900.29 | 4.906 | −0.0079 | 0.0035 | 0.0075 | 0.0195 |
| ecliptic | 60921.21 | 4.970 | 0.4266 | 0.4072 | 0.3480 | 0.4088 |
| mid-latitude | 60810.41 | 5.001 | −0.0550 | −0.0702 | −0.0468 | −0.0530 |
| mid-latitude | 60830.66 | 4.929 | 0.0044 | 0.0163 | 0.0182 | 0.0159 |
| mid-latitude | 61029.17 | 5.009 | 0.1706 | 0.1756 | 0.1586 | 0.2053 |

- **Notes:** Job 3675 (sweeps/report_fz_table.jl). NEP rows are 8 visits evenly spaced over the mission (lows, rises, the peak near MJD 61075); ecliptic and mid-latitude rows are the middle visit of each burst (each spot is seen in short bursts about twice a year). Single visits scatter; over all held-out visits of each cell the robust rms against the measured change is: NEP (903 visits) F 0.0045, ZODI/1.165 0.0059, ZODI 0.0072; ecliptic (34) 0.019, 0.018, 0.017; mid-latitude (31) 0.011, 0.014, 0.016 MJy/sr. The tall table has no Kelsall evaluation, so ZODI/1.165 stands in for it. These are changes (each pixel's mission median removed), not absolute sky: for scale, the cell's median absolute brightness at 5 μm is 0.484 MJy/sr measured vs 0.456 for ZODI at the NEP (the difference includes the static sky).

## Backup E. Task 6: Is the margin a drift?
- **Type:** table slide (backup)
- **Title:** Is our margin just a slow drift?
- **Caption:** Removing a sky-wide offset per day, taking away the calendar-like inputs, or leaving a 5-day gap around each held-out month leaves arm F 16–21% better than ZODI/1.165, so the margin is not a slow drift the network learned by date.
- **Table** (held-out visits, seed 42, 5 folds; robust rms of the change, MJy/sr):

| check | arm F | ZODI/1.165 | F/(ZODI/1.165) | margin |
|---|---|---|---|---|
| as reported (14 inputs) | 0.0081 | 0.0102 | 0.798 | 20% |
| one sky-wide offset per day removed from both | 0.0081 | 0.0096 | 0.841 | 16% |
| no S·x, S·y (12 inputs) | 0.0081 | 0.0102 | 0.796 | 20% |
| also no Jupiter terms (10 inputs) | 0.0081 | 0.0102 | 0.794 | 21% |
| no training days within 5 days of a held-out month | 0.0082 | 0.0102 | 0.807 | 19% |

- **Notes:** Jobs 3645 (offset rescore, no retraining), 3647 (12 and 10 inputs), 3648 (gap; 7–10% of training rows left out). The mission spans 500 days (MJD 60790–61290), so S·x, S·y act as an annual calendar and Jupiter (~40° in 500 days) as a slow clock; removing them changes nothing. The per-day offset costs 4 points because ZODI/1.165's sky-wide level drifts by ~0.009 MJy/sr over the mission (+0.005 to −0.004) while F's stays within ±0.0015; whether that drift is ZODI's error or calibration we can't tell from this. Every row is λ 4.90–5.02 μm (one detector band), so a per-detector offset is the same as per day.
