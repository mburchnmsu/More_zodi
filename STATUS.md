# More_zodi status
Updated: 2026-11-29, DESKTOP-BBASC81

## Headline
Round 34 is complete. Training the parallax dust-band model for **2000 epochs instead of 500** gives the best 500-day
model so far. On the full 6-shift sky map: median 0.0157% → **0.0130%**, p95 0.049% → **0.035%**, within 2° of the
ecliptic 0.0285% → **0.0162%**. 5 of 6 splits improve by 29–41%; shift 30 is worse (+11%, mild overfitting in 2 of 5
seeds). Rounds 35–36: a cos×exp learning-rate schedule beats one-cycle at 500 epochs on all 6 shifts (mean −12%,
ecliptic 0.0285% → 0.0247%). **Round 37: cos×exp at 1000 epochs beats one-cycle at 2000** on shifts 0 and 30
(ensemble MSE 1.38 / 1.57 vs 1.47 / 2.80; shift 30 no longer overfits). **Round 38: on all 6 shifts it ties one-cycle
2000** (mean 1.52 vs 1.74; sky median 0.0130% both; ecliptic 0.0181% vs 0.0162%). **Round 39 (first cluster round):
cos×exp 2000 gives the best sky map** (median 0.0129%, ecliptic 0.0163%) but overfits again on shifts 30/40. Rounds 40–41: AdamW λ = 1e-4 is a marginal
gain (ecliptic 0.0161%); round 42's best-epoch selection failed (its validation window leaves a 90-day orbital hole). First real SPHEREx data: the north ecliptic pole at 5 μm (notebook 10292026). **Poster: final (presented 2026-10-23).**

## Week 15 (from 2026-11-20)
Mentor's Week 15 cards, relayed by the hub; plan approved by the user Nov 20. The full tall table is on Colibrí (read only:
/fs1/project/18-interstellar/data/talltable, 64,854 partitions, ~146 TB, all qr3; footer check job 664: all 64,854 partitions OK, 6.32 trillion rows).
- **Task 1, no wavelength input (done Nov 21):** measured sky, |b| > 15°, cross-validated median |Δ|: with λ 1.20%,
  no λ 1.77% (MSE no λ 1.90%); months held out: with λ 1.01%, no λ 1.59%; baseline SPHEREx zodi + b 1.47%. Holding out
  whole months does not hurt, so no sign of memorizing time; λ carries real signal (without it the network loses to
  the SPHEREx zodi baseline). Arrays 673/674; sweeps/report_real.jl.
- **Task 2, parameter counts (done):** MLP 64-64-32-16 = 64n + 6849 for n inputs (each Dense = weights + biases).
  Best simulated model 7632 (band layer 15 + MLP 7617, n = 12); real-data best with λ 7696; round 48 bandmlp 7629 /
  7181 / 7053; poster MLP 7425.
- **Task 3, card input test (round 49, done Nov 21):** plain MLP with n·z, n·S, S·z, |S|² (the
  rotation-invariant reading: no ecliptic longitude) vs the literal reading (pointing vector + S·z) vs all inputs.
  Median error on withheld months: all inputs 0.0135%; no angle 1.23% (p95 7.4%; behind Earth −1.0%, ahead +0.8%);
  literal 7.8% (p95 38%; behind +8.9%, ahead −10.5%). So ~1% of the zodi sky depends on direction (Earth's longitude:
  trailing cloud, cloud tilt/offset); without the Sun direction the literal model can't place the Sun and fails.
  The no-angle runs vary a lot between shifts (test MSE 2×10⁻⁴ to 3×10⁻³). Figure 11212026_r49_earth2d_moll.png.
  The card means the onboarding base registry {n̂, S⃗, ẑ} (ẑ = ecliptic pole), so the no-angle arm is the answer;
  the literal arm was a misreading (choices log, Nov 22).
- **Task 4, difference-image medians (full sky done Nov 21, array 713 after 695 ran out of memory; summary job 765):** per exposure, median of the zodi-cleaned
  difference image (unflagged pixels, s = flux − zodi minus its per-cell time median, 3σ MAD clip); empirical zodi =
  ZODI + that median (realdata/tt_diffmed.py; timing 672: ~1.3 s per partition, checked against a full read, 694).
  Local NEP check (realdata/diffimg_timeseries.jl): qr3 frames scatter 0.0008 MJy/sr; qr2 frames split into
  wavelength bands (old calibration). Figure 11202026_nep_diffmed_time.png.
  Full sky: 63,893 of 64,854 partitions have usable pixels (the rest are in the masked Galactic plane), 243,868
  exposures, 97.6 billion pixels kept. Empirical / ZODI per exposure 0.982–1.034 (1–99%); median(d) spread
  0.0020 MJy/sr (~0.4% of zodi). Daily median drifts by up to −0.003 MJy/sr around MJD 61050–61100. The time
  spread per partition is largest along the ecliptic (ZODI misses some of zodi's change in time there) and the
  Galactic plane (stars). Figures 11212026_fullsky_diffmed_time.png, _maps.png (realdata/diffmed_fullsky.jl).
- **Task 5:** the 4 orange lines in 11042026_talltable_nep.png = the 4 wavelengths the NEP is seen at (ZODI scales with λ).
- **Task 6 (redefined Nov 22, approved, no λ input):** a geometric network trained on the CHANGE only (no borrowed
  absolute level), onboarding registry inputs: A = {n̂, S⃗, ẑ} dots, B = A + v̂_E; plan docs/plan_task6.md. Pixels scaled
  to 5 μm with (5/λ)^6.1 (slope measured from the masked flux). Local test on the 192 patches, fold 0, 300 epochs
  (test robust rms of the change, MJy/sr): no change 0.0627, SPHEREx ZODI 0.0094, arm A 0.0188, arm B 0.0074
  (closer than ZODI on 61% of test rows). Nov 23: running on Colibrí. Timing test job 1152 (6 s and 1 GB for 3
  partitions), sky-wide extraction job 1153 (10 tasks, 3.5–6.4 h), prep job 1163 (afterok). The 20 training runs are submitted
  after extraction (30-job submit limit).
  **Result (job 1274, 20/20 done):** arm B beats ZODI in all 10 runs, robust rms 0.0090–0.0100 vs 0.0134–0.0146
  (B/ZODI 0.68, range 0.65–0.75), closer on 61.5% of held-out visits (58.5–63.3); pooled 1.36M visits: B 0.0096,
  ZODI 0.0140, arm A 0.0220. Arm A loses in all 10 (1.6× ZODI; overfits after epoch 50). B better in 83% of 6° sky bins;
  ties at the ecliptic poles, worse in a few low-latitude patches. ZODI drifts ±0.007 over time, B stays flat; both drift
  up to +0.02 above 5.0 μm (shared, so not the α scaling). Figures: figures/11232026_task6_{folds,maps,lambda}.png.
  **Correction Nov 29 (sweeps/rescore_zodi_scale.jl):** most of that margin is ZODI's ×1.165 scale. Against ZODI/1.165
  (≈ Kelsall, which matches the measured change) arm B wins by only ~7%: 0.0096 vs 0.0103 (fitted scale 0.91: 0.0104),
  closer on 53% of visits (49.5–55% per fold). Arm A loses to every version. Arm B uses v̂_E, which card 2 excluded.
  Whole-sky table built (prep job 3011: 47.6M rows, 2.97M cells, data/tt_change_all.*).
  **Full sky, full model (Nov 29, the user's go; job 3018, report jobs 3044/3045):** arm F = 14 inputs (B + x̂, ŷ, Ĵ,
  M̂; no δ̂, no λ), 100 epochs, 5 folds × 2 seeds. Mean of 10 runs: F 0.0093 vs ZODI/1.165 0.0102 (−9%) and ZODI as
  published 0.0137 (−32%); closer than ZODI/1.165 on 54% of 43.6M held-out visits. Fold 3 seed 42 is a tie. F wins
  along the ecliptic and loses at mid latitudes and along the edges of the Galactic plane (better than ZODI/1.165 in 69%
  of 6° bins). Held-out error was lowest at epoch 25 in every run (0.0086) and rose after that, so 100 epochs overtrains;
  reported at epoch 100. Arm A on the full sky not run (the user's choice): see round 49. Figures:
  figures/11292026_fullsky_F_{maps,folds,lambda,epochs}.png; script sweeps/report_fullsky.jl.
  **Step 1, early stopping (Nov 29, the user's go; array 3057):** validation = days 14–16 of every training block (10% of
  training rows), best validation epoch kept and scored once on the unchanged test blocks; 10- and 30-epoch schedules,
  10-epoch chosen by mean validation error (0.007732 vs 0.007736, a tie). Arm F 0.0081 vs ZODI/1.165 0.0102 (−20%,
  closer on 59% of visits) and ZODI 0.0137 (−41%, 66%); wins all 10 runs (ratio 0.76–0.86, fold 3 weakest); best epochs
  3–10. So the 100-epoch runs (−9%) overtrained. Script sweeps/report_val.jl.
  **Step 2, cell size 6.9′ vs 13.7′ (done Nov 30):** level-8 extraction array 3083 (57,702 files), table job 3252
  (15.1M rows, 751,735 cells), 10 runs array 3253 (10-epoch schedule, same validation and stopping), report job 3270
  (sweeps/report_cellsize.jl, figures/11302026_cellsize_noise.png). Cell size makes almost no difference:
  F/(ZODI/1.165) 0.798 at 6.9′ vs 0.794 at 13.7′ (F 0.00814 → 0.00799, −2%). Pixel noise is only 4–9% of the residual
  variance at the median cell (fit var = a/n_kept + b); the floor √b is the same at both sizes (F 0.0073 vs 0.0075,
  ZODI/1.165 0.0095 vs 0.0096), so the remaining error is model/sky structure, not pixel noise. Fold 3 is no longer the
  weakest at 13.7′. Median n_kept 2,316 → 6,103 (2.6×, masking). Caveat: n_kept also tracks sky position, so the a/b
  split is approximate. Level 9 stays the default unless the user says otherwise. Slides: slides_week15.md 11 (early
  stopping, maps job 3604, figures/11302026_fullsky_Fv_*) and 12 (cell size, figure job 3605).
  **Robustness checks (Dec 1, the user's go): is the margin slow non-zodi drift?** Mission is 500.2 days
  (MJD 60789.76–61290.00); every row is λ 4.90–5.02 μm (one band of D6).
  Check 1 (job 3645, sweeps/report_offset.jl, seed-42 test residuals, no retraining): removing one sky-wide offset per
  day from each model's residual gives F 0.00805 vs ZODI/1.165 0.00957 (ratio 0.841, −16%; was −20%). Per day × detector
  is identical (one band). Per exposure (flagged: also removes real zodi change) 0.912. ZODI/1.165's per-block median
  drifts +0.005 → −0.004 while F stays within ±0.0015, so ~4 of the 20 points are a direction-independent drift.
  Checks 2a (F12, no S·x, S·y), 2b (F10, also no n·J, S·J) array 3647 and 3 (5-day gap at test-block edges, 9.2% of
  training rows dropped) array 3648, seed 42, 5 folds each (sweeps/report_robust.jl): the margin holds. F/(ZODI/1.165)
  0.798 (14 inputs, seed 42) → F12 0.796, F10 0.794, 5-day gap 0.807 (−19%; 7.3–9.5% of training rows dropped). The
  calendar inputs and the days next to the test month carry essentially none of the margin.
  **Sky maps (Dec 1, hub request; jobs 4314, 4319, sweeps/report_fz_maps.jl):** (1) signed arm F − ZODI/1.165 per
  HEALPix level-6 pixel (nside 64, 0.92°; median over held-out visits, grey < 50 visits; 95.6% of observed pixels pass):
  median |median| 0.0020, 95th pct 0.0096 MJy/sr; 56% of pixels F > ZODI/1.165; structure is stripes along scan rings.
  (2) arm F's predicted change (5 fold models' mean) on every pixel at MJD 60800/60891/60982/61073, relative to each
  pixel's median prediction over the mission; grey outside the training ranges or the observed Sun elongation 87.8–128.4°
  (~30% of the sky per date). (3) the same in a Sun-centred frame (λ − λ☉): a fixed ring, brightest (+0.3 MJy/sr) at
  ~90° from the Sun and below the median (−0.1) at ~125°; measured c has 1/99th pct −0.18/+0.35, so the range is real.
  **Mean-difference maps and units check (Dec 1, the user in the meeting; job 4352, sweeps/report_fz_mean.jl):** per-pixel
  MEAN of arm F − ZODI/1.165 (and F − ZODI) over held-out visits, at level 6 (0.9°, ≥ 50 visits) and level 9 (6.9′,
  ≥ 5 visits, 2.48M cells, median 12 visits). Level 6: median +0.0009, |mean| 95th pct 0.011 MJy/sr; level 9: median
  +0.0008, 95th pct 0.015. Overall mean F − Z/1.165 +0.0012, F − Z +0.0001 MJy/sr. Units: both sides are MJy/sr change
  at 5 μm from the same pixels; measured change on ZODI's change has slope 0.909 (0.909 before / 0.902 after MJD 61241),
  vs 1/1.165 = 0.858, so ZODI's change needs ×~0.91, not ÷1.165 (the 1.165 was set on the full level, not the change).
  **2.5 μm band (Dec 1–2, the user; 2.45–2.55 μm, detector D4; jobs 4358–4362, training rerun 4497 after OOM at 16 GB):**
  α = 1.37 (within-exposure slope, tt_alpha.py; ZODI 1.11), 24.3M rows, 2.61M cells. Arm F, seed 42, 5 folds, 10 epochs:
  pooled robust rms **F 0.00472 vs ZODI 0.00226, ZODI/1.165 0.00215, ZODI × fitted scale (0.91–0.92) ~0.0021**; no change
  0.0084. F is 2.2× worse than ZODI/1.165, closer on only 23% of visits; the opposite of 5 μm (F 0.0081 vs 0.0102). The
  training loss is flat from epoch 1 (0.30 normalised vs 0.08 at 5 μm): the change at 2.5 μm is ~6× smaller and noisier
  relative to it, and the network only removes 45% of it (ZODI 74%). (Correction: this run already used flags == 0, so
  MP_SOURCE pixels were masked; "no star mask yet" in the Dec 2 version was wrong.)
  **Stricter star mask (Dec 6, the user; TTC_STARMASK=1, jobs 5125 test, 5128–5131):** grown MP_SOURCE footprint (level-14
  cells with SOURCE in ≥ 10% of samples) plus faint-source cut (level-15 time median > 5 robust σ above its level-9 cell);
  57% of flags == 0 pixels pass, 22.0M rows (−9%), 2.35M cells. Everything else as the 2.5 μm run. Result unchanged:
  **F 0.00468 vs ZODI 0.00226, ZODI/1.165 0.00217** (was 0.00472), closer on 23.5%; training curve still flat. Stars are not
  what holds arm F back at 2.5 μm; next suspect is the fit itself (loss flat from epoch 1). Figures 12062026_*F25m*. Mean F − ZODI maps show no bias (level 6 median +0.00004, 95th pct 0.0018). Units slope at
  2.5 μm 0.917 (0.915 / 0.949 before/after MJD 61241), close to 5 μm. Figures 12012026_fullsky_F25_* and 12012026_F25_zodi_*.
- **Task 7:** tall-table points are 6.9′ HEALPix level-9 cells (the NEP time plot: medians over a 0.9° level-6 patch).

## Week 14 (from 2026-11-13)
Mentor's Week 14 cards received; tasks 1, 2, 4, 7 and 8 done (task 3 left to the user, task 6 pending data). Running
record of analysis choices: **docs/choices_log.md** (the card asks us to keep track of them). New slide rule: each figure
slide says what the plot is and the conclusion.
Task results so far (Nov 13; slide text in docs/slides_week14.md):
- **Grey bands:** they are sky SPHEREx never sees (it points ~90–115° from the Sun).
- **"Jump" near MJD 61,200:** not a release step. The tall table has none. It is 3× denser NEP visits on Apr 29–Jun 18,
  2026, many at the noisy 4.98–5.01 μm edge (realdata/nep_burst.jl).
- **SPHEREx's zodi column:** Kelsall × 1.165, with only 1–2% geometric terms (realdata/spherex_vs_kelsall.jl).
- **The leak:** the Week 13 −3.5% (−5% near the ecliptic) behind − ahead signal is mostly Kelsall's 18% scale error
  leaking through median subtraction, because "behind" is seen at elongation 109° vs 93° for "ahead". After scaling,
  −0.7 ± 0.4% remains (−2.6% in a joint fit), so a v_e term of 1–3% may remain (realdata/residual_leak.jl).
- **Task 7, the emulator on real data (Nov 14; notebook 11142026, slides 6–8):** 197,523 rows (exposure × level-9
  sub-pixel, 192 patches, 4.9–5.0 μm) from the tall table on Discovery; 31 runs on Colibrí (jobs 211, 222), 5-fold patch
  cross-validation (sweeps/train_real.jl, sweeps/report_real.jl). Held-out median |Δ|:
  - ZodiPy control: 0.026% (our simulation-trained emulator: 0.011%), so 192 patches are enough to learn Kelsall.
  - SPHEREx zodi: 1.02% (rms 2.03%) vs Kelsall × a 0.96% (1.45%): no gain; the network has no wavelength input and
    SPHEREx zodi / Kelsall moves −1.4% per 0.05 μm (a wavelength-only fit gives 0.65%).
  - Measured sky, |b| > 15°: 3.2% (13.8%) vs SPHEREx zodi + b 1.9% (4.1%): overfits stars and residual sky.
  - **Wavelength input (approved and run Nov 14, Colibrí job 232):** SPHEREx zodi reproduced to **0.20%** (rms 0.28%)
    on held-out patches, vs 0.62% for the best wavelength-only correction (Kelsall × binned f(λ)). Slide 9.
  - **Star mask (approved Nov 14; Discovery 700324, Colibrí 243):** drop MP_SOURCE pixels (the tall table's default
    query already drops artifact flags). 59% of pixels kept (73% off the plane, 13% on it). Measured sky, |b| > 15°:
    network + λ 2.3% (12.2%) vs SPHEREx zodi + b 1.7% (3.2%): masking helps all models by 10–30%, but the network still
    has a few badly wrong patches. Slide 10.
  - **Robust loss + clean rows (approved and run Nov 14, Colibrí job 254):** relative Huber loss (δ 2%) and training only
    on rows ≥ 50% clean. Measured sky, |b| > 15°, same rows: network **1.20% (rms 2.77%)** vs SPHEREx zodi + b 1.44%
    (2.63%); rows off by > 10%: 6.5% → 0.8%. The network now beats SPHEREx's model + constant on the median. Slide 11.
  - **Flag census (done Nov 14; Discovery 700408–700415, realdata/talltable_flags.py + flags_xmatch.py; notebook
    section 8, slide 12):** 682 M pixel samples: 56.5% unflagged, 40.9% SOURCE, 3.65% other flags (OUTLIER 1.5%,
    TRANSIENT 1.1%; undocumented bit 28 1.4%). 184,370 flagged objects; in a 24,891-object sample off the plane: Gaia
    stars 60%, galaxies 3.4%, quasars/AGN 2.4%, WISE-only 12.3%, unmatched 21.8%. 11.5 M single-exposure events: 89%
    pipeline-flagged (cosmic rays etc.), 2109 satellite streaks (in 11% of exposures), 5440 unflagged point
    brightenings (none a known asteroid). Bright known asteroids (V < 18) are detected (30/37 vs 12 by chance) and
    flagged TRANSIENT/OUTLIER. Open: what bit 28 is.
  - **With/without Earth, redone (round 47, Colibrí 361–365, Nov 17):** the Week 13 "without" model could rebuild the
    Earth-limb direction (n·δ̂ linear in n·S, n·E, R² 0.9996). Round 47 uses Earth-only inputs (quadratic R² 0.71 left,
    from survey geometry). Simulated sky: with − without 0.008% rms (median 0.0136% → 0.0131%), so still no difference,
    as expected (Kelsall has no Earthshine/moonlight). Fake-Earthshine control: the new "without" still learns 88% of it
    (Week 13's: 98%), the "with" 100%; fake moonlight: 0% without, 100% with. A "without" test cannot rule out Earthshine;
    the useful test is n·δ̂, n·M̂ on the real measured sky. Figures 11172026_r47_earth2d_moll.png, 11172026_r44_injection.png.
  - **Does the model need Earth? (round 48, Colibrí 366–371, Nov 17–18):** Earth's position removed from the inputs, same
    network (learnable bands, no parallax), 6 shifts × 2 seeds. Median |error| on withheld months: all inputs 0.0132%
    (p95 0.039%); no Earth position, Sun angle kept 2.51% (p95 14.1%, ~190×); pointing only 16.1% (p95 62.6%, ~1200×).
    Pointing-only can't tell leading from trailing (behind Earth +17%, ahead −24%). Yardstick for adding Mars/Moon later
    (Kelsall has neither, so those should be ~0 on simulated data). Figure 11182026_r48_earth2d_moll.png.
  - **Difference imaging, first versions (Nov 17):** 6.9′ cells per patch (realdata/tt_diffimg*.jl) and pixel-level on
    the real NEP/ecliptic cutouts (realdata/diffimg_frames.jl): stars cancel, 0.06 MJy/sr pixel noise, a satellite.
  - **qr2 vs qr3 settled (Nov 17):** the tall table's qr2-date files differ from IRSA's public qr2 files pixel by pixel
    (flux ×0.92–0.94, zodi ×1.12–1.13); qr3 identical. Trust the tall table.
  - Task 6 (sky-wide difference imaging) waits for the data (40% copied to Colibrí as of Nov 17).

## Best model
500 days, heliocentric inputs (default for ZODI_DATA="z500" since Oct 21): n·S n·z n·E n·vS n·vE n·x⊕ n·y⊕ sinλ⊕ cosλ⊕
(no n·J) + S·x S·y S·z for the parallax band layer (sweeps/band_layer.jl, arch :bandplx: 3 Kelsall-shaped bands with
trainable inclination, node, width, shape and effective distance R), then a 64-64-32-16 gelu MLP, Adam, batch 512,
one-cycle LR (peak 1e-3), **2000 epochs** (round 34, sweeps/configs_v34.jl), 5-network average, corrected 500-day targets.
Full sky map: median 0.0130%, p95 0.035%, ecliptic 0.0162%, above 60° 0.0120%.
Same at 500 epochs (rounds 31–32): 0.0157% / 0.049% / 0.0285% / 0.0134%.
Without the band layer (round 29, 500 epochs): 0.0154% / 0.050% / 0.0499% / 0.0130%.
Poster model (final; 140 days, barycentric, 750 epochs): median 0.0159%, p95 0.063%, ecliptic 0.083%.

## Latest results (Oct 23–27) — notebooks: 10242026, 10262026, 10272026
| Shift | 500 epochs | 2000 epochs | Change (ensemble test MSE) |
|---|---|---|---|
| 0 (poster split) | 2.44e-8 | **1.47e-8** | −40% |
| 10 | 2.37e-8 | **1.48e-8** | −38% |
| 20 | 2.40e-8 | **1.54e-8** | −36% |
| 30 | **2.53e-8** | 2.80e-8 | +11% |
| 40 | 2.43e-8 | **1.73e-8** | −29% |
| 50 | 2.37e-8 | **1.43e-8** | −40% |

- Shift 30: seeds 43 and 45 sit well above the rest from epoch ~1000 (4.2e-8 / 4.7e-8 vs 2.7–3.0e-8), mostly in the
  withheld windows at days 180–270. All five flatten from ~epoch 1600 while the training loss keeps falling
  (figures/10272026_r34_seed_curves.png; sweeps/diag34_shift30.jl, sweeps/diag34b.jl).
- Fitted bands at 2000 epochs (30 networks): inclinations ~1° (unchanged), band 2 width 1.62° and R 1.41 AU (unchanged).
  The nodes move from 18–23° to 26–29° with less spread; bands 1 and 3 come out narrower (3.0°, 4.6°) and closer
  (1.56, 1.72 AU).
- Figures: figures/10272026_r34_sky_6shifts.png (full map), 10272026_r34_loss.png, 10272026_r34_seed_curves.png.
- The run lost ~36 h (Sat 22:39 → Mon 10:28) to Modern Standby while the laptop was on battery; nothing was lost.

## Earlier (Oct 20–23)
Heliocentric inputs replaced n·J (the Sun moved 0.0035 AU about the barycentre over 500 days). Mentor's trailing-cloud
tests: test 1 passed; test 2 (no Earth dot products) clearly worse. Learnable bands (round 30), the parallax band layer
(rounds 31–32: ecliptic 0.050% → 0.0285%), Earth-centric null test passes (round 33). Notebooks 10202026–10232026.

## Round 35 (done 04:35 Wed Oct 28) — notebook: notebooks/10282026.ipynb
Learning-rate schedule test: cos×exp with a 5% warm-up (new schedule `:cosexpw` in sweeps/mb_train.jl; peak 2e-3,
decay 3) against one-cycle (peak 1e-3). Both have the same average learning rate (5.1e-4), so only the shape differs.
Parallax band layer, 500 epochs, shifts 0 and 30 × 5 seeds (sweeps/configs_v35.jl; report sweeps/report35.jl →
figures/10282026_r35_schedule.png).
- **cos×exp wins.** Shift 0: ensemble MSE 2.44e-8 → **1.94e-8** (−21%, ~2.7 standard errors over seeds), median
  0.0162% → 0.0149%, ecliptic 0.0292% → 0.0247%. Shift 30: 2.53e-8 → **2.32e-8** (−8%, within seed noise), ecliptic
  0.0299% → 0.0261%.
- The loss falls much faster early. The withheld-month loss flattens from ~epoch 350 while the training loss keeps
  falling.

## Mentor's requests (Oct 28 afternoon) — notebook 10282026 §4–6, sweeps/mentor1028.jl
Best model (round 34), saved runs only.
- **Interpolation vs extrapolation sky map.** The usual map already uses interpolation windows only: median 0.0130%,
  p95 0.035%, ecliptic 0.0162%. Adding the first/last withheld windows changes little (0.0132% / 0.035% / 0.0166%).
  The extrapolation windows alone (10% of exposures, only 10–30 days past the training data): 0.0168% / 0.043% / 0.0226%,
  about 30% worse. Figure: figures/10282026_r34_interp_extrap_sky.png.
- **2-D trailing-cloud residual map** (longitude from Earth's direction of motion, 0–360°, × ecliptic latitude): **no
  residual from the cloud.** Fitted missing fraction −0.0001 ± 0.0001 near the plane. Behind vs ahead of Earth:
  −0.0006% vs +0.0005%, against −0.07% if 1% of the cloud were missed. SPHEREx covers 38% of this frame (near 0°, 180°
  and the poles). Figure: figures/10282026_r34_trailing_2d.png.
- **Precision target (user leading, reading the Kelsall paper):** our 0.013% is emulation error (network vs Kelsall).
  Kelsall's residuals are model vs DIRBE data. The target should come from SPHEREx's zodi-subtraction needs.

## Real SPHEREx data (Oct 28–29) — notebook 10292026, realdata/
The user's task: one sky point, all SPHEREx images of it at 4.9–5.1 μm, a movie over time. Point: the north ecliptic
pole. Detector D6 covers 4.41–5.01 μm, so the window is 4.9–5.01 μm. IRSA TAP search plus footprint-based wavelength
estimates selected 644 images; 200-px cutouts downloaded (3.3 GB, git-ignored in data/spherex_real/). **435 frames**
with the pole at 4.90–4.97 μm, June 2025 – September 2026 (371 qr2 + 64 qr3).
- Movie figures/10292026_nep_movie.mp4 (git-ignored; realdata/make_movie.jl), light curve, montage. Stars not masked.
- Yearly cycle of ~±15% at the pole, matched by ZodiPy (amplitude 14.3% vs 14.8%, peaks ~8 days apart). qr2: image =
  1.06–1.09 × ZodiPy + 0.10 MJy/sr, scatter 0.006–0.008 MJy/sr (~1.5%).
- SPHEREx's own zodi layer: 1.04 × ZodiPy in qr2, 1.17 × in qr3 (a one-day jump at the release boundary; the image level
  drops ~7% too). The releases are calibrated differently: ask the mentor which to trust.

## Round 36 (done 06:35 Thu Oct 29) — notebook 10292026 §5
cos×exp schedule on all 6 shifts, 500 epochs (sweeps/configs_v36.jl; report sweeps/report36.jl →
figures/10292026_r36_sky.png). Ensemble test MSE ×10⁻⁸, shifts 0/10/20/30/40/50:
one-cycle 500: 2.44 2.37 2.40 2.53 2.43 2.37 (mean 2.42); **cos×exp 500: 1.93 1.96 2.25 2.32 2.28 2.10 (mean 2.14, −12%)**;
one-cycle 2000: 1.47 1.48 1.54 2.80 1.73 1.43 (mean 1.74).
- cos×exp wins on every split (−6 to −21%). Per seed, that's 2.4–2.9 standard errors on shifts 0/10/50 and 0.7–1.2 on 20/30/40.
- Sky map, 6 shifts: cos×exp 500 median 0.0147%, p95 0.046%, ecliptic 0.0247%, above 60° 0.0128% (one-cycle 500:
  0.0157 / 0.049 / 0.0285 / 0.0134). One-cycle 2000 is still the best model (0.0130 / 0.035 / 0.0162 / 0.0120).

## Real data, Oct 29 — notebook 10292026 §6–7
- qr3-only pole movie (figures/10292026_nep_qr3_movie.mp4, 64 frames, git-ignored): SPHEREx zodi = 1.168 × ZodiPy, steady.
- Ecliptic point at longitude 45° (RA 42.536, Dec 16.336, Galactic latitude −38°; chosen by realdata/scan_ecliptic.py): only 8 frames
  at 4.9–5.1 μm (3 visits: Aug 2025, Jan 2026 in qr2; Aug 2026 in qr3). Zodi ~2× the pole; the same qr2→qr3 jump
  (1.06 → 1.20 × ZodiPy); non-zodi light ~0.2 MJy/sr. Data in data/spherex_real/ecl045_d6* (git-ignored).
- Geometry figures (§8): figures/10292026_geometry_3panel.png / _2panel.png (realdata/geometry.py, plot_geometry.jl). Both
  perihelion (Jan 4) and the cloud's 2° tilt set the pole's yearly cycle; half the light comes from within 0.15 AU.
- Precision comparison (§9): figures/10292026_precision_compare.png (realdata/precision_compare.jl). Emulator 0.013% vs
  Kelsall-vs-DIRBE ≥0.28% (~20×), few % to 30% vs other data, SPHEREx zodi model 4–21% off ZodiPy. The emulator is not the
  limit. Literature numbers still to check against the papers (Table 5 at 4.9 μm).
- find_frames / download_cutouts / extract_frames / make_movie now take any sky point.
- Git history rewritten 2026-10-29 (template images removed); the other PC must re-clone or `git fetch; git reset --hard origin/main`.

## Round 37 (done 22:51 Thu Oct 29) — notebook 10292026 §10
cos×exp at 1000 epochs, shifts 0 and 30 × 5 seeds (sweeps/configs_v37.jl; report sweeps/report37.jl →
figures/10292026_r37_sky.png). Ensemble test MSE ×10⁻⁸, shift 0 / 30: one-cycle 500 2.44 / 2.53; cos×exp 500 1.93 / 2.32;
**cos×exp 1000 1.38 / 1.57**; one-cycle 2000 1.47 / 2.80.
- **Beats one-cycle 2000 with half the epochs.** Shift 0: a tie within seed noise. Shift 30: −44% (~3.4 standard errors),
  no overfitting (seeds 1.95–2.31).
- Sky map (shifts 0 and 30): median 0.0132%, p95 0.041%, ecliptic 0.0181%, above 60° 0.0122% (one-cycle 2000 on the same
  shifts: 0.0156 / 0.048 / 0.0183 / 0.0154).

## Round 38 (done 21:40 Fri Oct 30) — notebook 10302026 §1
cos×exp at 1000 epochs on shifts 10/20/40/50 × 5 seeds (sweeps/configs_v38.jl, ThinkPad, ~5.4 h per shift; report
sweeps/report38.jl → figures/10302026_r38_sky.png). Ensemble test MSE ×10⁻⁸, shifts 0/10/20/30/40/50:
**cos×exp 1000: 1.38 1.46 1.70 1.57 1.50 1.53 (mean 1.52)**; one-cycle 2000: 1.47 1.48 1.54 2.80 1.73 1.43 (mean 1.74).
- **A tie with one-cycle 2000 at half the epochs** (1.51 vs 1.53 without shift 30). Per seed: better on 30 (and 40,
  ~1 SE), equal on 0/10, worse on 20 (~4.5 SE) and 50 (~3 SE). No overfitting: all 30 seeds 1.5–2.3.
- Sky map, 6 shifts: median 0.0130% (tie), p95 0.038% vs 0.035%, ecliptic 0.0181% vs **0.0162%**, above 60° **0.0118%**
  vs 0.0120%. One-cycle 2000 still wins on the ecliptic.

## Real data 30° above the ecliptic (Oct 30) — notebook 10302026 §2
β = 30°, λ = 210° (RA 218.487, Dec 16.649, Galactic latitude +64°; chosen by realdata/scan_ecliptic.py at β = 30° and
40°). 15 frames at 4.9–5.1 μm, all qr2 (June 2025, Jan 2026, June 2026). January ~1.8× brighter (solar elongation ~91°
vs ~119°), matched by ZodiPy. Image = 1.11 × ZodiPy + 0.11 MJy/sr (rms 0.008), like the pole; SPHEREx zodi / ZodiPy 1.055.
Figures 10302026_b30l210_{lightcurve,montage}.png; movie git-ignored. Data in data/spherex_real/b30l210_d6* (git-ignored).

## Round 39 (Discovery, done 05:09 Sun Nov 1) — notebook 11012026
cos×exp at 2000 epochs, all 6 shifts × 5 seeds (sweeps/configs_v39.jl; jobs 689786–689791 started at once, 13–21 h;
report sweeps/report39.jl → figures/11012026_r39_sky.png). Ensemble test MSE ×10⁻⁸, shifts 0/10/20/30/40/50:
**cos×exp 2000: 1.39 1.46 1.58 2.12 1.68 1.43 (mean 1.61)**; cos×exp 1000: 1.38 1.46 1.70 1.57 1.50 1.53 (1.52);
one-cycle 2000: 1.47 1.48 1.54 2.80 1.73 1.43 (1.74).
- Sky map, 6 shifts: **median 0.0129%, p95 0.035%, ecliptic 0.0163%**, above 60° 0.0119%: best or tied everywhere
  (cos×exp 1000: 0.0130 / 0.038 / 0.0181 / 0.0118; one-cycle 2000: 0.0130 / 0.035 / 0.0162 / 0.0120).
- 2000 epochs helps the ecliptic and shifts 20/50, but overfitting returns on shifts 30 (seeds 1.89–3.94) and 40.

## Round 40 (Discovery, done 16:03 Mon Nov 2)
Round 39's setup + AdamW weight decay (new `adamw` kwarg in train_mb: lr-scaled, MLP only, band layer not decayed),
λ = 1e-4 / 1e-3 / 1e-2 × shifts 0/30/40 × 5 seeds (sweeps/configs_v40.jl; jobs 691131–691139; report sweeps/report40.jl,
numbers only). Ensemble test MSE ×10⁻⁸, shifts 0/30/40 (mean); ecliptic median over those shifts:
cos×exp 1000: 1.38 1.57 1.50 (1.48), 0.0178% · cos×exp 2000: 1.39 2.12 1.68 (1.73), 0.0164% ·
**+1e-4: 1.29 1.99 1.70 (1.66), 0.0164%** · +1e-3: 1.45 1.80 1.59 (1.61), 0.0190% · +1e-2: 6.18 6.31 6.24 (underfits).
- Decay helps shift 30 a little but no λ beats cos×exp 1000 there; 1e-3 loses the ecliptic gain. 1e-4 keeps it and gives
  the best shift 0 yet (seeds 1.60 ± 0.09). Seed 43 on shift 30 overfits every time (3.5–4.2): not a weight-size problem.
- Next candidates: best-epoch selection on a validation month; λ = 1e-4 on shifts 10/20/50.

## Round 41 (Discovery, done ~13:30 Tue Nov 3) — notebook 11032026 §1
AdamW 1e-4 on shifts 10/20/50 (jobs 691528–691530) → full 6 shifts with round 40 (report sweeps/report41.jl,
figure figures/11032026_r41_sky.png). Ensemble MSE ×10⁻⁸, shifts 0–50 (mean): 1.29 1.51 1.59 1.99 1.70 1.40 (1.58) vs
cos×exp 2000 1.61 and cos×exp 1000 **1.52**. Sky map: median 0.0129%, p95 0.035%, **ecliptic 0.0161%** (vs 0.0163% / 0.0181%).
Marginal, mostly neutral gain over no decay.

## Round 42 (Discovery, done ~13:17 Tue Nov 3) — notebook 11032026 §2
Best-epoch selection (validation = training window k = 8, t_rel ∈ [Δ+240, Δ+270); jobs 691539–691541; report
sweeps/report42.jl). **Failed: ensemble MSE 6.72 / 7.70 / 4.54 vs 1.39 / 2.12 / 1.68** (shifts 0/30/40); last-epoch
networks just as bad, best epochs 111–531. Cause: days ~135–365 of Earth's orbit are seen only once in the 500 days, so
holding out window 8 leaves a 90-day orbital-phase hole with no training data (validation MSE ~1–4 × 10⁻⁶). Every test
window degrades 2–7× (why the far ones degrade too is not proven). Retry only with a validation window whose orbital
phase repeats (days 365–500 ↔ 0–135) or a few days from each training window.

## Round 43 (Discovery, done ~08:20 Wed Nov 4) — notebook 11042026
Dr. Saydjari's Nov 3 request: the 2-D residual map as Mollweide maps (Earth-motion + ecliptic frames), with vs without
the Earth-centric inputs n·δ̂, n·M̂ (best model, cos×exp 1000, 6 shifts × 5 seeds; sweeps/configs_v43.jl, jobs
692009–692014; figure sweeps/earth2d.jl → figures/11042026_earth2d_moll.png). **Null again:** ensemble MSE mean 1.56 vs
1.52, ecliptic 0.0173% vs 0.0181%, median 0.0130% both; with − without rms 0.006%. Missing trailing-cloud share
0.0000–0.0002 ± 0.0001 in both (no trailing-cloud residual).

- Meeting deck for Dr. Saydjari (Nov 3), organized by last week's 4 tasks: https://claude.ai/artifact/Sg4Rbzq7QuvVqff4EPXsXD
  (private until shared).

## Cluster validation (job 689233, done 03:02 Oct 31)
Round 37 shift 0 (cos×exp 1000, 5 seeds) rerun on Discovery node c17: **identical to the laptop** (test MSE 1.5204,
1.7110, 1.7876, 1.5979, 2.1394e-8 for seeds 42–46, the same to all printed digits). 10.75 h total: ~16 min package
precompiling on the compute node, then ~37,000 s per run vs ~25,000 s on the laptop (cluster cores ~1.5× slower each).
MaxRSS 7.9 GB for 5 trainings. Results in sweeps/results_cluster_check/ (git-ignored).

## Cluster (NMSU Discovery, set up 2026-10-30)
Passwordless SSH from the ThinkPad (alias `discovery`). Repo in ~/More_zodi (home is backed up; scratch purges after
120 days), juliaup Julia 1.12.6 (same as the laptop), data/*.h5 copied (sha256 match). Packages precompiled by
pipeline/cluster/setup_discovery.sbatch (job 689215, 10 min). Training: `sbatch --cpus-per-task=K
pipeline/cluster/threaded.sbatch sweeps/configs_vN.jl [--only ...]`, logs in ~/More_zodi/logs/. Rule: never heavy
compute on the login node. Real SPHEREx data: the mentor is putting it on Discovery directly (no location yet).

## Waiting on user
Nothing blocking.

Decided 2026-10-19: no fixed Kelsall dust-band inputs; learn the band parameters from the data (done: round 30–32).

## Next up
**Done: rounds 44 / 44b**, positive control for the Earth-centric inputs (user's choice, Nov 4): fake Earthshine
(gE from n·δ̂) + moonlight (gM from the Moon angle) added to the target at A = 1e-2 and 1e-3 of mean y (ZODI_INJECT,
sweeps/extra_features.jl); base model vs with n·δ̂, n·M̂ (configs_v44.jl) vs base without n·S (configs_v44b.jl), shift 0
× 3 seeds. Why noS: n·δ̂ = (n·S − n·E)/|δ| is a function of the base inputs (R² 0.9998), n·M̂ is not (0.41).
sweeps/report44.jl fits (network − clean Kelsall) = cE·injected Earthshine + cM·injected moonlight + c0 on the withheld
interpolation months (1 = fully learned, 0 = missed):

| A | model | cE | cM | rms left (% of y; injected 0.364 / 0.036) |
|---|---|---|---|---|
| 1e-2 | base | 0.98 | −0.16 | 0.159 |
| 1e-2 | with n·δ̂, n·M̂ | **1.00** | **1.00** | **0.021** |
| 1e-2 | base without n·S | 0.97 | −0.09 | 0.152 |
| 1e-3 | base | 0.91 | −0.06 | 0.024 |
| 1e-3 | with n·δ̂, n·M̂ | 1.04 | 1.02 | 0.021 |
| 1e-3 | base without n·S | 0.90 | −0.06 | 0.024 |

The test works: with a real Earth-centric signal, the Earth-centric inputs learn it exactly (test MSE 40–60× lower at
1e-2), so round 43's null means there is no such signal to find in the simulated sky. Moonlight is out of reach without
n·M̂. Earthshine is learned ~90–100% even without n·δ̂, and also without n·S, so the leak is not only through n·S (the
remaining inputs and the band layer still recover the Earth direction). Figure figures/11042026_r44_injection.png.
**Done: round 45**, the mentor's "with + without Earth cloud" (Week 13): best model (cos×exp 1000) on the sky without
Kelsall's Earth-trailing cloud (ZODI_NOCLOUD; the emission file stores the cloud, so no ZodiPy rerun), 6 shifts × 5
seeds (sweeps/configs_v45.jl). Cloud on = rounds 37–38. sweeps/report45.jl: mean ensemble MSE OFF 1.46 vs ON 1.52 ×10⁻⁸
(within seed spread), same sky maps (median 0.0129 vs 0.0130%, ecliptic 0.0183 vs 0.0181%). ON − OFF reproduces Kelsall's
cloud with slope 1.0000; rms leftover 0.012% (|β|<15°) / 0.006% (whole sky) vs cloud rms 5.0 / 3.6%. The network learns
the cloud fully and it costs nothing. Figure figures/11042026_r45_cloud_onoff.png; notebook 11042026 §4.
Week 13 notes: Discovery job start-up is only 2–3 min (job start → epoch 1) since round 40; the ~16 min compile was
a one-time event after setup, so the mentor's compile-once tip already holds there (use it on Colibrí). Discovery's
normal partition also has GPU nodes (A100/V100/T4). Real data: the NYU "tall table" (web service first; the full ~111 TB
is coming to the HPC). First query works (client in ~/envs/talltable on Discovery; healpy has no Windows build):
realdata/talltable_pole.py, north ecliptic pole 4.9–5.0 μm → 811 exposures (May 2025 – Sep 2026). It matches our
qr3 cutouts (flux −0.4%, zodi −0.02%) but not our older qr2 cutouts (−7% flux, +13% zodi): the tall table has the
newer calibration, so earlier qr2-based real-data numbers (e.g. SPHEREx zodi vs ZodiPy) need redoing with it.
Figure figures/11042026_talltable_nep.png (realdata/compare_talltable_nep.jl).
**Our model on real data** (realdata/talltable_ours.jl; geometry from the nearest simulated exposure, ~1 min; wavelength
moved from 5.0 μm with ZodiPy's spectral shape, talltable_zodipy.py): it equals ZodiPy to 0.01–0.03% at every exposure.
Week 13 binning (realdata/talltable_bins.py: server-side median per exposure over a 0.23° HEALPix level-8 patch):
measured = a·ours + b with a = 1.02 (NEP, 1020 exp.), 0.93 (SEP, 808), 1.09 (30° above ecliptic, 27), 1.03 (ecliptic
λ 45°, 19) and b = +0.076/+0.113/+0.075/+0.165 MJy/sr. After subtracting each series' median over time, the time-variable
part matches: amplitude measured vs ours 0.148/0.144, 0.063/0.061, 0.356/0.320, 0.348/0.348 MJy/sr; residual
scatter 0.005–0.010 MJy/sr (1–2.5%). Kelsall's TIME variation is right to ~0–10%; real sky = Kelsall + ~0.08–0.17 MJy/sr
offset that is larger on the ecliptic (so not only a fixed extragalactic background). Figures
figures/11042026_talltable_{nep,L8_nep,L8_sep,L8_b30l210,L8_ecl045}_ours.png.
**Done: round 46**, one-at-a-time ablation (user's choice, Nov 6, while the tall table is down; notebook 11072026): the
best model minus one MLP input or pair, or minus the band layer, shifts 0 and 30 × seeds 42–44 = 48 runs
(sweeps/configs_v46.jl, jobs 693547–693554, 7.4–11.9 h; report sweeps/report46.jl, figure sweeps/plot46.jl →
figures/11072026_r46_ablation.png). Ensemble MSE ÷ full model: **n·z 2090×, sin/cos λ⊕ 1062×, band layer 1.29×**
(ecliptic 0.0189% → 0.0289%), n·E 1.01, n·x⊕/n·y⊕ 0.98, n·S 0.95, n·vS 0.93, n·vE 0.93 (seed noise: 3- vs 5-seed full
model differ by up to 9%). n·z carries the sign of the latitude (the rest give only |n·z|); n·S≈n·E, n·vS≈n·vE, n·E≈|E|n·x⊕
are redundant pairs.
**Done: the offset map (Week 13 mean-sky question), Nov 8, notebook 11082026.** The tall-table web service is still
down (database invalidated since Nov 4; wait job 692861 gave up after 72 hourly tries). Workaround, OK'd by Dr. Saydjari:
download the partitions from the public Flatiron file server to /fs1/scratch/mburch6/talltable and run the same SQL
locally in DuckDB (`pipeline/cluster/talltable_download.sbatch G [lo:hi ...]`, `TALLTABLE_LOCAL=1`, `TT_LAM=lo:hi`;
`realdata/talltable_local_size.py` sizes a grid). Grid 1 = 48 level-6 patches, 84.5 GB, ~90 MB/s, ~2 s per patch query.
Then ZodiPy per patch (talltable_zodipy.py, zodipy env), `realdata/talltable_offsetmap.jl 6 1 <tag> [wtag]` (also writes
per-exposure `_ours.csv`: our model next to flux / SPHEREx zodi / ZodiPy = "replace the ZodiPy column"), and
`realdata/offset_fit.jl <tag>` (c0 + c1·Kelsall + c2·csc|b| fit over |b| > 15°, spectrum figure). Results: near the plane
(|b| < 10°) offset 0.2–1.45 MJy/sr (Galaxy). Off the plane at 5 μm: offset = 0.033 + 0.19·Kelsall (R² 0.74; Galactic-only
R² 0.00). At 1.6–5 μm c1 = 0.11–0.27 (with the csc|b| term; 1.3 μm 0.05), csc|b| term 0.006–0.015 MJy/sr growing to short λ
(starlight, no masking). Per-patch time fits a = 1.05–1.31. SPHEREx zodi model: c1 ≈ 0 (−0.07…0), constant 0.025–0.055.
Figures figures/11082026_offsetmap_L6_grid1[_w*].png, 11082026_offset_spectrum_L6_grid1.png; draft §5.3 filled.
Evening (user's pick for a small ThinkPad project): **Kelsall components vs the data**
(realdata/talltable_zodipy_comps.py → offset_comps.jl → plot_comps_spectrum.jl; notebook 11082026 §5). measured − Kelsall =
const + Σ k·component; (A) across the sky, (B) per-patch constants and yearly changes. Smooth cloud too faint at every λ
(B: +0.04 to +0.35); SPHEREx's zodi model vs Kelsall shows the same (+0.09 to +0.28). Trailing feature weaker at 3.4–5 μm
(B: −0.29 to −0.79, scatter > errors), mixed below 3 μm (a hint only). Bands brighter at 1–2σ. Ring unconstrained.
**Done: grid 2 (Nov 8 overnight, notebook 11092026).** Job 695791 (192 patches, 228 partitions, 389 GB, 8 windows) + the
ThinkPad chain (ZodiPy, offset maps, offset_fit, component fits; tag 11092026). 144 patches off the plane. Confirms grid 1
with 2–4× smaller errors: c1 (with csc|b|) = 0.07, 0.14, 0.12, 0.12, **0.31 ± 0.03 (3.45 μm peak is real)**, 0.17, 0.14,
0.19 ± 0.01 at 1.3…4.95 μm; at 5 μm offset = 0.036 + 0.181·Kelsall (R² 0.65). SPHEREx zodi model: c1 −0.06…+0.01, constant
0.026–0.056. R² lower below 4 μm (0.15–0.36; more star/Galaxy-dominated patches, no masking). Components (B, over time):
cloud too faint at every λ (+0.04 to +0.32); feature weaker at 4.1 and 5 μm (−0.67 ± 0.09, −0.63 ± 0.07) but +0.48 at
1.65 μm (still a hint); bands now consistent with zero; ring +1.0 ± 0.2 at 3.45 μm. Scratch copy (~470 GB, /fs1/scratch/mburch6/talltable)
kept for now (user, Nov 8) in case new tasks use it; scratch purges after 120 days. Late Nov 8: 2-D residual maps (notebook 11092026 §5): with vs without the trailing cloud, round-45 models, round-43 layout (sweeps/cloud2d.jl; without − with median 0.0027%, nothing cloud-shaped); real sky at 4.9–5.1 μm (realdata/realsky2d.jl; per patch behind − ahead −3.5% vs Kelsall, −3.7% SPHEREx model − Kelsall, +0.9% vs SPHEREx model). Slide content: docs/slides_week13.md (5 μm only, user's choice); the 8-wavelength slides (spectrum, 8-row table, component spectrum, 3.45 μm map and questions) are kept in docs/slides_other_wavelengths.md, to pick up if Dr. Saydjari asks for other wavelengths. Next: other options: best-epoch selection with a
validation window whose orbital phase repeats (code exists: val_tranges + keep_best); per-band radial profile (inner cutoff + ~1/R falloff, as in ZodiPy) instead of one
effective R; one-at-a-time ablation table; Earth-centric terms + star masking on real SPHEREx data (masking only when the
user says so).
