# How the full-sky runs are trained and tested (slides for the meeting with Dr. Saydjari)

Draft, Nov 29, for review by the hub. Dark theme, one slide per `##`, titles of 2–8 words, one caption sentence that
says what the slide shows and the conclusion. Applies to the full-sky change-only runs (task 6, arm F) with the new
validation split (step 1). Code: realdata/tt_change.py (target), sweeps/train_change.jl (split, loss, scoring).

---

## 1. What does the network predict?
- **Type:** text + equation slide
- **Title:** What does the network predict?
- **Figure (right, optional):** `figures/11172026_nep_diffimg_montage.png` (difference images at the NEP)
- **Caption:** The network predicts only how each 6.9′ cell changes from visit to visit, c, never the absolute sky, so it can't borrow ZODI's level.
- **Body:**
  - Each pixel's flux is scaled to 5 μm: f5 = flux × (5/λ)^6.1
  - Subtract that pixel's median over the whole mission (the static sky and the average zodi cancel)
  - c = median over the cell's unflagged pixels in one exposure (3σ clip): one row per exposure × cell
- **Notes:** 47.6M rows, 2.97M cells (HEALPix level 9), stars and every flagged pixel masked. Inputs are 14 dot products of the pointing, the Sun, the ecliptic pole, Earth's velocity, x̂, ŷ, Jupiter and the Moon; no λ, no δ̂.

## 2. What does the loss ignore?
- **Type:** text slide
- **Title:** What does the loss ignore?
- **Caption:** For each cell, the loss removes the mean of the network's error over that cell's training visits, so any constant per cell (static sky, absolute zodi level) costs nothing and only the change in time is learned.
- **Body:**
  - error r = c − network(geometry)
  - loss = Huber(r − mean of r over the cell's training visits), δ = 3 robust σ
- **Notes:** The same per-cell offset idea is used for scoring (slide 5), but with the median, which is robust to the few bad visits.

## 3. How do we split the mission?
- **Type:** figure slide
- **Title:** How do we split the mission?
- **Figure:** `figures/11292026_split_diagram_notitle.png`
- **Caption:** The mission is cut into 30-day blocks; every 5th block is the test set (5 folds, so every block is tested once), and 3 days in the middle of every other block are the validation set.
- **Notes:** Holding out whole months means the network never sees the test month's geometry, so it can't memorize time. Every cell keeps training visits in the other blocks, so its offset can be measured. Validation takes 3 of 30 days from every training block (about 10% of training rows), so all orbital phases stay in training; a single held-out window (round 42) left a 90-day hole in orbital phase.

## 4. How do we choose the epoch?
- **Type:** text + small figure
- **Title:** How do we choose the epoch?
- **Figure (optional):** `figures/11292026_fullsky_F_epochs_notitle.png` (why it matters: the 100-epoch runs overtrained)
- **Caption:** We keep the epoch with the lowest validation error and score that one model once on the test blocks, so the test set plays no part in any choice.
- **Body:**
  - Training: the loss sees only the training (blue) days
  - Every epoch: score the validation (yellow) days; keep the best model
  - Stop after 10 epochs with no improvement
  - End: score the kept model on the test (red) blocks, once
- **Notes:** In the first full-sky runs (job 3018, 100 epochs, no validation) the test error was lowest at epoch 25 and rose by epoch 100 (−9% vs ZODI/1.165 at epoch 100, against −20% with early stopping); choosing epoch 25 from that curve would have peeked at the test set. Validation days sit next to training days, so the validation error is a little optimistic, but it is only used to rank epochs.

## 5. How is ZODI scored?
- **Type:** text slide
- **Title:** Scoring ZODI the same way
- **Caption:** ZODI's own change on the same pixels goes through the exact same steps as the network, so both are judged on the same visits with the same rules.
- **Body:**
  - ZODI's change cz: the same scaling, pixel medians and masks as c
  - For each test visit: residual minus the cell's median residual over its training visits
  - Score: robust rms (1.4826 × MAD) over all test visits, plus the fraction of visits where the network is closer
- **Notes:** Both the network and ZODI get the per-cell offset from their own training visits; neither gets the absolute level. 43.6M test visits pooled over the 5 folds.

## 6. Why ZODI/1.165?
- **Type:** text slide
- **Title:** Why divide ZODI by 1.165?
- **Caption:** SPHEREx's ZODI is Kelsall × 1.165, but the measured change matches Kelsall at ×1.0, so ZODI/1.165 is the fair baseline, and against it our margin is 20%, not 41%.
- **Body:**
  - SPHEREx ZODI = Kelsall × 1.165 + 1–2% geometric terms (Week 14)
  - Measured change vs Kelsall: ×~1.0 (NEP amplitude 0.148 measured vs 0.144 Kelsall)
  - So ZODI as published overstates every change by ~16% and is too easy to beat
  - A scale fitted on the training visits (arm B, every 32nd partition) gives 0.91, close to 1/1.165 = 0.86, and the same result
- **Notes:** Full sky, arm F with early stopping (array 3057; 10-epoch schedule, chosen by validation; 5 folds × 2 seeds): 0.0081 vs ZODI/1.165 0.0102 (−20%, closer on 59% of visits) and vs ZODI as published 0.0137 (−41%, 66%); F wins in all 10 runs (F/(ZODI/1.165) 0.76–0.86, fold 3 weakest). We report both, and headline the ZODI/1.165 margin. The 100-epoch runs without validation (job 3018) gave only −9%: they overtrained.
