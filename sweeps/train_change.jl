# Week 15 task 6 (redefined Nov 22, approved by the user with no λ input): a geometric network trained on the CHANGE of the
# sky only. No absolute zodi level is borrowed (no SPHEREx ZODI, no Kelsall × 1.165 added back).
# Data: realdata/tt_change.py → tt_change_prep.py (every 32nd partition): per exposure × level-9 cell, c = flux scaled to
# 5 μm minus each pixel's median over time, stars and all flagged pixels masked.
# Loss: residual r = c − f(geometry); per cell, its mean over that cell's training visits is removed before the (Huber)
# loss, so any per-cell constant (the static sky, an absolute zodi level) drops out and f learns only the change.
# Inputs, the onboarding notebook's vector registry (dot products, standardized with training medians and IQR/1.349):
#   ARM A: base registry {n̂, S⃗, ẑ}: n·S, n·z, S·z, S·S (rotation-invariant: the Week 15 card)
#   ARM B: A + v̂_E (Earth's velocity direction): n·v, S·v, z·v (time-variable, still invariant about ẑ)
#   ARM F: B + x̂, ŷ, Ĵ (Sun→Jupiter), M̂ (Earth→Moon): n·x, n·y, S·x, S·y, n·J, S·J, n·M (14 inputs; Nov 29, full sky)
# Split: 30-day blocks, test = blocks with index % 5 == FOLD (onboarding rung 2; same as the task 1 months test).
# Scoring: on the test visits, r minus that cell's median r over its TRAINING visits, robust rms (1.4826 MAD) in MJy/sr;
# SPHEREx ZODI scored on the same footing with its own change cz (realdata/tt_change.py) in place of f.
#   julia --project=. -t 4 sweeps/train_change.jl ARM FOLD SEED [EPOCHS=400]
#   TTC_TABLE=tt_change_all (whole sky, Nov 29) reads data/tt_change_all.* and adds _all to the run name
# Also scored against ZODI/1.165 (≈ Kelsall; the measured change matches Kelsall at ×~1.0, Weeks 13–14), hub question Nov 29.
#   → sweeps/results_change/chg_<ARM>_f<FOLD>_s<SEED>_e<EPOCHS>.jls (+ .test.f32 residuals of the test rows)
# Early stopping done fairly (TTC_VAL=1, Nov 29, the user's step 1): days [VAL_D0, VAL_D1) of EVERY training block are a
# validation set (default days 14–16 of 30, 10% of training rows, so every orbital phase stays in training). They are
# left out of the loss, the standardization and the target scale; scored every epoch like the test (offset = the cell's
# median residual over its fit visits); the epoch with the lowest validation error is kept and scored once on the test
# blocks (offset from all training-block visits, fit + validation, as before). Stops after TTC_PATIENCE (10) epochs
# with no gain. The test error per epoch is logged as a diagnostic only. Run name gets the suffix _v.
using Flux, Statistics, Random, Printf, Serialization, LinearAlgebra
BLAS.set_num_threads(parse(Int, get(ENV, "OPENBLAS_NUM_THREADS", "4")))
const ROOT = normpath(joinpath(@__DIR__, ".."))
ARM, FOLD, SEED = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]); EPOCHS = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 400
HOLD, BLOCK, BATCH, MINVIS = 5, 30.0, 8192, 3
FEATS = Dict("A" => ["n·S", "n·z", "S·z", "S·S"], "B" => ["n·S", "n·z", "S·z", "S·S", "n·v", "S·v", "z·v"],
             # F (Nov 29, the user): the onboarding full registry incl. stretch goals, no δ̂ (no SPHEREx orbit in the tall table)
             "F" => ["n·S", "n·z", "S·z", "S·S", "n·v", "S·v", "z·v", "n·x", "n·y", "S·x", "S·y", "n·J", "S·J", "n·M"],
             # robustness check 2 (Dec 1, the user): no calendar inputs. F12 drops S·x, S·y (an annual calendar over the
             # 500-day mission); F10 also drops n·J, S·J (Jupiter moves ~40° in 500 days: a slow monotonic clock)
             "F12" => ["n·S", "n·z", "S·z", "S·S", "n·v", "S·v", "z·v", "n·x", "n·y", "n·J", "S·J", "n·M"],
             "F10" => ["n·S", "n·z", "S·z", "S·S", "n·v", "S·v", "z·v", "n·x", "n·y", "n·M"])[ARM]
TABLE = get(ENV, "TTC_TABLE", "tt_change_train")
VAL = get(ENV, "TTC_VAL", "0") == "1"
VAL_D0, VAL_D1 = parse(Float64, get(ENV, "VAL_D0", "14")), parse(Float64, get(ENV, "VAL_D1", "17"))
PATIENCE = parse(Int, get(ENV, "TTC_PATIENCE", "10"))
# robustness check 3 (Dec 1, the user): TTC_GAP=N leaves out of the loss (and validation) every training visit within N days
# of a test block's edge, so the network can't interpolate from the days next to the test month. Scoring (scored cells,
# per-cell offsets from all training-block visits) is unchanged, so the test set is identical.
GAP = parse(Float64, get(ENV, "TTC_GAP", "0"))
name = "chg_$(ARM)_f$(FOLD)_s$(SEED)_e$(EPOCHS)" * (TABLE == "tt_change_train" ? "" : "_" * replace(TABLE, "tt_change_" => "")) *
       (VAL ? "_v" : "") * (GAP > 0 ? "_g$(round(Int, GAP))" : "")
outdir = joinpath(ROOT, "sweeps", "results_change"); mkpath(outdir)
isfile(joinpath(outdir, "$name.jls")) && (println("$name: already done"); exit(0))

D = joinpath(ROOT, "data")
cols = filter(!isempty, readlines(joinpath(D, "$TABLE.cols"))); nc = length(cols)
raw = reinterpret(Float32, read(joinpath(D, "$TABLE.f32"))); M = permutedims(reshape(raw, nc, :))   # rows × cols
cell = reinterpret(Int64, read(joinpath(D, "$TABLE.cell"))) |> collect
col(n) = Float64.(M[:, findfirst(==(n), cols)])
t, c, cz = col("t_mid"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ BLOCK); istest = blk .% HOLD .== FOLD
dib = (t .- minimum(t)) .- BLOCK .* blk                                    # day within the 30-day block
isval = VAL ? (.!istest .& (VAL_D0 .<= dib .< VAL_D1)) : falses(length(t))
bmax = maximum(blk)
isgap = GAP > 0 ? (.!istest .& (((mod.(blk .+ 1, HOLD) .== FOLD) .& (blk .+ 1 .<= bmax) .& (dib .>= BLOCK - GAP)) .|
                                ((mod.(blk .- 1, HOLD) .== FOLD) .& (blk .>= 1) .& (dib .< GAP)))) : falses(length(t))
isval = isval .& .!isgap
isfit = .!istest .& .!isval .& .!isgap                                     # rows the loss sees
GAP > 0 && @printf("gap of %.0f days at test-block edges: %d training rows left out (%.1f%%)\n", GAP, sum(isgap), 100sum(isgap) / sum(.!istest))
# cells (rows are sorted by cell): keep cells with ≥ MINVIS training-block visits and ≥ 1 test visit for scoring
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
keepcell = [count(.!istest[a:b]) >= MINVIS for (a, b) in zip(starts, stops)]   # same scored cells with or without validation
fitcell = [k && count(isfit[a:b]) >= 2 for (k, a, b) in zip(keepcell, starts, stops)]   # cells the loss uses
@printf("%s: %d rows, %d cells (%d with ≥ %d training visits); test rows %d (%.1f%%), validation rows %d (%.1f%% of training)\n",
        name, length(c), length(starts), sum(keepcell), MINVIS, sum(istest), 100mean(istest), sum(isval), 100sum(isval) / sum(.!istest))

X = reduce(hcat, [col(f) for f in FEATS])
tr_rows = reduce(vcat, [collect(a:b)[isfit[a:b]] for (a, b, k) in zip(starts, stops, fitcell) if k])
μ = vec(median(X[tr_rows, :], dims=1)); σ = [(quantile(X[tr_rows, j], 0.75) - quantile(X[tr_rows, j], 0.25)) / 1.349 for j in axes(X, 2)]
σ[σ .== 0] .= 1
Xs = Float32.(((X .- μ') ./ σ')')                                          # features × rows
cdm = reduce(vcat, [c[g] .- mean(c[g]) for g in (collect(a:b)[isfit[a:b]] for (a, b, k) in zip(starts, stops, fitcell) if k)])
sc = 1.4826 * median(abs.(cdm))                                            # target scale: spread of the change (MJy/sr)
y = Float32.(c ./ sc)
@printf("features %s; target scale %.5f MJy/sr\n", join(FEATS, ", "), sc)
# training groups: each kept cell's training rows
groups = [collect(a:b)[isfit[a:b]] for (a, b, k) in zip(starts, stops, fitcell) if k]

Random.seed!(SEED)
model = Chain(Dense(length(FEATS) => 64, gelu), Dense(64 => 64, gelu), Dense(64 => 32, gelu), Dense(32 => 16, gelu), Dense(16 => 1))
huber(x, δ=3f0) = ifelse(abs(x) <= δ, 0.5f0 * x^2, δ * (abs(x) - 0.5f0 * δ))
"""Loss on one batch of whole cells: rows `rows`, group index `gid` (1..G), visits per group `cnt`."""
function closs(m, xb, yb, gid, cnt)
    r = yb .- vec(m(xb))
    mr = Flux.NNlib.scatter(+, r, gid; dstsize=(length(cnt),)) ./ cnt
    mean(huber.(r .- mr[gid]))
end
function batches(rng)
    order = shuffle(rng, eachindex(groups)); out = Vector{Vector{Int}}(); cur = Int[]; n = 0
    for g in order
        push!(cur, g); n += length(groups[g])
        n >= BATCH && (push!(out, cur); cur = Int[]; n = 0)
    end
    isempty(cur) || push!(out, cur); out
end
"""Per-cell offset = median of r over the cell's training visits; returns the test residuals for a prediction p (MJy/sr)."""
function test_resid(p)
    rt = fill(NaN, length(c))
    for (a, b, k) in zip(starts, stops, keepcell)
        k || continue
        r = c[a:b] .- p[a:b]; tr = .!istest[a:b]; te = istest[a:b]
        any(te) || continue
        rt[(a:b)[te]] .= r[te] .- median(r[tr])
    end
    rt
end
"""Validation residuals: r on the validation visits minus the cell's median r over its fit visits."""
function val_resid(p)
    rt = fill(NaN, length(c))
    for (a, b, k) in zip(starts, stops, keepcell)
        k || continue
        v = isval[a:b]; (any(v) && any(isfit[a:b])) || continue
        r = c[a:b] .- p[a:b]
        rt[(a:b)[v]] .= r[v] .- median(r[isfit[a:b]])
    end
    rt
end
rrms(v) = (w = filter(isfinite, v); 1.4826 * median(abs.(w .- median(w))))
predict(m) = Float64.(vec(m(Xs))) .* sc
rZ = test_resid(cz); rZn = rrms(rZ); rK = test_resid(cz ./ 1.165); rKn = rrms(rK)
r0 = test_resid(zeros(length(c))); r0n = rrms(r0)
@printf("baselines on the test visits (robust rms, MJy/sr): no change %.5f, SPHEREx ZODI %.5f, ZODI/1.165 %.5f\n", r0n, rZn, rKn)

opt = Flux.setup(Adam(2f-3), model); rng = MersenneTwister(SEED)
hist = NamedTuple[]; t0 = time()
best_state, best_ep, best_val = deepcopy(Flux.state(model)), 0, Inf
VAL && @printf("validation, ZODI/1.165 on the same visits: %.5f MJy/sr\n", rrms(val_resid(cz ./ 1.165)))
for ep in 1:EPOCHS
    lr = ep <= ceil(Int, 0.05EPOCHS) ? 2f-3 * ep / ceil(Int, 0.05EPOCHS) : 2f-3 * Float32(0.5 * (1 + cos(π * (ep - 0.05EPOCHS) / (0.95EPOCHS)))) + 1f-6
    Flux.adjust!(opt, lr)
    tl = 0.0; nb = 0
    for bg in batches(rng)
        rows = reduce(vcat, groups[bg]); gid = reduce(vcat, [fill(i, length(groups[g])) for (i, g) in enumerate(bg)])
        cnt = Float32[length(groups[g]) for g in bg]
        xb, yb = Xs[:, rows], y[rows]
        l, gr = Flux.withgradient(m -> closs(m, xb, yb, gid, cnt), model)
        Flux.update!(opt, model, gr[1]); tl += l; nb += 1
    end
    if VAL                                                  # every epoch: validation picks the model; test logged only
        global best_state, best_ep, best_val
        te = time(); pe = predict(model); rv = rrms(val_resid(pe)); rt = rrms(test_resid(pe))
        push!(hist, (ep=ep, train=tl / nb, val=rv, test=rt))
        rv < best_val && ((best_state, best_ep, best_val) = (deepcopy(Flux.state(model)), ep, rv))
        @printf("ep %4d  lr %.2e  train loss %.4f  val %.5f  (test %.5f, diagnostic)  best ep %d  %.0f s (eval %.0f s)\n",
                ep, lr, tl / nb, rv, rt, best_ep, time() - t0, time() - te)
        ep - best_ep >= PATIENCE && (println("no validation gain for $PATIENCE epochs: stop"); break)
    elseif ep % 25 == 0 || ep == EPOCHS
        rN = test_resid(predict(model)); push!(hist, (ep=ep, train=tl / nb, test=rrms(rN)))
        @printf("ep %4d  lr %.2e  train loss %.4f  test robust rms %.5f MJy/sr (ZODI %.5f)  %.0f s\n", ep, lr, tl / nb, rrms(rN), rZn, time() - t0)
    end
end
VAL && (Flux.loadmodel!(model, best_state); @printf("kept epoch %d (validation %.5f)\n", best_ep, best_val))
p = predict(model); rN = test_resid(p)
ok = isfinite.(rN) .& isfinite.(rZ)
beat = mean(abs.(rN[ok]) .< abs.(rZ[ok])); beatK = mean(abs.(rN[ok]) .< abs.(rK[ok]))
@printf("DONE %s: test robust rms network %.5f, ZODI %.5f, no change %.5f MJy/sr; median |r| %.5f vs %.5f; network closer on %.1f%% of test rows\n",
        name, rrms(rN[ok]), rrms(rZ[ok]), rrms(r0[ok]), median(abs.(rN[ok])), median(abs.(rZ[ok])), 100beat)
res = (name=name, arm=ARM, fold=FOLD, seed=SEED, epochs=EPOCHS, feats=FEATS, μ=μ, σ=σ, sc=sc, state=Flux.state(model), hist=hist,
       rms_net=rrms(rN[ok]), rms_zodi=rrms(rZ[ok]), rms_none=rrms(r0[ok]), beat=beat, rms_kelsall=rrms(rK[ok]), beat_kelsall=beatK,
       table=TABLE, minutes=(time() - t0) / 60, val=VAL, best_ep=best_ep, rms_val=best_val, val_days=(VAL_D0, VAL_D1))
tmp = joinpath(outdir, "$name.jls.part"); serialize(tmp, res); mv(tmp, joinpath(outdir, "$name.jls"); force=true)
# test rows: cell, t, c, network residual, ZODI residual, prediction (Float32 except the cell)
k = findall(ok)
open(joinpath(outdir, "$name.test.f32"), "w") do io
    write(io, Float32.(hcat(t[k], c[k], rN[k], rZ[k], p[k], col("elat")[k], col("elon")[k], col("f5")[k])'))
end
@printf("vs ZODI/1.165: %.5f, network closer on %.1f%%\n", rrms(rK[ok]), 100beatK)
println("wrote ", length(k), " test rows")
