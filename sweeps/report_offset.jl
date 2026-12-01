# Robustness check 1 (the user's go, Dec 1): is the full-sky arm F margin over ZODI/1.165 partly the network absorbing slow,
# sky-wide, non-zodi drifts (calibration, detector)? Rescore the step 1 early-stopped runs (seed 42, 5 folds, 10-epoch
# schedule, table all) after removing ONE offset per group from each model's test residual (median over the group's
# test visits, applied separately and identically to F, ZODI/1.165 and ZODI as published). No retraining.
#   per day            : all test visits in one MJD day, whole sky. A drift common to every direction is removed; zodi
#                        errors, which vary with direction, mostly stay. The clean version.
#   per day × detector : the same within each SPHEREx detector band (detector from the visit's median λ; approximate,
#                        since a cell's pixels in one exposure can straddle a band edge).
#   per exposure       : one offset per t_mid. FLAGGED: an exposure covers only a few degrees, where zodi is smooth, so
#                        this strips most of the real zodi error from both models as well.
# Groups with fewer than MIN visits are dropped from all three models alike.
#   julia --project=. sweeps/report_offset.jl            (~45 GB: compute node)
using Serialization, Statistics, Printf
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const TAG = get(ENV, "OFF_TAG", "e10_all_v"); const TAB = get(ENV, "OFF_TABLE", "all"); const MIN = 20
rrms(v) = (w = filter(isfinite, v); length(w) < 20 ? NaN : 1.4826 * median(abs.(w .- median(w))))
cols = filter(!isempty, readlines(joinpath(D, "tt_change_$TAB.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "tt_change_$TAB.f32"))), nc, :)
cell = reinterpret(Int64, read(joinpath(D, "tt_change_$TAB.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, lam, c, cz = col("t_mid"), col("lam"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
T, L, rF, rZ, rK = Float64[], Float64[], Float64[], Float64[], Float64[]
for f in 0:4
    istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_$(TAG).test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk) && maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
    append!(T, t[kk]); append!(L, lam[kk]); append!(rF, tb[3, :]); append!(rZ, tb[4, :]); append!(rK, k1)
end
Mt = cell = c = cz = nothing; GC.gc()
# SPHEREx detector bands (μm): D1 0.75–1.10, D2 1.10–1.63, D3 1.63–2.42, D4 2.42–3.82, D5 3.82–4.42, D6 4.42–5.03
det = [searchsortedlast([0.0, 1.10, 1.63, 2.42, 3.82, 4.42], l) for l in L]
day = floor.(Int, T)
expo = [hash(x) for x in round.(T, digits=6)]
"""Remove the median of each group (key) from v; groups with < MIN visits → NaN. Also returns the robust spread of the offsets."""
function deoffset(v, key)
    o = sortperm(key); ks = key[o]; out = fill(NaN, length(v)); offs = Float64[]
    s0 = [1; findall(diff(ks) .!= 0) .+ 1]; s1 = [s0[2:end] .- 1; length(ks)]
    for (a, b) in zip(s0, s1)
        b - a + 1 >= MIN || continue
        idx = view(o, a:b); m = median(view(v, idx)); out[idx] .= v[idx] .- m; push!(offs, m)
    end
    out, offs, length(s0)
end
@printf("%d pooled seed-42 test visits, 5 folds; t %.2f–%.2f (MJD − 60000)\n", length(rF), extrema(T)...)
println("offset removed      F        ZODI/1.165  ZODI      F/(Z/1.165)  F/Z    closer vs Z/1.165  groups  rms of offsets F, Z/1.165 (MJy/sr)")
for (lab, key) in (("none", zeros(Int, length(T))), ("per day", day), ("per day × detector", day .* 10 .+ det), ("per exposure (flagged)", expo))
    if lab == "none"
        f_, k_, z_ = rF, rK, rZ; of, ok_, ng = [0.0], [0.0], 1
    else
        (f_, of, ng), (k_, ok_, _), (z_, _, _) = deoffset(rF, key), deoffset(rK, key), deoffset(rZ, key)
    end
    m = isfinite.(f_) .& isfinite.(k_) .& isfinite.(z_)
    a, b, z = rrms(f_[m]), rrms(k_[m]), rrms(z_[m])
    @printf("%-22s %.5f  %.5f     %.5f   %.3f        %.3f  %.1f%%              %7d  %.5f, %.5f\n", lab, a, b, z, a / b, a / z,
            100mean(abs.(f_[m]) .< abs.(k_[m])), ng, lab == "none" ? 0.0 : std(of), lab == "none" ? 0.0 : std(ok_))
end
# per-day offsets over time (do they drift?): median residual per day, F and ZODI/1.165, printed in 30-day blocks
println("\nmedian test residual per 30-day block (MJy/sr):  block  F        ZODI/1.165  ZODI")
bt = floor.(Int, (T .- minimum(T)) ./ 30)
for b in sort(unique(bt))
    v = bt .== b
    @printf("  %2d  %8.5f  %8.5f  %8.5f\n", b, median(rF[v]), median(rK[v]), median(rZ[v]))
end
