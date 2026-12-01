# How close is arm F's predicted change to SPHEREx's ZODI? (hub request for the Dec 1 meeting; no training)
# Step 1 early-stopped runs, seed 42, 5 folds pooled: every visit is predicted by the model whose training left out its
# 30-day block. Each model's curve on a test visit = c − (its test residual) = its prediction + its per-cell offset
# (median of c − model over the cell's training visits), so all models sit on the same footing as the scoring.
#  (a) time series at 3 cells (NEP, ecliptic, mid-latitude: the cell with the most test visits in each zone)
#  (b) 2D histogram of F's change vs ZODI/1.165's change on all test visits, 1:1 line, correlation, robust rms of F − Z/1.165
#   julia --project=. sweeps/report_fz.jl        (~45 GB: compute node)  → figures/12012026_F_vs_zodi{,_notitle}.png
using Serialization, Statistics, Printf, CairoMakie
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
rrms(v) = (w = filter(isfinite, v); 1.4826 * median(abs.(w .- median(w))))
set_theme!(merge(Theme(fontsize=17), theme_black()))
cols = filter(!isempty, readlines(joinpath(D, "tt_change_all.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "tt_change_all.f32"))), nc, :)
cell = reinterpret(Int64, read(joinpath(D, "tt_change_all.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, c, cz = col("t_mid"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
T, C, F, K, Z, B, CL = Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Int64[]
for f in 0:4
    istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_e10_all_v.test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk) && maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
    append!(T, t[kk]); append!(C, c[kk]); append!(F, c[kk] .- tb[3, :]); append!(K, c[kk] .- k1); append!(Z, c[kk] .- tb[4, :])
    append!(B, tb[6, :]); append!(CL, cell[kk])
end
Mt = cell = t = c = cz = nothing; GC.gc()
d = F .- K
@printf("%d test visits: corr(F, ZODI/1.165) = %.4f, corr(F, ZODI) = %.4f; robust rms F − Z/1.165 %.5f, F − Z %.5f MJy/sr; spread of change %.5f\n",
        length(F), cor(F, K), cor(F, Z), rrms(d), rrms(F .- Z), rrms(K))
# pick cells: most test visits within each latitude zone
o = sortperm(CL); cs = CL[o]; s0 = [1; findall(diff(cs) .!= 0) .+ 1]; s1 = [s0[2:end] .- 1; length(cs)]
zones = (("north ecliptic pole (β > 85°)", b -> b > 85), ("ecliptic (|β| < 3°)", b -> abs(b) < 3), ("mid-latitude (40° < β < 50°)", b -> 40 < b < 50))
picks = map(zones) do (lab, ok)
    best = 0; bi = 0
    for (a, b) in zip(s0, s1)
        n = b - a + 1; n > best && ok(B[o[a]]) && (best = n; bi = a)
    end
    idx = o[bi:s1[findfirst(==(bi), s0)]]; idx = idx[sortperm(T[idx])]
    @printf("%s: cell %d, %d test visits, β %.1f°; rms F−c %.5f, Z/1.165−c %.5f, Z−c %.5f\n", lab, CL[idx[1]], length(idx), B[idx[1]],
            rrms(F[idx] .- C[idx]), rrms(K[idx] .- C[idx]), rrms(Z[idx] .- C[idx]))
    (lab, idx)
end
"""Insert NaN where consecutive visits are > 5 days apart, so lines are not drawn across gaps with no visits."""
function brk(tt, v)
    x, y = Float64[], Float64[]
    for i in eachindex(tt)
        i > 1 && tt[i] - tt[i - 1] > 5 && (push!(x, NaN); push!(y, NaN)); push!(x, tt[i]); push!(y, v[i])
    end
    x, y
end
fig = Figure(size=(1600, 900)); axs = Axis[]
for (i, (lab, idx)) in enumerate(picks)
    ax = Axis(fig[i, 1], ylabel="change (MJy/sr)", xlabel=i == 3 ? "time (MJD − 60000)" : "")
    push!(axs, ax); text!(ax, 0.01, 0.97, text=lab, space=:relative, align=(:left, :top), color=:white, fontsize=15)   # panel label, kept in the notitle copy
    scatter!(ax, T[idx], C[idx], color=(:white, 0.7), markersize=5, label="measured change c")
    lines!(ax, brk(T[idx], F[idx])..., color=:deepskyblue, linewidth=1.5, label="arm F")
    lines!(ax, brk(T[idx], K[idx])..., color=:darkorange, linewidth=1.5, label="ZODI/1.165")
    lines!(ax, brk(T[idx], Z[idx])..., color=:darkorange, linewidth=1.2, linestyle=:dash, label="ZODI as published")
    v = [C[idx]; F[idx]; K[idx]; Z[idx]]; lo_, hi_ = quantile(v, 0.001), quantile(v, 0.999); ylims!(ax, lo_ - 0.08(hi_ - lo_), hi_ + 0.15(hi_ - lo_))
end
linkxaxes!(axs...)
Legend(fig[4, 1], axs[1], orientation=:horizontal, framevisible=false)
lo, hi = quantile(K, 0.005), quantile(K, 0.995)
ax2 = Axis(fig[1:3, 2], xlabel="ZODI/1.165 change (MJy/sr)", ylabel="arm F change (MJy/sr)", aspect=1,
           title="all held-out visits: arm F vs ZODI/1.165"); push!(axs, ax2)
m = (lo .<= K .<= hi) .& (lo .<= F .<= hi); nb = 200
H = zeros(nb, nb); ix(v) = clamp(floor(Int, (v - lo) / (hi - lo) * nb) + 1, 1, nb)
for j in findall(m); H[ix(K[j]), ix(F[j])] += 1; end
xc = range(lo, hi, length=nb + 1)[1:end-1] .+ (hi - lo) / 2nb
hm = heatmap!(ax2, xc, xc, log10.(max.(H, 0.5)), colormap=:inferno, colorrange=(0, log10(maximum(H))))
lines!(ax2, [lo, hi], [lo, hi], color=:white, linestyle=:dash, linewidth=1)
text!(ax2, lo + 0.03(hi - lo), hi - 0.03(hi - lo), align=(:left, :top), color=:white, fontsize=16,
      text=@sprintf("r = %.3f\nrobust rms(F − ZODI/1.165) = %.4f MJy/sr\n%.1fM visits", cor(F, K), rrms(d), length(F) / 1e6))
Colorbar(fig[1:3, 3], hm, label="log₁₀ visits")
colsize!(fig.layout, 1, Relative(0.55))
save(joinpath(R, "figures", "12012026_F_vs_zodi.png"), fig, px_per_unit=1.2)
ax2.title = ""; save(joinpath(R, "figures", "12012026_F_vs_zodi_notitle.png"), fig, px_per_unit=1.2)
println("wrote figures/12012026_F_vs_zodi{,_notitle}.png")
