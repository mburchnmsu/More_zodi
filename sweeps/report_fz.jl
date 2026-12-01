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
T, C, F, K, Z, B, E, CL = Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Int64[]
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
    append!(B, tb[6, :]); append!(E, tb[7, :]); append!(CL, cell[kk])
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
    scatter!(ax, T[idx], F[idx], color=:deepskyblue, marker=:diamond, markersize=7)
    scatter!(ax, T[idx], K[idx], color=:darkorange, marker=:utriangle, markersize=7)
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

# ---- map of where arm F and ZODI disagree (hub request, Dec 1): Mollweide, ecliptic, 6° bins (≥ 50 visits), as slide 11.
# Per bin: robust rms ABOUT ZERO of the difference d = F's change − ZODI/1.165's change (1.4826 × median |d|, MJy/sr), so a
# bias between the two counts as disagreement; the plain rms is printed too. Same vs ZODI as published; and the fraction of
# visits where F is closer than ZODI/1.165 to the measured change.
rz(v) = 1.4826 * median(abs.(v))
eb, lb = -90:6:90, 0:6:360; NL, NB = length(lb) - 1, length(eb) - 1
binid = clamp.(floor.(Int, mod.(E, 360) ./ 6) .+ 1, 1, NL) .+ NL .* (clamp.(floor.(Int, (B .+ 90) ./ 6) .+ 1, 1, NB) .- 1)
ordb = sortperm(binid); bsrt = binid[ordb]
bstart = [1; findall(diff(bsrt) .!= 0) .+ 1]; bstop = [bstart[2:end] .- 1; length(bsrt)]
function binmap(fun)
    G = fill(NaN, NL, NB)
    for (a, b) in zip(bstart, bstop)
        b - a + 1 >= 50 || continue
        G[bsrt[a]] = fun(view(ordb, a:b))
    end
    G
end
function moll(lon, lat)
    λ = deg2rad(mod(lon + 180, 360) - 180); φ = deg2rad(lat); θ = φ
    if abs(φ) < π / 2 - 1e-9
        for _ in 1:50
            Δ = (2θ + sin(2θ) - π * sin(φ)) / (2 + 2cos(2θ)); θ -= Δ; abs(Δ) < 1e-12 && break
        end
    end
    (-2√2 / π * λ * cos(θ), √2 * sin(θ))
end
function inv_moll(x, y)
    abs(y) > √2 && return (NaN, NaN)
    θ = asin(y / √2); lon = -rad2deg(π * x / (2√2 * cos(θ)))
    abs(lon) > 180 && return (NaN, NaN)
    (lon, asind(clamp((2θ + sin(2θ)) / π, -1.0, 1.0)))
end
const XS, YS = range(-2√2, 2√2, length=900), range(-√2, √2, length=450)
function moll_raster(G)
    img = fill(NaN, length(XS), length(YS))
    for (j, y) in enumerate(YS), (i, x) in enumerate(XS)
        lon, lat = inv_moll(x, y); isnan(lon) && continue
        img[i, j] = G[clamp(floor(Int, mod(lon, 360) / 6) + 1, 1, NL), clamp(floor(Int, (lat + 90) / 6) + 1, 1, NB)]
    end
    img
end
function graticule!(ax)
    for lat in -60:30:60
        lines!(ax, [Point2f(moll(l, lat)...) for l in range(-179.999, 179.999, length=361)], color=(:white, lat == 0 ? 0.6 : 0.25),
               linewidth=lat == 0 ? 1.0 : 0.6)
    end
    for l in -120:60:120
        lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=(:white, 0.25), linewidth=0.6)
        text!(ax, Point2f(moll(l, 0)...), text="$(mod(l, 360))°", fontsize=11, color=(:white, 0.8), align=(:center, :bottom), offset=(0, 2))
    end
    for l in (-179.999, 179.999); lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=:white, linewidth=1); end
end
GDK = binmap(v -> rz(F[v] .- K[v])); GDZ = binmap(v -> rz(F[v] .- Z[v]))
GW = binmap(v -> mean(abs.(F[v] .- C[v]) .< abs.(K[v] .- C[v])))
GP = binmap(v -> sqrt(mean((F[v] .- K[v]) .^ 2)))
# Galactic latitude of each bin centre (ecliptic J2000 → equatorial → Galactic)
function gal_b(lon, lat)
    ε = deg2rad(23.4392911); x = [cosd(lat) * cosd(lon), cosd(lat) * sind(lon), sind(lat)]
    q = [1 0 0; 0 cos(ε) -sin(ε); 0 sin(ε) cos(ε)] * x
    Rg = [-0.0548755604 -0.8734370902 -0.4838350155; 0.4941094279 -0.4448296300 0.7469822445; -0.8676661490 -0.1980763734 0.4559837762]
    asind(clamp((Rg * q)[3], -1, 1))
end
good = findall(isfinite, GDK); vals = GDK[good]
p50, p95 = median(vals), quantile(vals, 0.95)
hot = good[GDK[good] .>= p95]
βc(I) = eb[I[2]] + 3; λc(I) = lb[I[1]] + 3
@printf("\nmap of robust rms(F − ZODI/1.165) over %d bins: median %.5f, 95th pct %.5f MJy/sr (plain rms: median %.5f, 95th %.5f); vs ZODI: median %.5f, 95th %.5f\n",
        length(good), p50, p95, median(GP[good]), quantile(GP[good], 0.95), median(filter(isfinite, GDZ)), quantile(filter(isfinite, GDZ), 0.95))
@printf("hot spots (top 5%%, %d bins): |β| ≤ 12° %.0f%% (all bins %.0f%%); |Galactic b| ≤ 15° %.0f%% (all bins %.0f%%); F closer than ZODI/1.165 there on %.1f%% of visits (median over hot bins; all bins %.1f%%)\n",
        length(hot), 100mean(abs(βc(I)) <= 12 for I in hot), 100mean(abs(βc(I)) <= 12 for I in good),
        100mean(abs(gal_b(λc(I), βc(I))) <= 15 for I in hot), 100mean(abs(gal_b(λc(I), βc(I))) <= 15 for I in good),
        100median(GW[hot]), 100median(GW[good]))
println("hot-spot bins (ecliptic λ, β; Galactic b; rms; F closer):")
for I in hot[sortperm(GDK[hot], rev=true)]
    @printf("  λ %3d°, β %+3d°; b %+4.0f°; %.4f; %.0f%%\n", λc(I), βc(I), gal_b(λc(I), βc(I)), GDK[I], 100GW[I])
end
cmax = quantile(vals, 0.99)
panels = ((GDK, "arm F vs ZODI/1.165", "robust rms of the difference (MJy/sr)", :magma, (0, cmax)),
          (GDZ, "arm F vs ZODI as published", "robust rms of the difference (MJy/sr)", :magma, (0, cmax)),
          (GW, "where arm F is closer to the data than ZODI/1.165", "fraction of visits", :RdBu, (0.2, 0.8)))
fig = Figure(size=(2100, 560)); maxs = Axis[]
for (k, (G, ttl, cl, cm, cr)) in enumerate(panels)
    local ax = Axis(fig[1, 2k - 1], title=ttl, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax); push!(maxs, ax)
    hm = heatmap!(ax, XS, YS, moll_raster(G), colormap=cm, colorrange=cr, nan_color=(:gray30, 1.0))
    graticule!(ax); Colorbar(fig[1, 2k], hm, label=cl, height=Relative(0.7))
end
save(joinpath(R, "figures", "12012026_F_vs_zodi_map.png"), fig, px_per_unit=1.2)
foreach(a -> a.title = "", maxs); save(joinpath(R, "figures", "12012026_F_vs_zodi_map_notitle.png"), fig, px_per_unit=1.2)
println("wrote figures/12012026_F_vs_zodi_map{,_notitle}.png")
