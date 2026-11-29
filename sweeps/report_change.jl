# Week 15 task 6 report: the change-only geometric network (sweeps/train_change.jl, Colibrí job 1274) against SPHEREx ZODI,
# both as published and divided by 1.165 (≈ Kelsall; SPHEREx ZODI = Kelsall × 1.165 plus 1–2% geometric terms, Week 14; Kelsall matches the measured change; hub question Nov 29).
# Needs sweeps/results_change/chg_{A,B}_f*_s*_e300.jls (the 20 stride-32 runs) and the seed-42 *.test.f32, plus
# data/tt_change_train.* (each test row's wavelength and the ZODI change cz, which the test files do not carry: the test
# rows are, in table order, the test visits of the cells with ≥ 3 training visits, exactly as train_change.jl selects them).
#   julia --project=. sweeps/report_change.jl
#   → figures/11292026_task6_{folds,maps,lambda}.png and *_notitle.png copies (Nov 29: Mollweide maps, ZODI/1.165 added)
using Serialization, Statistics, Printf, CairoMakie
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const FIG = joinpath(R, "figures")
rrms(v) = (w = filter(isfinite, v); length(w) < 20 ? NaN : 1.4826 * median(abs.(w .- median(w))))
const KS = 1 / 1.165                                     # ZODI → Kelsall scale
set_theme!(merge(Theme(fontsize=17), theme_black()))      # dark, like the deck and the earlier Week 13–15 figures

# 1. per-run table (stride-32 runs only)
runs = [deserialize(joinpath(RD, f)) for f in sort(readdir(RD)) if occursin(r"^chg_[AB]_f\d_s\d+_e300\.jls$", f)]
println("arm fold seed   net      ZODI     none     closer")
for r in sort(runs, by=r -> (r.arm, r.fold, r.seed))
    @printf("%s   %d    %d   %.5f  %.5f  %.5f  %.1f%%\n", r.arm, r.fold, r.seed, r.rms_net, r.rms_zodi, r.rms_none, 100r.beat)
end

# 2. pooled test rows over the 5 folds (seed 42; each visit is a test row in exactly one fold), plus ZODI/1.165
cols = filter(!isempty, readlines(joinpath(D, "tt_change_train.cols"))); nc = length(cols)
M = permutedims(reshape(reinterpret(Float32, read(joinpath(D, "tt_change_train.f32"))), nc, :))
cell = collect(reinterpret(Int64, read(joinpath(D, "tt_change_train.cell"))))
col(n) = Float64.(M[:, findfirst(==(n), cols)])
t, lam, c, cz = col("t_mid"), col("lam"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
P = Dict(k => Float64[] for k in (:t, :lam, :rB, :rA, :rZ, :rK, :elat, :elon))
foldK = Float64[]
for f in 0:4
    istest = blk .% 5 .== f
    kc = [(a, b) for (a, b) in zip(starts, stops) if count(.!istest[a:b]) >= 3]
    k = reduce(vcat, [collect(a:b)[istest[a:b]] for (a, b) in kc])
    rK = reduce(vcat, [(r = c[a:b] .- KS .* cz[a:b]; r[istest[a:b]] .- median(r[.!istest[a:b]])) for (a, b) in kc])
    tb = [reshape(reinterpret(Float32, read(joinpath(RD, "chg_$(a)_f$(f)_s42_e300.test.f32"))), 8, :) for a in ("B", "A")]
    @assert size(tb[1], 2) == size(tb[2], 2) == length(k) "fold $f: $(size(tb[1], 2)) test rows vs $(length(k)) selected"
    @assert maximum(abs.(tb[1][1, :] .- t[k])) < 1e-3
    append!(P[:t], t[k]); append!(P[:lam], lam[k]); append!(P[:rB], tb[1][3, :]); append!(P[:rA], tb[2][3, :])
    append!(P[:rZ], tb[1][4, :]); append!(P[:rK], rK); append!(P[:elat], tb[1][6, :]); append!(P[:elon], tb[1][7, :])
    push!(foldK, rrms(rK))
end
rB, rA, rZ, rK = P[:rB], P[:rA], P[:rZ], P[:rK]
@printf("pooled %d test visits: robust rms B %.5f, A %.5f, ZODI %.5f, ZODI/1.165 %.5f; B closer than ZODI on %.1f%%, than ZODI/1.165 on %.1f%%\n",
        length(rB), rrms(rB), rrms(rA), rrms(rZ), rrms(rK), 100mean(abs.(rB) .< abs.(rZ)), 100mean(abs.(rB) .< abs.(rK)))

"""Save `fig` as NAME.png with the axis titles, and NAME_notitle.png with the given axes' titles blanked (for slides)."""
function save_two(fig, name, axs; ppu=1.5)
    save(joinpath(FIG, "$name.png"), fig, px_per_unit=ppu)
    old = [a.title[] for a in axs]; foreach(a -> a.title = "", axs)
    save(joinpath(FIG, "$(name)_notitle.png"), fig, px_per_unit=ppu)
    foreach(((a, o),) -> a.title = o, zip(axs, old))
end

# 3. figure: per fold
fig = Figure(size=(900, 500))
ax = Axis(fig[1, 1], xlabel="held-out fold (30-day blocks, index mod 5)", ylabel="robust rms of the change residual (MJy/sr)",
          title="Task 6: change-only network vs SPHEREx ZODI, held-out visits")
for (a, cl, m, o) in (("A", :gray50, :circle, -0.15), ("B", :firebrick, :diamond, 0.15))
    rs = filter(r -> r.arm == a, runs)
    scatter!(ax, [r.fold + o for r in rs], [r.rms_net for r in rs], color=cl, marker=m, markersize=12,
             label=a == "A" ? "arm A (card): n·S, n·z, S·z, S·S" : "arm B: A + n·v, S·v, z·v")
end
z = sort(unique([(r.fold, r.rms_zodi) for r in runs]))
scatter!(ax, first.(z), last.(z), color=:deepskyblue, marker=:hline, markersize=28, label="SPHEREx ZODI as published")
scatter!(ax, 0:4, foldK, color=:darkorange, marker=:hline, markersize=28, label="ZODI / 1.165 (≈ Kelsall)")
ylims!(ax, 0, 0.03)
Legend(fig[2, 1], ax, orientation=:horizontal, nbanks=2, framevisible=false)
save_two(fig, "11292026_task6_folds", [ax])

# 4. figure: Mollweide sky maps (ecliptic; λ = 0° at the centre, increasing to the left as on the sky; 6° bins)
eb, lb = -90:6:90, 0:6:360
function binmap(fun)
    G = fill(NaN, length(lb) - 1, length(eb) - 1)
    il = clamp.(floor.(Int, P[:elon] ./ 6) .+ 1, 1, length(lb) - 1); ib = clamp.(floor.(Int, (P[:elat] .+ 90) ./ 6) .+ 1, 1, length(eb) - 1)
    idx = Dict{Tuple{Int,Int},Vector{Int}}()
    for i in eachindex(il); push!(get!(idx, (il[i], ib[i]), Int[]), i); end
    for ((i, j), v) in idx; length(v) >= 50 && (G[i, j] = fun(v)); end
    G
end
function moll(lon, lat)                                   # same convention as elongation_map.jl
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
        img[i, j] = G[clamp(floor(Int, mod(lon, 360) / 6) + 1, 1, length(lb) - 1), clamp(floor(Int, (lat + 90) / 6) + 1, 1, length(eb) - 1)]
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
GB, GZ, GK = binmap(v -> rrms(rB[v])), binmap(v -> rrms(rZ[v])), binmap(v -> rrms(rK[v]))
GWK = binmap(v -> mean(abs.(rB[v]) .< abs.(rK[v])))
panels = ((GB, "arm B: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (log2.(GB ./ GZ), "log₂(arm B / ZODI as published): blue = network better", :RdBu, (1, -1)),
          (GZ, "ZODI as published: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (log2.(GB ./ GK), "log₂(arm B / (ZODI/1.165)): blue = network better", :RdBu, (1, -1)),
          (GK, "ZODI/1.165: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (GWK, "fraction of visits where arm B beats ZODI/1.165", :RdBu, (0.2, 0.8)))
fig = Figure(size=(1500, 1180)); axs = Axis[]
for (k, (G, ttl, cm, cr)) in enumerate(panels)
    r, cc = (k - 1) ÷ 2 + 1, 2((k - 1) % 2) + 1
    local ax = Axis(fig[r, cc], title=ttl, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax); push!(axs, ax)
    hm = heatmap!(ax, XS, YS, moll_raster(G), colormap=cr[1] > cr[2] ? Reverse(cm) : cm, colorrange=(min(cr...), max(cr...)),
                  nan_color=(:gray30, 1.0))
    graticule!(ax); Colorbar(fig[r, cc + 1], hm, height=Relative(0.75))
end
save_two(fig, "11292026_task6_maps", axs; ppu=1.2)
fb(A, Bm) = (a = vec(A); b = vec(Bm); ok = isfinite.(a) .& isfinite.(b); 100mean(a[ok] .< b[ok]))
@printf("6° bins with ≥ 50 visits: arm B lower rms than ZODI in %.1f%%, than ZODI/1.165 in %.1f%%; B closer than ZODI/1.165 on > 50%% of visits in %.1f%%\n",
        fb(GB, GZ), fb(GB, GK), 100mean(filter(isfinite, GWK) .> 0.5))

# 5. figure: residual vs wavelength and vs time (checks the single (5/λ)^6.1 scaling and the time blocks)
fig = Figure(size=(1200, 500)); axs = Axis[]
for (k, (x, xl, w)) in enumerate(((P[:lam], "median wavelength of the visit's pixels (μm)", 0.01),
                                  (P[:t], "time (MJD − 60000)", 10.0)))
    e = minimum(x):w:maximum(x) + w; xc = Float64[]; mb = Float64[]; mz = Float64[]; mk = Float64[]; sb = Float64[]; sk = Float64[]
    for i in 1:length(e) - 1
        v = findall(e[i] .<= x .< e[i + 1]); length(v) < 200 && continue
        push!(xc, (e[i] + e[i + 1]) / 2); push!(mb, median(rB[v])); push!(mz, median(rZ[v])); push!(mk, median(rK[v]))
        push!(sb, rrms(rB[v])); push!(sk, rrms(rK[v]))
    end
    local ax = Axis(fig[1, k], xlabel=xl, ylabel="change residual (MJy/sr)", title=k == 1 ? "residual vs wavelength" : "residual vs time")
    push!(axs, ax)
    band!(ax, xc, mb .- sb, mb .+ sb, color=(:tomato, 0.2)); lines!(ax, xc, mb, color=:tomato, label="arm B median ± robust rms")
    lines!(ax, xc, mk, color=:darkorange, label="ZODI/1.165 median ± robust rms")
    lines!(ax, xc, mk .- sk, color=:darkorange, linestyle=:dash); lines!(ax, xc, mk .+ sk, color=:darkorange, linestyle=:dash)
    lines!(ax, xc, mz, color=:deepskyblue, label="ZODI as published, median"); hlines!(ax, 0, color=:white, linewidth=0.5)
    k == 1 && vlines!(ax, 5.01, color=:gray70, linestyle=:dot)
    k == 1 && @printf("vs λ (%.2f–%.2f μm): |median| B ≤ %.5f, ZODI ≤ %.5f, ZODI/1.165 ≤ %.5f MJy/sr\n",
                      extrema(xc)..., maximum(abs.(mb)), maximum(abs.(mz)), maximum(abs.(mk)))
end
Legend(fig[2, 1:2], axs[1], orientation=:horizontal, framevisible=false)
save_two(fig, "11292026_task6_lambda", axs)
println("wrote figures/11292026_task6_{folds,maps,lambda}{,_notitle}.png")
