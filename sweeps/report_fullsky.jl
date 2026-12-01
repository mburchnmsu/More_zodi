# Week 15 task 6, full sky (the user's go, Nov 29): arm F (14 inputs, no δ̂, no λ), 100 epochs, 5 folds × 2 seeds,
# on the whole-sky table data/tt_change_all.* (Colibrí job 3018). Scored like report_change.jl against SPHEREx ZODI
# as published and ZODI/1.165 (≈ Kelsall). Arm A on the full sky was not run (the user, Nov 29: report round 49 instead).
# Needs sweeps/results_change/chg_F_f*_s*_e100_all.jls, the seed-42 *.test.f32 and data/tt_change_all.*  (~40 GB RAM:
# run on a compute node, pipeline/cluster/report_fullsky_colibri.sbatch)
#   julia --project=. sweeps/report_fullsky.jl
#   → figures/11292026_fullsky_F_{folds,maps,lambda,epochs}{,_notitle}.png
# Nov 30: FS_TAG / FS_OUT select other runs, e.g. the step 1 early-stopped runs (array 3057, 10-epoch schedule chosen by
# validation):  FS_TAG=e10_all_v FS_OUT=11302026_fullsky_Fv julia --project=. sweeps/report_fullsky.jl
using Serialization, Statistics, Printf, CairoMakie
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const TAG = get(ENV, "FS_TAG", "e100_all"); const OUT = get(ENV, "FS_OUT", "11292026_fullsky_F")
const TABLE = get(ENV, "FS_TABLE", "tt_change_all")   # Dec 1: tt_change_all25 for the 2.5 μm band
const FIG = joinpath(R, "figures"); mkpath(FIG)
rrms(v) = (w = filter(isfinite, v); length(w) < 20 ? NaN : 1.4826 * median(abs.(w .- median(w))))
const KS = 1 / 1.165
set_theme!(merge(Theme(fontsize=17), theme_black()))

# 1. per-run table
runs = [deserialize(joinpath(RD, f)) for f in sort(readdir(RD)) if occursin(Regex("^chg_F_f\\d_s\\d+_$(TAG)\\.jls\$"), f)]
const VAL = hasproperty(runs[1], :best_ep)
println("fold seed  net      ZODI     ZODI/1.165  closer(ZODI)  closer(Z/1.165)  best-epoch test rms  minutes")
for r in sort(runs, by=r -> (r.fold, r.seed))
    b = argmin([h.test for h in r.hist])
    @printf("%d    %d    %.5f  %.5f  %.5f     %.1f%%         %.1f%%           %.5f (ep %d)        %.0f\n", r.fold, r.seed, r.rms_net,
            r.rms_zodi, r.rms_kelsall, 100r.beat, 100r.beat_kelsall, r.hist[b].test, r.hist[b].ep, r.minutes)
end
for (k, s) in ((:rms_net, "net"), (:rms_zodi, "ZODI"), (:rms_kelsall, "ZODI/1.165"))
    v = [getfield(r, k) for r in runs]; @printf("mean over %d runs: %s %.5f (range %.5f–%.5f)\n", length(v), s, mean(v), extrema(v)...)
end
@printf("net / (ZODI/1.165) = %.3f; net / ZODI = %.3f\n", mean(r.rms_net / r.rms_kelsall for r in runs), mean(r.rms_net / r.rms_zodi for r in runs))

"""Save `fig` as NAME.png and NAME_notitle.png (axis titles blanked, for slides)."""
function save_two(fig, name, axs; ppu=1.5)
    save(joinpath(FIG, "$name.png"), fig, px_per_unit=ppu)
    old = [a.title[] for a in axs]; foreach(a -> a.title = "", axs)
    save(joinpath(FIG, "$(name)_notitle.png"), fig, px_per_unit=ppu)
    foreach(((a, o),) -> a.title = o, zip(axs, old))
end

# 2. figure: test rms vs epoch for every run (25-epoch checkpoints)
fig = Figure(size=(900, 500))
ax = Axis(fig[1, 1], xlabel="epoch", ylabel="held-out robust rms (MJy/sr)", title="Full sky, arm F: held-out error during training")
for r in runs
    lines!(ax, [h.ep for h in r.hist], [h.test for h in r.hist], color=r.seed == 42 ? :tomato : :gold, linewidth=1.5)
    VAL && scatter!(ax, [r.best_ep], [r.hist[r.best_ep].test], color=:white, markersize=8)   # epoch kept (best validation)
end
hlines!(ax, [mean(r.rms_kelsall for r in runs)], color=:darkorange, linestyle=:dash)
hlines!(ax, [mean(r.rms_zodi for r in runs)], color=:deepskyblue, linestyle=:dash)
Legend(fig[2, 1], [LineElement(color=:tomato), LineElement(color=:gold), LineElement(color=:darkorange, linestyle=:dash),
                   LineElement(color=:deepskyblue, linestyle=:dash)],
       ["arm F, seed 42 (one line per fold)", "arm F, seed 43", "ZODI/1.165 (mean of folds)", "ZODI as published"],
       orientation=:horizontal, nbanks=2, framevisible=false)
save_two(fig, "$(OUT)_epochs", [ax])

# 3. figure: per fold
fig = Figure(size=(900, 500))
ax = Axis(fig[1, 1], xlabel="held-out fold (30-day blocks, index mod 5)", ylabel="robust rms of the change residual (MJy/sr)",
          title="Full sky: arm F vs SPHEREx ZODI, held-out visits")
scatter!(ax, [r.fold + (r.seed == 42 ? -0.1 : 0.1) for r in runs], [r.rms_net for r in runs], color=:firebrick, marker=:diamond,
         markersize=12, label="arm F (14 inputs), 2 seeds")
z = sort(unique([(r.fold, r.rms_zodi, r.rms_kelsall) for r in runs]))
scatter!(ax, first.(z), getindex.(z, 2), color=:deepskyblue, marker=:hline, markersize=28, label="SPHEREx ZODI as published")
scatter!(ax, first.(z), getindex.(z, 3), color=:darkorange, marker=:hline, markersize=28, label="ZODI / 1.165 (≈ Kelsall)")
ylims!(ax, 0, nothing)
Legend(fig[2, 1], ax, orientation=:horizontal, nbanks=2, framevisible=false)
save_two(fig, "$(OUT)_folds", [ax])

# 4. pooled seed-42 test rows over the 5 folds, plus ZODI/1.165 (rows = test visits of cells with ≥ 3 training visits)
cols = filter(!isempty, readlines(joinpath(D, "$TABLE.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "$TABLE.f32"))), nc, :)          # cols × rows (no copy)
cell = reinterpret(Int64, read(joinpath(D, "$TABLE.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, lam, c, cz = col("t_mid"), col("lam"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
P = Dict(k => Float32[] for k in (:t, :lam, :rF, :rZ, :rK, :elat, :elon))
for f in 0:4
    istest = blk .% 5 .== f
    nk = 0
    rK = Float32[]; kk = Int[]
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- KS .* cz[a:b]; append!(rK, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_$(TAG).test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk) "fold $f: $(size(tb, 2)) test rows vs $(length(kk)) selected"
    @assert maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
    append!(P[:t], t[kk]); append!(P[:lam], lam[kk]); append!(P[:rF], tb[3, :]); append!(P[:rZ], tb[4, :]); append!(P[:rK], rK)
    append!(P[:elat], tb[6, :]); append!(P[:elon], tb[7, :])
    @printf("fold %d: %d test rows, ZODI/1.165 %.5f\n", f, length(kk), rrms(rK))
end
t = lam = c = cz = nothing; GC.gc()
rF, rZ, rK = P[:rF], P[:rZ], P[:rK]
@printf("pooled %d test visits (seed 42): robust rms F %.5f, ZODI %.5f, ZODI/1.165 %.5f; F closer than ZODI on %.1f%%, than ZODI/1.165 on %.1f%%\n",
        length(rF), rrms(rF), rrms(rZ), rrms(rK), 100mean(abs.(rF) .< abs.(rZ)), 100mean(abs.(rF) .< abs.(rK)))

# 5. figure: Mollweide maps (ecliptic, λ = 0° at the centre, increasing to the left; 6° bins, ≥ 50 visits)
eb, lb = -90:6:90, 0:6:360; NL, NB = length(lb) - 1, length(eb) - 1
binid = clamp.(floor.(Int, P[:elon] ./ 6) .+ 1, 1, NL) .+ NL .* (clamp.(floor.(Int, (P[:elat] .+ 90) ./ 6) .+ 1, 1, NB) .- 1)
ord = sortperm(binid); bs = binid[ord]
bstart = [1; findall(diff(bs) .!= 0) .+ 1]; bstop = [bstart[2:end] .- 1; length(bs)]
function binmap(fun)
    G = fill(NaN, NL, NB)
    for (a, b) in zip(bstart, bstop)
        b - a + 1 >= 50 || continue
        G[bs[a]] = fun(view(ord, a:b))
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
GF, GZ, GK = binmap(v -> rrms(rF[v])), binmap(v -> rrms(rZ[v])), binmap(v -> rrms(rK[v]))
GWK = binmap(v -> mean(abs.(rF[v]) .< abs.(rK[v])))
panels = ((GF, "arm F: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (log2.(GF ./ GZ), "log₂(arm F / ZODI as published): blue = network better", :RdBu, (1, -1)),
          (GZ, "ZODI as published: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (log2.(GF ./ GK), "log₂(arm F / (ZODI/1.165)): blue = network better", :RdBu, (1, -1)),
          (GK, "ZODI/1.165: robust rms (MJy/sr)", :viridis, (0, 0.03)),
          (GWK, "fraction of visits where arm F beats ZODI/1.165", :RdBu, (0.2, 0.8)))
fig = Figure(size=(1500, 1180)); axs = Axis[]
for (k, (G, ttl, cm, cr)) in enumerate(panels)
    r, cc = (k - 1) ÷ 2 + 1, 2((k - 1) % 2) + 1
    local ax = Axis(fig[r, cc], title=ttl, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax); push!(axs, ax)
    hm = heatmap!(ax, XS, YS, moll_raster(G), colormap=cr[1] > cr[2] ? Reverse(cm) : cm, colorrange=(min(cr...), max(cr...)),
                  nan_color=(:gray30, 1.0))
    graticule!(ax); Colorbar(fig[r, cc + 1], hm, height=Relative(0.75))
end
save_two(fig, "$(OUT)_maps", axs; ppu=1.2)
fb(A, Bm) = (a = vec(A); b = vec(Bm); ok = isfinite.(a) .& isfinite.(b); 100mean(a[ok] .< b[ok]))
@printf("6° bins with ≥ 50 visits (%d): arm F lower rms than ZODI in %.1f%%, than ZODI/1.165 in %.1f%%; F closer than ZODI/1.165 on > 50%% of visits in %.1f%%\n",
        count(isfinite, GF), fb(GF, GZ), fb(GF, GK), 100mean(filter(isfinite, GWK) .> 0.5))
# where F loses to ZODI/1.165: ecliptic latitude and longitude of those bins
lose = findall(isfinite.(GF) .& isfinite.(GK) .& (GF .> GK))
@printf("bins where F loses to ZODI/1.165: %d; |β| ≤ 12° for %.0f%% of them\n", length(lose),
        isempty(lose) ? NaN : 100mean(abs.(eb[[I[2] for I in lose]] .+ 3) .<= 12))

# 6. figure: residual vs wavelength and vs time
fig = Figure(size=(1200, 500)); axs = Axis[]
for (k, (x, xl, w)) in enumerate(((P[:lam], "median wavelength of the visit's pixels (μm)", 0.01f0), (P[:t], "time (MJD − 60000)", 10f0)))
    e = minimum(x):w:maximum(x) + w; xc = Float64[]; mb = Float64[]; mz = Float64[]; mk = Float64[]; sb = Float64[]; sk = Float64[]
    ib = clamp.(floor.(Int, (x .- minimum(x)) ./ w) .+ 1, 1, length(e) - 1); o = sortperm(ib); ibs = ib[o]
    s0 = [1; findall(diff(ibs) .!= 0) .+ 1]; s1 = [s0[2:end] .- 1; length(ibs)]
    for (a, b) in zip(s0, s1)
        b - a + 1 >= 200 || continue
        v = view(o, a:b); i = ibs[a]
        push!(xc, (e[i] + e[i + 1]) / 2); push!(mb, median(rF[v])); push!(mz, median(rZ[v])); push!(mk, median(rK[v]))
        push!(sb, rrms(rF[v])); push!(sk, rrms(rK[v]))
    end
    local ax = Axis(fig[1, k], xlabel=xl, ylabel="change residual (MJy/sr)", title=k == 1 ? "residual vs wavelength" : "residual vs time")
    push!(axs, ax)
    band!(ax, xc, mb .- sb, mb .+ sb, color=(:tomato, 0.2)); lines!(ax, xc, mb, color=:tomato, label="arm F median ± robust rms")
    lines!(ax, xc, mk, color=:darkorange, label="ZODI/1.165 median ± robust rms")
    lines!(ax, xc, mk .- sk, color=:darkorange, linestyle=:dash); lines!(ax, xc, mk .+ sk, color=:darkorange, linestyle=:dash)
    lines!(ax, xc, mz, color=:deepskyblue, label="ZODI as published, median"); hlines!(ax, 0, color=:white, linewidth=0.5)
    k == 1 && vlines!(ax, 5.01, color=:gray70, linestyle=:dot)
    @printf("%s: |median| F ≤ %.5f, ZODI ≤ %.5f, ZODI/1.165 ≤ %.5f MJy/sr\n", k == 1 ? "vs λ" : "vs time",
            maximum(abs.(mb)), maximum(abs.(mz)), maximum(abs.(mk)))
end
Legend(fig[2, 1:2], axs[1], orientation=:horizontal, framevisible=false)
save_two(fig, "$(OUT)_lambda", axs)
println("wrote figures/$(OUT)_{epochs,folds,maps,lambda}{,_notitle}.png")
