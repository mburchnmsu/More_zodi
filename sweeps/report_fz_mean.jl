# Backup C redone in the meeting (Dec 1, the user relaying Dr. Saydjari): the MEAN signed difference (not the robust rms)
# between arm F's change and ZODI's, per sky cell, at the native 6.9′ cells (HEALPix level 9) and at 0.92′ (level 6),
# plus a units check of the comparison. Same seed-42 early-stopped full-sky models and held-out visits as report_fz.jl.
#   level 9: one map per file (F − ZODI/1.165, F − ZODI), cells with ≥ MIN9 held-out visits (default 5)
#   level 6: 3 panels like Backup C (F − ZODI/1.165, F − ZODI, fraction of visits F is closer), pixels with ≥ 50 visits
#   julia --project=. sweeps/report_fz_mean.jl      (~45 GB: compute node)
#   → figures/12012026_F_zodi_mean9_{k,z}{,_notitle}.png, figures/12012026_F_zodi_mean6{,_notitle}.png
using Statistics, Printf, CairoMakie, Healpix
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const MIN9 = parse(Int, get(ENV, "FZ_MIN9", "5")); MIN6 = 50
const TABLE = get(ENV, "FZ_TABLE", "tt_change_all"); TAG = get(ENV, "FZ_TAG", "e10_all_v"); OUT = get(ENV, "FZ_OUT", "12012026_F_zodi")
# Dec 1 (2.5 μm band): FZ_TABLE=tt_change_all25 FZ_TAG=e10_all25_v FZ_OUT=12012026_F25_zodi
set_theme!(merge(Theme(fontsize=17), theme_black()))
cols = filter(!isempty, readlines(joinpath(D, "$TABLE.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "$TABLE.f32"))), nc, :)
cell = reinterpret(Int64, read(joinpath(D, "$TABLE.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, c, cz = col("t_mid"), col("c"), col("cz")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]

# ---------- units check ----------
# c and cz are both (value × (5/λ)^6.1 − the same pixel's median over time) on the same kept pixels, from the tall table's
# flux and zodi columns (both MJy/sr), so they share units by construction. Checks on the numbers:
f5, z5 = col("f5"), col("z5")
@printf("UNITS: median f5 %.4f, median z5 %.4f MJy/sr (z5/f5 median %.3f); c 1/50/99th pct %+.4f %+.4f %+.4f; cz %+.4f %+.4f %+.4f MJy/sr\n",
        median(f5), median(z5), median(z5 ./ f5), quantile(c, 0.01), median(c), quantile(c, 0.99), quantile(cz, 0.01), median(cz), quantile(cz, 0.99))
f5 = z5 = nothing
# slope of the cell-demeaned measured change on the cell-demeaned ZODI change: Kelsall-like ≈ 1/1.165 = 0.858; split at the
# qr2 → qr3 file boundary (MJD 61241) to check that no scale changes inside the tall table
for (lab, sel) in (("all", t -> true), ("before MJD 61241 (qr2 files)", t -> t < 1241), ("after MJD 61241 (qr3 files)", t -> t >= 1241))
    num = 0.0; den = 0.0
    for (a, b) in zip(starts, stops)
        k = [i for i in a:b if sel(t[i])]; length(k) >= 3 || continue
        dc = c[k] .- mean(c[k]); dz = cz[k] .- mean(cz[k]); num += sum(dc .* dz); den += sum(abs2, dz)
    end
    @printf("UNITS: slope of measured change on ZODI's change, %s: %.3f (1/1.165 = %.3f)\n", lab, num / den, 1 / 1.165)
end

C, F, K, Z, CL = Float64[], Float64[], Float64[], Float64[], Int64[]
for f in 0:4
    istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]; ks = Float64[]
    num = 0.0; den = 0.0                    # ZODI's scale fitted on this fold's training visits (as rescore_zodi_scale.jl)
    for (a, b) in zip(starts, stops)
        tr = (a:b)[.!istest[a:b]]; length(tr) >= 3 || continue
        dc = c[tr] .- mean(c[tr]); dz = cz[tr] .- mean(cz[tr]); num += sum(dc .* dz); den += sum(abs2, dz)
    end
    sfit = num / den
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
        r = c[a:b] .- sfit .* cz[a:b]; append!(ks, r[te] .- median(r[tr]))
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_$(TAG).test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk) && maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
    rr(v) = 1.4826 * median(abs.(v .- median(v)))
    @printf("fold %d: ZODI scale fitted on training visits %.3f; robust rms of held-out residual: F %.5f, ZODI/1.165 %.5f, ZODI × fit %.5f, ZODI %.5f MJy/sr\n",
            f, sfit, rr(Float64.(tb[3, :])), rr(k1), rr(ks), rr(Float64.(tb[4, :])))
    append!(C, c[kk]); append!(F, c[kk] .- tb[3, :]); append!(K, c[kk] .- k1); append!(Z, c[kk] .- tb[4, :]); append!(CL, cell[kk])
end
Mt = cell = t = c = cz = blk = nothing; GC.gc()
dK, dZ = F .- K, F .- Z
@printf("UNITS: all %d held-out visits: mean F − Z/1.165 %+.5f, F − Z %+.5f MJy/sr; mean |·| %.5f, %.5f; mean c %+.5f, F %+.5f, Z/1.165 %+.5f, Z %+.5f\n",
        length(F), mean(dK), mean(dZ), mean(abs.(dK)), mean(abs.(dZ)), mean(C), mean(F), mean(K), mean(Z))

# ---------- maps ----------
const ε = deg2rad(23.4392911)
const Req = [1 0 0; 0 cos(ε) -sin(ε); 0 sin(ε) cos(ε)]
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
function rastpix(lev, nx)
    hr = Healpix.Resolution(2^lev); XS = range(-2√2, 2√2, length=nx); YS = range(-√2, √2, length=nx ÷ 2)
    P = zeros(Int, length(XS), length(YS))
    for (j, y) in enumerate(YS), (i, x) in enumerate(XS)
        lon, lat = inv_moll(x, y); isnan(lon) && continue
        q = Req * [cosd(lat) * cosd(lon), cosd(lat) * sind(lon), sind(lat)]
        P[i, j] = Healpix.ang2pixNest(hr, acos(clamp(q[3], -1, 1)), mod(atan(q[2], q[1]), 2π))
    end
    XS, YS, P
end
raster(m, P) = [p == 0 ? NaN : m[p] for p in P]
function graticule!(ax)
    for lat in -60:30:60
        lines!(ax, [Point2f(moll(l, lat)...) for l in range(-179.999, 179.999, length=361)], color=(:black, lat == 0 ? 0.6 : 0.3), linewidth=lat == 0 ? 1.0 : 0.6)
    end
    for l in -120:60:120
        lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=(:black, 0.3), linewidth=0.6)
        text!(ax, Point2f(moll(l, 0)...), text="$(mod(l, 360))°", fontsize=11, color=(:black, 0.8), align=(:center, :bottom), offset=(0, 2))
    end
    for l in (-179.999, 179.999); lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=:white, linewidth=1); end
end
"""Per-pixel mean of each vector in vs (and the fraction F closer) at level lev; NaN below nmin visits."""
function pixmaps(lev, nmin)
    pix = (CL .>> (2 * (9 - lev))) .+ 1; o = sortperm(pix); ps = pix[o]
    s0 = [1; findall(diff(ps) .!= 0) .+ 1]; s1 = [s0[2:end] .- 1; length(ps)]
    np = 12 * 4^lev; MK, MZ, FW = fill(NaN, np), fill(NaN, np), fill(NaN, np); nshown = 0
    for (a, b) in zip(s0, s1)
        b - a + 1 >= nmin || continue
        v = view(o, a:b); p = ps[a]; nshown += 1
        MK[p] = mean(view(dK, v)); MZ[p] = mean(view(dZ, v)); FW[p] = mean(abs.(F[v] .- C[v]) .< abs.(K[v] .- C[v]))
    end
    @printf("level %d: %d pixels with visits, %d shown (≥ %d held-out visits, median %d); mean F − Z/1.165 per pixel: median %+.5f, |·| 50/95/99th %.5f %.5f %.5f; F − Z: median %+.5f, |·| 95th %.5f MJy/sr\n",
            lev, length(s0), nshown, nmin, median(s1 .- s0 .+ 1), median(filter(isfinite, MK)), quantile(abs.(filter(isfinite, MK)), 0.5),
            quantile(abs.(filter(isfinite, MK)), 0.95), quantile(abs.(filter(isfinite, MK)), 0.99), median(filter(isfinite, MZ)), quantile(abs.(filter(isfinite, MZ)), 0.95))
    MK, MZ, FW
end
# level 6, 3 panels (Backup C layout); one shared symmetric range for both difference panels
MK, MZ, FW = pixmaps(6, MIN6); XS, YS, P = rastpix(6, 900)
cr = quantile(abs.(filter(isfinite, [MK; MZ])), 0.99)
panels = ((MK, "mean of arm F − ZODI/1.165", "mean difference (MJy/sr)", Reverse(:RdBu), (-cr, cr)),
          (MZ, "mean of arm F − ZODI as published", "mean difference (MJy/sr)", Reverse(:RdBu), (-cr, cr)),
          (FW, "where arm F is closer to the data than ZODI/1.165", "fraction of visits", :RdBu, (0.2, 0.8)))
fig = Figure(size=(2100, 560)); maxs = Axis[]
for (k, (G, ttl, cl, cm, crr)) in enumerate(panels)
    local ax = Axis(fig[1, 2k - 1], title=ttl, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax); push!(maxs, ax)
    local hm = heatmap!(ax, XS, YS, raster(G, P), colormap=cm, colorrange=crr, nan_color=(:gray40, 1.0))
    graticule!(ax); Colorbar(fig[1, 2k], hm, label=cl, height=Relative(0.7))
end
save(joinpath(R, "figures", "$(OUT)_mean6.png"), fig, px_per_unit=1.2)
foreach(a -> a.title = "", maxs); save(joinpath(R, "figures", "$(OUT)_mean6_notitle.png"), fig, px_per_unit=1.2)
println("wrote figures/$(OUT)_mean6{,_notitle}.png")
# level 9: native 6.9′ cells, one map per file, raster 3200 px wide (≈ 1 raster pixel per cell at the ecliptic)
MK, MZ, FW = pixmaps(9, MIN9); XS, YS, P = rastpix(9, 3200)
cr = quantile(abs.(filter(isfinite, [MK; MZ])), 0.99)
for (G, tag, ttl) in ((MK, "k", "mean of arm F − ZODI/1.165 per 6.9′ cell"), (MZ, "z", "mean of arm F − ZODI as published per 6.9′ cell"))
    local fig = Figure(size=(2900, 1450), fontsize=26)
    local ax = Axis(fig[1, 1], title=ttl, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax)
    local hm = heatmap!(ax, XS, YS, raster(G, P), colormap=Reverse(:RdBu), colorrange=(-cr, cr), nan_color=(:gray40, 1.0))
    graticule!(ax); Colorbar(fig[1, 2], hm, label="mean difference (MJy/sr); grey: < $MIN9 held-out visits", height=Relative(0.6))
    save(joinpath(R, "figures", "$(OUT)_mean9_$tag.png"), fig, px_per_unit=1.1)
    ax.title = ""; save(joinpath(R, "figures", "$(OUT)_mean9_$(tag)_notitle.png"), fig, px_per_unit=1.1)
    println("wrote figures/$(OUT)_mean9_$tag{,_notitle}.png")
end
