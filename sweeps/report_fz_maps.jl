# Three sky maps of arm F (hub request, Dec 1): same seed-42 early-stopped full-sky models as report_fz.jl (job 3673).
#  (1) signed difference arm F − ZODI/1.165 per HEALPix pixel (level 6, nside 64, 0.92°): median over held-out visits of
#      (F's change − ZODI/1.165's change), each from the model whose training left out that visit's block (as report_fz.jl);
#      grey = fewer than MINV held-out visits. Red-white-blue, symmetric range.
#  (2) arm F's predicted change on the sky at 4 dates: the 5 fold models (mean) evaluated on every level-6 pixel with the
#      ephemeris of the nearest exposure. The loss only fixes the change up to a per-pixel constant, so each pixel's map is
#      relative to its own median prediction over the mission's dates (every 2 days) — the same definition as c (flux minus
#      the pixel's mission median). Pixels where any input is outside its training range (0.1–99.9 %) at that date are grey:
#      the network has never seen that geometry; and pixels whose Sun elongation is outside the visits' 0.5–99.5 % range
#      (SPHEREx only looks near 90° from the Sun; the marginal ranges alone let through 70–140°).
#  (3) the same snapshots in a Sun-referenced frame: ecliptic longitude minus the Sun's longitude, Sun at the centre.
#   julia --project=. sweeps/report_fz_maps.jl     (~45 GB: compute node)  → figures/12012026_F_{minus_zodi_hpx,zodi_sky,zodi_sunframe}{,_notitle}.png
using Serialization, Statistics, Printf, CairoMakie, Healpix, Flux, DelimitedFiles
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const LEV = parse(Int, get(ENV, "FZ_LEVEL", "6")); MINV = parse(Int, get(ENV, "FZ_MINV", "50"))
const NS = 2^LEV; HR = Healpix.Resolution(NS); NPIX = 12NS^2
set_theme!(merge(Theme(fontsize=17), theme_black()))
cols = filter(!isempty, readlines(joinpath(D, "tt_change_all.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "tt_change_all.f32"))), nc, :)
cell = reinterpret(Int64, read(joinpath(D, "tt_change_all.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, c, cz = col("t_mid"), col("c"), col("cz")
tmin, tmax = extrema(t)
res0 = deserialize(joinpath(RD, "chg_F_f0_s42_e10_all_v.jls")); FEATS = res0.feats
rng_lo = Dict(f => quantile(col(f), 0.001) for f in FEATS); rng_hi = Dict(f => quantile(col(f), 0.999) for f in FEATS)
elg = acosd.(clamp.(-col("n·S") ./ sqrt.(col("S·S")), -1, 1)); EL = (quantile(elg, 0.005), quantile(elg, 0.995))   # Sun elongation of the observed visits
@printf("Sun elongation of the visits: 0.5/50/99.5th pct %.1f %.1f %.1f deg\n", EL[1], median(elg), EL[2]); elg = nothing
blk = floor.(Int, (t .- tmin) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
F, K, CL = Float64[], Float64[], Int64[]
for f in 0:4
    istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_e10_all_v.test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk) && maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
    append!(F, c[kk] .- tb[3, :]); append!(K, c[kk] .- k1); append!(CL, cell[kk])
end
Mt = cell = t = c = cz = blk = nothing; GC.gc()

# ---------- geometry helpers ----------
const ε = deg2rad(23.4392911)
const Req = [1 0 0; 0 cos(ε) -sin(ε); 0 sin(ε) cos(ε)]          # ecliptic → equatorial
eclvec(lon, lat) = [cosd(lat) * cosd(lon), cosd(lat) * sind(lon), sind(lat)]
function ecl2pix(lon, lat)                                          # 1-based nested level-LEV pixel
    q = Req * eclvec(lon, lat); Healpix.ang2pixNest(HR, acos(clamp(q[3], -1, 1)), mod(atan(q[2], q[1]), 2π))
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
"""Raster → pixel index (0 outside the ellipse) for a map whose longitude is ecliptic lon − off (off = Sun's lon for the Sun frame)."""
function rastpix(off=0.0)
    P = zeros(Int, length(XS), length(YS))
    for (j, y) in enumerate(YS), (i, x) in enumerate(XS)
        lon, lat = inv_moll(x, y); isnan(lon) || (P[i, j] = ecl2pix(lon + off, lat))
    end
    P
end
raster(m, P) = [p == 0 ? NaN : m[p] for p in P]
function graticule!(ax; labels=true)
    for lat in -60:30:60
        lines!(ax, [Point2f(moll(l, lat)...) for l in range(-179.999, 179.999, length=361)], color=(:black, lat == 0 ? 0.6 : 0.3), linewidth=lat == 0 ? 1.0 : 0.6)
    end
    for l in -120:60:120
        lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=(:black, 0.3), linewidth=0.6)
        labels && text!(ax, Point2f(moll(l, 0)...), text="$(mod(l, 360))°", fontsize=11, color=(:black, 0.8), align=(:center, :bottom), offset=(0, 2))
    end
    for l in (-179.999, 179.999); lines!(ax, [Point2f(moll(l, b)...) for b in -90:0.5:90], color=:white, linewidth=1); end
end

# ---------- (1) signed difference map ----------
sh = 2 * (9 - LEV); pix = (CL .>> sh) .+ 1                       # level-9 nested (0-based) → level-LEV parent (1-based)
for lv in (5, 6, 7)                                               # coverage at neighbouring levels, to justify the choice
    cnt = zeros(Int, 12 * 4^lv); for p in CL; cnt[(p >> (2 * (9 - lv))) + 1] += 1; end
    obs = count(>(0), cnt)
    @printf("level %d (nside %d): %d pixels with visits, %.1f%% of them ≥ %d visits, median %d visits\n", lv, 2^lv, obs, 100count(>=(MINV), cnt) / obs, MINV, median(cnt[cnt .> 0]))
end
d = F .- K; o = sortperm(pix); ps = pix[o]
s0 = [1; findall(diff(ps) .!= 0) .+ 1]; s1 = [s0[2:end] .- 1; length(ps)]
DM = fill(NaN, NPIX); NV = zeros(Int, NPIX)
for (a, b) in zip(s0, s1)
    NV[ps[a]] = b - a + 1; b - a + 1 >= MINV && (DM[ps[a]] = median(view(d, view(o, a:b))))
end
good = filter(isfinite, DM); cr = quantile(abs.(good), 0.99)
@printf("(1) level %d: %d pixels shown (≥ %d held-out visits), %d grey with fewer; median of the signed median %+.5f, |median| 50/95/99th pct %.5f %.5f %.5f MJy/sr; %.0f%% of pixels F > ZODI/1.165\n",
        LEV, length(good), MINV, count(>(0), NV) - length(good), median(good), quantile(abs.(good), 0.5), quantile(abs.(good), 0.95), cr, 100mean(good .> 0))
P0 = rastpix()
fig = Figure(size=(1300, 680))
ax = Axis(fig[1, 1], title="arm F − ZODI/1.165: median over held-out visits (HEALPix nside $NS)", aspect=DataAspect())
hidedecorations!(ax); hidespines!(ax)
hm = heatmap!(ax, XS, YS, raster(DM, P0), colormap=Reverse(:RdBu), colorrange=(-cr, cr), nan_color=(:gray40, 1.0))
graticule!(ax)
Colorbar(fig[1, 2], hm, label="arm F − ZODI/1.165 change (MJy/sr)", height=Relative(0.7))
save(joinpath(R, "figures", "12012026_F_minus_zodi_hpx.png"), fig, px_per_unit=1.2)
ax.title = ""; save(joinpath(R, "figures", "12012026_F_minus_zodi_hpx_notitle.png"), fig, px_per_unit=1.2)
println("wrote figures/12012026_F_minus_zodi_hpx{,_notitle}.png")
F = K = CL = d = pix = o = ps = nothing; GC.gc()

# ---------- (2)/(3) arm F's prediction on the full grid ----------
models = map(0:4) do f
    r = deserialize(joinpath(RD, "chg_F_f$(f)_s42_e10_all_v.jls"))
    m = Chain(Dense(length(FEATS) => 64, gelu), Dense(64 => 64, gelu), Dense(64 => 32, gelu), Dense(32 => 16, gelu), Dense(16 => 1))
    Flux.loadmodel!(m, r.state); (m=m, μ=r.μ, σ=r.σ, sc=r.sc)
end
eph, hdr = readdlm(joinpath(D, "tt_change_ephem.csv"), ',', header=true); hdr = vec(String.(hdr))
ec(n) = Float64.(eph[:, findfirst(==(n), hdr)]); et = ec("t_mid") .- 60000
eo = sortperm(et); et = et[eo]; EV = Dict(n => ec(n)[eo] for n in ("Sx", "Sy", "Sz", "vx", "vy", "vz", "Jx", "Jy", "Jz", "Mx", "My", "Mz"))
Nv = zeros(3, NPIX)                                                # pixel centres, ecliptic unit vectors
for p in 1:NPIX
    θ, φ = Healpix.pix2angNest(HR, p); q = [sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)]; Nv[:, p] = Req' * q
end
"""Arm F (mean of the 5 fold models) on every pixel at time tt (MJD − 60000); NaN where an input is outside its training range."""
function predict_sky(tt)
    k = searchsortedfirst(et, tt); k = k > length(et) ? length(et) : (k > 1 && tt - et[k-1] < et[k] - tt ? k - 1 : k)
    S = [EV["Sx"][k], EV["Sy"][k], EV["Sz"][k]]; v = [EV["vx"][k], EV["vy"][k], EV["vz"][k]]; v ./= sqrt(sum(abs2, v))
    J = [EV["Jx"][k], EV["Jy"][k], EV["Jz"][k]]; Mo = [EV["Mx"][k], EV["My"][k], EV["Mz"][k]]
    nS = vec(S' * Nv); nv = vec(v' * Nv); nJ = vec(J' * Nv); nM = vec(Mo' * Nv); o1 = ones(NPIX)
    fv = Dict("n·S" => nS, "n·z" => Nv[3, :], "S·z" => S[3] .* o1, "S·S" => sum(abs2, S) .* o1, "n·v" => nv, "S·v" => (S' * v) .* o1,
              "z·v" => v[3] .* o1, "n·x" => Nv[1, :], "n·y" => Nv[2, :], "S·x" => S[1] .* o1, "S·y" => S[2] .* o1, "n·J" => nJ,
              "S·J" => (S' * J) .* o1, "n·M" => nM)
    X = reduce(hcat, [fv[f] for f in FEATS])
    el = acosd.(clamp.(-nS ./ sqrt(sum(abs2, S)), -1, 1)); ok = EL[1] .<= el .<= EL[2]
    for (j, f) in enumerate(FEATS); ok .&= rng_lo[f] .<= X[:, j] .<= rng_hi[f]; end
    p = zeros(NPIX)
    for m in models; p .+= Float64.(vec(m.m(Float32.(((X .- m.μ') ./ m.σ')')))) .* m.sc; end
    p ./= length(models); p[.!ok] .= NaN
    p, mod(atand(-S[2], -S[1]), 360), abs(et[k] - tt)                 # prediction, Sun's ecliptic longitude, ephemeris offset (d)
end
dates = collect(range(tmin, tmax, step=2.0)); PP = Matrix{Float32}(undef, NPIX, length(dates))
for (i, tt) in enumerate(dates); PP[:, i] = predict_sky(tt)[1]; end
inr = isfinite.(PP); nin = vec(sum(inr, dims=2))
base = [nin[p] >= 3 ? median(PP[p, inr[p, :]]) : NaN for p in 1:NPIX]
@printf("(2) %d dates every 2 d; per date %.1f%% of the sky inside the training ranges (median); %.1f%% of pixels have ≥ 3 in-range dates\n",
        length(dates), 100median(vec(mean(inr, dims=1))), 100mean(nin .>= 3))
snaps = [800.0, 891.0, 982.0, 1073.0]                              # quarter-year steps through the first mission year
maps = map(snaps) do tt
    p, ls, dt = predict_sky(tt); m = p .- base
    @printf("  MJD %d: Sun at ecliptic λ %.1f°, nearest exposure %.2f d away; %.1f%% of sky in range; change 1/50/99th pct %+.4f %+.4f %+.4f MJy/sr\n",
            60000 + tt, ls, dt, 100mean(isfinite, m), quantile(filter(isfinite, m), 0.01), median(filter(isfinite, m)), quantile(filter(isfinite, m), 0.99))
    (tt=tt, m=m, ls=ls)
end
allv = reduce(vcat, [filter(isfinite, s.m) for s in maps]); c2 = (quantile(allv, 0.01), quantile(allv, 0.99))
for (frame, fn, ttl0) in (("ecl", "12012026_F_zodi_sky", "arm F's predicted zodi change, ecliptic coordinates"),
                          ("sun", "12012026_F_zodi_sunframe", "arm F's predicted zodi change seen from Earth (Sun at centre)"))
    local fig = Figure(size=(1700, 900)); axs = Axis[]; local hm
    for (k, s) in enumerate(maps)
        P = frame == "ecl" ? P0 : rastpix(s.ls)
        local ax = Axis(fig[(k - 1) ÷ 2 + 1, (k - 1) % 2 + 1], title=@sprintf("MJD %d", 60000 + s.tt), aspect=DataAspect())
        hidedecorations!(ax); hidespines!(ax); push!(axs, ax)
        hm = heatmap!(ax, XS, YS, raster(s.m, P), colormap=:viridis, colorrange=c2, nan_color=(:gray30, 1.0))
        graticule!(ax)
        sx = frame == "ecl" ? s.ls : 0.0
        scatter!(ax, [Point2f(moll(sx, 0)...)], color=:yellow, markersize=16, strokecolor=:black, strokewidth=1)
        text!(ax, Point2f(moll(sx, 0)...), text="Sun", color=:yellow, fontsize=13, align=(:center, :top), offset=(0, -10))
    end
    Colorbar(fig[1:2, 3], hm, label="predicted change from the pixel's mission median (MJy/sr)", height=Relative(0.6))
    sup = Label(fig[0, 1:2], ttl0 * (frame == "sun" ? " (longitude = ecliptic λ − Sun's λ)" : ""), fontsize=20)
    save(joinpath(R, "figures", "$fn.png"), fig, px_per_unit=1.2)
    delete!(sup); trim!(fig.layout); save(joinpath(R, "figures", "$(fn)_notitle.png"), fig, px_per_unit=1.2)    # panel dates kept: they're labels
    println("wrote figures/$fn{,_notitle}.png")
end
