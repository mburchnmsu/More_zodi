# Week 15 task 6, step 2 (the user's go, Nov 29): cell size 6.9′ (level 9, data/tt_change_all.*) vs 13.7′ (level 8,
# data/tt_change_all8.*, re-extracted with realdata/tt_change.py TTC_CELL=8). Both arm F with step 1's validation split,
# stopping rule and chosen schedule; only the cell size differs. Compared by the network / ZODI ratio at each size (raw
# rms falls at 13.7′ just from averaging more pixels), and the residual variance is split into pixel noise and the rest:
#   var(residual) = a / n_kept + b,  fitted over bins of n_kept (pixels kept in the cell for that exposure), per size and
#   per model; a = pixel-noise term, b = the part that does not average down with more pixels (should agree across sizes).
# Uses the seed-42 test residuals of the 5 folds (pooled) and the tables for n_kept and ZODI's change. ~50 GB: Colibrí.
#   julia --project=. sweeps/report_cellsize.jl EPOCHS        → figures/11302026_cellsize_noise{,_notitle}.png
using Serialization, Statistics, Printf, CairoMakie
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
E = parse(Int, ARGS[1])
rrms(v) = (w = filter(isfinite, v); length(w) < 20 ? NaN : 1.4826 * median(abs.(w .- median(w))))
set_theme!(merge(Theme(fontsize=17), theme_black()))
out = Dict{String,Any}()
for (tab, lab) in (("all", "6.9′ (level 9)"), ("all8", "13.7′ (level 8)"))
    runs = [deserialize(joinpath(RD, "chg_F_f$(f)_s$(s)_e$(E)_$(tab)_v.jls")) for f in 0:4 for s in (42, 43)]
    @printf("%s: mean of 10 runs F %.5f, ZODI/1.165 %.5f, ZODI %.5f; F/(Z/1.165) %.3f, F/Z %.3f; best epochs %s\n", lab,
            mean(r.rms_net for r in runs), mean(r.rms_kelsall for r in runs), mean(r.rms_zodi for r in runs),
            mean(r.rms_net / r.rms_kelsall for r in runs), mean(r.rms_net / r.rms_zodi for r in runs), join([r.best_ep for r in runs], ","))
    cols = filter(!isempty, readlines(joinpath(D, "tt_change_$tab.cols"))); nc = length(cols)
    Mt = reshape(reinterpret(Float32, read(joinpath(D, "tt_change_$tab.f32"))), nc, :)
    cell = reinterpret(Int64, read(joinpath(D, "tt_change_$tab.cell")))
    col(n) = Float64.(Mt[findfirst(==(n), cols), :])
    t, c, cz, nk = col("t_mid"), col("c"), col("cz"), col("n_kept")
    blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
    starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
    rF, rZ, rK, N = Float64[], Float64[], Float64[], Float64[]
    for f in 0:4
        istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]
        for (a, b) in zip(starts, stops)
            tr = .!istest[a:b]; count(tr) >= 3 || continue
            te = istest[a:b]; any(te) || continue
            r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
        end
        tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_e$(E)_$(tab)_v.test.f32"))), 8, :)
        @assert size(tb, 2) == length(kk) && maximum(abs.(tb[1, :] .- t[kk])) < 1e-3
        append!(rF, tb[3, :]); append!(rZ, tb[4, :]); append!(rK, k1); append!(N, nk[kk])
    end
    # robust variance per n_kept bin (log-spaced), then weighted least squares var = a/n + b
    e = exp.(range(log(20), log(maximum(N) + 1), length=25))
    xs, vF, vK, vZ, w = Float64[], Float64[], Float64[], Float64[], Float64[]
    for i in 1:length(e) - 1
        v = findall(e[i] .<= N .< e[i + 1]); length(v) < 2000 && continue
        push!(xs, 1 / median(N[v])); push!(vF, rrms(rF[v])^2); push!(vK, rrms(rK[v])^2); push!(vZ, rrms(rZ[v])^2); push!(w, length(v))
    end
    fitab(y) = (A = hcat(xs, ones(length(xs))) .* sqrt.(w); A \ (y .* sqrt.(w)))
    ab = Dict("F" => fitab(vF), "Z/1.165" => fitab(vK), "Z" => fitab(vZ))
    println("  bins (1/n, visits, share, var F, fit F, var Z/1.165, fit Z/1.165):")
    for i in eachindex(xs)
        @printf("    %.2e  %9d  %5.1f%%  %.3e %.3e  %.3e %.3e\n", xs[i], w[i], 100w[i] / sum(w), vF[i], ab["F"][1] * xs[i] + ab["F"][2],
                vK[i], ab["Z/1.165"][1] * xs[i] + ab["Z/1.165"][2])
    end
    for (k, (a, b)) in ab
        @printf("  %-8s a = %.3e (MJy/sr)² pixel, b = %.3e (MJy/sr)² → floor √b = %.5f MJy/sr; noise share at median n_kept %.0f: %.0f%%\n",
                k, a, b, sqrt(max(b, 0)), median(N), 100 * (a / median(N)) / (a / median(N) + b))
    end
    @printf("  pooled seed 42: F %.5f, Z/1.165 %.5f, Z %.5f; F/(Z/1.165) floor ratio √(b_F/b_K) = %.3f\n", rrms(rF), rrms(rK), rrms(rZ),
            sqrt(max(ab["F"][2], 0) / max(ab["Z/1.165"][2], eps())))
    out[tab] = (lab=lab, xs=xs, vF=vF, vK=vK, vZ=vZ, ab=ab)
    Mt = cell = nothing; GC.gc()
end
# colour = model (arm F light blue, ZODI/1.165 orange); marker + line style = cell size. Lines are the fits var = a/n + b
# (weighted least squares in variance, weights = visits per bin, so the many-pixel bins that hold most visits dominate).
const CF, CK = :deepskyblue, :darkorange
fig = Figure(size=(1000, 600))
ax = Axis(fig[1, 1], xlabel="1 / pixels kept in the cell", ylabel="variance of the change residual ((MJy/sr)²)", xscale=log10, yscale=log10,
          title="Residual variance vs pixels per cell: pixel noise (slope) and floor")
for (tab, mk, ls) in (("all", :circle, :solid), ("all8", :utriangle, :dash))
    o = out[tab]
    for (y, k, cl) in ((o.vF, "F", CF), (o.vK, "Z/1.165", CK))
        scatter!(ax, o.xs, y, color=cl, marker=mk, markersize=10)
        a, b = o.ab[k]; xx = range(extrema(o.xs)..., length=50); lines!(ax, xx, a .* xx .+ b, color=cl, linestyle=ls, linewidth=2)
    end
end
Legend(fig[2, 1], [[MarkerElement(color=CF, marker=:rect, markersize=14)], [MarkerElement(color=CK, marker=:rect, markersize=14)],
                   [MarkerElement(color=:white, marker=:circle), LineElement(color=:white, linestyle=:solid)],
                   [MarkerElement(color=:white, marker=:utriangle), LineElement(color=:white, linestyle=:dash)]],
       ["arm F", "ZODI/1.165", "6.9′ cells (level 9): binned ●, fit a/n + b solid", "13.7′ cells (level 8): binned ▲, fit a/n + b dashed"],
       orientation=:horizontal, nbanks=2, framevisible=false)
save(joinpath(R, "figures", "11302026_cellsize_noise.png"), fig, px_per_unit=1.5)
ax.title = ""; save(joinpath(R, "figures", "11302026_cellsize_noise_notitle.png"), fig, px_per_unit=1.5)
println("wrote figures/11302026_cellsize_noise{,_notitle}.png")
