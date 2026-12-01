# Per-visit table of the change (hub request, Dec 1), in the style of the Week 14 NEP table: arm F vs SPHEREx ZODI on
# held-out visits at the 3 cells of figures/12012026_F_vs_zodi (NEP, ecliptic, mid-latitude). Step 1 early-stopped runs,
# seed 42, 5 folds pooled; each model's value = c − its test residual = prediction + per-cell offset (as scored).
# The tall table has no Kelsall evaluation, so "≈ Kelsall" is ZODI/1.165. No training.
#   julia --project=. sweeps/report_fz_table.jl      (~45 GB: compute node)
using Statistics, Printf
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
const CELLS = (("NEP", 982989), ("ecliptic", 1878407), ("mid-latitude", 670634))
cols = filter(!isempty, readlines(joinpath(D, "tt_change_all.cols"))); nc = length(cols)
Mt = reshape(reinterpret(Float32, read(joinpath(D, "tt_change_all.f32"))), nc, :)
cell = reinterpret(Int64, read(joinpath(D, "tt_change_all.cell")))
col(n) = Float64.(Mt[findfirst(==(n), cols), :])
t, lam, c, cz, f5, z5 = col("t_mid"), col("lam"), col("c"), col("cz"), col("f5"), col("z5")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
want = Set(last.(CELLS)); rows = Dict{Int64,Vector{NTuple{8,Float64}}}()
for f in 0:4
    istest = blk .% 5 .== f; kk = Int[]; k1 = Float64[]
    for (a, b) in zip(starts, stops)
        tr = .!istest[a:b]; count(tr) >= 3 || continue
        te = istest[a:b]; any(te) || continue
        r = c[a:b] .- cz[a:b] ./ 1.165; append!(k1, r[te] .- median(r[tr])); append!(kk, (a:b)[te])
    end
    tb = reshape(reinterpret(Float32, read(joinpath(RD, "chg_F_f$(f)_s42_e10_all_v.test.f32"))), 8, :)
    @assert size(tb, 2) == length(kk)
    for (j, i) in enumerate(kk)
        cell[i] in want || continue
        push!(get!(rows, cell[i], NTuple{8,Float64}[]), (t[i], lam[i], c[i], c[i] - tb[4, j], c[i] - k1[j], c[i] - tb[3, j], f5[i], z5[i]))
    end
end
println("| location | MJD | λ (μm) | measured change | SPHEREx ZODI | ≈ Kelsall (ZODI/1.165) | arm F |")
println("|---|---|---|---|---|---|---|")
for (lab, cid) in CELLS
    v = sort(rows[cid]); tt = first.(v)
    if lab == "NEP"        # 8 visits evenly spaced over the mission (covers lows, rises and the peak)
        pick = unique([argmin(abs.(tt .- x)) for x in range(tt[1], tt[end], length=8)])
    else                   # one visit per burst of visits (bursts > 5 days apart), up to 3
        bs = [1; findall(diff(tt) .> 5) .+ 1]; pick = [b + (findnext(x -> x - tt[b] > 5, tt, b) === nothing ? 0 : 0) for b in bs][1:min(3, end)]
        pick = [bs[k] + div((k < length(bs) ? bs[k + 1] - 1 : length(tt)) - bs[k], 2) for k in 1:min(3, length(bs))]   # middle visit of each burst
    end
    for i in pick
        x = v[i]
        @printf("| %s | %.2f | %.3f | %.4f | %.4f | %.4f | %.4f |\n", lab, 60000 + x[1], x[2], x[3], x[4], x[5], x[6])
    end
    m = [x[3] for x in v]
    @printf("<!-- %s cell %d: %d held-out visits; rms vs measured: ZODI %.4f, ZODI/1.165 %.4f, F %.4f; median f5 %.4f, median z5 %.4f -->\n", lab, cid,
            length(v), sqrt(mean(([x[4] for x in v] .- m) .^ 2)), sqrt(mean(([x[5] for x in v] .- m) .^ 2)), sqrt(mean(([x[6] for x in v] .- m) .^ 2)),
            median([x[7] for x in v]), median([x[8] for x in v]))
end
