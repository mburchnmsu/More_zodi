# Week 15 task 6 check (hub question 2a, Nov 29): is arm B's win over SPHEREx ZODI just ZODI's ×1.165 scale?
# SPHEREx ZODI = Kelsall × 1.165, and the measured time change matched Kelsall at ×~1.0 (Weeks 13–14), so ZODI's change
# may be ~16% too large. Re-scores ZODI on the same held-out visits with its change scaled by s:
#   s = 1 (as reported), s = 1/1.165 (plain Kelsall), s = fitted per fold on the TRAINING visits (least squares of the
#   cell-demeaned change c on the cell-demeaned ZODI change cz), against arm B and arm A (seed 42, saved test residuals).
# No new training.   julia --project=. sweeps/rescore_zodi_scale.jl
using Statistics, Printf
const R = normpath(joinpath(@__DIR__, "..")); RD = joinpath(R, "sweeps", "results_change"); D = joinpath(R, "data")
rrms(v) = (w = filter(isfinite, v); 1.4826 * median(abs.(w .- median(w))))
cols = filter(!isempty, readlines(joinpath(D, "tt_change_train.cols"))); nc = length(cols)
M = permutedims(reshape(reinterpret(Float32, read(joinpath(D, "tt_change_train.f32"))), nc, :))
cell = collect(reinterpret(Int64, read(joinpath(D, "tt_change_train.cell"))))
col(n) = Float64.(M[:, findfirst(==(n), cols)])
t, c, cz, lam = col("t_mid"), col("c"), col("cz"), col("lam")
blk = floor.(Int, (t .- minimum(t)) ./ 30.0)
starts = [1; findall(diff(cell) .!= 0) .+ 1]; stops = [starts[2:end] .- 1; length(cell)]
pool = Dict{String,Vector{Float64}}()
add!(k, v) = append!(get!(pool, k, Float64[]), v)
@printf("%-4s %-7s %-8s %-8s %-8s %-8s %-8s  %s\n", "fold", "s_fit", "B", "A", "Z×1", "Z/1.165", "Z×s_fit", "B closer than: Z×1  Z/1.165  Z×s_fit")
for f in 0:4
    istest = blk .% 5 .== f
    kc = [(a, b) for (a, b) in zip(starts, stops) if count(.!istest[a:b]) >= 3]
    # fitted scale on training visits only
    num = 0.0; den = 0.0
    for (a, b) in kc
        tr = (a:b)[.!istest[a:b]]; dc = c[tr] .- mean(c[tr]); dz = cz[tr] .- mean(cz[tr]); num += sum(dc .* dz); den += sum(dz .^ 2)
    end
    sfit = num / den
    rz(s) = reduce(vcat, [(r = c[a:b] .- s .* cz[a:b]; tr = .!istest[a:b]; r[istest[a:b]] .- median(r[tr])) for (a, b) in kc])
    Z1, Zk, Zf = rz(1.0), rz(1 / 1.165), rz(sfit)
    tb = [reshape(reinterpret(Float32, read(joinpath(RD, "chg_$(a)_f$(f)_s42_e300.test.f32"))), 8, :) for a in ("B", "A")]
    rB, rA = Float64.(tb[1][3, :]), Float64.(tb[2][3, :])
    @assert length(rB) == length(Z1) && maximum(abs.(Float64.(tb[1][4, :]) .- Z1)) < 1e-4
    cl(z) = 100mean(abs.(rB) .< abs.(z))
    @printf("%-4d %-7.3f %-8.5f %-8.5f %-8.5f %-8.5f %-8.5f  %5.1f%%   %5.1f%%   %5.1f%%\n", f, sfit, rrms(rB), rrms(rA),
            rrms(Z1), rrms(Zk), rrms(Zf), cl(Z1), cl(Zk), cl(Zf))
    add!("B", rB); add!("A", rA); add!("Z1", Z1); add!("Zk", Zk); add!("Zf", Zf)
end
B = pool["B"]
@printf("pooled %d visits: B %.5f, A %.5f, Z×1 %.5f, Z/1.165 %.5f, Z×s_fit %.5f MJy/sr\n", length(B), rrms(B), rrms(pool["A"]),
        rrms(pool["Z1"]), rrms(pool["Zk"]), rrms(pool["Zf"]))
@printf("B/Z: ×1 %.3f, /1.165 %.3f, fitted %.3f; B closer on %.1f%%, %.1f%%, %.1f%%\n", rrms(B) / rrms(pool["Z1"]),
        rrms(B) / rrms(pool["Zk"]), rrms(B) / rrms(pool["Zf"]), (100mean(abs.(B) .< abs.(pool[k])) for k in ("Z1", "Zk", "Zf"))...)
# question 2e: how many visits sit above 5.0 μm (the long edge of the band)?
@printf("visits with median λ > 5.00 μm: %.2f%%, > 5.01: %.2f%%; max %.3f μm\n", 100mean(lam .> 5.0), 100mean(lam .> 5.01), maximum(lam))
