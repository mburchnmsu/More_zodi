# Week 15 task 6, step 1 (the user's go, Nov 29): full-sky arm F with early stopping on a validation split (days 14–16 of
# every training block), 10- and 30-epoch schedules, 5 folds × 2 seeds (Colibrí array 3057). The schedule is chosen by
# the mean VALIDATION error over the 10 runs only; the test numbers of the chosen schedule are then reported.
# Needs only the run summaries sweeps/results_change/chg_F_f*_s*_e{10,30}_<TABLE>_v.jls.
#   julia --project=. sweeps/report_val.jl [TABLE=all]      (all = level 9; all8 = level 8, step 2)
using Serialization, Statistics, Printf
const RD = joinpath(normpath(joinpath(@__DIR__, "..")), "sweeps", "results_change")
TAB = length(ARGS) >= 1 ? ARGS[1] : "all"
runs = [deserialize(joinpath(RD, f)) for f in sort(readdir(RD)) if occursin(Regex("^chg_F_f\\d_s\\d+_e(10|30)_$(TAB)_v\\.jls\$"), f)]
println("$(length(runs)) runs (table $TAB)")
sched = sort(unique(r.epochs for r in runs))
for e in sched
    rs = sort(filter(r -> r.epochs == e, runs), by=r -> (r.fold, r.seed))
    println("\n$e-epoch schedule:\nfold seed  best ep / ran   val      test     ZODI/1.165  ZODI     F/(Z/1.165)  closer vs Z/1.165, Z")
    for r in rs
        @printf("%d    %d    %3d / %3d       %.5f  %.5f  %.5f     %.5f  %.3f        %.1f%%  %.1f%%\n", r.fold, r.seed, r.best_ep,
                length(r.hist), r.rms_val, r.rms_net, r.rms_kelsall, r.rms_zodi, r.rms_net / r.rms_kelsall, 100r.beat_kelsall, 100r.beat)
    end
    @printf("mean: val %.5f, test %.5f, ZODI/1.165 %.5f, ZODI %.5f; F/(Z/1.165) %.3f, F/Z %.3f; closer %.1f%% / %.1f%%; best epochs %s\n",
            mean(r.rms_val for r in rs), mean(r.rms_net for r in rs), mean(r.rms_kelsall for r in rs), mean(r.rms_zodi for r in rs),
            mean(r.rms_net / r.rms_kelsall for r in rs), mean(r.rms_net / r.rms_zodi for r in rs), 100mean(r.beat_kelsall for r in rs),
            100mean(r.beat for r in rs), join(sort([r.best_ep for r in rs]), ","))
end
mv = Dict(e => mean(r.rms_val for r in runs if r.epochs == e) for e in sched)
best = argmin(mv)
println("\nchosen by mean validation error: $best-epoch schedule (", join(["$e: $(round(mv[e], digits=6))" for e in sched], ", "), ")")
