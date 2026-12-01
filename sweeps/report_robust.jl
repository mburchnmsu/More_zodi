# Robustness checks 2 and 3 (the user's go, Dec 1), seed 42, 5 folds, full sky, 10-epoch schedule with validation:
#   F    : step 1 reference, 14 inputs (chg_F_f*_s42_e10_all_v)
#   F12  : no S·x, S·y (check 2a)            F10 : also no n·J, S·J (check 2b)
#   F gap: 14 inputs, training days within 5 days of each test block's edges left out (check 3, chg_F_f*_s42_e10_all_v_g5)
# Needs only the run summaries in sweeps/results_change.   julia --project=. sweeps/report_robust.jl
using Serialization, Statistics, Printf
const RD = joinpath(normpath(joinpath(@__DIR__, "..")), "sweeps", "results_change")
arms = (("F (14 inputs, step 1)", "F", ""), ("F12: no S·x, S·y", "F12", ""), ("F10: also no n·J, S·J", "F10", ""),
        ("F, 5-day gap", "F", "_g5"))
println("arm                      fold:  F/(Z/1.165) per fold                 mean   test rms  closer   best epochs")
ref = Float64[]
for (lab, a, suf) in arms
    fs = [joinpath(RD, "chg_$(a)_f$(f)_s42_e10_all_v$(suf).jls") for f in 0:4]
    all(isfile, fs) || (println("$lab: missing ", count(!isfile, fs), " runs"); continue)
    rs = deserialize.(fs); q = [r.rms_net / r.rms_kelsall for r in rs]
    @printf("%-24s %s   %.3f  %.5f  %.1f%%   %s\n", lab, join([@sprintf("%.3f", x) for x in q], " "), mean(q),
            mean(r.rms_net for r in rs), 100mean(r.beat_kelsall for r in rs), join([r.best_ep for r in rs], ","))
    a == "F" && suf == "" && (global ref = q)
    isempty(ref) || a == "F" && suf == "" || @printf("%24s margin vs ZODI/1.165: %.0f%% (step 1 reference %.0f%%)\n", "", 100(1 - mean(q)), 100(1 - mean(ref)))
end
