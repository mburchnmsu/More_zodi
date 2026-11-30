# Diagram of the full-sky train / validation / test split (Week 15 task 6, Nov 29) for the meeting deck:
# 30-day blocks along the mission, test = blocks with index mod 5 == fold, validation = days 14–16 of every training block.
#   julia --project=. sweeps/split_diagram.jl  → figures/11292026_split_diagram{,_notitle}.png
using CairoMakie
const R = normpath(joinpath(@__DIR__, ".."))
set_theme!(merge(Theme(fontsize=17), theme_black()))
T0, T1, B = 60789.75, 61295.0, 30.0                      # first and last exposure (MJD), block length (days)
nb = ceil(Int, (T1 - T0) / B)
ctrain, cval, ctest = RGBf(0.30, 0.55, 0.85), RGBf(1.0, 0.80, 0.20), RGBf(0.90, 0.35, 0.30)
fig = Figure(size=(1300, 560))
ax = Axis(fig[1, 1], xlabel="mission time (days since the first exposure, MJD 60790)", yticks=(0:4, ["fold $f" for f in 0:4]),
          yreversed=true, title="Train / validation / test split along the mission (30-day blocks)")
for f in 0:4, k in 0:nb - 1
    a, b = k * B, min((k + 1) * B, T1 - T0)
    if k % 5 == f
        poly!(ax, Rect(a, f - 0.35, b - a, 0.7), color=ctest, strokecolor=:black, strokewidth=1)
    else
        poly!(ax, Rect(a, f - 0.35, b - a, 0.7), color=ctrain, strokecolor=:black, strokewidth=1)
        b - a > 14 && poly!(ax, Rect(a + 14, f - 0.35, min(3, b - a - 14), 0.7), color=cval)
    end
end
xlims!(ax, -5, T1 - T0 + 5); hidespines!(ax, :t, :r)
Legend(fig[2, 1], [PolyElement(color=ctrain), PolyElement(color=cval), PolyElement(color=ctest)],
       ["training (fit): the loss sees these", "validation: days 14–16 of every training block, picks the epoch",
        "test: every 5th block, scored once at the end"], orientation=:horizontal, framevisible=false)
save(joinpath(R, "figures", "11292026_split_diagram.png"), fig, px_per_unit=1.5)
ax.title = ""; save(joinpath(R, "figures", "11292026_split_diagram_notitle.png"), fig, px_per_unit=1.5)
println("$nb blocks; wrote figures/11292026_split_diagram{,_notitle}.png")
