# %%
# ==============================================================================
# Predicted time of the checkpointed gradient against the number of checkpoints, from a checkpoint_sweep.jl results
# file: one stacked bar per number (reverse passes, checkpoint restores and stores, recomputed forward pieces, and the
# benchmark's unaccounted time), the total without the copies, and the measured gradient.
#
#   julia --project=adjoint/plots adjoint/plot_checkpoint_sweep.jl adjoint/configs/plot_checkpoint_sweep.json
#
# Config keys (paths relative to adjoint/): sweep (results file), title, output.
# ==============================================================================

using CairoMakie
using JLD2
using JSON

config_path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "configs", "plot_checkpoint_sweep.json")
P = JSON.parsefile(config_path)
sweep = load(joinpath(@__DIR__, P["sweep"]))
checkpoints = sweep["checkpoints"]
bars = eachindex(checkpoints)

# %%
##### Figure

parts = ["reverse passes" => sweep["reverse"], "checkpoint restores" => sweep["restore"],
         "checkpoint stores" => sweep["store"], "recomputed forward pieces" => sweep["forward"],
         "other (measured)" => fill(sweep["unaccounted"], length(bars))]
colors = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#eda100", colorant"#b5b5b5"]
total = sum(last, parts)
without_copies = sweep["reverse"] .+ sweep["forward"] .+ sweep["unaccounted"]
host_gib = checkpoints .* sweep["checkpoint_bytes"] ./ 2^30

fig = Figure(size = (900, 500), fontsize = 17)
ax = Axis(fig[1, 1]; xlabel = "checkpoints (and the memory they take)", ylabel = "gradient time (s)", title = P["title"],
          xticks = (bars, ["$c\n$(round(Int, g)) GiB" for (c, g) in zip(checkpoints, host_gib)]),
          xgridvisible = false, limits = (nothing, (0, 1.12 * maximum(total))))
for (n, (_, seconds)) in enumerate(parts)
    barplot!(ax, bars, seconds; offset = sum(last, parts[1:n-1]; init = zero(seconds)), color = colors[n],
             strokecolor = :white, strokewidth = 1.5, width = 0.7)
end
scatterlines!(ax, bars, without_copies; color = :gray15, linewidth = 2, markersize = 11, marker = :diamond)
measured = findfirst(==(sweep["measured_checkpoints"]), checkpoints)
labels = [n == measured ? "measured\n$(round(Int, t))" : string(round(Int, t)) for (n, t) in zip(bars, total)]
text!(ax, bars, total; text = labels, align = (:center, :bottom), offset = (0, 3), fontsize = 15)

segments = [PolyElement(color = color) for color in reverse(colors)]
line = [LineElement(color = :gray15, linewidth = 2), MarkerElement(color = :gray15, marker = :diamond, markersize = 11)]
Legend(fig[1, 2], [segments; [line]], [reverse(first.(parts)); "total without the copies"]; framevisible = false)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
