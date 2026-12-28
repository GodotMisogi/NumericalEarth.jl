# %%
# ==============================================================================
# Forward runs against saved gradients along uniform directions (`fd_scan` stages with `fd_directions`), one
# panel per direction: the change of the objective per unit of forcing at every step size, from the +h, the −h
# and both runs, with each gradient's gᵀd as a horizontal line. A correct gradient is the limit at step zero.
#
#   julia --project=adjoint/plots adjoint/plot_fd_steps.jl adjoint/configs/plot_fd_steps_<config>.json
#
# Config keys (paths relative to adjoint/):
#   results    results files holding the same `fd_scan` directions at different steps
#   panels     [[label in the files, panel title, number of ones in the direction], ...]
#   gradients  [[name in `fd_compare`, a gradient's results file, or "" for the scan's own gradient, legend label], ...],
#              at most 3; a results file is summed over the scan's `fd_directions` file
#   xlabel, ylabel, title, output
# ==============================================================================

using CairoMakie
using JLD2
using JSON

P = JSON.parsefile(ARGS[1])
files = [jldopen(f -> (scan = Dict(k => f["fd_scan"][k] for k in keys(f["fd_scan"])),
                       compare = Dict(k => Dict(l => f["fd_compare"][k][l] for l in keys(f["fd_compare"][k]))
                                      for k in keys(f["fd_compare"])),
                       directions = f["config"]["fd_directions"]),
                 joinpath(@__DIR__, path)) for path in P["results"]]

# gᵀd of a saved gradient along a normalized direction file, as the scan computes it.
function saved_slope(gradient_path, direction_path)
    return jldopen(joinpath(@__DIR__, gradient_path)) do g
        jldopen(joinpath(@__DIR__, direction_path)) do d
            names = filter(startswith("gradient_"), keys(d))
            sum(sum(Float64.(g[n]) .* d[n]) for n in names) / sqrt(sum(sum(abs2, d[n]) for n in names))
        end
    end
end

# %%
##### Figure

ink, muted = colorant"#222222", colorant"#8a8986"
colors = [colorant"#257de0", colorant"#f47230", colorant"#00b894"]

fig = Figure(size = (640 * length(P["panels"]), 600), fontsize = 16)
for (column, (label, title, n_ones)) in enumerate(P["panels"])
    unit = sqrt(n_ones)   # d is normalized, so h = step × √n_ones
    rows = sort(reduce(vcat, [file.scan[label].rows for file in files]); by = r -> r.h)
    step = [r.h / unit for r in rows]
    plus = [r.Δplus for r in rows] ./ step
    minus = [-r.Δminus for r in rows] ./ step
    central = (plus .+ minus) ./ 2

    ax = Axis(fig[1, column]; title, titlealign = :left, limits = ((0, 1.1 * maximum(step)), nothing),
              xticks = (step, string.(round.(step; digits = 3))), xlabel = P["xlabel"],
              ylabel = column == 1 ? P["ylabel"] : "", xgridvisible = false, ygridcolor = (:black, 0.07),
              topspinevisible = false, rightspinevisible = false)
    for ((name, gradient_label), color) in zip(P["gradients"], colors)
        gd = isempty(name) ? files[1].scan[label].gd :
             endswith(name, ".jld2") ? saved_slope(name, files[1].directions[label]) : files[1].compare[name][label]
        hlines!(ax, [gd * unit]; color, linewidth = 2.5, label = gradient_label)
    end
    scatter!(ax, step, plus; color = muted, marker = :utriangle, markersize = 13, label = "forward runs, +step")
    scatter!(ax, step, minus; color = muted, marker = :dtriangle, markersize = 13, label = "forward runs, −step")
    scatterlines!(ax, step, central; color = ink, linewidth = 2, markersize = 12, label = "forward runs, both sides")
    for (s, p) in zip(step, plus)
        isfinite(p) || text!(ax, s, minus[findfirst(==(s), step)]; text = "+step run: NaN", color = ink,
                             align = (:right, :center), offset = (-12, 0), fontsize = 13)
    end
    column == 1 && Legend(fig[2, 1:length(P["panels"])], ax; orientation = :horizontal, nbanks = 2, framevisible = false)
end
Label(fig[0, :], P["title"]; fontsize = 19, font = :bold)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
