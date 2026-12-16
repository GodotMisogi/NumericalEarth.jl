# %%
# ==============================================================================
# Finite differences against the adjoint along the gradient: Δf / (h gᵀd) at each step size h of the Taylor check
# saved by test_omip_adjoint.jl (`taylor`), for several results files, with ratios from forward runs made elsewhere
# along the same gradients. A gradient that matches its finite differences sits at 1.
#
#   julia --project=adjoint/plots adjoint/plot_taylor_check.jl adjoint/configs/plot_taylor_<config>.json
#
# Config keys (paths relative to adjoint/):
#   runs    [[results file, label], ...]
#   scans   optional [[label, run, [[h, ratio], ...]], ...]: ratios from forward runs along the gradient of the
#           `run`-th results file, drawn in that run's color with diamonds
#   output  the image to write
#   title   figure title
#   ylims   optional
# ==============================================================================

using CairoMakie
using JLD2
using JSON

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_taylor_check.jl <config.json>")
P = JSON.parsefile(config_path)

# %%
# Step sizes and Δf / (h gᵀd) of a results file's Taylor rows.
function taylor_ratios(path)
    taylor = jldopen(f -> f["taylor"], path)
    return [r.h for r in taylor.rows], [r.Δf / (r.h * taylor.gd) for r in taylor.rows]
end

# %%
##### Figure

colors = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#eda100", colorant"#e87ba4"]
fig = Figure(size = (980, 560), fontsize = 15)
ax = Axis(fig[1, 1]; title = P["title"], titlealign = :left, xscale = log10,
          xlabel = "step size h along the normalized gradient (m/s)",
          ylabel = "finite difference ÷ adjoint,  Δf / (h gᵀd)",
          xgridcolor = RGBAf(0, 0, 0, 0.08), ygridcolor = RGBAf(0, 0, 0, 0.08))
hlines!(ax, [0, 1]; color = :gray55, linewidth = 1)
for (n, (path, label)) in enumerate(P["runs"])
    h, ratio = taylor_ratios(joinpath(@__DIR__, path))
    scatterlines!(ax, h, ratio; color = colors[n], label, linewidth = 2, markersize = 12,
                  strokecolor = :white, strokewidth = 1.5)
end
for (label, run, points) in get(P, "scans", [])
    scatterlines!(ax, Float64.(first.(points)), Float64.(last.(points)); color = colors[run], label, linewidth = 2,
                  linestyle = :dash, marker = :diamond, markersize = 13, strokecolor = :white, strokewidth = 1.5)
end
haskey(P, "ylims") && ylims!(ax, P["ylims"]...)
Legend(fig[1, 2], ax; framevisible = false, labelsize = 13)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
