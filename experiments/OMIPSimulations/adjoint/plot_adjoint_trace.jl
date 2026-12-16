# %%
# ==============================================================================
# Growth of the adjoint during the reverse sweep: the largest prognostic adjoint (u, v, T, S, η) at each traced
# state, against the model day of that state, for several traced results files of test_omip_adjoint.jl
# (`adjoint_trace_every`). The sweep runs from the right (end of the window) to the left. A curve stops where
# the adjoint is no longer finite.
#
#   julia --project=adjoint/plots adjoint/plot_adjoint_trace.jl adjoint/configs/plot_adjoint_trace.json
#
# Config keys (paths relative to adjoint/): runs ([[results file, label], ...]), output; optional ylims,
# legend_position ("lt", "rb", ...) and panels ([[title, [traced field, ...]], ...]: one panel per entry with the
# largest adjoint among its fields, e.g. ["ice velocity", ["sea_ice.u", "sea_ice.v"]], in place of the one panel of
# the prognostic ocean fields).
# ==============================================================================

using CairoMakie
using JLD2
using JSON

config_path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "configs", "plot_adjoint_trace.json")
P = JSON.parsefile(config_path)
prognostic = ["velocities.u", "velocities.v", "tracers.T", "tracers.S", "free_surface.η"]
panels = get(P, "panels", [["", prognostic]])

# %%
# Day and largest adjoint among `names` of each traced state, from the last state where it is not zero (the
# objective may not touch these fields at the window's end) back to the first state that is not finite or zero (an
# overflowed sweep records zeros).
function sweep_maximum(path, names)
    records, Δt = jldopen(f -> (f["adjoint_trace"], f["config"]["dt"]), path)
    days, peaks = Float64[], Float64[]
    for step in sort(unique(r.step for r in records); rev = true)
        values = [r.max_abs for r in records if r.step == step && r.name in names]
        isempty(peaks) && all(iszero, values) && continue
        (all(isfinite, values) && maximum(values) > 0) || break
        push!(days, step * Δt / 86400); push!(peaks, maximum(values))
    end
    return days, peaks
end

# %%
##### Figure

colors = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#eda100", colorant"#e87ba4"]
columns = min(3, length(panels))
rows = cld(length(panels), columns)
fig = Figure(size = length(panels) == 1 ? (900, 520) : (520 * columns, 380 * rows + 60), fontsize = 15)
for (k, (title, names)) in enumerate(panels)
    ax = Axis(fig[cld(k, columns), mod1(k, columns)]; title, yscale = log10,
              xlabel = "model day (the reverse sweep runs from right to left)",
              ylabel = length(panels) == 1 ? "largest prognostic adjoint" : "largest adjoint")
    for (n, (path, label)) in enumerate(P["runs"])
        days, peaks = sweep_maximum(joinpath(@__DIR__, path), names)
        scatterlines!(ax, days, peaks; color = colors[n], label, linewidth = 2, markersize = 7)
    end
    ylimits = get(P, "ylims", length(panels) == 1 ? [1e0, 1e40] : nothing)
    isnothing(ylimits) || ylims!(ax, ylimits...)
    length(panels) == 1 && axislegend(ax; position = Symbol(get(P, "legend_position", "lt")), framevisible = false)
end
length(panels) > 1 && Legend(fig[rows + 1, 1:columns], content(fig[1, 1]); orientation = :horizontal, framevisible = false)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
