# %%
# ==============================================================================
# Cost and memory of the checkpointed gradient against the window length, from gradient_benchmark.jl results files:
# gradient time over forward-window time, device memory (XLA's peak after the gradient and the peak of the compiled
# pieces alone, what the gradient needs) and the host's peak memory, one line per series of windows.
#
#   julia --project=adjoint/plots adjoint/plot_gradient_benchmark.jl adjoint/configs/plot_gradient_benchmark.json
#
# Config keys (paths relative to adjoint/): series ([[label, [results file per window, ...]], ...]), output.
# ==============================================================================

using CairoMakie
using JLD2
using JSON

config_path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "configs", "plot_gradient_benchmark.json")
P = JSON.parsefile(config_path)

gib(bytes) = bytes / 2^30
memory_after(run, label) = only(filter(record -> record.label == label, run["memory"]))

# %%
##### Figure

colors = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a"]
windows = [1, 7, 30, 90]
fig = Figure(size = (1000, 370), fontsize = 16)
axis(column; kwargs...) = Axis(fig[1, column]; xlabel = "window (days)", xscale = log10,
                               xticks = (windows, string.(windows)), xminorticksvisible = false, kwargs...)
ratio = axis(1; title = "gradient time ÷ forward time", limits = (nothing, (0, 21)))
device = axis(2; title = "device memory (GiB)", yscale = log10, yticks = ([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"]),
              yminorticksvisible = false, limits = (nothing, (1.5, 110)))
host = axis(3; title = "host memory, max RSS (GiB)", limits = (nothing, (0, 90)))

pool = 0.0
for (n, (label, paths)) in enumerate(P["series"])
    runs = [load(joinpath(@__DIR__, path)) for path in paths]
    days = [run["config"]["steps"] * run["config"]["dt"] / 86400 for run in runs]
    style = (; color = colors[n], linewidth = 2, markersize = 9)
    scatterlines!(ratio, days, [run["gradient_seconds"] / run["forward_seconds"] for run in runs]; style..., label)
    scatterlines!(device, days, [gib(memory_after(run, "after gradient").peak_bytes_in_use) for run in runs]; style...)
    lines!(device, days, [gib(memory_after(run, "after pieces").peak_bytes_in_use) for run in runs];
           color = colors[n], linewidth = 2, linestyle = :dash)
    scatterlines!(host, days, [gib(memory_after(run, "after gradient").host_max_rss) for run in runs]; style...)
    global pool = gib(memory_after(runs[1], "after gradient").bytes_limit)
end
hlines!(device, pool; color = :gray50, linestyle = :dot)
text!(device, 1, pool; text = "XLA pool", align = (:left, :bottom), color = :gray30, fontsize = 14)
kinds = [LineElement(color = :gray30, linewidth = 2), LineElement(color = :gray30, linewidth = 2, linestyle = :dash)]
axislegend(device, kinds, ["XLA peak", "need"]; position = :lc, framevisible = false, labelsize = 14)
Legend(fig[2, 1:3], ratio; orientation = :horizontal, framevisible = false)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
