# %%
# ==============================================================================
# The ocean state of a forward run at one snapshot of a forward_health.jl diagnostics file: maps of the surface
# temperature, free-surface displacement and surface speed, the global overturning streamfunction across the grid
# rows, and the streamfunction profile across the objective's section.
#
#   julia --project=adjoint/plots adjoint/plot_forward_state.jl adjoint/configs/plot_<config>.json
#
# Config keys (paths relative to adjoint/): results, output, day (the snapshot nearest to it is drawn), title.
# ==============================================================================

using CairoMakie
using JLD2
using JSON
using Printf

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_forward_state.jl <config.json>")
P = JSON.parsefile(config_path)
R = jldopen(f -> Dict(k => f[k] for k in keys(f)), joinpath(@__DIR__, P["results"]))
record = R["records"][argmin([abs(r.day - P["day"]) for r in R["records"]])]
fields, wet = record.fields, R["surface_wet"]

# %%
##### Figure

λ = vec(mod.(R["λ"] .+ 180, 360) .- 180)
φ = vec(R["φ"])
ocean(f) = vec(ifelse.(wet, Float64.(f), NaN))
speed = sqrt.(Float64.(fields.u) .^ 2 .+ Float64.(fields.v) .^ 2)
# The free surface relative to its ocean mean, so the color scale is centered.
η = Float64.(fields.free_surface) .- sum(fields.free_surface[wet]) / count(wet)
η_limit = ceil(maximum(abs, filter(isfinite, η[wet])) * 0.8; digits = 1)

fig = Figure(size = (1700, 950), fontsize = 15)
Label(fig[0, 1:6], @sprintf("%s, day %d", P["title"], round(Int, record.day)); fontsize = 19, font = :bold)
maps = (("Surface temperature (°C)", ocean(fields.temperature), :thermal, (-2, 30)),
        ("Free surface minus its mean (m)", ocean(η), :balance, (-η_limit, η_limit)),
        ("Surface speed (m s⁻¹)", ocean(speed), :dense, (0, 1)))
for (n, (title, values, colormap, colorrange)) in enumerate(maps)
    ax = Axis(fig[1, 2n - 1]; title, xlabel = "longitude", ylabel = n == 1 ? "latitude" : "",
              backgroundcolor = :gray85, limits = ((-180, 180), (-80, 90)))
    plot = scatter!(ax, λ, φ; color = values, colormap, colorrange, marker = :rect, markersize = 3.2,
                    nan_color = :transparent)
    Colorbar(fig[1, 2n], plot)
end

# ψ at the top of each level; rows whose mean latitude does not increase (the northern fold) are left out.
latitude, depth = R["row_latitude"], R["depth"]
rows = [j for j in eachindex(latitude) if all(latitude[j] .> latitude[1:j-1])]
ψ = Float64.(fields.row_streamfunction[rows, :])
ψ_limit = 5 * ceil(maximum(abs, ψ[latitude[rows] .> -30, :]) / 5)
ax = Axis(fig[2, 1:3]; title = "Global overturning streamfunction across grid rows (Sv)",
          xlabel = "mean latitude of the row", ylabel = "depth (m)")
plot = contourf!(ax, latitude[rows], depth, ψ; colormap = :balance, levels = range(-ψ_limit, ψ_limit; length = 21),
                 extendlow = :auto, extendhigh = :auto)
contour!(ax, latitude[rows], depth, ψ; levels = [0], color = :gray30, linewidth = 0.8)
vlines!(ax, [26.5]; color = :black, linestyle = :dash, linewidth = 1.2)
Colorbar(fig[2, 4], plot)

ax = Axis(fig[2, 5:6]; title = @sprintf("Streamfunction across 26.5°N, 80°W–14°W (J = %.2f Sv at 1000 m)", record.J),
          xlabel = "ψ (Sv)", ylabel = "depth (m)")
lines!(ax, Float64.(record.section_streamfunction), depth; color = colorant"#2a78d6", linewidth = 2)
vlines!(ax, [0]; color = :gray50, linewidth = 0.8)
hlines!(ax, [-1000]; color = :black, linestyle = :dash, linewidth = 1.2)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
