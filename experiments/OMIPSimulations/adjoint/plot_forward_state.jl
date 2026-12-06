# %%
# ==============================================================================
# The ocean state of a forward run at one snapshot of a forward_health.jl diagnostics file: global maps of the
# surface temperature, salinity, free-surface displacement and speed, the global overturning streamfunction across
# the grid rows, and the streamfunction profile across the objective's section.
#
#   julia --project=adjoint/plots adjoint/plot_forward_state.jl adjoint/configs/plot_<config>.json
#
# Config keys (paths relative to adjoint/): results, output, day (the snapshot nearest to it is drawn), title.
# ==============================================================================

using CairoMakie
using GeoMakie
using JLD2
using JSON
using Printf

include(joinpath(@__DIR__, "plots", "cell_mesh.jl"))

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_forward_state.jl <config.json>")
P = JSON.parsefile(config_path)
R = jldopen(f -> Dict(k => f[k] for k in keys(f)), joinpath(@__DIR__, P["results"]))
record = R["records"][argmin([abs(r.day - P["day"]) for r in R["records"]])]
fields, geometry = record.fields, R["geometry"]
wet = .!geometry.land

# %%
##### Maps

ocean(f) = ifelse.(wet, Float64.(f), NaN)
speed = sqrt.(Float64.(fields.u) .^ 2 .+ Float64.(fields.v) .^ 2)
# The free surface relative to its area mean, so the color scale is centered.
η = Float64.(fields.free_surface) .- sum(fields.free_surface[wet] .* geometry.area[wet]) / sum(geometry.area[wet])

maps = (("Surface temperature", "°C", ocean(fields.temperature), :thermal, (-2, 30)),
        ("Surface salinity", "g kg⁻¹", ocean(fields.salinity), :haline, (32, 38)),
        ("Free surface minus its mean", "m", ocean(η), :balance, (-1.5, 1.5)),
        ("Surface speed", "m s⁻¹", ocean(speed), :dense, (0, 1)))

# Robinson maps are about twice as wide as tall; each sits over its own horizontal colorbar.
fig = Figure(size = (1700, 1560), fontsize = 16)
Label(fig[0, 1:2], @sprintf("%s, day %d", P["title"], round(Int, record.day)); fontsize = 21, font = :bold)
land_points, land_faces, _ = cell_mesh(geometry.λ, geometry.φ, ifelse.(geometry.land, 0.0, NaN))
for (n, (title, units, values, colormap, colorrange)) in enumerate(maps)
    cell = fig[fld1(n, 2), mod1(n, 2)] = GridLayout()
    ax = GeoAxis(cell[1, 1]; dest = "+proj=robin", title, xticklabelsvisible = false, yticklabelsvisible = false,
                 xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
    mesh!(ax, land_points, land_faces; color = :gray80, shading = NoShading)
    points, faces, index = cell_mesh(geometry.λ, geometry.φ, values)
    mesh!(ax, points, faces; color = Float32.(values[index]), colormap, colorrange, shading = NoShading)
    Colorbar(cell[2, 1]; colormap, limits = colorrange, vertical = false, flipaxis = false, label = units,
             width = Relative(0.6), height = 12)
    rowgap!(cell, 4)
end

# %%
##### Overturning

# ψ at the top of each level; rows whose mean latitude does not increase (the northern fold) are left out.
latitude, depth = R["row_latitude"], R["depth"]
rows = [j for j in eachindex(latitude) if all(latitude[j] .> latitude[1:j-1])]
ψ = Float64.(fields.row_streamfunction[rows, :])
ψ_limit = 5 * ceil(maximum(abs, ψ) / 5)
bottom = fig[3, 1:2] = GridLayout()
ax = Axis(bottom[1, 1]; title = "Global overturning streamfunction across grid rows (Sv)",
          xlabel = "mean latitude of the row", ylabel = "depth (m)", xticks = -60:30:60)
plot = contourf!(ax, latitude[rows], depth, ψ; colormap = :balance, levels = range(-ψ_limit, ψ_limit; length = 21))
contour!(ax, latitude[rows], depth, ψ; levels = [0], color = :gray30, linewidth = 0.8)
vlines!(ax, [26.5]; color = :black, linestyle = :dash, linewidth = 1.2)
Colorbar(bottom[1, 2], plot)

ax = Axis(bottom[1, 3]; title = @sprintf("ψ across 26.5°N, 80°W–14°W (%.2f Sv at 1000 m)", record.J),
          xlabel = "ψ (Sv)", ylabel = "depth (m)")
lines!(ax, Float64.(record.section_streamfunction), depth; color = colorant"#2a78d6", linewidth = 2)
vlines!(ax, [0]; color = :gray50, linewidth = 0.8)
hlines!(ax, [-1000]; color = :black, linestyle = :dash, linewidth = 1.2)
colsize!(bottom, 1, Relative(0.6))
rowsize!(fig.layout, 3, Relative(0.27))

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
