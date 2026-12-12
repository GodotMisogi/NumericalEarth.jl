# %%
# ==============================================================================
# Animation of a forward run from the snapshots of a forward_health.jl diagnostics file: global maps of the
# temperature, salinity and speed at the surface or a saved level and of the free-surface displacement, the
# objective's overturning at 26.5°N and 1000 m in time, and its streamfunction profile across the section, one
# frame per snapshot.
#
#   julia --project=adjoint/plots adjoint/plot_forward_animation.jl adjoint/configs/plot_forward_animation_<config>.json
#
# Config keys (paths relative to adjoint/): results, output (.mp4), title; optional average_days (the objective's
# averaging period at the window's end, shaded; default none), framerate (default 8) and depth (m; the maps are
# drawn on the level saved by the run's `field_depths` nearest it; default the surface).
# ==============================================================================

using CairoMakie
using GeoMakie
using JLD2
using JSON
using Printf

include(joinpath(@__DIR__, "plots", "cell_mesh.jl"))

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_forward_animation.jl <config.json>")
P = JSON.parsefile(config_path)
R = jldopen(f -> Dict(k => f[k] for k in keys(f)), joinpath(@__DIR__, P["results"]))
records, geometry, depth = R["records"], R["geometry"], R["depth"]
length(records) > 1 || error("$(P["results"]) holds $(length(records)) snapshot; an animation needs more")
wet = .!geometry.land
days = [r.day for r in records]
J = [r.J for r in records]

# %%
##### Maps

level = haskey(P, "depth") ? argmin(abs.(R["field_depths"] .- P["depth"])) : nothing
level_wet = isnothing(level) ? wet : R["field_wet"][:, :, level]
level_state(r) = isnothing(level) ? r.fields : map(a -> a[:, :, level], r.level_fields)
at(name) = isnothing(level) ? "Surface $name" : @sprintf("%s at %.0f m", uppercasefirst(name), R["field_depths"][level])
speed(f) = sqrt.(Float64.(f.u) .^ 2 .+ Float64.(f.v) .^ 2)
# The free surface relative to its area mean, so the color scale is centered.
η(f) = Float64.(f.free_surface) .- sum(f.free_surface[wet] .* geometry.area[wet]) / sum(geometry.area[wet])

maps = ((at("temperature"), "°C", r -> level_state(r).temperature, level_wet, :thermal, (-2, 30)),
        (at("salinity"), "g kg⁻¹", r -> level_state(r).salinity, level_wet, :haline, (32, 38)),
        ("Free surface minus its mean", "m", r -> η(r.fields), wet, :balance, (-1.5, 1.5)),
        (at("speed"), "m s⁻¹", r -> speed(level_state(r)), level_wet, :dense, (0, 1)))

frame = Observable(1)
fig = Figure(size = (1700, 1560), fontsize = 16)
Label(fig[0, 1:2], @lift(@sprintf("%s, day %d", P["title"], round(Int, days[$frame]))); fontsize = 21, font = :bold)
for (n, (title, units, value, mask, colormap, colorrange)) in enumerate(maps)
    dry_points, dry_faces, _ = cell_mesh(geometry.λ, geometry.φ, ifelse.(mask, NaN, 0.0))
    points, faces, index = cell_mesh(geometry.λ, geometry.φ, ifelse.(mask, 0.0, NaN))
    cell = fig[fld1(n, 2), mod1(n, 2)] = GridLayout()
    ax = GeoAxis(cell[1, 1]; dest = "+proj=robin", title, xticklabelsvisible = false, yticklabelsvisible = false,
                 xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
    mesh!(ax, dry_points, dry_faces; color = :gray80, shading = NoShading)
    color = @lift(Float32.(value(records[$frame])[index]))
    mesh!(ax, points, faces; color, colormap, colorrange, shading = NoShading)
    Colorbar(cell[2, 1]; colormap, limits = colorrange, vertical = false, flipaxis = false, label = units,
             width = Relative(0.6), height = 12)
    rowgap!(cell, 4)
end

# %%
##### Overturning

bottom = fig[3, 1:2] = GridLayout()
ax = Axis(bottom[1, 1]; title = "ψ at 26.5°N and 1000 m (Sv)", xlabel = "day of the run", ylabel = "ψ (Sv)")
if haskey(P, "average_days")
    vspan!(ax, [days[end] - P["average_days"]], [days[end]]; color = (:gray50, 0.15))
end
lines!(ax, days, J; color = colorant"#2a78d6", linewidth = 2)
scatter!(ax, @lift(Point2f(days[$frame], J[$frame])); color = colorant"#2a78d6", markersize = 12,
         strokecolor = :white, strokewidth = 2)

ψ_limit = 5 * ceil(maximum(r -> maximum(abs, r.section_streamfunction), records) / 5)
ax = Axis(bottom[1, 2]; title = @lift(@sprintf("ψ across 26.5°N, 80°W–14°W (%.2f Sv at 1000 m)", J[$frame])),
          xlabel = "ψ (Sv)", ylabel = "depth (m)", limits = ((-ψ_limit, ψ_limit), nothing))
lines!(ax, @lift(Float64.(records[$frame].section_streamfunction)), depth; color = colorant"#2a78d6", linewidth = 2)
vlines!(ax, [0]; color = :gray50, linewidth = 0.8)
hlines!(ax, [-1000]; color = :black, linestyle = :dash, linewidth = 1.2)
colsize!(bottom, 1, Relative(0.6))
rowsize!(fig.layout, 3, Relative(0.22))

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
record(fig, output_path, eachindex(days); framerate = get(P, "framerate", 8)) do n
    frame[] = n
end
println("saved ", output_path)
