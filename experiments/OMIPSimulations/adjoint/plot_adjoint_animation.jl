# %%
# ==============================================================================
# Animation of the adjoint during the reverse sweep, from the daily snapshots of a checkpointed gradient
# (`<output>_adjoint_snapshots.jld2` of test_omip_adjoint.jl): global maps of the adjoints of the free surface and
# of the zonal velocity, temperature and salinity at one saved level, one frame per day from the window's end back
# to its start.
#
#   julia --project=adjoint/plots adjoint/plot_adjoint_animation.jl adjoint/configs/plot_animation_<config>.json
#
# Config keys (paths relative to adjoint/): results (the gradient's results file, for the geometry and the window
# length), snapshots, output (.mp4), title; optional framerate (default 8), depth (m; the saved level nearest it
# is drawn; default the surface) and color_quantile (default 1).
#
# Values are per unit area. Colors are logarithmic over four decades below the power of ten above the `color_quantile`
# of each field's non-zero magnitudes over the window (1: the largest); smaller values are white, larger ones saturate.
# ==============================================================================

using CairoMakie
using GeoMakie
using JLD2
using JSON
using Printf
using Statistics: quantile

include(joinpath(@__DIR__, "plots", "cell_mesh.jl"))

P = JSON.parsefile(ARGS[1])
geometry, window_end = jldopen(f -> (f["geometry"], f["window_seconds"] / 86400), joinpath(@__DIR__, P["results"]))
S = JLD2.load(joinpath(@__DIR__, P["snapshots"]))
days = S["days"]
wet = .!geometry.land

const n_decades = 4
function signed_log(v, vmax)
    vmin = vmax / 10.0^n_decades
    return @. ifelse(abs(v) < vmin, 0.0, sign(v) * min(1.0, log10(abs(v) / vmin) / n_decades))
end

# %%
per_area(a) = Float64.(a) ./ geometry.area
# The saved level nearest `depth`; the shallowest saved level is the surface.
level = argmin(abs.(S["depths"] .- get(P, "depth", 0)))
at(name) = level == argmin(S["depths"]) ? "surface $name" : @sprintf("%s at %.0f m", name, S["depths"][level])
panels = (("free surface (Sv m⁻¹ m⁻²)", per_area(S["η"])),
          (at("zonal velocity") * " (Sv (m s⁻¹)⁻¹ m⁻²)", per_area(S["u"][:, :, level, :])),
          (at("temperature") * " (Sv K⁻¹ m⁻²)", per_area(S["T"][:, :, level, :])),
          (at("salinity") * " (Sv (g kg⁻¹)⁻¹ m⁻²)", per_area(S["S"][:, :, level, :])))

frame = Observable(length(days))
fig = Figure(size = (1500, 900), fontsize = 15)
Label(fig[0, 1:2], @lift(@sprintf("%s, day %d (lead %d days)", P["title"], round(Int, days[$frame]),
                                  round(Int, window_end - days[$frame]))); fontsize = 19, font = :bold)
land_points, land_faces, _ = cell_mesh(geometry.λ, geometry.φ, ifelse.(geometry.land, 0.0, NaN))
points, faces, index = cell_mesh(geometry.λ, geometry.φ, ifelse.(wet, 0.0, NaN))
for (n, (name, field)) in enumerate(panels)
    vmax = 10.0^ceil(log10(quantile(filter(>(0), abs.(field[wet, :])), get(P, "color_quantile", 1))))
    cell = fig[fld1(n, 2), mod1(n, 2)] = GridLayout()
    ax = GeoAxis(cell[1, 1]; dest = "+proj=robin", title = name, xticklabelsvisible = false,
                 yticklabelsvisible = false, xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
    mesh!(ax, land_points, land_faces; color = :gray80, shading = NoShading)
    color = @lift(Float32.(signed_log(view(field, :, :, $frame), vmax)[index]))
    mesh!(ax, points, faces; color, colormap = :balance, colorrange = (-1, 1), shading = NoShading)
    e = round(Int, log10(vmax))
    Colorbar(cell[1, 2]; colormap = :balance, limits = (-1, 1), width = 10,
             ticks = ([-1, 0, 1], ["−10^$e", "±10^$(e - n_decades)", "10^$e"]))
end

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
record(fig, output_path, reverse(eachindex(days)); framerate = get(P, "framerate", 8)) do n
    frame[] = n
end
println("saved ", output_path)
