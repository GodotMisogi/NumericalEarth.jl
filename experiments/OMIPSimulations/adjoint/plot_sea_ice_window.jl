# %%
# ==============================================================================
# Movies and stills of a window of the ocean and sea ice model and of its adjoint, one per saved depth, on a polar
# map: the forward ice thickness and concentration and the temperature and salinity at the depth above the adjoints
# of the same four fields, one frame per day from the window's start to its end.
#
#   julia --project=adjoint/plots adjoint/plot_sea_ice_window.jl adjoint/configs/plot_sea_ice_window_<config>.json
#
# Config keys (paths relative to adjoint/): forward (a forward_health.jl file with `sea_ice` and `field_depths`),
# snapshots (the `_adjoint_snapshots.jld2` of the gradient over the same window, on the same depths), output (prefix
# of `_<depth>m.mp4` and `_<depth>m.png`, the still being the window's first day), title, objective (its name and
# units, for the adjoints' labels), start_date; optional latitude (the map's southern edge; default 40),
# framerate (default 4) and color_quantile (default 1).
#
# Adjoints are per unit area. Their colors are logarithmic over four decades below the power of ten above the
# `color_quantile` of each field's non-zero magnitudes over the window (1: the largest); smaller values are white,
# larger ones saturate.
# ==============================================================================

using CairoMakie
using GeoMakie
using Dates
using JLD2
using JSON
using Printf
using Statistics: quantile

include(joinpath(@__DIR__, "plots", "cell_mesh.jl"))

P = JSON.parsefile(length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_sea_ice_window.jl <config.json>"))
R = jldopen(f -> Dict(k => f[k] for k in ("records", "geometry", "field_depths", "field_wet")),
            joinpath(@__DIR__, P["forward"]))
S = JLD2.load(joinpath(@__DIR__, P["snapshots"]))
records, geometry, depths = R["records"], R["geometry"], R["field_depths"]
depths ≈ S["depths"] || error("the forward run's depths $depths are not the adjoint snapshots' $(S["depths"])")
days = S["days"]
# The forward record of each adjoint snapshot's day.
record_of = [argmin(abs.([r.day for r in records] .- day)) for day in days]
southern_edge = get(P, "latitude", 40)
date(day) = Dates.format(Date(P["start_date"]) + Day(round(Int, day)), "d u yyyy")

# %%
# Cells north of the map's southern edge.
shown = [minimum(geometry.φ[i:i+1, j:j+1]) >= southern_edge for i in axes(geometry.land, 1), j in axes(geometry.land, 2)]
# Gray under every cell: land, and the seafloor on levels below it.
land_points, land_faces, _ = cell_mesh(geometry.λ, geometry.φ, ifelse.(shown, 0.0, NaN))

const n_decades = 4
function signed_log(v, vmax)
    vmin = vmax / 10.0^n_decades
    return @. ifelse(abs(v) < vmin, 0.0, sign(v) * min(1.0, log10(abs(v) / vmin) / n_decades))
end

function polar_axis(cell, title)
    ax = GeoAxis(cell[1, 1]; dest = "+proj=stere +lat_0=90 +lon_0=-30", limits = ((-180, 180), (southern_edge, 90)),
                 title, xticklabelsvisible = false, yticklabelsvisible = false,
                 xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
    mesh!(ax, land_points, land_faces; color = :gray80, shading = NoShading)
    return ax
end

# `field(frame)` is the map (Nx, Ny) of a frame; the color range spans the 1st to 99th percentile over the window.
function forward_panel!(cell, frame, field, mask, title, label, colormap)
    points, faces, index = cell_mesh(geometry.λ, geometry.φ, ifelse.(mask, 0.0, NaN))
    values = reduce(vcat, (field(n)[mask] for n in eachindex(days)))
    colorrange = (quantile(values, 0.01), quantile(values, 0.99) + eps(Float32))
    mesh!(polar_axis(cell, title), points, faces; color = @lift(Float32.(field($frame)[index])), colormap, colorrange,
          shading = NoShading)
    Colorbar(cell[1, 2]; colormap, limits = colorrange, width = 10, label)
end

# `adjoint` is (Nx, Ny, frames).
function adjoint_panel!(cell, frame, adjoint, mask, title)
    points, faces, index = cell_mesh(geometry.λ, geometry.φ, ifelse.(mask, 0.0, NaN))
    density = Float64.(adjoint) ./ geometry.area
    magnitudes = filter(>(0), abs.(density[mask, :]))
    vmax = isempty(magnitudes) ? 1.0 : 10.0^ceil(log10(quantile(magnitudes, get(P, "color_quantile", 1))))
    color = @lift(Float32.(signed_log(view(density, :, :, $frame), vmax)[index]))
    mesh!(polar_axis(cell, title), points, faces; color, colormap = :balance, colorrange = (-1, 1), shading = NoShading)
    e = round(Int, log10(vmax))
    Colorbar(cell[1, 2]; colormap = :balance, limits = (-1, 1), width = 10,
             ticks = ([-1, 0, 1], ["−10^$e", "±10^$(e - n_decades)", "10^$e"]))
end

# %%
surface_wet = .!geometry.land .& shown
framerate = get(P, "framerate", 4)
mkpath(dirname(joinpath(@__DIR__, P["output"])))
for (k, depth) in enumerate(depths)
    level_wet = R["field_wet"][:, :, k] .& shown
    frame = Observable(1)
    fig = Figure(size = (2000, 1050), fontsize = 15)
    Label(fig[0, 1:4], @lift(@sprintf("%s, %s (day %d of %d)", P["title"], date(days[$frame]),
                                      round(Int, days[$frame]), round(Int, records[end].day)));
          fontsize = 19, font = :bold)
    forward_panel!(GridLayout(fig[1, 1]), frame, n -> records[record_of[n]].sea_ice.h, surface_wet,
                   "Ice thickness", "m", :ice)
    forward_panel!(GridLayout(fig[1, 2]), frame, n -> records[record_of[n]].sea_ice.ℵ, surface_wet,
                   "Ice concentration", "", :ice)
    forward_panel!(GridLayout(fig[1, 3]), frame, n -> records[record_of[n]].level_fields.temperature[:, :, k],
                   level_wet, @sprintf("Temperature at %.0f m", depth), "°C", :thermal)
    forward_panel!(GridLayout(fig[1, 4]), frame, n -> records[record_of[n]].level_fields.salinity[:, :, k],
                   level_wet, @sprintf("Salinity at %.0f m", depth), "g kg⁻¹", :haline)
    J = P["objective"]
    adjoint_panel!(GridLayout(fig[2, 1]), frame, S["h"], surface_wet, "∂($J) / ∂(ice thickness), m⁻¹ m⁻²")
    adjoint_panel!(GridLayout(fig[2, 2]), frame, S["ℵ"], surface_wet, "∂($J) / ∂(ice concentration), m⁻²")
    adjoint_panel!(GridLayout(fig[2, 3]), frame, S["T"][:, :, k, :], level_wet,
                   @sprintf("∂(%s) / ∂(temperature at %.0f m), K⁻¹ m⁻²", J, depth))
    adjoint_panel!(GridLayout(fig[2, 4]), frame, S["S"][:, :, k, :], level_wet,
                   @sprintf("∂(%s) / ∂(salinity at %.0f m), (g kg⁻¹)⁻¹ m⁻²", J, depth))

    prefix = joinpath(@__DIR__, @sprintf("%s_%.0fm", P["output"], depth))
    save(prefix * ".png", fig)
    record(n -> frame[] = n, fig, prefix * ".mp4", eachindex(days); framerate)
    println("saved ", prefix, ".png and .mp4")
end
