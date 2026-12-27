# %%
# ==============================================================================
# Polar maps of an objective's sensitivity to the 10-m winds and the air temperature, from the gradients of
# test_omip_adjoint.jl with JRA55 forcing, one row per results file, above each gradient's share of its squared norm
# per forcing slice.
#
#   julia --project=adjoint/plots adjoint/plot_forcing_sensitivity.jl adjoint/configs/plot_forcing_<config>.json
#
# Config keys (paths relative to adjoint/):
#   runs       [[results file, label], ...]
#   output     the image to write
#   title      figure title
#   objective  its name and units, for the color bars (e.g. "ice volume, km³")
#   scale      optional factor from the saved objective's units to those named in `objective` (default 1)
#   latitude   optional southern edge of the maps (default 50)
#   block      optional side, in forcing cells, of the boxes the maps are summed over (default 4)
#   wind_limit, temperature_limit  optional ends of every row's color ranges, in the color bars' units; larger values
#              saturate
#
# The maps are the gradients summed over the forcing slices and over boxes of forcing cells: the response to a
# perturbation held over the window in a box. Without limits each row has its own color range, the largest magnitude
# among its wind maps and that of its temperature map.
# ==============================================================================

using CairoMakie
using GeoMakie
using JLD2
using JSON
using Printf

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_forcing_sensitivity.jl <config.json>")
P = JSON.parsefile(config_path)
southern_edge = get(P, "latitude", 50)
scale = get(P, "scale", 1)
block = get(P, "block", 4)

# %%
# Gradients (Nx, Ny, slices) on the regular 0–360° forcing grid and the slice times in days.
function forcing_gradients(path)
    return jldopen(path) do f
        (; u = dropdims(f["gradient_u"]; dims = 3), v = dropdims(f["gradient_v"]; dims = 3),
           T = dropdims(f["gradient_air_temperature"]; dims = 3), days = f["slice_times"] ./ 86400, J = f["J"])
    end
end

runs = [(; label, forcing_gradients(joinpath(@__DIR__, path))...) for (path, label) in P["runs"]]
Nx, Ny, _ = size(first(runs).u)
box_degrees = block * 360 / Nx
λ = (collect(1:Nx÷block) .- 0.5) .* box_degrees
φ = -90 .+ (collect(1:Ny÷block) .- 0.5) .* box_degrees
north = findall(>=(southern_edge), φ)
# The gradient held over the window, summed over each box.
held_in_boxes(g) = [scale * sum(view(g, i:i+block-1, j:j+block-1, :)) for i in 1:block:Nx, j in 1:block:Ny]
coastlines = GeoMakie.coastlines()

# %%
##### Figure

function polar_map!(cell, field, colorrange, title)
    ax = GeoAxis(cell; dest = "+proj=stere +lat_0=90 +lon_0=-30", limits = ((-180, 180), (southern_edge, 90)), title,
                 xticklabelsvisible = false, yticklabelsvisible = false,
                 xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
    # the first column again at 360°, to close the map
    surface!(ax, [λ; λ[1] + 360], φ[north], field[[axes(field, 1); 1], north]; colormap = :balance, colorrange,
             shading = NoShading)
    lines!(ax, coastlines; color = :gray35, linewidth = 0.7)
    return ax
end

colors = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#eda100", colorant"#e87ba4"]
fig = Figure(size = (1500, 470 * length(runs) + 330), fontsize = 15)
Label(fig[0, 1:5], P["title"]; fontsize = 20, font = :bold)
for (row, run) in enumerate(runs)
    held = map(held_in_boxes, (; run.u, run.v, run.T))
    wind_range = (-1, 1) .* get(P, "wind_limit", max(maximum(abs, held.u[:, north]), maximum(abs, held.v[:, north])))
    temperature_range = (-1, 1) .* get(P, "temperature_limit", maximum(abs, held.T[:, north]))
    polar_map!(fig[row, 1], held.u, wind_range, "$(run.label)\n∂J/∂u₁₀, zonal wind")
    polar_map!(fig[row, 2], held.v, wind_range, "\n∂J/∂v₁₀, meridional wind")
    Colorbar(fig[row, 3]; colormap = :balance, colorrange = wind_range, width = 10,
             label = @sprintf("%s per m/s per %.4g° box", P["objective"], box_degrees))
    polar_map!(fig[row, 4], held.T, temperature_range, "\n∂J/∂T, air temperature")
    Colorbar(fig[row, 5]; colormap = :balance, colorrange = temperature_range, width = 10,
             label = @sprintf("%s per K per %.4g° box", P["objective"], box_degrees))
end

ax = Axis(fig[length(runs) + 1, 1:5]; xlabel = "forcing time (days from the window's start)",
          ylabel = "share of the wind gradient's ‖g‖²", height = 210,
          title = "When the wind sensitivity sits, per three-hourly forcing slice", titlealign = :left,
          xgridvisible = false, ygridcolor = RGBAf(0, 0, 0, 0.08))
for (n, run) in enumerate(runs)
    squares = vec(sum(abs2, run.u; dims = (1, 2)) .+ sum(abs2, run.v; dims = (1, 2)))
    stairs!(ax, run.days, squares ./ sum(squares); step = :post, color = colors[n], linewidth = 2, label = run.label)
end
axislegend(ax; position = :rt, framevisible = false)

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 1.5)
println("saved ", output_path)
