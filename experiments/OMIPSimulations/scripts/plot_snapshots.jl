# %%
# ==============================================================================
# Maps and movies of a run's depth snapshots (`snapshot_depths` of `omip_simulation`). For each depth: a movie of
# the temperature, salinity and speed there and of the free surface, one frame per snapshot, on a regular
# longitude-latitude raster of nearest cells, above the Atlantic overturning of the averaging window the frame falls
# in; and a figure of the last snapshot beside the time mean, drawn cell by cell on a Robinson map.
#
#   julia --project=. scripts/snapshot_geometry.jl scripts/configs/plot_snapshots_<run>.json    (once)
#   julia --project=. scripts/snapshot_overturning.jl scripts/configs/plot_snapshots_<run>.json (once)
#   julia --project=adjoint/plots scripts/plot_snapshots.jl scripts/configs/plot_snapshots_<run>.json
#
# Config keys (paths relative to scripts/): snapshots_dir, prefix, geometry, overturning, output_dir, title,
# start_date, snapshot_depths (m), framerate.
# ==============================================================================

using CairoMakie
using GeoMakie
using JLD2
using JSON
using Dates
using Printf
using Statistics

include(joinpath(@__DIR__, "..", "adjoint", "plots", "cell_mesh.jl"))

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_snapshots.jl <config.json>")
P = JSON.parsefile(config_path)
G = jldopen(file -> Dict(key => file[key] for key in keys(file)), joinpath(@__DIR__, P["geometry"]))
Nx, Ny = size(G["area"])
M = load(joinpath(@__DIR__, P["overturning"]))
start_date = Date(P["start_date"])
output_dir = joinpath(@__DIR__, P["output_dir"])
mkpath(output_dir)

# %%
##### Snapshot records across the file parts

snapshots_dir = joinpath(@__DIR__, P["snapshots_dir"])
paths = filter(contains(Regex("^" * P["prefix"] * "_snapshots_part\\d+\\.jld2\$")), readdir(snapshots_dir))
isempty(paths) && error("no $(P["prefix"])_snapshots_part*.jld2 in $snapshots_dir")
files = [jldopen(joinpath(snapshots_dir, path)) for path in paths]
records = [(; file, key, day = file["timeseries/t/$key"] / 86400) for file in files for key in keys(file["timeseries/t"])]
sort!(records; by = record -> record.day)
unique!(record -> record.day, records)

function interior(record, name)
    a = record.file["timeseries/$name/$(record.key)"]
    halo = (size(a, 1) - Nx) ÷ 2
    return Float64.(a[halo+1:halo+Nx, halo+1:halo+Ny, 1])
end

# %%
##### Overturning: the strength at 26.5°N is the streamfunction's maximum below 500 m, as for the RAPID array

rapid_row = argmin(abs.(M["latitude"] .- 26.5))
atlantic_rows = findall(φ -> -34 <= φ <= 65, M["latitude"])
strength = [maximum(filter(isfinite, ψ[rapid_row, M["depth"] .>= 500])) for ψ in M["streamfunction"]]
window(day) = min(searchsortedfirst(M["days"], day), length(M["days"]))

# %%
##### One movie and one figure per depth

rounded_range(a, low, high; digits = 0) = (floor(quantile(a, low); digits), ceil(quantile(a, high); digits))

for (n, depth) in enumerate(P["snapshot_depths"])
    tag = @sprintf("%dm", depth)
    wet = .!G["land"][:, :, n]
    surface_wet = .!G["land"][:, :, 1]
    at = @sprintf("at %.0f m", G["level_depths"][n])
    speed(record) = sqrt.(interior(record, "uo_$tag") .^ 2 .+ interior(record, "vo_$tag") .^ 2)
    # The free surface relative to its area mean, so the color scale is centered.
    free_surface(record) = (η = interior(record, "zos"); η .- sum(η[surface_wet] .* G["area"][surface_wet]) / sum(G["area"][surface_wet]))

    # Color ranges from the last record, which is spun up, unlike the first.
    last_record = records[end]
    panels = [("Temperature $at", "°C", record -> interior(record, "to_$tag"), wet, :thermal,
               rounded_range(interior(last_record, "to_$tag")[wet], 0.001, 0.999)),
              ("Salinity $at", "g kg⁻¹", record -> interior(record, "so_$tag"), wet, :haline,
               rounded_range(interior(last_record, "so_$tag")[wet], 0.02, 0.995; digits = 1)),
              ("Speed $at", "m s⁻¹", speed, wet, :dense,
               (0.0, ceil(quantile(speed(last_record)[wet], 0.995); digits = 2))),
              ("Free surface minus its mean", "m", free_surface, surface_wet, :balance, (-1.5, 1.5))]

    ##### Movie

    columns = 2
    frame = Observable(1)
    fig = Figure(size = (1500, 1330), fontsize = 16)
    Label(fig[0, 1:columns], @lift(@sprintf("%s, %s (day %d)", P["title"], start_date + Day(round(Int, records[$frame].day)),
                                            round(Int, records[$frame].day))); fontsize = 21, font = :bold)
    means = [zeros(Nx, Ny) for _ in panels]
    rasters = [Observable(fill(NaN32, size(G["nearest"]))) for _ in panels]
    for (p, (title, units, value, mask, colormap, colorrange)) in enumerate(panels)
        cell = fig[fld1(p, columns), mod1(p, columns)] = GridLayout()
        ax = Axis(cell[1, 1]; title, aspect = DataAspect(), limits = ((-180, 180), (-90, 90)), backgroundcolor = :gray80,
                  xticks = -120:60:120, yticks = -60:30:60)
        heatmap!(ax, G["raster_λ"], G["raster_φ"], rasters[p]; colormap, colorrange, nan_color = :transparent)
        Colorbar(cell[1, 2]; colormap, limits = colorrange, label = units, width = 12)
        colgap!(cell, 6)
    end

    bottom = fig[3, 1:2] = GridLayout()
    current = @lift(window(records[$frame].day))
    ax = Axis(bottom[1, 1]; title = "Atlantic overturning at 26.5°N, $(round(Int, M["days"][1]))-day means",
              xlabel = "day of the run", ylabel = "Sv")
    stairs!(ax, [0; M["days"]], [strength[1]; strength]; step = :pre, color = colorant"#2a78d6", linewidth = 2)
    scatter!(ax, @lift(Point2f(records[$frame].day, strength[$current])); color = colorant"#2a78d6", markersize = 12,
             strokecolor = :white, strokewidth = 2)
    ax = Axis(bottom[1, 2]; title = @lift(@sprintf("Atlantic overturning streamfunction, mean to day %d (%.1f Sv at 26.5°N)",
                                                   M["days"][$current], strength[$current])),
              xlabel = "latitude (°N)", ylabel = "depth (m)", yreversed = true, backgroundcolor = :gray80)
    ψ = @lift(M["streamfunction"][$current][atlantic_rows, :])
    overturning_map = heatmap!(ax, M["latitude"][atlantic_rows], M["depth"], ψ; colormap = :balance, colorrange = (-25, 25),
                               nan_color = :transparent)
    vlines!(ax, [26.5]; color = :black, linestyle = :dash, linewidth = 1)
    Colorbar(bottom[1, 3], overturning_map; label = "Sv", width = 12)
    colsize!(bottom, 1, Relative(0.4))
    rowsize!(fig.layout, 3, Relative(0.26))

    movie_path = joinpath(output_dir, "snapshots_$tag.mp4")
    record(fig, movie_path, eachindex(records); framerate = P["framerate"]) do r
        for (p, (_, _, value, mask, _, _)) in enumerate(panels)
            field = value(records[r])
            means[p] .+= field ./ length(records)
            rasters[p][] = Float32.(ifelse.(mask, field, NaN)[G["nearest"]])
        end
        frame[] = r
    end
    println("saved ", movie_path)

    ##### Last snapshot beside the time mean

    fig = Figure(size = (1500, 420 * length(panels)), fontsize = 16)
    Label(fig[0, 1:2], @sprintf("%s: %s (left) and mean of days %d–%d (right)", P["title"],
                                start_date + Day(round(Int, last_record.day)), records[1].day, last_record.day);
          fontsize = 21, font = :bold)
    for (p, (title, units, value, mask, colormap, colorrange)) in enumerate(panels)
        dry_points, dry_faces, _ = cell_mesh(G["λ"], G["φ"], ifelse.(mask, NaN, 0.0))
        points, faces, index = cell_mesh(G["λ"], G["φ"], ifelse.(mask, 0.0, NaN))
        for (column, field) in enumerate((value(last_record), means[p]))
            ax = GeoAxis(fig[p, column]; dest = "+proj=robin", title, xticklabelsvisible = false, yticklabelsvisible = false,
                         xgridcolor = RGBAf(0, 0, 0, 0.12), ygridcolor = RGBAf(0, 0, 0, 0.12))
            mesh!(ax, dry_points, dry_faces; color = :gray80, shading = NoShading)
            mesh!(ax, points, faces; color = Float32.(field[index]), colormap, colorrange, shading = NoShading)
        end
        Colorbar(fig[p, 3]; colormap, limits = colorrange, label = units, width = 12)
    end
    figure_path = joinpath(output_dir, "snapshots_$tag.png")
    save(figure_path, fig)
    println("saved ", figure_path)
end
