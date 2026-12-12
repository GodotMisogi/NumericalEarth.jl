# %%
# ==============================================================================
# Maps and movies of a regional heat-content gradient and its forward run, on the saved levels: a still of the
# adjoints at the window's start, a movie of the temperature and free-surface adjoints from the window's end back to
# its start, and a movie of the forward temperature with the heat content.
#
#   julia +1.12 --project=adjoint/plots adjoint/plot_heat_content.jl adjoint/configs/plot_heat_content_<month>.json
#
# Config keys (paths relative to adjoint/): output (prefix of _adjoint.png, _adjoint.mp4 and _forward.mp4), title,
# start_date, average_days; snapshots (a gradient's `_adjoint_snapshots.jld2`) with results (any results file, for
# the grid) and/or forward (a forward_health.jl file), whichever is absent being skipped; optional region (outline,
# [[longitude, latitude], ...]), longitude and latitude (map limits; default -100..20, 0..75), framerate (default 8).
#
# Adjoints are divided by the heat capacity of the cell perturbed (of 1 m of water, for the free surface). The
# temperature's is then the fraction of heat added to a cell that the averaged heat content keeps.
# ==============================================================================

using CairoMakie
using Dates
using JLD2
using JSON
using Printf
using Statistics: quantile

include(joinpath(@__DIR__, "plots", "cell_mesh.jl"))

P = JSON.parsefile(length(ARGS) >= 1 ? ARGS[1] : error("usage: plot_heat_content.jl <config.json>"))
path(name) = joinpath(@__DIR__, P[name])
output(suffix) = joinpath(@__DIR__, P["output"] * suffix)
mkpath(dirname(output("")))

const ρcₚ = 1026 * 3991.86795711963   # J m⁻³ K⁻¹, the model ocean's
λ_limits, φ_limits = Tuple(get(P, "longitude", (-100, 20))), Tuple(get(P, "latitude", (0, 75)))
region = [Point2f(p...) for p in get(P, "region", [])]
framerate = get(P, "framerate", 8)
date(day) = Dates.format(Date(P["start_date"]) + Day(round(Int, day)), "d u yyyy")

# Cells inside the map limits.
function visible(geometry)
    λ = [mod(x + 180, 360) - 180 for x in geometry.λ[1:end-1, 1:end-1]]
    φ = geometry.φ[1:end-1, 1:end-1]
    return (λ_limits[1] .<= λ .<= λ_limits[2]) .& (φ_limits[1] .<= φ .<= φ_limits[2])
end

# Draw the observable field on the map's wet cells, the dry ones gray.
function draw_map!(cell, field, mask, geometry; title, label, colormap, colorrange)
    ax = Axis(cell[1, 1]; title, limits = (λ_limits, φ_limits), xticks = -90:30:20,
              yticks = 0:20:80, xtickformat = xs -> [@sprintf("%g°", x) for x in xs],
              ytickformat = ys -> [@sprintf("%g°", y) for y in ys])
    shown = visible(geometry)
    dry_points, dry_faces, _ = cell_mesh(geometry.λ, geometry.φ, ifelse.(shown .& .!mask, 0.0, NaN))
    points, faces, index = cell_mesh(geometry.λ, geometry.φ, ifelse.(shown .& mask, 0.0, NaN))
    mesh!(ax, dry_points, dry_faces; color = :gray60, shading = NoShading)
    mesh!(ax, points, faces; color = @lift(Float32.($field[index])), colormap, colorrange, shading = NoShading)
    isempty(region) || lines!(ax, region; color = :black, linewidth = 1)
    Colorbar(cell[1, 2]; colormap, limits = colorrange, width = 10, label)
    rowsize!(cell, 1, Aspect(1, (φ_limits[2] - φ_limits[1]) / (λ_limits[2] - λ_limits[1])))
    return ax
end

# One significant digit, above the 99th percentile of the magnitudes.
function color_limit(field)
    values = filter(x -> isfinite(x) && x > 0, abs.(vec(field)))
    isempty(values) && return 1.0
    q = quantile(values, 0.99)
    scale = 10.0^floor(log10(q))
    return ceil(q / scale) * scale
end

# %%
##### Adjoints

if haskey(P, "snapshots")
    geometry = jldopen(f -> f["geometry"], path("results"))
    S = load(path("snapshots"))
    days, depths = S["days"], S["depths"]
    wet = .!geometry.land
    shown = visible(geometry) .& wet
    cell_heat_capacity = geometry.area .* reshape(S["thickness"], 1, 1, :) .* ρcₚ / 1e21   # ZJ K⁻¹
    # v has one row of faces more than there are cells.
    scaled(name) = Float64.(S[name][:, axes(wet, 2), :, :]) ./ cell_heat_capacity
    η = Float64.(S["η"]) ./ (geometry.area .* ρcₚ / 1e21)
    T = scaled("T")
    # Below the sea floor the adjoint is zero at every time.
    level_wet = dropdims(any(!iszero, T; dims = 4); dims = 4) .& wet

    variables = (("Temperature", T, "fraction of the added heat kept"),
                 ("Salinity", scaled("S"), "K (g kg⁻¹)⁻¹"),
                 ("Velocity along i", scaled("u"), "K (m s⁻¹)⁻¹"),
                 ("Velocity along j", scaled("v"), "K (m s⁻¹)⁻¹"))
    start = argmin(days)
    fig = Figure(size = (2300, 390 * length(depths)), fontsize = 15)
    Label(fig[0, 1:4], @sprintf("%s: sensitivity to the state on %s", P["title"], date(days[start])); fontsize = 22,
          font = :bold)
    for (column, (name, a, label)) in enumerate(variables), (k, depth) in enumerate(depths)
        field = a[:, :, k, start]
        local limit = name == "Temperature" ? 1.0 : color_limit(field[shown])
        draw_map!(GridLayout(fig[k, column]), Observable(field), level_wet[:, :, k], geometry;
             title = @sprintf("%s at %.0f m", name, depth), label, colormap = :balance, colorrange = (-limit, limit))
    end
    save(output("_adjoint.png"), fig; px_per_unit = 1.5)
    println("saved ", output("_adjoint.png"))

    frame = Observable(length(days))
    fig = Figure(size = (1700, 820), fontsize = 15)
    Label(fig[0, 1:3], @lift(@sprintf("%s: sensitivity to the state on %s", P["title"], date(days[$frame])));
          fontsize = 22, font = :bold)
    for (k, depth) in enumerate(depths)
        draw_map!(GridLayout(fig[fld1(k, 3), mod1(k, 3)]), @lift(T[:, :, k, $frame]), level_wet[:, :, k], geometry;
             title = @sprintf("Temperature at %.0f m", depth), label = "fraction of the added heat kept",
             colormap = :balance, colorrange = (-1, 1))
    end
    n = length(depths) + 1
    limit = color_limit(η[shown, :])
    draw_map!(GridLayout(fig[fld1(n, 3), mod1(n, 3)]), @lift(η[:, :, $frame]), wet, geometry; title = "Free surface",
         label = "K", colormap = :balance, colorrange = (-limit, limit))
    record(i -> frame[] = i, fig, output("_adjoint.mp4"), reverse(eachindex(days)); framerate)
    println("saved ", output("_adjoint.mp4"))
end

# %%
##### Forward run

if haskey(P, "forward")
    R = load(path("forward"))
    records, geometry, depths = R["records"], R["geometry"], R["field_depths"]
    isempty(depths) && error("$(P["forward"]) holds no fields on levels (field_depths)")
    shown = visible(geometry)
    days = [r.day for r in records]
    heat = [r.heat_content for r in records]

    frame = Observable(1)
    fig = Figure(size = (1700, 820), fontsize = 15)
    Label(fig[0, 1:3], @lift(@sprintf("%s: forward run, %s", P["title"], date(days[$frame]))); fontsize = 22,
          font = :bold)
    for (k, depth) in enumerate(depths)
        mask = R["field_wet"][:, :, k]
        values = reduce(vcat, (r.level_fields.temperature[:, :, k][mask .& shown] for r in records))
        colorrange = (floor(quantile(values, 0.005)), ceil(quantile(values, 0.995)))
        draw_map!(GridLayout(fig[fld1(k, 3), mod1(k, 3)]), @lift(records[$frame].level_fields.temperature[:, :, k]), mask,
             geometry; title = @sprintf("Temperature at %.0f m", depth), label = "°C", colormap = :thermal, colorrange)
    end
    n = length(depths) + 1
    ax = Axis(fig[fld1(n, 3), mod1(n, 3)]; title = "Heat content of the region above 700 m", xlabel = "day", ylabel = "ZJ")
    vspan!(ax, [days[end] - P["average_days"]], [days[end]]; color = (:gray50, 0.15))
    lines!(ax, days, heat; color = colorant"#2a78d6", linewidth = 2)
    scatter!(ax, @lift(Point2f(days[$frame], heat[$frame])); color = colorant"#2a78d6", markersize = 12,
             strokecolor = :white, strokewidth = 2)
    record(i -> frame[] = i, fig, output("_forward.mp4"), eachindex(days); framerate)
    println("saved ", output("_forward.mp4"))
end
