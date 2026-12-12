# %%
# ==============================================================================
# Hovmöller diagrams of the adjoint during the reverse sweep, from the daily snapshots of a checkpointed gradient
# (`<output>_adjoint_snapshots.jld2` of test_omip_adjoint.jl): how the sensitivity of the objective spreads from
# the section as the lead grows.
#
#   julia --project=adjoint/plots adjoint/plot_adjoint_hovmoller.jl adjoint/configs/plot_hovmoller_<config>.json
#
# Config keys (paths relative to adjoint/):
#   results    the gradient's results file (for the surface geometry and the window length)
#   snapshots  its adjoint snapshots
#   output     the image to write
#   title      figure title
#   average_days  optional: the objective's averaging period, marked on the time axis
#
# Rows: the adjoints of the free surface, of the surface zonal velocity and of the surface temperature, per unit
# area. Columns: longitude against time along the equator (2°S–2°N) and along the section's latitude band
# (25–28°N), each the area-weighted mean over the band; latitude against time in the Atlantic sector, the root mean
# square over the sector's longitudes. Time runs up, so the reverse sweep reads from the top down. Colors are
# logarithmic over four decades below each panel's maximum; smaller values are white. The dashed lines move at
# 2.8 m s⁻¹, a first-mode Kelvin wave, going back in time from the window's end.
# ==============================================================================

using CairoMakie
using JLD2
using JSON
using Printf

P = JSON.parsefile(ARGS[1])
geometry, window_end = jldopen(f -> (f["geometry"], f["window_seconds"] / 86400), joinpath(@__DIR__, P["results"]))
S = JLD2.load(joinpath(@__DIR__, P["snapshots"]))
days = S["days"]
area, wet = geometry.area, .!geometry.land

# %%
##### Cell centers from the corners

corner_mean(a) = (a[1:end-1, 1:end-1] .+ a[2:end, 1:end-1] .+ a[1:end-1, 2:end] .+ a[2:end, 2:end]) ./ 4
φ = corner_mean(geometry.φ)
# Longitude in [-180, 180) through the mean unit vector, which is safe across the date line.
λ = rad2deg.(atan.(corner_mean(sind.(geometry.λ)), corner_mean(cosd.(geometry.λ))))

##### Sections

const n_decades = 4
kelvin_speed = 2.8                                     # m s⁻¹
degrees_per_day(latitude) = kelvin_speed * 86400 / (111.2e3 * cosd(latitude))

# Area-weighted mean over the wet cells of a latitude band, in 1° longitude bins.
function longitude_section(field, band)
    bins = -180:179
    out = fill(NaN, length(bins), size(field, 3))
    inside = wet .& (band[1] .<= φ .<= band[2])
    for (b, λ₀) in enumerate(bins)
        cells = findall(inside .& (λ₀ .<= λ .< λ₀ + 1))
        isempty(cells) && continue
        for n in axes(field, 3)
            out[b, n] = sum(view(field, :, :, n)[cells]) / sum(area[cells])
        end
    end
    return bins .+ 0.5, out
end

# The Atlantic sector: 98°W–20°E north of 18°N (without the Mediterranean) and 70°W–20°E south of it.
atlantic = wet .& (λ .<= 20) .& ifelse.(φ .>= 18, λ .>= -98, λ .>= -70) .& .!((30 .< φ .< 48) .& (λ .> -5))

# Root mean square of the per-area value over the sector's cells, in 1° latitude bins.
function latitude_section(field)
    bins = -78:89
    out = fill(NaN, length(bins), size(field, 3))
    for (b, φ₀) in enumerate(bins)
        cells = findall(atlantic .& (φ₀ .<= φ .< φ₀ + 1))
        isempty(cells) && continue
        for n in axes(field, 3)
            out[b, n] = sqrt(sum(abs2, view(field, :, :, n)[cells] ./ area[cells]) / length(cells))
        end
    end
    return bins .+ 0.5, out
end

# Signed log scale over `n_decades` below `vmax`: [-1, 1], zero below the range.
function signed_log(v, vmax)
    vmin = vmax / 10.0^n_decades
    return @. ifelse(abs(v) < vmin, 0.0, sign(v) * min(1.0, log10(abs(v) / vmin) / n_decades))
end

# %%
##### Figure

surface(name) = Float64.(S[name][:, :, 1, :])
rows = (("free surface (Sv m⁻¹ m⁻²)", Float64.(S["η"])),
        ("surface zonal velocity (Sv (m s⁻¹)⁻¹ m⁻²)", surface("u")),
        ("surface temperature (Sv K⁻¹ m⁻²)", surface("T")))
fig = Figure(size = (1500, 1250), fontsize = 15)
Label(fig[0, 1:3], P["title"]; fontsize = 19, font = :bold)
for (r, (name, field)) in enumerate(rows)
    sections = (("equator, 2°S–2°N", longitude_section(field, (-2, 2))..., "longitude", 0.0),
                ("25–28°N", longitude_section(field, (25, 28))..., "longitude", 26.5),
                ("Atlantic sector, rms", latitude_section(field)..., "latitude", nothing))
    for (c, (where_, x, values, xlabel, latitude)) in enumerate(sections)
        vmax = 10.0^ceil(log10(maximum(abs, filter(isfinite, values))))
        ax = Axis(fig[r, c]; title = r == 1 ? where_ : "", xlabel = r == length(rows) ? xlabel : "",
                  ylabel = c == 1 ? "day of the window" : "", limits = (extrema(x), (0, window_end)),
                  xticks = xlabel == "longitude" ? (-180:60:180) : (-60:30:90))
        heatmap!(ax, x, days, signed_log(values, vmax); colormap = :balance, colorrange = (-1, 1), nan_color = :gray85)
        haskey(P, "average_days") && hlines!(ax, [window_end - P["average_days"]]; color = :black, linewidth = 0.8)
        # Guides at the Kelvin speed, going back in time: poleward and equatorward from the section along the
        # boundaries, and westward along the equator from the eastern boundary (10°E).
        t = [0.0, window_end]
        if latitude === nothing
            for s in (-1, 1)
                lines!(ax, 26.5 .+ s .* (window_end .- t) .* kelvin_speed .* 86400 ./ 111.2e3, t;
                       color = :black, linestyle = :dash, linewidth = 1)
            end
        elseif latitude == 0
            lines!(ax, 10 .- (window_end .- t) .* degrees_per_day(0), t; color = :black, linestyle = :dash, linewidth = 1)
        end
        e = round(Int, log10(vmax))
        Colorbar(fig[r, c][1, 2]; colormap = :balance, limits = (-1, 1), label = c == 3 ? name : "", width = 10,
                 ticks = ([-1, 0, 1], ["−10^$e", "±10^$(e - n_decades)", "10^$e"]))
    end
end

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
save(output_path, fig; px_per_unit = 2)
println("saved ", output_path)
