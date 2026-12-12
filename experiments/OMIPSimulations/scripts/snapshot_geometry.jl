# %%
# ==============================================================================
# Plotting geometry of a run's depth snapshots, read from the grid serialized in the snapshot files: cell corners,
# cell areas, the land mask on each snapshot level, and for a regular longitude-latitude raster the nearest cell
# of each pixel. Plain arrays, so that plot_snapshots.jl needs no Oceananigans.
#
#   julia --project=. scripts/snapshot_geometry.jl scripts/configs/plot_snapshots_<run>.json
#
# Config keys (paths relative to scripts/): snapshots_dir, prefix, geometry (output .jld2), snapshot_depths (m),
# raster_resolution (degrees).
# ==============================================================================

using Oceananigans
using Oceananigans.Grids: λnode, φnode, znodes, inactive_node
using Oceananigans.Operators: Azᶜᶜᶜ
using JLD2

const JSON = Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"), "JSON"))

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: snapshot_geometry.jl <config.json>")
P = JSON.parsefile(config_path)
snapshot_path = joinpath(@__DIR__, P["snapshots_dir"], P["prefix"] * "_snapshots_part1.jld2")
isfile(snapshot_path) || error("no snapshot file at $snapshot_path")
grid = jldopen(file -> file["serialized/grid"], snapshot_path)
Nx, Ny, Nz = size(grid)

# %%
##### Cells and levels

z = znodes(grid, Center())
levels = [argmin(abs.(z .+ depth)) for depth in P["snapshot_depths"]]
λ = [λnode(i, j, Nz, grid, Face(), Face(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
φ = [φnode(i, j, Nz, grid, Face(), Face(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
area = [Azᶜᶜᶜ(i, j, Nz, grid) for i in 1:Nx, j in 1:Ny]
land = [inactive_node(i, j, k, grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny, k in levels]

# %%
##### Nearest cell of each raster pixel, by the largest dot product of unit vectors

unit_vectors(λ, φ) = hcat(cosd.(φ) .* cosd.(λ), cosd.(φ) .* sind.(λ), sind.(φ))
λ_center = vec([λnode(i, j, Nz, grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny])
φ_center = vec([φnode(i, j, Nz, grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny])
cells = permutedims(unit_vectors(λ_center, φ_center))

Δ = P["raster_resolution"]
raster_λ = collect(-180 + Δ / 2 : Δ : 180)
raster_φ = collect(-90 + Δ / 2 : Δ : 90)
nearest = zeros(Int, length(raster_λ), length(raster_φ))
for (n, φ_row) in enumerate(raster_φ)
    nearest[:, n] = map(argmax, eachrow(unit_vectors(raster_λ, fill(φ_row, length(raster_λ))) * cells))
end

output_path = joinpath(@__DIR__, P["geometry"])
jldsave(output_path; λ, φ, area, land, levels, level_depths = -z[levels], raster_λ, raster_φ, nearest)
println("saved ", output_path, "; levels ", levels, " centered at ", round.(-z[levels], digits=1), " m")
