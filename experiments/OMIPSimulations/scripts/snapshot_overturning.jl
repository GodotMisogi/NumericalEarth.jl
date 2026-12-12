# %%
# ==============================================================================
# Atlantic meridional overturning streamfunction of a run, from the time-mean meridional volume fluxes in its
# `_fields` files: resolved (`vvol`) plus bolus (`vvolgm`, when saved), summed over the Atlantic along grid rows and
# from the bottom up, ψ(j, k) in Sv at the top face of level k (NaN where the row has no Atlantic water at that
# level), one per averaging window.
#
#   julia --project=. scripts/snapshot_overturning.jl scripts/configs/plot_snapshots_<run>.json
#
# Config keys (paths relative to scripts/): snapshots_dir, prefix, overturning (output .jld2).
# ==============================================================================

using Oceananigans
using Oceananigans.Grids: φnode, znodes
using NumericalEarth
using JLD2
using Statistics

const JSON = Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"), "JSON"))

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: snapshot_overturning.jl <config.json>")
P = JSON.parsefile(config_path)
directory = joinpath(@__DIR__, P["snapshots_dir"])
paths = filter(contains(Regex("^" * P["prefix"] * "_fields_part\\d+\\.jld2\$")), readdir(directory))
isempty(paths) && error("no $(P["prefix"])_fields_part*.jld2 in $directory")

grid = jldopen(file -> file["serialized/grid"], joinpath(directory, paths[1]))
Nx, Ny, Nz = size(grid)
atlantic = Bool.(dropdims(Array(interior(atlantic_ocean_basin(grid).mask)); dims = 3))
# Rows of the mesh are lines of latitude south of about 20°N and close to them at 26.5°N.
latitude = [mean(φnode(i, j, 1, grid, Center(), Face(), Center()) for i in 1:Nx) for j in 1:Ny]

# %%
##### ψ(j, k) = -∑ over levels up to k of the Atlantic sum of the flux, positive for the upper cell

function overturning(file, key)
    halo = (size(file["timeseries/vvol/$key"], 1) - Nx) ÷ 2
    rows, columns, levels = halo+1:halo+Ny, halo+1:halo+Nx, halo+1:halo+Nz
    flux = Float64.(file["timeseries/vvol/$key"][columns, rows, levels])
    haskey(file["timeseries"], "vvolgm") && (flux .+= file["timeseries/vvolgm/$key"][columns, rows, levels])
    ψ = -cumsum(dropdims(sum(flux .* atlantic; dims = 1); dims = 1); dims = 2) ./ 1e6
    # The flux is exactly zero in the seafloor; a row and level with no Atlantic water has no streamfunction.
    return ifelse.(dropdims(any(!iszero, flux .* atlantic; dims = 1); dims = 1), ψ, NaN)
end

days, ψ = Float64[], Matrix{Float64}[]
for path in paths
    jldopen(joinpath(directory, path)) do file
        for key in keys(file["timeseries/t"])
            day = file["timeseries/t/$key"] / 86400
            (day == 0 || day in days) && continue   # the record at the start is not a window mean
            push!(days, day)
            push!(ψ, overturning(file, key))
        end
    end
end
order = sortperm(days)

output_path = joinpath(@__DIR__, P["overturning"])
jldsave(output_path; days = days[order], streamfunction = ψ[order], latitude, depth = -znodes(grid, Face())[2:end])
println("saved ", output_path, "; ", length(days), " windows ending on days ", days[order])
