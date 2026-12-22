# %%
# Remap an OMIPSimulations eORCA1 checkpoint onto the adjoint's vertical grid: the ocean's T, S, e, u, v by
# thickness-weighted averages over the source cells each target cell overlaps, and η and the sea ice thickness,
# concentration and surface temperature copied, with the barotropic transports summed from the remapped u and v.
# The result is a partial snapshot (parent arrays under `fields` and `sea_ice`) that test_omip_adjoint.jl lays
# over the model's own initial state through `remapped_state`. Snow, ice velocities and stresses are not carried over.
#
#   julia --project=adjoint adjoint/remap_checkpoint.jl adjoint/configs/remap_orca_spinup_nz40.json
#
# Config: "source" (checkpoint path), "source_Nz", "source_depth", "source_dz_top", "source_dz_max" (the source's
# capped vertical grid), "Nz" and optional "dz_top" (the adjoint grid), "output".

using OMIPAdjoint
using Oceananigans
using Oceananigans.Grids: znodes, halo_size
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using OMIPSimulations: capped_geometric_vertical_faces
using JLD2
using JSON

length(ARGS) >= 1 || error("usage: remap_checkpoint.jl config.json")
P = JSON.parsefile(ARGS[1])
source_path = joinpath(@__DIR__, P["source"])   # an absolute path stands as it is

grid = OMIPAdjoint.orca_adjoint_grid(CPU(); Nz = P["Nz"], Δz_top = get(P, "dz_top", nothing)).cpu_grid
Nx, Ny, Nz = size(grid)
Hx, Hy, Hz = halo_size(grid)
target_faces = collect(znodes(grid, Face()))
source_faces = capped_geometric_vertical_faces(P["source_Nz"], P["source_depth"];
                                               surface_grid_size = P["source_dz_top"],
                                               maximum_grid_size = P["source_dz_max"])

# The source is z-star; its cells are taken at rest, an error of η / depth in their positions.
"""
Average `source` (Nx × Ny × source levels) over each target cell, weighted by the thickness of the wet source
cells (`wet`) it overlaps. A target cell below the column's deepest wet source cell takes that cell's value; a
column with no wet source cell is left at zero.
"""
function remap_columns(source, wet, source_faces, target_faces)
    nx, ny, source_levels = size(source)
    target = zeros(nx, ny, length(target_faces) - 1)
    for j in 1:ny, i in 1:nx
        deepest = findfirst(@view wet[i, j, :])
        isnothing(deepest) && continue
        for k in axes(target, 3)
            bottom, top = target_faces[k], target_faces[k + 1]
            total = thickness = 0.0
            for m in deepest:source_levels
                wet[i, j, m] || continue
                overlap = min(top, source_faces[m + 1]) - max(bottom, source_faces[m])
                overlap > 0 || continue
                total += overlap * source[i, j, m]
                thickness += overlap
            end
            target[i, j, k] = thickness > 0 ? total / thickness : source[i, j, deepest]
        end
    end
    return target
end

# Parent arrays, halos included, as `snapshot_state` holds them: the horizontal halos are remapped with the interior,
# the vertical ones are left at zero for the model's halo fill.
function remap_parent(source, wet, source_halo)
    levels = source_halo+1:size(source, 3)-source_halo
    target = zeros(size(source, 1), size(source, 2), Nz + 2Hz)
    target[:, :, Hz+1:Hz+Nz] .= remap_columns(source[:, :, levels], wet[:, :, levels], source_faces, target_faces)
    return target
end

# The free surface of the source sits on extended halos in y; cut it down to the grid's.
grid_halos(data) = data[:, (size(data, 2) - Ny - 2Hy) ÷ 2 .+ (1:Ny+2Hy), :]

function barotropic_transport(velocity, data)
    parent(velocity) .= data
    mask_immersed_field!(velocity)
    transport = Field(Integral(velocity, dims = 3))
    compute!(transport)
    return Array(parent(velocity)), Array(parent(transport))
end

fields, sea_ice, source_time, iteration = jldopen(source_path, "r") do file
    clock = file["simulation/model/clock"]
    ocean = file["simulation/model/ocean/model"]
    ice = file["simulation/model/sea_ice/model"]
    S = ocean["tracers/S/data"]
    size(S)[1:2] == (Nx + 2Hx, Ny + 2Hy) ||
        error("the checkpoint's horizontal size $(size(S)[1:2]) is not the adjoint grid's")
    source_halo = (size(S, 3) - P["source_Nz"]) ÷ 2
    wet = S .!= 0
    remap(path, mask) = remap_parent(ocean[path], mask, source_halo)
    data(array) = (; data = array)

    u, U = barotropic_transport(XFaceField(grid), remap("velocities/u/data", ocean["velocities/u/data"] .!= 0))
    v, V = barotropic_transport(YFaceField(grid), remap("velocities/v/data", ocean["velocities/v/data"] .!= 0))
    fields = (velocities = (u = data(u), v = data(v)),
              tracers = (T = data(remap("tracers/T/data", wet)), S = data(remap("tracers/S/data", wet)),
                         e = data(max.(remap("tracers/e/data", wet), 0))),
              free_surface = (displacement = data(grid_halos(ocean["free_surface/displacement/data"])),
                              barotropic_velocities = (U = data(U), V = data(V))))
    sea_ice = (ice_thickness = data(ice["ice_thickness/data"]), ice_concentration = data(ice["ice_concentration/data"]),
               ice_thermodynamics = (; top_surface_temperature = data(ice["ice_thermodynamics/top_surface_temperature/data"])))
    fields, sea_ice, clock.time, clock.iteration
end

output = joinpath(@__DIR__, P["output"])
mkpath(dirname(output))
jldsave(output; fields, sea_ice, source = source_path, source_time, iteration)
println("remapped ", source_path, " (", source_time / 86400, " days, iteration ", iteration, ") onto ", Nz,
        " levels: ", output)
