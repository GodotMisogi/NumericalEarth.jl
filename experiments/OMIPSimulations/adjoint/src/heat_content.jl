#####
##### Ocean heat content over a region: an objective linear in temperature
#####

const ocean_regions = (
    global_ocean = [((0.0, 360.0), (-90.0, 90.0))],
    # 26.5–65°N, 80°W–0°, less the Alboran Sea and Hudson Bay
    north_atlantic = [((-80.0, 0.0), (26.5, 34.0)), ((-80.0, -5.6), (34.0, 41.0)),
                      ((-80.0, 0.0), (41.0, 51.0)), ((-65.0, 0.0), (51.0, 65.0))])

"""
    OceanHeatContent

Heat content objective, relative to 0 °C: the sum of density × heat capacity × temperature × cell volume above a
depth, over the wet cells of a region, in ZJ (10²¹ J).
"""
struct OceanHeatContent{W}
    weight :: W   # heat capacity of each cell's part in the region and above the depth, (Nx, Ny, Nz), ZJ K⁻¹
end

"""
$(TYPEDSIGNATURES)

Build an [`OceanHeatContent`](@ref) of `ocean` above `depth` (m) and inside `boxes`, a vector of
`((λ₁, λ₂), (φ₁, φ₂))` longitude and latitude intervals in degrees (one of `ocean_regions`, for instance); the globe by
default. A cell that `depth` cuts counts by its part above it. `cpu_grid` is the `CPU()` twin of the ocean's grid.
"""
function OceanHeatContent(cpu_grid, ocean; depth = 700, boxes = ocean_regions.global_ocean)
    Nx, Ny, Nz = size(cpu_grid)
    z = [znode(1, 1, k, cpu_grid, Center(), Center(), Face()) for k in 1:Nz+1]
    thickness = [max(0, z[k+1] - max(z[k], -depth)) for k in 1:Nz]
    inside = [in_boxes(λnode(i, j, Nz, cpu_grid, Center(), Center(), Center()),
                       φnode(i, j, Nz, cpu_grid, Center(), Center(), Center()), boxes) for i in 1:Nx, j in 1:Ny]
    wet = [!inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    area = [Azᶜᶜᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny]
    ρcₚ = reference_density(ocean) * heat_capacity(ocean)
    weight = @. ρcₚ / 1e21 * wet * inside * area * $reshape(thickness, 1, 1, Nz)
    any(!iszero, weight) || throw(ArgumentError("no wet cell above $depth m inside $boxes"))
    return OceanHeatContent(on_architecture(architecture(ocean.model.grid), weight))
end

(obj::OceanHeatContent)(model) = sum(obj.weight .* interior(ocean_model(model).tracers.T))

objective_host(obj::OceanHeatContent, model) =
    sum(Array(obj.weight) .* Array(interior(ocean_model(model).tracers.T)))
