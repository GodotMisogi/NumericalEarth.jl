# %%
# ==============================================================================
# Heat content of a uniform-temperature ocean against its volume, on the CPU: above a depth that cuts a level, and
# over regions that tile the globe.
#
#   julia --project=adjoint adjoint/test_heat_content.jl
# ==============================================================================

using OMIPAdjoint
using Oceananigans
using NumericalEarth
using NumericalEarth.EarthSystemModels: reference_density, heat_capacity
using Test

grid = LatitudeLongitudeGrid(CPU(); size = (36, 16, 10), longitude = (0, 360), latitude = (-80, 80), z = (-1000, 0),
                             halo = (7, 7, 7))
ocean = ocean_simulation(grid; closure = nothing, radiative_forcing = nothing, warn = false)
set!(ocean.model, T = 2, S = 35)
model = (; ocean)
heat_content(; kw...) = objective_host(OceanHeatContent(grid, ocean; kw...), model)

@testset "Ocean heat content" begin
    area = 4π * grid.radius^2 * sind(80)
    @test heat_content(depth = 650) ≈ reference_density(ocean) * heat_capacity(ocean) * 2 * area * 650 / 1e21
    north, south = [((0, 360), (0, 80))], [((0, 360), (-80, 0))]
    @test heat_content(boxes = north) + heat_content(boxes = south) ≈ heat_content()
    @test OceanHeatContent(grid, ocean)(model) ≈ heat_content()
    @test_throws ArgumentError OceanHeatContent(grid, ocean; boxes = [((0, 360), (85, 90))])
end
