#####
##### Thermodynamic sea ice coupled to the OMIP ocean
#####
# OMIPSimulations' sea ice without motion: slab thermodynamics, no snow, no advection and no momentum equation, so
# the ice grows and melts in place. The coupling is OMIPSimulations' `:ncar` configuration, with a fixed
# iteration count in the atmosphere-ice flux solver so that it traces.

const OceanSeaIceAdjointModel = EarthSystemModel{<:Any, <:Any, <:Any, <:Simulation{<:SeaIceModel}}

"""
$(TYPEDSIGNATURES)

The thermodynamic sea ice simulation on `grid` above `ocean`, with thickness and concentration from ECCO4's
monthly mean for `initial_date`, regridded on `cpu_grid` and copied onto `grid`.
"""
function omip_adjoint_sea_ice(grid, cpu_grid, ocean; Δt, initial_date, ice_salinity = 4)
    FT = eltype(grid)
    itd_shape = UniformThicknessDistribution(FT; categories = 1)
    # The frazil heat flux reads the simulation's Δt, which a compiled step does not update.
    sea_ice = sea_ice_simulation(grid, ocean;
                                 Δt,
                                 dynamics = nothing,
                                 advection = nothing,
                                 ice_salinity,
                                 internal_heat_flux = ConductiveFlux(FT; conductivity = 2, itd_shape),
                                 snow_thermodynamics = nothing)

    for (field, name) in ((sea_ice.model.ice_thickness, :sea_ice_thickness),
                          (sea_ice.model.ice_concentration, :sea_ice_concentration))
        initial = Field{Center, Center, Nothing}(cpu_grid)
        set!(initial, Metadatum(name; dataset = ECCO4Monthly(), date = initial_date))
        fill_halo_regions!(initial)
        parent(field) .= Array(parent(initial))
    end

    return sea_ice
end

# CCSM3 albedo of the ice surface, read from the live thickness and surface temperature.
function sea_ice_radiation_properties(sea_ice)
    model = sea_ice.model
    albedo = SeaIceAlbedo(model.ice_thickness, model.snow_thickness, model.ice_thermodynamics.top_surface_temperature)
    return SurfaceRadiationProperties(albedo, 1.0)
end

function ocean_sea_ice_interfaces(atmosphere, ocean, sea_ice, radiation; flux_iterations = 5)
    FT = eltype(ocean.model.grid)
    humidity = saturation_enhanced_humidities(FT)
    return ComponentInterfaces(atmosphere, ocean, sea_ice;
                               radiation,
                               atmosphere_ocean_fluxes = ncar_atmosphere_ocean_fluxes(FT),
                               atmosphere_sea_ice_fluxes =
                                   ncar_atmosphere_sea_ice_fluxes(FT; solver_stop_criteria = FixedIterations(flux_iterations)),
                               sea_ice_ocean_heat_flux = corrected_ice_ocean_heat_flux(),
                               ice_meltwater_enthalpy = InterfaceTemperatureMeltwater(),
                               atmosphere_ocean_interface_specific_humidity = humidity.ocean,
                               atmosphere_sea_ice_interface_specific_humidity = humidity.sea_ice)
end

# TODO: ClimaSeaIce's forward-Euler step refreshes the state behind `iteration == 0 && …`, which a traced iteration
# cannot branch on; it should call `maybe_prepare_first_time_step!` as Oceananigans' steps do. This is that step
# without the guard: the window refreshes the state before its first step (`refresh_diagnostics!`).
const TracedForwardEulerSeaIceModel = SeaIceModel{<:Any, <:Any, <:Any, <:Any, <:ForwardEulerTimeStepper,
                                                  <:Clock{<:Reactant.TracedRNumber}}

function TimeSteppers.time_step!(model::TracedForwardEulerSeaIceModel, Δt; kwargs...)
    compute_tendencies!(model, Δt)
    time_step_momentum!(model, model.dynamics, Δt)
    dynamic_time_step!(model, Δt)
    thermodynamic_time_step!(model, model.ice_thermodynamics, model.snow_thermodynamics, Δt)
    tick!(model.clock, Δt)
    update_state!(model)
    return nothing
end

component_clocks(model::OceanSeaIceAdjointModel) =
    (model.clock, ocean_model(model).clock, model.atmosphere.clock, model.radiation.clock, model.sea_ice.model.clock)

# The surface temperature is the flux solver's first guess and the mass fluxes drive the next ice-ocean exchange,
# so both are carried from step to step with the thickness and concentration.
sea_ice_state_fields(sea_ice) = (; sea_ice.ice_thickness, sea_ice.ice_concentration, sea_ice.ice_thermodynamics,
                                   sea_ice.mass_fluxes)

sea_ice_state(model) = nothing
sea_ice_state(model::OceanSeaIceAdjointModel) = prognostic_state(sea_ice_state_fields(model.sea_ice.model))

restore_sea_ice_state!(model, ::Nothing) = nothing
restore_sea_ice_state!(model::OceanSeaIceAdjointModel, state) =
    restore_prognostic_state!(sea_ice_state_fields(model.sea_ice.model), state)

# The ice shadows join the ocean's in an `AdjointTrace`.
function traced_shadow_fields(dmodel::OceanSeaIceAdjointModel)
    out = invoke(traced_shadow_fields, Tuple{Any}, dmodel)
    ice = dmodel.sea_ice.model
    named_fields!(out, "sea_ice.h", ice.ice_thickness)
    named_fields!(out, "sea_ice.ℵ", ice.ice_concentration)
    named_fields!(out, "sea_ice.top_surface_temperature", ice.ice_thermodynamics.top_surface_temperature)
    return out
end

function refresh_diagnostics!(model::OceanSeaIceAdjointModel)
    update_state!(model.sea_ice.model)
    update_state!(model)
    update_state!(ocean_model(model))
    return nothing
end

"""
    SeaIceVolume

Sea ice volume objective: the sum of thickness × concentration × cell area over the cells between `latitudes`, in
10³ km³.
"""
struct SeaIceVolume
    weight :: Array{Float64, 3}         # cell areas inside the band, (Nx, Ny, 1), 10³ km³ per m
    latitudes :: Tuple{Float64, Float64}
end

"""
$(TYPEDSIGNATURES)

Build a [`SeaIceVolume`](@ref) on `cpu_grid` over the wet cells whose latitude lies in `latitudes` (degrees
north; the northern hemisphere by default).
"""
function SeaIceVolume(cpu_grid; latitudes = (0, 90))
    Nx, Ny, Nz = size(cpu_grid)
    weight = zeros(Nx, Ny, 1)
    for j in 1:Ny, i in 1:Nx
        φ = φnode(i, j, Nz, cpu_grid, Center(), Center(), Center())
        wet = !inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center())
        weight[i, j, 1] = (wet && latitudes[1] <= φ <= latitudes[2]) * Azᶜᶜᶜ(i, j, Nz, cpu_grid) / 1e12
    end
    return SeaIceVolume(weight, Float64.(latitudes))
end

sea_ice_volume(obj::SeaIceVolume, h, ℵ) = sum(obj.weight .* h .* ℵ)

(obj::SeaIceVolume)(model) =
    sea_ice_volume(obj, interior(model.sea_ice.model.ice_thickness), interior(model.sea_ice.model.ice_concentration))

objective_host(obj::SeaIceVolume, model) =
    sea_ice_volume(obj, Array(interior(model.sea_ice.model.ice_thickness)),
                   Array(interior(model.sea_ice.model.ice_concentration)))

function ocean_sea_ice_setup(arch, grid, cpu_grid, ocean; Δt, start_date, n_atmosphere_slices, initial_date)
    isnothing(initial_date) && throw(ArgumentError("sea ice needs an initial_date for its ECCO4 initial state"))
    sea_ice = omip_adjoint_sea_ice(grid, cpu_grid, ocean; Δt, initial_date)
    forcing = omip_adjoint_forcing(arch; start_date, n_slices = n_atmosphere_slices,
                                   sea_ice_surface = sea_ice_radiation_properties(sea_ice))
    interfaces = ocean_sea_ice_interfaces(forcing.atmosphere, ocean, sea_ice, forcing.radiation)
    model = OceanSeaIceModel(ocean, sea_ice; atmosphere = forcing.atmosphere, radiation = forcing.radiation,
                             interfaces, clock = Clock(grid))
    return (; model, cpu_grid, Δt, times = forcing.times)
end
