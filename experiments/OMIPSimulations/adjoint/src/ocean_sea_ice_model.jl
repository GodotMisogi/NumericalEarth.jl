#####
##### Sea ice coupled to the OMIP ocean
#####
# OMIPSimulations' sea ice without snow: slab thermodynamics, and either no motion (the ice grows and melts in place),
# free drift (`sea_ice_free_drift.jl`) or the elasto-visco-plastic rheology (`sea_ice_evp.jl`), with first-order upwind
# advection. The coupling is OMIPSimulations'
# `:ncar` configuration, with a fixed iteration count in the atmosphere-ice flux solver so that it traces.

const OceanSeaIceAdjointModel = EarthSystemModel{<:Any, <:Any, <:Any, <:Simulation{<:SeaIceModel}}

const FREEZE_SKIN_TEMPERATURE_GUESS = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether the skin temperature the atmosphere–sea ice flux solver starts from, the previous step's, is held
constant in derivatives (`true`) or differentiated (`false`). The converged skin temperature does not depend on its
first guess; after a fixed number of iterations it does, steeply where the first iterate is near neutral. The forward
model is unchanged. The choice is read when a model step is traced, so it must be set before `@compile`. Returns `flag`.
"""
freeze_skin_temperature_guess!(flag::Bool) = (FREEZE_SKIN_TEMPERATURE_GUESS[] = flag; flag)

function InterfaceComputations.compute_atmosphere_sea_ice_fluxes!(model::OceanSeaIceAdjointModel)
    if FREEZE_SKIN_TEMPERATURE_GUESS[]
        guess = parent(model.interfaces.atmosphere_sea_ice_interface.temperature)
        guess .= ignore_derivatives(guess)
    end
    return invoke(InterfaceComputations.compute_atmosphere_sea_ice_fluxes!, Tuple{Any}, model)
end

"""
    ConsolidatedNewIce(margin)

ClimaSeaIce's `ProportionalEvolution` of the ice concentration, with ice that freezes over open water forming at the
thickness `hᶜ (1 + margin)`, for `hᶜ` the consolidation thickness.
"""
struct ConsolidatedNewIce{FT}
    margin :: FT
end

# New ice at hᶜ itself has h = hᶜ to round-off, which then decides every `h ≥ hᶜ`.
@inline SeaIceThermodynamics.concentration_thermodynamic_step(evolution::ConsolidatedNewIce, ∂t_𝓋, ℵⁿ, hⁿ, hᶜ, Δt) =
    concentration_thermodynamic_step(ProportionalEvolution(), ∂t_𝓋, ℵⁿ, hⁿ, hᶜ * (1 + evolution.margin), Δt)

"""
$(TYPEDSIGNATURES)

The sea ice simulation on `grid` above `ocean`, with thickness and concentration from ECCO4's monthly mean for
`initial_date`, regridded on `cpu_grid` and copied onto `grid`. With `dynamics = :none` the ice is thermodynamic only;
with `:free_drift` ([`free_drift_dynamics`](@ref)) or `:evp` ([`evp_dynamics`](@ref)), built with `dynamics_keywords`,
it also moves and is advected by first-order upwinding.
"""
function omip_adjoint_sea_ice(grid, cpu_grid, ocean; Δt, initial_date, ice_salinity = 4, dynamics = :none,
                              dynamics_keywords = (;))
    dynamics in (:none, :free_drift, :evp) ||
        throw(ArgumentError("sea ice dynamics must be :none, :free_drift or :evp, got :$dynamics"))
    FT = eltype(grid)
    itd_shape = UniformThicknessDistribution(FT; categories = 1)
    # The frazil heat flux reads the simulation's Δt, which a compiled step does not update.
    sea_ice = sea_ice_simulation(grid, ocean;
                                 Δt,
                                 dynamics = dynamics == :free_drift ? free_drift_dynamics(grid, ocean; dynamics_keywords...) :
                                            dynamics == :evp ? evp_dynamics(grid, ocean; dynamics_keywords...) : nothing,
                                 # not OMIPSimulations' incremental remapping: Reactant cannot raise the bounds-check
                                 # trap in its quadrature loop
                                 advection = dynamics == :none ? nothing : UpwindBiased(order = 1),
                                 ice_salinity,
                                 internal_heat_flux = ConductiveFlux(FT; conductivity = 2, itd_shape),
                                 concentration_evolution = ConsolidatedNewIce(FT(1e-8)),
                                 snow_thermodynamics = nothing)

    for (field, name) in ((sea_ice.model.ice_thickness, :sea_ice_thickness),
                          (sea_ice.model.ice_concentration, :sea_ice_concentration))
        initial = Field{Center, Center, Nothing}(cpu_grid)
        set!(initial, Metadatum(name; dataset = ECCO4Monthly(), date = initial_date))
        fill_halo_regions!(initial)
        copyto!(parent(field), collect(local_part(grid, parent(initial))))
    end

    return sea_ice
end

# CCSM3 albedo of the ice surface, read from the live thickness and surface temperature.
function sea_ice_radiation_properties(sea_ice)
    model = sea_ice.model
    albedo = SeaIceAlbedo(model.ice_thickness, model.snow_thickness, model.ice_thermodynamics.top_surface_temperature)
    return SurfaceRadiationProperties(albedo, 1.0)
end

"""
    UnderRelaxedTransferCoefficients(coefficients, relaxation)

Transfer `coefficients` whose flux iteration moves each turbulent scale the fraction `relaxation` of the way from its
last value to its iterate. The plain iteration (`relaxation = 1`) of Large and Yeager's coefficients does not converge
in light wind over much warmer water; it does for a `relaxation` near 0.7, in about ten iterations.
"""
struct UnderRelaxedTransferCoefficients{C, FT}
    coefficients :: C
    relaxation :: FT
end

Adapt.adapt_structure(to, c::UnderRelaxedTransferCoefficients) =
    UnderRelaxedTransferCoefficients(Adapt.adapt(to, c.coefficients), c.relaxation)

@inline function InterfaceComputations.iterate_interface_fluxes(fluxes::CoefficientBasedFluxes{<:UnderRelaxedTransferCoefficients},
                                                                Tⁱⁿ, qⁱⁿ, Δθ, Δq, Δh, approximate_interface_state, args...)
    ω = fluxes.transfer_coefficients.relaxation
    plain = CoefficientBasedFluxes(fluxes.transfer_coefficients.coefficients, fluxes.solver_stop_criteria)
    u★, θ★, q★, Ξθ, Ξq = InterfaceComputations.iterate_interface_fluxes(plain, Tⁱⁿ, qⁱⁿ, Δθ, Δq, Δh,
                                                                       approximate_interface_state, args...)
    last = approximate_interface_state.fluxes
    return last.u★ + ω * (u★ - last.u★), last.θ★ + ω * (θ★ - last.θ★), last.q★ + ω * (q★ - last.q★), Ξθ, Ξq
end

# OMIPSimulations' Large and Yeager fluxes, under-relaxed when `relaxation` is not 1.
function atmosphere_ocean_fluxes(FT, iterations, relaxation)
    coefficients = LargeYeagerTransferCoefficients(FT)
    relaxation == 1 || (coefficients = UnderRelaxedTransferCoefficients(coefficients, FT(relaxation)))
    return CoefficientBasedFluxes(coefficients, FixedIterations(iterations))
end

function ocean_sea_ice_interfaces(atmosphere, ocean, sea_ice, radiation; flux_iterations = 5,
                                  atmosphere_ocean_flux_iterations = 5, atmosphere_ocean_flux_relaxation = 1)
    FT = eltype(ocean.model.grid)
    humidity = saturation_enhanced_humidities(FT)
    return ComponentInterfaces(atmosphere, ocean, sea_ice;
                               radiation,
                               atmosphere_ocean_fluxes = atmosphere_ocean_fluxes(FT, atmosphere_ocean_flux_iterations,
                                                                                 atmosphere_ocean_flux_relaxation),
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

# The surface temperature is the flux solver's first guess, the mass fluxes drive the next ice-ocean exchange and the
# velocities advect the ice in the next step, and a rheology relaxes its stresses from the last step's, so all are
# carried from step to step with the thickness and concentration.
sea_ice_state_fields(sea_ice) = (; sea_ice.ice_thickness, sea_ice.ice_concentration, sea_ice.ice_thermodynamics,
                                   sea_ice.mass_fluxes, sea_ice.velocities, sea_ice.dynamics)

sea_ice_state(model) = nothing
sea_ice_state(model::OceanSeaIceAdjointModel) = prognostic_state(sea_ice_state_fields(model.sea_ice.model))

restore_sea_ice_state!(model, ::Nothing) = nothing
restore_sea_ice_state!(model::OceanSeaIceAdjointModel, state) =
    restore_prognostic_state!(sea_ice_state_fields(model.sea_ice.model), state)

sea_ice_snapshot(model::OceanSeaIceAdjointModel) =
    (h = interior_surface(model.sea_ice.model.ice_thickness), ℵ = interior_surface(model.sea_ice.model.ice_concentration))

# The ice shadows join the ocean's in an `AdjointTrace`.
function traced_shadow_fields(dmodel::OceanSeaIceAdjointModel)
    out = invoke(traced_shadow_fields, Tuple{Any}, dmodel)
    ice = dmodel.sea_ice.model
    named_fields!(out, "sea_ice.h", ice.ice_thickness)
    named_fields!(out, "sea_ice.ℵ", ice.ice_concentration)
    named_fields!(out, "sea_ice.top_surface_temperature", ice.ice_thermodynamics.top_surface_temperature)
    named_fields!(out, "sea_ice.u", ice.velocities.u)
    named_fields!(out, "sea_ice.v", ice.velocities.v)
    return out
end

sea_ice_shadows(dmodel::OceanSeaIceAdjointModel) =
    (("sea_ice.h", dmodel.sea_ice.model.ice_thickness), ("sea_ice.ℵ", dmodel.sea_ice.model.ice_concentration),
     ("sea_ice.u", dmodel.sea_ice.model.velocities.u), ("sea_ice.v", dmodel.sea_ice.model.velocities.v))

function refresh_diagnostics!(model::OceanSeaIceAdjointModel)
    update_state!(model.sea_ice.model)
    return @invoke refresh_diagnostics!(model::Any)
end

# Whether longitude λ and latitude φ (degrees) lie in one of `boxes`, each `((λ₁, λ₂), (φ₁, φ₂))`; the longitude
# interval runs eastward from λ₁ to λ₂ and may cross 0° or 180°.
function in_boxes(λ, φ, boxes)
    return any(boxes) do ((λ₁, λ₂), (φ₁, φ₂))
        φ₁ <= φ <= φ₂ && (λ₂ - λ₁ >= 360 || mod(λ - λ₁, 360) <= mod(λ₂ - λ₁, 360))
    end
end

# Wet-cell areas inside `boxes`, (Nx, Ny, 1), in 10⁶ km² (10³ km³ per m of thickness).
function box_weights(cpu_grid, boxes)
    Nx, Ny, Nz = size(cpu_grid)
    weight = zeros(Nx, Ny, 1)
    for j in 1:Ny, i in 1:Nx
        λ = λnode(i, j, Nz, cpu_grid, Center(), Center(), Center())
        φ = φnode(i, j, Nz, cpu_grid, Center(), Center(), Center())
        wet = !inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center())
        weight[i, j, 1] = (wet && in_boxes(λ, φ, boxes)) * Azᶜᶜᶜ(i, j, Nz, cpu_grid) / 1e12
    end
    return weight
end

const northern_hemisphere = [((0.0, 360.0), (0.0, 90.0))]

"""
    SeaIceVolume

Sea ice volume objective: the sum of thickness × concentration × cell area over the wet cells inside `boxes`, in
10³ km³.
"""
struct SeaIceVolume
    weight :: Array{Float64, 3}   # cell areas inside the boxes, (Nx, Ny, 1), 10³ km³ per m
    boxes :: Vector{Tuple{Tuple{Float64, Float64}, Tuple{Float64, Float64}}}
end

"""
    SeaIceArea

Sea ice area objective: the sum of concentration × cell area over the wet cells inside `boxes`, in 10⁶ km².
"""
struct SeaIceArea
    weight :: Array{Float64, 3}   # cell areas inside the boxes, (Nx, Ny, 1), 10⁶ km²
    boxes :: Vector{Tuple{Tuple{Float64, Float64}, Tuple{Float64, Float64}}}
end

"""
$(TYPEDSIGNATURES)

Build a [`SeaIceVolume`](@ref) on `cpu_grid` over the wet cells inside `boxes`, a vector of
`((λ₁, λ₂), (φ₁, φ₂))` longitude and latitude intervals in degrees (the longitude interval runs eastward from λ₁ to
λ₂); the northern hemisphere by default.
"""
SeaIceVolume(cpu_grid; boxes = northern_hemisphere) = SeaIceVolume(box_weights(cpu_grid, boxes), boxes)

"""
$(TYPEDSIGNATURES)

Build a [`SeaIceArea`](@ref) on `cpu_grid` over the wet cells inside `boxes`, as for [`SeaIceVolume`](@ref).
"""
SeaIceArea(cpu_grid; boxes = northern_hemisphere) = SeaIceArea(box_weights(cpu_grid, boxes), boxes)

sea_ice_objective(obj::SeaIceVolume, h, ℵ) = sum(obj.weight .* h .* ℵ)
sea_ice_objective(obj::SeaIceArea, h, ℵ) = sum(obj.weight .* ℵ)

const SeaIceObjective = Union{SeaIceVolume, SeaIceArea}

(obj::SeaIceObjective)(model) =
    sea_ice_objective(obj, interior(model.sea_ice.model.ice_thickness), interior(model.sea_ice.model.ice_concentration))

objective_host(obj::SeaIceObjective, model) =
    sea_ice_objective(obj, Array(interior(model.sea_ice.model.ice_thickness)),
                      Array(interior(model.sea_ice.model.ice_concentration)))

# The ice also answers to the air temperature.
forcing_fields(model::OceanSeaIceAdjointModel) = (; wind_fields(model)..., air_temperature = model.atmosphere.temperature)

initial_state_adjoint(dmodel::OceanSeaIceAdjointModel) =
    (; ocean_initial_state_adjoint(dmodel)...,
       h = Array(interior(dmodel.sea_ice.model.ice_thickness)),
       ℵ = Array(interior(dmodel.sea_ice.model.ice_concentration)))

function ocean_sea_ice_setup(arch, grid, cpu_grid, ocean; Δt, start_date, n_atmosphere_slices, initial_date,
                             dynamics = :none, dynamics_keywords = (;), interface_keywords = (;))
    isnothing(initial_date) && throw(ArgumentError("sea ice needs an initial_date for its ECCO4 initial state"))
    sea_ice = omip_adjoint_sea_ice(grid, cpu_grid, ocean; Δt, initial_date, dynamics, dynamics_keywords)
    forcing = omip_adjoint_forcing(arch; start_date, n_slices = n_atmosphere_slices,
                                   sea_ice_surface = sea_ice_radiation_properties(sea_ice))
    interfaces = ocean_sea_ice_interfaces(forcing.atmosphere, ocean, sea_ice, forcing.radiation; interface_keywords...)
    model = OceanSeaIceModel(ocean, sea_ice; atmosphere = forcing.atmosphere, radiation = forcing.radiation,
                             interfaces, clock = Clock(grid))
    return (; model, cpu_grid, Δt, times = forcing.times, forcing_grid = forcing.grid)
end
