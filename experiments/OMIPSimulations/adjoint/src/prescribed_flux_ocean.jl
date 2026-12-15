#####
##### OMIP ocean driven by prescribed ECCO4 surface fluxes
#####
# The same ocean as the JRA55 setup, but the surface fluxes are ECCO4's monthly wind stress (EXFtaue, EXFtaun),
# net heat flux (oceQnet) and net freshwater flux (oceFWflx), interpolated in time, instead of bulk formulae
# evaluated against a 3-hourly atmosphere. The control is then the wind stress itself on the ocean grid, a
# year is 13 slices instead of 2920, and the initial state is ECCO4's own.
#
# TODO: a prescribed-flux ocean belongs in NumericalEarth.Oceans, with the ECCO variables behind a
# DataWrangling hook.

"""
An ocean simulation whose surface fluxes are read from field time series: `stress` holds the eastward and
northward stress (N m⁻²), `heat_flux` the net heat flux into the ocean (W m⁻²) and `freshwater_flux` the
net freshwater mass flux into the ocean (kg m⁻² s⁻¹), all at cell centers of the ocean grid.
`update_state!` writes them into the ocean's surface flux fields at the current time; `time_step!` steps
the ocean and then updates the fluxes, as the coupled model does.

`shortwave` is `nothing`, or `(; flux, surface_flux)`: the net shortwave flux into the ocean (W m⁻²), which is then
taken out of `heat_flux` at the surface and handed to the ocean's radiative forcing through its `surface_flux`.
`salinity_restoring` is `nothing`, or `(; salinity, piston_velocity, weight, mask)`: the surface salinity is restored
to the series `salinity` with `piston_velocity` (m s⁻¹), and the wet-area mean of the restoring flux, taken with
`weight` (wet-cell area over the total wet area) over the cells of `mask`, is removed so that it adds no salt.
`temperature_floor` is `nothing`, or the temperature (°C) below which no cell is left by `update_state!`.
"""
struct PrescribedFluxOcean{O, S, Q, W, F, FT, P, R, TF}
    ocean :: O
    stress :: S
    heat_flux :: Q
    freshwater_flux :: W
    surface_fluxes :: F
    reference_density :: FT
    heat_capacity :: FT
    shortwave :: P
    salinity_restoring :: R
    temperature_floor :: TF
end

@inline function intrinsic_stress(i, j, k, grid, τᵉ, τⁿ, itp)
    @inbounds return intrinsic_vector(i, j, k, grid, τᵉ[i, j, 1, itp], τⁿ[i, j, 1, itp])
end

@inline intrinsic_zonal_stress(i, j, k, grid, τᵉ, τⁿ, itp)      = intrinsic_stress(i, j, k, grid, τᵉ, τⁿ, itp)[1]
@inline intrinsic_meridional_stress(i, j, k, grid, τᵉ, τⁿ, itp) = intrinsic_stress(i, j, k, grid, τᵉ, τⁿ, itp)[2]

# The ocean's surface flux fields are kinematic and positive upward, −τ / ρ₀ and −Q / (ρ₀ cₚ), except the
# freshwater volume flux Jʷ = F / ρ₀, positive into the ocean; the salinity boundary condition turns it into
# the virtual salt flux. The freshwater arrives at the surface temperature (heat content Tᴺ Jʷ), as in the
# coupled model.
@kernel function _prescribe_surface_fluxes!(fluxes, grid, T, S, τᵉ, τⁿ, Q, F, shortwave, restoring, itp, ρ₀, cₚ)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())
    Qˢʷ = penetrating_shortwave!(shortwave, i, j, itp, inactive, ρ₀, cₚ)
    @inbounds begin
        Jʷ = F[i, j, 1, itp] / ρ₀
        fluxes.u[i, j, 1] = ifelse(inactive, zero(grid), - ℑxᶠᵃᵃ(i, j, kᴺ, grid, intrinsic_zonal_stress, τᵉ, τⁿ, itp) / ρ₀)
        fluxes.v[i, j, 1] = ifelse(inactive, zero(grid), - ℑyᵃᶠᵃ(i, j, kᴺ, grid, intrinsic_meridional_stress, τᵉ, τⁿ, itp) / ρ₀)
        fluxes.T[i, j, 1] = ifelse(inactive, zero(grid), - (Q[i, j, 1, itp] - Qˢʷ) / (ρ₀ * cₚ))
        fluxes.S[i, j, 1] = ifelse(inactive, zero(grid), restoring_salinity_flux(restoring, i, j, kᴺ, itp, S))
        fluxes.η[i, j, 1] = ifelse(inactive, zero(grid), Jʷ)
        fluxes.freshwater_heat_content[i, j, 1] = ifelse(inactive, zero(grid), T[i, j, kᴺ] * Jʷ)
    end
end

# The shortwave part of the net heat flux, which the radiative forcing absorbs over depth instead of the top cell.
# ECCO4's optimized shortwave is negative in places (polar night); that part stays in the surface flux.
@inline penetrating_shortwave!(::Nothing, i, j, itp, inactive, ρ₀, cₚ) = 0

@inline function penetrating_shortwave!(shortwave, i, j, itp, inactive, ρ₀, cₚ)
    Qˢʷ = @inbounds max(0, shortwave.flux[i, j, 1, itp])
    # the radiative forcing's surface flux is positive into the ocean, unlike the boundary fluxes
    @inbounds shortwave.surface_flux[i, j, 1] = ifelse(inactive, zero(Qˢʷ), Qˢʷ / (ρ₀ * cₚ))
    return Qˢʷ
end

# Upward salt flux relaxing the surface salinity toward the series, before its area mean is removed.
# Of the surface flux's type: beside `zero(grid)` in an `ifelse`, an integer zero gives a Float64/Int union,
# which Reactant cannot compile.
@inline restoring_salinity_flux(::Nothing, i, j, kᴺ, itp, S) = zero(eltype(S))

@inline restoring_salinity_flux(restoring, i, j, kᴺ, itp, S) =
    @inbounds - restoring.piston_velocity * (restoring.salinity[i, j, 1, itp] - S[i, j, kᴺ])

remove_area_mean!(flux, ::Nothing) = nothing

function remove_area_mean!(flux, restoring)
    J = interior(flux)
    J .-= sum(restoring.weight .* J) .* restoring.mask
    return nothing
end

limit_temperature!(T, ::Nothing) = nothing

# Halos included, so they stay equal to the interior cells they copy.
function limit_temperature!(T, coldest)
    parent(T) .= max.(parent(T), coldest)
    return nothing
end

function TimeSteppers.update_state!(model::PrescribedFluxOcean)
    limit_temperature!(model.ocean.model.tracers.T, model.temperature_floor)
    grid = model.ocean.model.grid
    arch = architecture(grid)
    τᵉ, τⁿ = model.stress
    # Calendar months are unevenly spaced, so beyond two slices `times` is not a range and Oceananigans' generic
    # `find_time_index` reads `times[n]` at a traced index; under tracing that read is a dynamic slice.
    # TODO: `cpu_interpolating_time_indices` in OceananigansReactantExt should allow it for traced vectors.
    itp = @allowscalar cpu_interpolating_time_indices(arch, τᵉ.times, τᵉ.time_indexing, model.ocean.model.clock.time)
    tracers = model.ocean.model.tracers
    launch!(arch, grid, :xy, _prescribe_surface_fluxes!, model.surface_fluxes, grid, tracers.T, tracers.S,
            τᵉ, τⁿ, model.heat_flux, model.freshwater_flux, model.shortwave, model.salinity_restoring, itp,
            model.reference_density, model.heat_capacity)
    remove_area_mean!(model.surface_fluxes.S, model.salinity_restoring)
    return nothing
end

function TimeSteppers.time_step!(model::PrescribedFluxOcean, Δt)
    time_step!(model.ocean.model, Δt)
    update_state!(model)
    return nothing
end

# Stage `stage` of the ocean's split Runge-Kutta `time_step!`. Every stage restarts from the fields cached at tⁿ, so a
# later stage recovers tⁿ from the previous stage's time.
function time_step_stage!(ocean::HydrostaticFreeSurfaceModel, Δt, ::Val{stage}) where stage
    clock = ocean.clock
    β = ocean.timestepper.β
    if stage == 1
        cache_current_fields!(ocean)
        cache_boundary_conditions!(ocean)
        tⁿ = clock.time
    else
        tⁿ = clock.time - Δt / β[stage - 1]
    end
    Δτ = Δt / β[stage]
    clock.stage = stage
    clock.last_stage_Δt = Δτ
    rk_substep!(ocean, Δτ, [])
    step_closure_prognostics!(ocean, Δτ)
    clock.time = tⁿ + Δτ
    last_stage = stage == ocean.timestepper.Nstages
    last_stage && (clock.last_Δt = Δt)
    update_state!(ocean, [])
    last_stage && (clock.iteration += 1)
    return nothing
end

# A stage of `time_step!(model, Δt)`, the last one completing the step as `time_step!` does.
function time_step_stage!(model::PrescribedFluxOcean, Δt, ::Val{stage}) where stage
    ocean = ocean_model(model)
    time_step_stage!(ocean, Δt, Val(stage))
    stage == ocean.timestepper.Nstages && update_state!(model)
    keep_messages!(ocean)
    return nothing
end

component_clocks(model::PrescribedFluxOcean) = (ocean_model(model).clock,)
wind_fields(model::PrescribedFluxOcean) = (u = model.stress.east, v = model.stress.north)
forcing_fields(model::PrescribedFluxOcean) = (; wind_fields(model)..., heat_flux = model.heat_flux,
                                               freshwater_flux = model.freshwater_flux)
forcing_shadows(dmodel::PrescribedFluxOcean) = (("stress.east", dmodel.stress.east), ("stress.north", dmodel.stress.north),
                                                 ("heat_flux", dmodel.heat_flux), ("freshwater_flux", dmodel.freshwater_flux))

# ECCO's potential temperature and practical salinity → TEOS-10 Conservative Temperature and Absolute Salinity.
function ecco_to_teos10!(T, S)
    grid = T.grid
    Nx, Ny, Nz = size(grid)
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        θ, Sᴾ = T[i, j, k], S[i, j, k]
        (isnan(θ) || isnan(Sᴾ)) && continue
        λ, φ, z = λnode(i, j, k, grid, Center(), Center(), Center()), φnode(i, j, k, grid, Center(), Center(), Center()),
                  znode(i, j, k, grid, Center(), Center(), Center())
        Sᴬ = Sᴬ_from_Sᴾ(Sᴾ, approx_pressure_dbar(z), λ, φ)
        T[i, j, k] = Θ_from_θᴾ(Sᴬ, θ)
        S[i, j, k] = Sᴬ
    end
    return T, S
end

# Monthly ECCO4 surface fields of the months `data_dates`, regridded onto `cpu_grid` and copied into a series on
# `grid` at the times of `dates`.
function ecco_surface_series(grid, cpu_grid, name, dates, data_dates = dates)
    times = [Dates.value(Millisecond(date - first(dates))) / 1000 for date in dates]
    series = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    # Assembled on the host and copied once: Reactant cannot copy into one time slice of a sharded array.
    host = zeros(eltype(grid), size(parent(series)))
    for (n, date) in enumerate(data_dates)
        slice = Field{Center, Center, Nothing}(cpu_grid)
        set!(slice, Metadatum(name; dataset = ECCO4Monthly(), date))
        host[:, :, :, n] .= local_part(grid, parent(slice))
    end
    parent(series) .= host
    return series
end

# The two-color shortwave scheme on `grid` with the blue-green absorption of the SeaWiFS chlorophyll climatology
# averaged over the months of `dates`, held fixed: a compiled step cannot read the monthly files.
function window_mean_two_color_radiation(grid, cpu_grid, dates)
    radiation = TwoColorRadiation(grid; chlorophyll = Field{Center, Center, Nothing}(grid))
    optics = radiation.chlorophyll_optics
    clear_water = equivalent_chlorophyll(optics, 1 / 23)   # where SeaWiFS has no data (polar night, ice)

    chlorophyll = Field{Center, Center, Nothing}(cpu_grid)
    for date in dates
        monthly = Field{Center, Center, Nothing}(cpu_grid)
        set!(monthly, Metadatum(:chlorophyll; dataset = SeaWiFSMonthly(), date = DateTime(2000, month(date), 1)))
        C = parent(monthly)
        parent(chlorophyll) .+= ifelse.(isfinite.(C), C, clear_water) ./ length(dates)
    end
    absorption = Field{Center, Center, Nothing}(cpu_grid)
    parent(absorption) .= absorption_coefficient.(Ref(optics), parent(chlorophyll))

    copyto!(parent(radiation.chlorophyll), collect(local_part(grid, parent(chlorophyll))))
    copyto!(parent(radiation.second_absorption_coefficient), collect(local_part(grid, parent(absorption))))
    return radiation
end

# The coupled model would recompute the absorption from the chlorophyll at every step, in a kernel Reactant cannot trace.
Oceans.compute_absorption_coefficient!(
    ::TwoColorRadiation{<:Any, <:Field{<:Any, <:Any, <:Any, <:Any, <:AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:ReactantState}}},
    time) = nothing

# Surface Absolute Salinity of the WOA monthly climatology for the months of `dates`, as a series on `grid` whose
# times are seconds from the first date.
function woa_surface_salinity_series(grid, cpu_grid, dates)
    times = [Dates.value(Millisecond(date - first(dates))) / 1000 for date in dates]
    series = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    Nx, Ny, Nz = size(cpu_grid)
    for (n, date) in enumerate(dates)
        # The monthly climatology reaches ~1500 m, less than the grid, so only its top level is interpolated.
        native = Field(Metadatum(:salinity; dataset = WOAMonthly(), date = DateTime(2018, month(date), 1)), CPU())
        native_surface = Field{Center, Center, Nothing}(native.grid)
        interior(native_surface) .= interior(native, :, :, size(native.grid, 3):size(native.grid, 3))
        fill_halo_regions!(native_surface)
        salinity = Field{Center, Center, Nothing}(cpu_grid)
        interpolate!(salinity, native_surface)
        slice = Field{Center, Center, Nothing}(cpu_grid)
        for j in 1:Ny, i in 1:Nx
            inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center()) && continue
            λ, φ, z = λnode(i, j, Nz, cpu_grid, Center(), Center(), Center()),
                      φnode(i, j, Nz, cpu_grid, Center(), Center(), Center()),
                      znode(i, j, Nz, cpu_grid, Center(), Center(), Center())
            slice[i, j, 1] = Sᴬ_from_Sᴾ(salinity[i, j, 1], approx_pressure_dbar(z), λ, φ)
        end
        parent(series[n]) .= collect(local_part(grid, parent(slice)))
    end
    return series
end

# Wet-cell area over the total wet area and the wet mask at the surface, (Nx, Ny, 1), on `arch`.
function wet_area_weights(arch, cpu_grid)
    Nx, Ny, Nz = size(cpu_grid)
    mask = [!inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny, _ in 1:1]
    area = [mask[i, j, 1] * Azᶜᶜᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny, _ in 1:1]
    return on_architecture(arch, area ./ sum(area)), on_architecture(arch, Float64.(mask))
end

"""
$(TYPEDSIGNATURES)

Build the OMIP ocean on `arch` driven by `n_months` of ECCO4 monthly wind stress, net heat flux and net
freshwater flux from `start_date`, initialized from ECCO4's temperature and salinity for that month, and
return `(; model, cpu_grid, Δt, times)` as [`omip_adjoint_setup`](@ref) does, with `model` a
[`PrescribedFluxOcean`](@ref). `mesh` is `:tripolar` (`Nx` × `Ny`, [`omip_adjoint_grid`](@ref)) or `:orca`
(eORCA1, [`orca_adjoint_grid`](@ref)). With `shortwave_penetration`, ECCO4's net shortwave flux is absorbed over
depth by a two-color scheme with the window-mean SeaWiFS chlorophyll. With `salinity_piston_velocity` (m day⁻¹), the
surface salinity is restored to the WOA monthly climatology, with no net salt flux. With `forcing_period` (months),
the ECCO4 months repeat with that period (12 repeats the first year). With `temperature_floor` (°C), water colder
than it is set to it after every step, in place of the missing sea ice.
"""
function ecco_adjoint_setup(arch; Nx = 180, Ny = 60, Nz = 20, depth = 5500, Δt = 7200.0, substeps = 50,
                            vertical_closure = :catke, κ_skew = 800, κ_symmetric = 800,
                            biharmonic_timescale = 50days, advection = :weno, horizontal_diffusivity = nothing,
                            biharmonic_tracer_timescale = nothing, convective_adjustment = nothing,
                            laplacian_viscosity = nothing, viscous_velocity = nothing, no_slip_sides = false,
                            materialize_buoyancy_gradients = false,
                            eddy_diffusivity_fields = false, start_date = DateTime(1993, 1, 1), n_months = 2,
                            mesh = :tripolar, shortwave_penetration = false, salinity_piston_velocity = nothing,
                            forcing_period = nothing, temperature_floor = nothing)

    n_months >= 2 || throw(ArgumentError("time interpolation needs n_months ≥ 2, got $n_months"))
    grid, cpu_grid = mesh === :orca     ? orca_adjoint_grid(arch; Nz, depth) :
                     mesh === :tripolar ? omip_adjoint_grid(arch; Nx, Ny, Nz, depth) :
                     throw(ArgumentError("mesh must be :tripolar or :orca, got $mesh"))
    dates = [start_date + Month(n) for n in 0:n_months-1]
    ecco_dates = isnothing(forcing_period) ? dates : [start_date + Month(mod(n, forcing_period)) for n in 0:n_months-1]

    radiative_forcing = shortwave_penetration ? window_mean_two_color_radiation(grid, cpu_grid, dates) : nothing
    ocean = omip_adjoint_ocean(grid, cpu_grid; Δt, substeps, vertical_closure, κ_skew, κ_symmetric,
                               biharmonic_timescale, advection, horizontal_diffusivity, biharmonic_tracer_timescale,
                               convective_adjustment, laplacian_viscosity, viscous_velocity, no_slip_sides, materialize_buoyancy_gradients,
                               eddy_diffusivity_fields, radiative_forcing, initial_date = start_date)

    stress = (east  = ecco_surface_series(grid, cpu_grid, :zonal_wind_stress, dates, ecco_dates),
              north = ecco_surface_series(grid, cpu_grid, :meridional_wind_stress, dates, ecco_dates))
    heat_flux = ecco_surface_series(grid, cpu_grid, :net_heat_flux, dates, ecco_dates)
    freshwater_flux = ecco_surface_series(grid, cpu_grid, :net_freshwater_flux, dates, ecco_dates)

    # ECCO4 names its net shortwave flux into the ocean (oceQsw) `:downwelling_shortwave`.
    shortwave = shortwave_penetration ?
        (flux = ecco_surface_series(grid, cpu_grid, :downwelling_shortwave, dates, ecco_dates),
         surface_flux = radiative_forcing.surface_flux) : nothing

    FT = eltype(grid)
    salinity_restoring = if isnothing(salinity_piston_velocity)
        nothing
    else
        weight, mask = wet_area_weights(arch, cpu_grid)
        (salinity = woa_surface_salinity_series(grid, cpu_grid, dates),
         piston_velocity = convert(FT, salinity_piston_velocity / days), weight, mask)
    end

    model = PrescribedFluxOcean(ocean, stress, heat_flux, freshwater_flux, net_fluxes(ocean),
                                convert(FT, reference_density(ocean)), convert(FT, heat_capacity(ocean)),
                                shortwave, salinity_restoring,
                                isnothing(temperature_floor) ? nothing : convert(FT, temperature_floor))
    update_state!(model)

    return (; model, cpu_grid, Δt, times = heat_flux.times)
end
