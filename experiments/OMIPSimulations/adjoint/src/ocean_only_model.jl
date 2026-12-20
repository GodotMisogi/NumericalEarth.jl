#####
##### Ocean-only OMIP model for differentiation
#####
# The OMIP ocean physics (tripolar grid, ETOPO bathymetry, WOA initial state, CATKE + GM/Redi +
# biharmonic closures, TEOS-10, split-explicit free surface, SplitRK3) coupled to the prescribed JRA55
# atmosphere and radiation through `OceanOnlyModel`. The same construction runs on `CPU()` and on
# `ReactantState()`: the forcing window is loaded into memory up front and nothing reads from disk
# during a time step.

# The 2° regridded bathymetry leaves a wet path through Panama; land the isthmus so the Atlantic and
# Pacific are separate basins.
function close_central_american_isthmus!(bottom_height)
    grid = bottom_height.grid
    for j in 1:size(grid, 2), i in 1:size(grid, 1)
        λ = λnode(i, j, 1, grid, Center(), Center(), Center())
        φ = φnode(i, j, 1, grid, Center(), Center(), Center())
        (276 <= λ <= 284 && 7 <= φ <= 12) && (bottom_height[i, j, 1] = 0)
    end
    return bottom_height
end

"""
$(TYPEDSIGNATURES)

The 2° tripolar OMIP grid with ETOPO bathymetry, returned as `(; grid, cpu_grid)`: the grid on `arch`
and its `CPU()` twin. The bathymetry is regridded on the CPU (host work) and copied onto `arch`.
"""
function omip_adjoint_grid(arch; Nx = 180, Ny = 60, Nz = 20, depth = 5500)
    z = ExponentialDiscretization(Nz, -depth, 0; scale = exponential_scale(Nz, depth, nothing))
    size, halo = (Nx, Ny, Nz), (8, 8, 8)

    cpu_underlying = TripolarGrid(CPU(); size, z, halo)
    cpu_bottom = regrid_bathymetry(cpu_underlying; minimum_depth = 20, major_basins = 1, interpolation_passes = 25)
    close_central_american_isthmus!(cpu_bottom)
    regularize_fold_metrics!(cpu_underlying)
    cpu_grid = ImmersedBoundaryGrid(cpu_underlying, GridFittedBottom(cpu_bottom))
    arch isa CPU && return (; grid = cpu_grid, cpu_grid)

    underlying = regularize_fold_metrics!(with_topology_of(cpu_underlying, TripolarGrid(arch; size, z, halo)))
    bottom = Field{Center, Center, Nothing}(underlying)
    parent(bottom) .= Array(parent(cpu_bottom))
    return (; grid = ImmersedBoundaryGrid(underlying, GridFittedBottom(bottom)), cpu_grid)
end

"""
$(TYPEDSIGNATURES)

The NEMO eORCA1 grid with its own bathymetry, `Nz` exponentially spaced levels (the top one `Δz_top` meters thick, when given)
and a static vertical coordinate, returned as `(; grid, cpu_grid)`: the grid on `arch` and its `CPU()` twin. The mesh is read and assembled on the CPU
and moved onto `arch`.
"""
function orca_adjoint_grid(arch; Nz = 40, depth = 5500, Δz_top = nothing)
    z = ExponentialDiscretization(Nz, -depth, 0; scale = exponential_scale(Nz, depth, Δz_top))
    cpu_grid = ORCAGrid(CPU(); dataset = ORCAOne(), Nz, z, halo = (8, 8, 8), major_basins = 1,
                        active_cells_map = false)
    arch isa CPU && return (; grid = cpu_grid, cpu_grid)

    global_cpu_grid[] = cpu_grid
    return (; grid = grid_on(arch, cpu_grid), cpu_grid)
end

# The part of a global host array, halos included, that `grid` holds: all of it, or on a grid divided over MPI ranks in
# y, whose parts are equal, this rank's rows.
local_part(grid, a) = a

function local_part(grid::DistributedGrid, a)
    arch = architecture(grid)
    size(grid, 1) + 2grid.Hx == size(a, 1) || error("only y-partitions are supported")
    j₀ = (arch.local_index[2] - 1) * size(grid, 2)
    return selectdim(a, 2, j₀ + 1:j₀ + size(grid, 2) + 2grid.Hy)
end

# The global host grid, from which a divided grid's widened halos are cut.
const global_cpu_grid = Ref{Any}(nothing)

rank_grid(arch, cpu_underlying) = on_architecture(arch, cpu_underlying)
rank_grid(arch::Distributed, cpu_underlying) = distribute_tripolar_grid(arch, cpu_underlying)

# The global immersed grid `cpu_grid` on `arch`, or on an `arch` divided over MPI ranks, this rank's part of it.
function grid_on(arch, cpu_grid)
    underlying = rank_grid(arch, cpu_grid.underlying_grid)
    bottom = Field{Center, Center, Nothing}(underlying)
    copyto!(parent(bottom), collect(local_part(underlying, parent(cpu_grid.immersed_boundary.bottom_height))))
    return ImmersedBoundaryGrid(underlying, GridFittedBottom(bottom))
end

# TODO: on `Distributed(ReactantState())` Oceananigans' `TripolarGrid` gives the northern side a `Connected` topology
# in place of the fold. The split-explicit free surface then widens the halos as it does between MPI ranks, and
# `with_halo` returns the widened grid unsharded. The sharded arrays are global, so the serial topology is the right
# one; Oceananigans should build the grid with it.
with_topology_of(reference, grid) =
    OrthogonalSphericalShellGrid{topology(reference)...}((getfield(grid, name) for name in fieldnames(typeof(grid)))...)

# TODO: Oceananigans' `TripolarGrid` sets Δxᶠᶜᵃ, Δyᶠᶜᵃ and Azᶠᶜᵃ to zero at the fold's singular u-points (i = 1 and
# Nx ÷ 2 + 1, j = Ny), so their inverses are Inf. The cells there are land and the forward model masks the 0/0, but
# reverse mode multiplies zero adjoints by the masked NaN, which pollutes the shadows beside the fold, the GM/Redi
# diffusivity fields' included. Giving those points their eastern neighbor's metrics leaves the forward model
# bit-identical (2°, CPU) and the shadows finite; Oceananigans should give them finite metrics.
function regularize_fold_metrics!(grid)
    j = grid.Ny + grid.Hy   # the fold row in the parent arrays
    for (metric, inverse) in ((:Δxᶠᶜᵃ, :Δx⁻¹ᶠᶜᵃ), (:Δyᶠᶜᵃ, :Δy⁻¹ᶠᶜᵃ), (:Azᶠᶜᵃ, :Az⁻¹ᶠᶜᵃ))
        a, a⁻¹ = Array(parent(getproperty(grid, metric))), Array(parent(getproperty(grid, inverse)))
        for i in findall(iszero, view(a, :, j))
            a[i + 1, j] > 0 || error("$metric is zero at both ($i, $j) and its eastern neighbor in the parent array")
            a[i, j] = a[i + 1, j]
            a⁻¹[i, j] = 1 / a[i, j]
        end
        copyto!(parent(getproperty(grid, metric)), a)
        copyto!(parent(getproperty(grid, inverse)), a⁻¹)
    end
    return grid
end

"""
$(TYPEDSIGNATURES)

The OMIP ocean simulation on `grid`: `omip_closure` (CATKE by default, GM/Redi when `κ_skew` and
`κ_symmetric` are given, biharmonic viscosity from `biharmonic_timescale`, Laplacian horizontal tracer diffusion of
`horizontal_diffusivity` (m² s⁻¹) when given, biharmonic tracer diffusion Az² / `biharmonic_tracer_timescale` (s)
when given, implicit convective adjustment of tracers with diffusivity `convective_adjustment` (m² s⁻¹) where
N² < 0, when given, Laplacian horizontal viscosity `laplacian_viscosity` (m² s⁻¹) when given, or the grid-scaled
`viscous_velocity` √Az / 2 for a `viscous_velocity` in m s⁻¹), the no-slip side-wall stress of that viscosity when
`no_slip_sides` (free slip otherwise), advection by
`advection`
(`:weno`, split WENO, or `:upwind3`, linear third-order upwind; both explicit in the vertical), buoyancy gradients
stored in fields when `materialize_buoyancy_gradients` (see [`freeze_buoyancy_gradients!`](@ref)), GM/Redi
diffusivities held in uniform center fields instead of numbers when `eddy_diffusivity_fields` (so that they are
device arrays with a gradient, see [`eddy_diffusivity_gradient`](@ref)),
enstrophy-conserving Coriolis, `substeps` split-explicit
barotropic substeps and SplitRK3 time stepping. `radiative_forcing` is the penetrating shortwave scheme, or `nothing`
when the whole surface heat flux enters the top cell. The initial state is the WOA annual climatology
converted to TEOS-10 variables on `cpu_grid` and copied onto `grid`, or ECCO4's monthly mean for
`initial_date` when one is given.
"""
function omip_adjoint_ocean(grid, cpu_grid; Δt, substeps = 50, vertical_closure = :catke,
                            κ_skew = 800, κ_symmetric = 800, biharmonic_timescale = 50days, initial_date = nothing,
                            advection = :weno, horizontal_diffusivity = nothing, biharmonic_tracer_timescale = nothing,
                            convective_adjustment = nothing, laplacian_viscosity = nothing, viscous_velocity = nothing,
                            no_slip_sides = false, materialize_buoyancy_gradients = false,
                            eddy_diffusivity_fields = false, radiative_forcing = nothing,
                            additional_surface_fluxes = NamedTuple())

    if eddy_diffusivity_fields && !isnothing(κ_skew)
        κ_skew, κ_symmetric = uniform_center_field(grid, κ_skew), uniform_center_field(grid, κ_symmetric)
    end
    closure = omip_closure(vertical_closure; grid, κ_skew, κ_symmetric, biharmonic_timescale, laplacian_viscosity,
                           viscous_velocity,
                           background_vertical_diffusivity = :henyey)
    isnothing(horizontal_diffusivity) ||
        (closure = (closure..., HorizontalScalarDiffusivity(κ = horizontal_diffusivity)))
    # The same Az² / λ coefficient as the biharmonic viscosity: a two-cell oscillation decays in λ/64 to λ/16.
    isnothing(biharmonic_tracer_timescale) ||
        (closure = (closure..., HorizontalScalarBiharmonicDiffusivity(κ = νhb, discrete_form = true,
                                                                      parameters = biharmonic_tracer_timescale)))
    # Removes the statically unstable columns CATKE leaves at this resolution; its diffusivity is piecewise constant
    # in the state, so the adjoint sees it as fixed.
    isnothing(convective_adjustment) ||
        (closure = (closure..., ConvectiveAdjustmentVerticalDiffusivity(convective_κz = convective_adjustment)))

    # Vertical advection is explicit: the adaptive implicit discretization keeps host state. Third-order upwind
    # is linear in the advected field, so its adjoint has none of the WENO weights' derivatives.
    momentum_advection, tracer_scheme = if advection === :weno
        (split_momentum_advection(:weno, 5, ExplicitTimeDiscretization()),
         split_tracer_advection(7, ExplicitTimeDiscretization(), 3))   # OMIPSimulations' default buffer order
    elseif advection === :upwind3
        upwind = UpwindBiased(order = 3)
        (VectorInvariant(vorticity_scheme = upwind, vertical_advection_scheme = upwind,
                         divergence_scheme = upwind, kinetic_energy_gradient_scheme = upwind),
         upwind)
    else
        throw(ArgumentError("advection must be :weno or :upwind3, got $advection"))
    end

    no_slip_sides && isnothing(viscous_velocity) &&
        throw(ArgumentError("no_slip_sides takes its viscosity from viscous_velocity, which is not set"))
    boundary_conditions = if no_slip_sides
        parameters = (U = viscous_velocity, r = 1 / 4Δt)
        u_wall = FluxBoundaryCondition(u_side_wall_flux; discrete_form = true, parameters)
        v_wall = FluxBoundaryCondition(v_side_wall_flux; discrete_form = true, parameters)
        (u = FieldBoundaryConditions(immersed = ImmersedBoundaryCondition(south = u_wall, north = u_wall)),
         v = FieldBoundaryConditions(immersed = ImmersedBoundaryCondition(west = v_wall, east = v_wall)))
    else
        NamedTuple()
    end

    ocean = ocean_simulation(grid;
                             Δt,
                             timestepper = :SplitRungeKutta3,
                             free_surface = SplitExplicitFreeSurface(; substeps),
                             coriolis = HydrostaticSphericalCoriolis(scheme = EnstrophyConserving()),
                             closure,
                             momentum_advection,
                             tracer_advection = (T = tracer_scheme, S = tracer_scheme),
                             radiative_forcing,
                             additional_surface_fluxes,
                             implicit_bottom_drag = true,
                             boundary_conditions,
                             materialize_buoyancy_gradients,
                             warn = false)

    T_init = CenterField(cpu_grid)
    S_init = CenterField(cpu_grid)
    if isnothing(initial_date)
        set!(T_init, Metadatum(:temperature; dataset = WOAAnnual()))
        set!(S_init, Metadatum(:salinity;    dataset = WOAAnnual()))
        woa_to_teos10!(T_init, S_init)
    else
        set!(T_init, Metadatum(:temperature; dataset = ECCO4Monthly(), date = initial_date))
        set!(S_init, Metadatum(:salinity;    dataset = ECCO4Monthly(), date = initial_date))
        ecco_to_teos10!(T_init, S_init)
    end
    copyto!(parent(ocean.model.tracers.T), collect(local_part(grid, parent(T_init))))
    copyto!(parent(ocean.model.tracers.S), collect(local_part(grid, parent(S_init))))

    return ocean
end

# No-slip stress on a side wall half a cell from the velocity point, 2ν u / Δ with ν = U √Az / 2. The exchange
# velocity is capped at r Δ because the stress is explicit: uncapped, it exceeds the time stepper's limit in the
# straits where the grid spacing is edited down to 10–20 km.
@inline u_side_wall_flux(i, j, k, grid, clock, Φ, p) =
    @inbounds - min(p.U * sqrt(Azᶠᶜᶜ(i, j, k, grid)) / Δyᶠᶜᶜ(i, j, k, grid), p.r * Δyᶠᶜᶜ(i, j, k, grid)) * Φ.u[i, j, k]
@inline v_side_wall_flux(i, j, k, grid, clock, Φ, p) =
    @inbounds - min(p.U * sqrt(Azᶜᶠᶜ(i, j, k, grid)) / Δxᶜᶠᶜ(i, j, k, grid), p.r * Δxᶜᶠᶜ(i, j, k, grid)) * Φ.v[i, j, k]

# A center field equal to `value` in every cell, halos included.
uniform_center_field(grid, value) = fill_everywhere!(CenterField(grid), value)

function fill_everywhere!(field, value)
    copyto!(parent(field), fill(convert(eltype(field), value), size(parent(field))))
    return field
end

# The atmosphere's and radiation's forcing series.
forcing_series(atmosphere, radiation) =
    (atmosphere.velocities.u, atmosphere.velocities.v, atmosphere.temperature, atmosphere.specific_humidity,
     atmosphere.pressure, atmosphere.precipitation_flux.rain, atmosphere.precipitation_flux.snow,
     radiation.downwelling_shortwave, radiation.downwelling_longwave)

# Host array, halos included, of `series` on `grid` at `n_slices` three-hourly times. The multi-year JRA55's means are
# stamped at the centers of their intervals, so they have one slice more and each time falls halfway between two.
function interpolated_slices(series, grid, n_slices)
    staggered = length(series.times) == n_slices + 1
    earlier, later = Field{Center, Center, Nothing}(grid), Field{Center, Center, Nothing}(grid)
    slices = zeros(size(parent(earlier))..., n_slices)
    for n in 1:n_slices
        interpolate!(earlier, series[n])
        staggered && interpolate!(later, series[n + 1])
        slices[:, :, :, n] .= staggered ? (parent(earlier) .+ parent(later)) ./ 2 : parent(earlier)
    end
    return slices
end

# `n_slices` three-hourly slices of JRA55 from `start_date`, read from `dir` and interpolated onto `grid` (on the CPU):
# host arrays in the order of `forcing_series`, with their times and the atmosphere's layer heights.
function jra55_slices(grid; dataset, dir, start_date, n_slices)
    kw = (; dataset, dir, start_date, end_date = start_date + Hour(3 * (n_slices - 1)),
            time_indices_in_memory = n_slices + 1)
    atmosphere = JRA55PrescribedAtmosphere(CPU(); kw..., prefetch = false)
    radiation  = JRA55PrescribedRadiation(CPU(); kw..., sea_ice_surface = nothing)
    slices = map(series -> interpolated_slices(series, grid, n_slices), forcing_series(atmosphere, radiation))
    return (; slices, times = atmosphere.velocities.u.times, atmosphere.surface_layer_height,
              atmosphere.boundary_layer_height)
end

load_slices!(atmosphere, radiation, slices) =
    foreach((series, host) -> copyto!(parent(series), host), forcing_series(atmosphere, radiation), slices)

"""
$(TYPEDSIGNATURES)

Replace the forcing of `model` by as many three-hourly JRA55 slices from `start_date`, read from `dir`. The model's
clocks keep counting from the first slice.
"""
function load_jra55_forcing!(model; dataset, dir = default_download_directory(dataset), start_date)
    atmosphere, radiation = model.atmosphere, model.radiation
    grid = jra55_forcing_grid(dataset)
    (; slices) = jra55_slices(grid; dataset, dir, start_date, n_slices = length(atmosphere.times))
    load_slices!(atmosphere, radiation, slices)
    return nothing
end

# Regular latitude-longitude grid of JRA55's size.
# Float64, not JRA55's Float32: with a traced clock, Oceananigans' time interpolation
# `ifelse(n₁ == n₂, ψ₁, ψ̃)` would mix the Float32 slice with the Float64-weighted blend, and Reactant
# cannot raise the resulting union. TODO: convert ψ₁ to eltype(ψ̃) in Oceananigans' `interpolate`.
jra55_forcing_grid(dataset) =
    LatitudeLongitudeGrid(CPU(), Float64; size = size(dataset, :temperature)[1:2], longitude = (0, 360),
                          latitude = (-90, 90), topology = (Periodic, Bounded, Flat))

const ocean_surface_radiation = SurfaceRadiationProperties(0.06, 1.0)

"""
$(TYPEDSIGNATURES)

JRA55 atmosphere and downwelling radiation of `dataset`, read from `dir`, for `n_slices` three-hourly slices from
`start_date`, interpolated on the CPU onto a regular latitude-longitude grid of the same size and copied into in-memory
`PrescribedAtmosphere` and `PrescribedRadiation` objects on `arch`, so that the coupled time step does no file I/O and
no search over Gaussian latitudes. `sea_ice_surface` holds the radiative properties of the ice surface, when there is
one.
"""
function omip_adjoint_forcing(arch; start_date = DateTime(1990, 1, 1), n_slices = 16, sea_ice_surface = nothing,
                              dataset = RepeatYearJRA55(), dir = default_download_directory(dataset))
    cpu_grid = jra55_forcing_grid(dataset)
    (; slices, times, surface_layer_height, boundary_layer_height) =
        jra55_slices(cpu_grid; dataset, dir, start_date, n_slices)

    # `Clock(grid)` keeps time on the device under ReactantState; the default host Float64 clock would be
    # read as a constant, and ticked, at trace time. Every rank of a divided model holds the whole atmosphere.
    grid = on_architecture(child_architecture(arch), cpu_grid)
    atmosphere = PrescribedAtmosphere(grid, times; clock = Clock(grid), surface_layer_height, boundary_layer_height)
    radiation  = PrescribedRadiation(grid, times; clock = Clock(grid), ocean_surface = ocean_surface_radiation,
                                     sea_ice_surface)
    load_slices!(atmosphere, radiation, slices)
    update_state!(atmosphere)
    update_state!(radiation)

    return (; atmosphere, radiation, times, grid = cpu_grid)
end

# Upward salt flux relaxing the surface salinity toward `salinity`, as an ocean's additional surface flux.
struct SurfaceSalinityRestoring{S, FT} <: Function
    salinity :: S
    piston_velocity :: FT   # m s⁻¹
end

Adapt.adapt_structure(to, r::SurfaceSalinityRestoring) =
    SurfaceSalinityRestoring(Adapt.adapt(to, r.salinity), r.piston_velocity)

@inline (r::SurfaceSalinityRestoring)(i, j, grid, clock, fields) =
    @inbounds - r.piston_velocity * (r.salinity[i, j, 1] - fields.S[i, j, size(grid, 3)])

"""
$(TYPEDSIGNATURES)

Build the ocean-only OMIP model on `arch` and return `(; model, cpu_grid, Δt, times)`: the
`OceanOnlyModel`, the `CPU()` twin of its grid (for host-side geometry), the time step and the forcing
times. `arch` is `CPU()` or `ReactantState()`; keyword arguments go to [`omip_adjoint_grid`](@ref),
[`omip_adjoint_ocean`](@ref) and [`omip_adjoint_forcing`](@ref). With `sea_ice`, the model is an `OceanSeaIceModel`
with the sea ice of [`omip_adjoint_sea_ice`](@ref), thermodynamic only or moving with `sea_ice_dynamics` (`:free_drift` or `:evp`, built with `sea_ice_dynamics_keywords`),
and `initial_date` (ECCO4's month for the ocean and ice initial state) is required; `sea_ice_interface_keywords` go to
its flux solvers (`atmosphere_ocean_flux_iterations`, `atmosphere_ocean_flux_relaxation`).

`mesh` is `:tripolar` or `:orca` ([`orca_adjoint_grid`](@ref), whose top cell is `Δz_top` meters thick when given).
`dataset` and `forcing_dir` are the JRA55 dataset and its directory. `bulk_fluxes` is `:ncar` (Large and Yeager) or `:corrected`, OMIPSimulations' COARE fluxes and salinity-aware
surface humidity, both with a fixed iteration count. With `shortwave_penetration`, shortwave is absorbed over depth by
a two-color scheme; with `salinity_piston_velocity` (m day⁻¹), the surface salinity is restored to the WOA
climatology. The chlorophyll and salinity climatologies are averages over `climatology_months` months from `start_date`.
"""
function omip_adjoint_setup(arch; Nx = 180, Ny = 60, Nz = 20, depth = 5500, Δt = 7200.0, substeps = 50,
                            vertical_closure = :catke, κ_skew = 800, κ_symmetric = 800,
                            biharmonic_timescale = 50days, advection = :weno, horizontal_diffusivity = nothing,
                            biharmonic_tracer_timescale = nothing, convective_adjustment = nothing,
                            laplacian_viscosity = nothing, viscous_velocity = nothing, no_slip_sides = false,
                            materialize_buoyancy_gradients = false,
                            start_date = DateTime(1990, 1, 1), n_atmosphere_slices = 16,
                            sea_ice = false, sea_ice_dynamics = :none, sea_ice_dynamics_keywords = (;),
                            sea_ice_interface_keywords = (;), initial_date = nothing,
                            mesh = :tripolar, Δz_top = nothing, dataset = RepeatYearJRA55(),
                            forcing_dir = default_download_directory(dataset), bulk_fluxes = :ncar,
                            shortwave_penetration = false, salinity_piston_velocity = nothing, climatology_months = 3)

    bulk_fluxes in (:ncar, :corrected) || throw(ArgumentError("bulk_fluxes must be :ncar or :corrected, got $bulk_fluxes"))
    grid, cpu_grid = mesh === :orca     ? orca_adjoint_grid(arch; Nz, depth, Δz_top) :
                     mesh === :tripolar ? omip_adjoint_grid(arch; Nx, Ny, Nz, depth) :
                     throw(ArgumentError("mesh must be :tripolar or :orca, got $mesh"))
    dates = [start_date + Month(n) for n in 0:climatology_months-1]
    radiative_forcing = shortwave_penetration ? window_mean_two_color_radiation(grid, cpu_grid, dates) : nothing
    additional_surface_fluxes = if isnothing(salinity_piston_velocity)
        NamedTuple()
    else
        monthly = parent(woa_surface_salinity_series(cpu_grid, cpu_grid, dates))
        salinity = Field{Center, Center, Nothing}(grid)
        copyto!(parent(salinity), collect(local_part(grid, dropdims(sum(monthly; dims = 4); dims = 4) ./ length(dates))))
        (; S = SurfaceSalinityRestoring(salinity, salinity_piston_velocity / days))
    end
    ocean = omip_adjoint_ocean(grid, cpu_grid; Δt, substeps, vertical_closure, κ_skew, κ_symmetric,
                               biharmonic_timescale, advection, horizontal_diffusivity, biharmonic_tracer_timescale,
                               convective_adjustment, laplacian_viscosity, viscous_velocity, no_slip_sides, materialize_buoyancy_gradients, initial_date,
                               radiative_forcing, additional_surface_fluxes)
    sea_ice && return ocean_sea_ice_setup(arch, grid, cpu_grid, ocean; Δt, start_date, n_atmosphere_slices, initial_date,
                                          dynamics = sea_ice_dynamics, dynamics_keywords = sea_ice_dynamics_keywords,
                                          interface_keywords = sea_ice_interface_keywords)
    forcing  = omip_adjoint_forcing(arch; start_date, n_slices = n_atmosphere_slices, dataset, dir = forcing_dir)

    # A fixed iteration count, so the flux solver traces.
    flux_kw = bulk_fluxes === :ncar ?
        (; atmosphere_ocean_fluxes = ncar_atmosphere_ocean_fluxes(Float64)) :
        (; atmosphere_ocean_fluxes = corrected_atmosphere_ocean_fluxes(Float64; solver_stop_criteria = FixedIterations(10)),
           atmosphere_ocean_interface_specific_humidity = saturation_enhanced_humidities(Float64).ocean)
    interfaces = ComponentInterfaces(forcing.atmosphere, ocean, default_sea_ice();
                                     radiation = forcing.radiation, flux_kw...)

    # The coupled clock times the atmosphere and radiation interpolation; on the device for the same reason.
    model = OceanOnlyModel(ocean; atmosphere = forcing.atmosphere, radiation = forcing.radiation, interfaces,
                           clock = Clock(grid))

    return (; model, cpu_grid, Δt, times = forcing.times, forcing_grid = forcing.grid)
end

# The forcing's clocks tick before the ocean's first stage, and the coupled update follows its last.
function time_step_stage!(model::EarthSystemModel, Δt, ::Val{stage}) where stage
    ocean = model.ocean.model
    if stage == 1
        time_step!(model.radiation, Δt)
        time_step!(model.atmosphere, Δt)
    end
    time_step_stage!(ocean, Δt, Val(stage))
    if stage == ocean.timestepper.Nstages
        time_step!(model.sea_ice, Δt)
        tick!(model.clock, Δt)
        update_state!(model)
    end
    keep_messages!(ocean)
    return nothing
end
