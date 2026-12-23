module OMIPAdjoint

export omip_adjoint_setup, ecco_adjoint_setup, PrescribedFluxOcean,
       OverturningStrength, BandOverturningStrength, SeaIceVolume, SeaIceArea, OceanHeatContent, ocean_regions,
       objective_host, load_jra55_forcing!,
       overturning_profile, row_overturning_geometry, forward_state,
       initial_state_adjoint, wind_speed_direction,
       roll_barotropic_substeps!, freeze_mixing!, freeze_buoyancy_gradients!, freeze_convective_flux!,
       freeze_small_tke!, freeze_weak_stratification!, freeze_entrainment!, freeze_eddy_stratification!, freeze_skin_temperature_guess!, freeze_ice_viscosities!, free_drift_derivative!,
       adjoint_compile_options, snapshot_state, build_primal, build_gradient, build_checkpointed_gradient,
       AdjointDamping, AdjointTrace, step_adjoint_growth, step_dot_products,
       wind_gradient, forcing_gradient, surface_geometry, shadow_census, print_shadow_census,
       taylor_remainder_check, finite_difference_scan, smooth_flux_controls,
       eddy_diffusivity_gradient, eddy_diffusivity, set_eddy_diffusivity!, eddy_diffusivity_taylor_check,
       compile_checkpointed_thunks, checkpointed_gradient, window_average_objective!,
       TracerWeights, TracerMisfit, observed_cells, misfit, build_eddy_calibration, bfgs_minimize

using Oceananigans
using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Units: days
using Oceananigans.Architectures: CPU, ReactantState, architecture, child_architecture, on_architecture,
                                  convert_to_device, AbstractArchitecture
using Oceananigans.Grids: AbstractGrid, ExponentialDiscretization, LatitudeLongitudeGrid, inactive_node, peripheral_node,
                          λnode, φnode, znode, Center, Face, Periodic, Bounded, Flat, volume_kernel_parameters,
                          OrthogonalSphericalShellGrid, topology, halo_size
using Oceananigans.Operators: Δxᶜᶠᶜ, Δzᶜᶠᶜ, Δyᶠᶜᶜ, Δzᶠᶜᶜ, Azᶜᶜᶜ, Azᶠᶜᶜ, Azᶜᶠᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, intrinsic_vector,
                              Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ, ℑxyᶠᶠᵃ, ℑxyᶜᶜᵃ, Azᶠᶠᶜ, ∂xᶠᶜᶜ, ∂yᶜᶠᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!, cache_boundary_conditions!,
                                       FieldBoundaryConditions, FluxBoundaryCondition
using Oceananigans.Fields: Field, CenterField, interior, interpolate!, instantiated_location
using Oceananigans.OutputReaders: FieldTimeSeries, cpu_interpolating_time_indices
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom, ImmersedBoundaryCondition
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid, distribute_tripolar_grid
using Oceananigans.DistributedComputations: Distributed, DistributedGrid
using Oceananigans.BuoyancyFormulations: BuoyancyFormulations, BuoyancyForce
using Oceananigans.Coriolis: HydrostaticSphericalCoriolis, EnstrophyConserving
using Oceananigans.TurbulenceClosures: TurbulenceClosures, ExplicitTimeDiscretization, HorizontalScalarDiffusivity,
                                     HorizontalScalarBiharmonicDiffusivity, ConvectiveAdjustmentVerticalDiffusivity,
                                     IsopycnalSkewSymmetricDiffusivity, ∂ⱼ_τ₁ⱼ, ∂ⱼ_τ₂ⱼ, ∇_dot_qᶜ, with_tracers,
                                     step_closure_prognostics!
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: FlavorOfCATKE, CATKEVerticalDiffusivity, CATKEMixingLength
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels, HydrostaticFreeSurfaceModel
using Oceananigans.TimeSteppers: TimeSteppers, Clock, time_step!, update_state!, tick!, rk_substep!, cache_current_fields!
using Oceananigans.Utils: configure_kernel, launch!, KernelParameters
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces:
    SplitExplicitFreeSurfaces, SplitExplicitFreeSurface, ExtendedHalos,
    _split_explicit_barotropic_velocity!, _split_explicit_free_surface!

using NumericalEarth: OceanOnlyModel, OceanSeaIceModel, EarthSystemModel, PrescribedAtmosphere, PrescribedRadiation,
                      SurfaceRadiationProperties, regrid_bathymetry
using NumericalEarth.Oceans: Oceans, ocean_simulation, TwoColorRadiation, absorption_coefficient, equivalent_chlorophyll
using NumericalEarth.Bathymetry: ORCAGrid
using NumericalEarth.SeaIces: sea_ice_simulation
using NumericalEarth.Radiations: SeaIceAlbedo
using NumericalEarth.DataWrangling: Metadatum
using NumericalEarth.DataWrangling.WOA: WOAAnnual, WOAMonthly
using NumericalEarth.DataWrangling.ORCA: ORCAOne
using NumericalEarth.DataWrangling.SeaWiFS: SeaWiFSMonthly
using NumericalEarth.DataWrangling.ECCO: ECCO4Monthly
using NumericalEarth.DataWrangling: default_download_directory
using NumericalEarth.DataWrangling.JRA55: RepeatYearJRA55, JRA55PrescribedAtmosphere, JRA55PrescribedRadiation
using NumericalEarth.EarthSystemModels: default_sea_ice, reference_density, heat_capacity, ocean_surface_velocities
using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, ComponentInterfaces, net_fluxes,
                                                              FixedIterations, CoefficientBasedFluxes,
                                                              LargeYeagerTransferCoefficients,
                                                              InterfaceTemperatureMeltwater

using OMIPSimulations: omip_closure, split_momentum_advection, split_tracer_advection, exponential_scale, νhb,
                       ncar_atmosphere_ocean_fluxes, corrected_atmosphere_ocean_fluxes, woa_to_teos10!, approx_pressure_dbar,
                       ncar_atmosphere_sea_ice_fluxes, corrected_ice_ocean_heat_flux, saturation_enhanced_humidities

using ClimaSeaIce: SeaIceModel, ForwardEulerTimeStepper, ConductiveFlux, compute_tendencies!,
                   dynamic_time_step!, ice_mass, default_sea_ice_boundary_conditions
using ClimaSeaIce.SeaIceDynamics: SeaIceDynamics, SeaIceMomentumEquation, SemiImplicitStress, time_step_momentum!,
                                  materialize_stress, update_external_stress!, explicit_τx, explicit_τy,
                                  implicit_τx_coefficient, implicit_τy_coefficient, x_f_cross_U_2D, y_f_cross_U_2D,
                                  LandfastBasalStress, basal_stress_magnitude, update_free_surface!
using ClimaSeaIce.Rheologies: ElastoViscoPlasticRheology, strain_rate_xx, strain_rate_yy, strain_rate_xy, ice_pressure,
                              lateral_boundary_condition, initialize_rheology!, finalize_rheology!,
                              ∂ⱼ_σ₁ⱼ, ∂ⱼ_σ₂ⱼ, immersed_∂ⱼ_σ₁ⱼ, immersed_∂ⱼ_σ₂ⱼ, sum_of_forcing_u, sum_of_forcing_v,
                              compute_substep_Δtᶠᶜᶜ, compute_substep_Δtᶜᶠᶜ
using ClimaSeaIce.SeaIceThermodynamics: SeaIceThermodynamics, thermodynamic_time_step!, UniformThicknessDistribution,
                                        ProportionalEvolution, concentration_thermodynamic_step

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using Reactant: Reactant, @compile, @trace, @allowscalar
using SeawaterPolynomials.TEOS10: Sᴬ_from_Sᴾ, Θ_from_θᴾ
using Enzyme: autodiff, set_strong_zero, Reverse, ReverseWithPrimal, Active, Duplicated, Const, make_zero, ignore_derivatives
using Checkpointing: Checkpointing, Revolve, next_action!
using Dates: Dates, DateTime, Hour, Month, Millisecond, month
using Printf: @printf
using DocStringExtensions: TYPEDSIGNATURES

include("ocean_only_model.jl")
include("prescribed_flux_ocean.jl")
include("overturning.jl")
include("heat_content.jl")
include("forward_state.jl")
include("rolled_substeps.jl")
include("frozen_mixing.jl")
include("gradient.jl")
include("flux_control_smoothing.jl")
include("adjoint_damping.jl")
include("adjoint_trace.jl")
include("checkpointed_gradient.jl")
include("step_jacobian.jl")
include("calibration.jl")
include("sea_ice_free_drift.jl")
include("sea_ice_evp.jl")
include("ocean_sea_ice_model.jl")

end # module OMIPAdjoint
