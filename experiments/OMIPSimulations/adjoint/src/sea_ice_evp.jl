#####
##### Elasto-visco-plastic sea ice dynamics whose derivatives stay finite, with substeps traced as one loop
#####
# TODO: ClimaSeaIce. Its split-explicit solver for the elasto-visco-plastic rheology has finite values but derivatives
# that reverse-mode differentiation turns into NaN, even in discarded `ifelse` branches:
#   - the viscosities take the root of the shear invariant and of Δ², infinite in derivative for ice at rest;
#   - the relaxation parameter, the tendencies and the velocity step divide by the ice mass, zero over open water and
#     land, and repair the result afterwards (`isnan`, `ifelse`);
#   - `LandfastBasalStress` takes the ice speed, infinite in derivative at rest;
#   - the free drift of marginal ice and the ocean drag take the root of a stress and of a relative velocity.
# And its substeps are a Julia loop, so a traced step carries one copy of the four kernels per substep.
# So the solver here repeats ClimaSeaIce's substep with each of these written to stay finite, by dispatch on its own
# type; the values equal ClimaSeaIce's to round-off for a drag without a minimum speed. On `ReactantState` grids the
# substeps trace as one loop.

"""
    NonsingularSplitExplicitSolver(substeps)

A solver for a `SeaIceMomentumEquation` with an `ElastoViscoPlasticRheology` that subcycles the ice momentum
`substeps` times per time step as ClimaSeaIce's `SplitExplicitSolver` does, with derivatives that stay finite for ice
at rest and where there is no ice. `substeps` is even: the order in which u and v are stepped alternates.
"""
struct NonsingularSplitExplicitSolver
    substeps :: Int

    function NonsingularSplitExplicitSolver(substeps)
        iseven(substeps) || throw(ArgumentError("the substeps come in pairs, got $substeps"))
        return new(substeps)
    end
end

const NonsingularEVPMomentumEquation = SeaIceMomentumEquation{<:NonsingularSplitExplicitSolver}

@inline positive_or_one(x) = ifelse(x > 0, x, one(x))

@inline function SeaIceDynamics.explicit_τx(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    uₑ = @inbounds τ.stress.uₑ[i, j, k]
    return implicit_τx_coefficient(i, j, k, grid, τ, clock, fields) * uₑ
end

@inline function SeaIceDynamics.explicit_τy(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    vₑ = @inbounds τ.stress.vₑ[i, j, k]
    return implicit_τy_coefficient(i, j, k, grid, τ, clock, fields) * vₑ
end

@inline function nonsingular_basal_τx_coefficient(i, j, k, grid, b::LandfastBasalStress, fields)
    kᵇ = ℑxᶠᵃᵃ(i, j, 1, grid, basal_stress_magnitude, b, fields)
    u = @inbounds fields.u[i, j, k]
    v = ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return kᵇ / (nonsingular_norm(u, v) + b.minimum_speed)
end

@inline function nonsingular_basal_τy_coefficient(i, j, k, grid, b::LandfastBasalStress, fields)
    kᵇ = ℑyᵃᶠᵃ(i, j, 1, grid, basal_stress_magnitude, b, fields)
    u = ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    v = @inbounds fields.v[i, j, k]
    return kᵇ / (nonsingular_norm(u, v) + b.minimum_speed)
end

# Δ = max(√(δ² + s² / e²), Δm) with divergence δ and shear s: s² is never rooted and the root is taken above the floor.
@inline plastic_Δ(ϵ̇₁₁, ϵ̇₂₂, ϵ̇₁₂, e⁻², Δm) = sqrt(max((ϵ̇₁₁ + ϵ̇₂₂)^2 + ((ϵ̇₁₁ - ϵ̇₂₂)^2 + 4ϵ̇₁₂^2) * e⁻², Δm^2))

@kernel function _nonsingular_evp_viscosities!(fields, grid, rheology, u, v, lbc)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    e⁻² = rheology.yield_curve_eccentricity^(-2)
    Δm = rheology.minimum_plastic_stress

    ϵ̇₁₁ᶜᶜᶜ = strain_rate_xx(i, j, kᴺ, grid, u, v)
    ϵ̇₂₂ᶜᶜᶜ = strain_rate_yy(i, j, kᴺ, grid, u, v)
    ϵ̇₁₂ᶜᶜᶜ = ℑxyᶜᶜᵃ(i, j, kᴺ, grid, strain_rate_xy, u, v, lbc)
    ϵ̇₁₁ᶠᶠᶜ = ℑxyᶠᶠᵃ(i, j, kᴺ, grid, strain_rate_xx, u, v)
    ϵ̇₂₂ᶠᶠᶜ = ℑxyᶠᶠᵃ(i, j, kᴺ, grid, strain_rate_yy, u, v)
    ϵ̇₁₂ᶠᶠᶜ = strain_rate_xy(i, j, kᴺ, grid, u, v, lbc)

    Δᶜᶜᶜ = plastic_Δ(ϵ̇₁₁ᶜᶜᶜ, ϵ̇₂₂ᶜᶜᶜ, ϵ̇₁₂ᶜᶜᶜ, e⁻², Δm)
    Δᶠᶠᶜ = plastic_Δ(ϵ̇₁₁ᶠᶠᶜ, ϵ̇₂₂ᶠᶠᶜ, ϵ̇₁₂ᶠᶠᶜ, e⁻², Δm)

    @inbounds begin
        fields.ζᶠᶠᶜ[i, j, 1] = ℑxyᶠᶠᵃ(i, j, 1, grid, fields.P) / 2Δᶠᶠᶜ
        fields.ζᶜᶜᶜ[i, j, 1] = fields.P[i, j, 1] / 2Δᶜᶜᶜ
        fields.Δ[i, j, 1] = Δᶜᶜᶜ
    end
end

# √(ζ c Δt / (m Az)) between the rheology's bounds [Kimmritz et al. (2017)], and the upper bound where there is no ice.
@inline function relaxation_parameter(ζ, m, Az, Δt, rheology)
    γ² = ζ * rheology.relaxation_strength * Δt / positive_or_one(m) / Az
    positive = (m > 0) & (γ² > 0)
    γ = ifelse(positive, sqrt(ifelse(positive, γ², one(γ²))), zero(γ²))
    α⁺ = rheology.max_relaxation_parameter
    return ifelse(m > 0, clamp(γ, rheology.min_relaxation_parameter, α⁺), α⁺)
end

@kernel function _nonsingular_evp_stresses!(fields, grid, rheology, u, v, h, ℵ, ρᵢ, Δt, lbc)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    e⁻² = rheology.yield_curve_eccentricity^(-2)
    σ₁₁, σ₂₂, σ₁₂ = fields.σ₁₁, fields.σ₂₂, fields.σ₁₂

    ϵ̇₁₁ = strain_rate_xx(i, j, kᴺ, grid, u, v)
    ϵ̇₂₂ = strain_rate_yy(i, j, kᴺ, grid, u, v)
    ϵ̇₁₂ = strain_rate_xy(i, j, kᴺ, grid, u, v, lbc)

    ζᶜᶜᶜ = @inbounds fields.ζᶜᶜᶜ[i, j, 1]
    ζᶠᶠᶜ = @inbounds fields.ζᶠᶠᶜ[i, j, 1]
    ηᶜᶜᶜ = ζᶜᶜᶜ * e⁻²
    ηᶠᶠᶜ = ζᶠᶠᶜ * e⁻²
    Pᵣ = ice_pressure(i, j, 1, grid, rheology.pressure_formulation, rheology, fields)

    # σ = 2η ϵ̇ + ((ζ - η) (ϵ̇₁₁ + ϵ̇₂₂) - P / 2) δ
    σ₁₁ᵖ⁺¹ = 2 * ηᶜᶜᶜ * ϵ̇₁₁ + ((ζᶜᶜᶜ - ηᶜᶜᶜ) * (ϵ̇₁₁ + ϵ̇₂₂) - Pᵣ / 2)
    σ₂₂ᵖ⁺¹ = 2 * ηᶜᶜᶜ * ϵ̇₂₂ + ((ζᶜᶜᶜ - ηᶜᶜᶜ) * (ϵ̇₁₁ + ϵ̇₂₂) - Pᵣ / 2)
    σ₁₂ᵖ⁺¹ = 2 * ηᶠᶠᶜ * ϵ̇₁₂

    mᶜᶜᶜ = ice_mass(i, j, 1, grid, h, ℵ, ρᵢ)
    mᶠᶠᶜ = ℑxyᶠᶠᵃ(i, j, 1, grid, ice_mass, h, ℵ, ρᵢ)
    γᶜᶜᶜ = relaxation_parameter(ζᶜᶜᶜ, mᶜᶜᶜ, Azᶜᶜᶜ(i, j, 1, grid), Δt, rheology)
    γᶠᶠᶜ = relaxation_parameter(ζᶠᶠᶜ, mᶠᶠᶜ, Azᶠᶠᶜ(i, j, 1, grid), Δt, rheology)

    @inbounds begin
        σ₁₁[i, j, 1] += ifelse(mᶜᶜᶜ > 0, (σ₁₁ᵖ⁺¹ - σ₁₁[i, j, 1]) / γᶜᶜᶜ, zero(grid))
        σ₂₂[i, j, 1] += ifelse(mᶜᶜᶜ > 0, (σ₂₂ᵖ⁺¹ - σ₂₂[i, j, 1]) / γᶜᶜᶜ, zero(grid))
        σ₁₂[i, j, 1] += ifelse(mᶠᶠᶜ > 0, (σ₁₂ᵖ⁺¹ - σ₁₂[i, j, 1]) / γᶠᶠᶜ, zero(grid))
        fields.α[i, j, 1] = γᶜᶜᶜ
    end
end

@kernel function _nonsingular_evp_u_step!(u, grid, Δt, rheology, fields, clock, coriolis, minimum_mass,
                                          minimum_concentration, immersed_bc, τᵀ, τᴮ, basal_stress, forcing)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    m = ℑxᶠᵃᵃ(i, j, kᴺ, grid, ice_mass, fields.h, fields.ℵ, fields.ρ)
    ℵ = ℑxᶠᵃᵃ(i, j, kᴺ, grid, fields.ℵ)
    m⁺ = positive_or_one(m)
    Δτ = compute_substep_Δtᶠᶜᶜ(i, j, grid, Δt, rheology, nothing, fields)

    G = ( - x_f_cross_U_2D(i, j, kᴺ, grid, coriolis, fields)
          - explicit_τx(i, j, kᴺ, grid, τᵀ, clock, fields) / m⁺ * ℵ
          + explicit_τx(i, j, kᴺ, grid, τᴮ, clock, fields) / m⁺ * ℵ
          + ∂ⱼ_σ₁ⱼ(i, j, kᴺ, grid, rheology, clock, fields, immersed_bc) / m⁺
          + immersed_∂ⱼ_σ₁ⱼ(i, j, kᴺ, grid, immersed_bc, rheology, clock, fields) / m⁺
          - fields.free_surface.g * ∂xᶠᶜᶜ(i, j, kᴺ, grid, fields.free_surface.η)
          + sum_of_forcing_u(i, j, kᴺ, grid, rheology, forcing, fields, Δτ))

    # The part of the stresses that is linear in the new velocity
    τ = ( implicit_τx_coefficient(i, j, kᴺ, grid, τᴮ, clock, fields) / m⁺ * ℵ
        - implicit_τx_coefficient(i, j, kᴺ, grid, τᵀ, clock, fields) / m⁺ * ℵ
        + nonsingular_basal_τx_coefficient(i, j, kᴺ, grid, basal_stress, fields) / m⁺)

    icy = m > 0
    uᴰ = @inbounds (u[i, j, 1] + Δτ * ifelse(icy, G, zero(G))) / (1 + Δτ * ifelse(icy, τ, zero(τ)))

    drag = τᴮ.stress
    τˣ = explicit_τx(i, j, kᴺ, grid, τᵀ, clock, fields)
    τʸ = ℑxyᶠᶜᵃ(i, j, kᴺ, grid, explicit_τy, τᵀ, clock, fields)
    uᶠ = @inbounds drift_velocity(drag.uₑ[i, j, kᴺ], τˣ, τʸ, drag.ρₑ * drag.Cᴰ, τᴮ.minimum_speed)

    # Thin or sparse ice drifts freely; where there is none the velocity is zero.
    dynamic = (m ≥ minimum_mass) & (ℵ ≥ minimum_concentration)
    active = !peripheral_node(i, j, kᴺ, grid, Face(), Center(), Center())
    @inbounds u[i, j, 1] = ifelse(dynamic, uᴰ, ifelse(has_ice(m, ℵ), uᶠ, zero(uᶠ))) * active
end

@kernel function _nonsingular_evp_v_step!(v, grid, Δt, rheology, fields, clock, coriolis, minimum_mass,
                                          minimum_concentration, immersed_bc, τᵀ, τᴮ, basal_stress, forcing)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    m = ℑyᵃᶠᵃ(i, j, kᴺ, grid, ice_mass, fields.h, fields.ℵ, fields.ρ)
    ℵ = ℑyᵃᶠᵃ(i, j, kᴺ, grid, fields.ℵ)
    m⁺ = positive_or_one(m)
    Δτ = compute_substep_Δtᶜᶠᶜ(i, j, grid, Δt, rheology, nothing, fields)

    G = ( - y_f_cross_U_2D(i, j, kᴺ, grid, coriolis, fields)
          - explicit_τy(i, j, kᴺ, grid, τᵀ, clock, fields) / m⁺ * ℵ
          + explicit_τy(i, j, kᴺ, grid, τᴮ, clock, fields) / m⁺ * ℵ
          + ∂ⱼ_σ₂ⱼ(i, j, kᴺ, grid, rheology, clock, fields, immersed_bc) / m⁺
          + immersed_∂ⱼ_σ₂ⱼ(i, j, kᴺ, grid, immersed_bc, rheology, clock, fields) / m⁺
          - fields.free_surface.g * ∂yᶜᶠᶜ(i, j, kᴺ, grid, fields.free_surface.η)
          + sum_of_forcing_v(i, j, kᴺ, grid, rheology, forcing, fields, Δτ))

    τ = ( implicit_τy_coefficient(i, j, kᴺ, grid, τᴮ, clock, fields) / m⁺ * ℵ
        - implicit_τy_coefficient(i, j, kᴺ, grid, τᵀ, clock, fields) / m⁺ * ℵ
        + nonsingular_basal_τy_coefficient(i, j, kᴺ, grid, basal_stress, fields) / m⁺)

    icy = m > 0
    vᴰ = @inbounds (v[i, j, 1] + Δτ * ifelse(icy, G, zero(G))) / (1 + Δτ * ifelse(icy, τ, zero(τ)))

    drag = τᴮ.stress
    τˣ = ℑxyᶜᶠᵃ(i, j, kᴺ, grid, explicit_τx, τᵀ, clock, fields)
    τʸ = explicit_τy(i, j, kᴺ, grid, τᵀ, clock, fields)
    vᶠ = @inbounds drift_velocity(drag.vₑ[i, j, kᴺ], τʸ, τˣ, drag.ρₑ * drag.Cᴰ, τᴮ.minimum_speed)

    dynamic = (m ≥ minimum_mass) & (ℵ ≥ minimum_concentration)
    active = !peripheral_node(i, j, kᴺ, grid, Center(), Face(), Center())
    @inbounds v[i, j, 1] = ifelse(dynamic, vᴰ, ifelse(has_ice(m, ℵ), vᶠ, zero(vᶠ))) * active
end

const FREEZE_ICE_VISCOSITIES = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether the viscosities of the elasto-visco-plastic rheology and its deformation rate Δ, which sets the
replacement pressure, are held constant in derivatives (`true`) or differentiated (`false`). The viscosities are the
ice strength over 2Δ, so their derivative grows without bound as the deformation of compact ice slows, and the
subcycle's reverse sweep amplifies it. The forward
model is unchanged. The choice is read when a model step is traced, so it must be set before `@compile`. Returns `flag`.
"""
freeze_ice_viscosities!(flag::Bool) = (FREEZE_ICE_VISCOSITIES[] = flag; flag)

function evp_stresses!(arch, grid, parameters, viscosity_args, stress_args)
    launch!(arch, grid, parameters, _nonsingular_evp_viscosities!, viscosity_args...)
    if FREEZE_ICE_VISCOSITIES[]
        fields = first(viscosity_args)
        for ζ in (parent(fields.ζᶜᶜᶜ), parent(fields.ζᶠᶠᶜ), parent(fields.Δ))
            ζ .= ignore_derivatives(ζ)
        end
    end
    launch!(arch, grid, parameters, _nonsingular_evp_stresses!, stress_args...)
    return nothing
end

function evp_velocity_step!(arch, grid, step!, velocity, args, halo_args)
    launch!(arch, grid, :xy, step!, velocity, args...)
    fill_halo_regions!(velocity, halo_args...)
    return nothing
end

# The viscosities and stresses are computed into the periodic and folded halos, as ClimaSeaIce does, but not south of
# the closed boundary: the grid's metrics vanish there, the strain rates are 0/0 and their derivatives NaN.
function evp_stress_parameters(grid)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    return KernelParameters(-Hx+2:Nx+Hx-1, 1:Ny+Hy-1)
end

# An odd and an even substep: v then u, and u then v (alternating leap-frog).
function evp_substep_pair!(arch, grid, parameters, viscosity_args, stress_args, u, v, u_args, v_args, halo_args)
    evp_stresses!(arch, grid, parameters, viscosity_args, stress_args)
    evp_velocity_step!(arch, grid, _nonsingular_evp_v_step!, v, v_args, halo_args)
    evp_velocity_step!(arch, grid, _nonsingular_evp_u_step!, u, u_args, halo_args)
    evp_stresses!(arch, grid, parameters, viscosity_args, stress_args)
    evp_velocity_step!(arch, grid, _nonsingular_evp_u_step!, u, u_args, halo_args)
    evp_velocity_step!(arch, grid, _nonsingular_evp_v_step!, v, v_args, halo_args)
    return nothing
end

function evp_substep_pairs!(grid, pairs, args)
    for _ in 1:pairs
        evp_substep_pair!(args...)
    end
    return nothing
end

function evp_substep_pairs!(::ReactantGrid, pairs, args)
    @trace track_numbers = false for pair in 1:pairs
        evp_substep_pair!(args...)
    end
    return nothing
end

function SeaIceDynamics.time_step_momentum!(model, dynamics::NonsingularEVPMomentumEquation, Δt)
    grid = model.grid
    arch = architecture(grid)
    u, v = model.velocities
    clock = model.clock
    rheology = dynamics.rheology
    τᵀ = dynamics.external_momentum_stresses.top
    τᴮ = dynamics.external_momentum_stresses.bottom
    fields = merge(dynamics.auxiliaries.fields, model.velocities,
                   (; h = model.ice_thickness, ℵ = model.ice_concentration, ρ = model.sea_ice_density,
                      free_surface = dynamics.free_surface))
    u_immersed_bc = u.boundary_conditions.immersed
    v_immersed_bc = v.boundary_conditions.immersed
    lbc = lateral_boundary_condition(u_immersed_bc, v_immersed_bc)

    initialize_rheology!(model, rheology)
    update_external_stress!(τᵀ, grid)
    update_external_stress!(τᴮ, grid)
    update_free_surface!(dynamics.free_surface)

    halo_args = (clock, Oceananigans.fields(model))
    fill_halo_regions!(u, halo_args...)
    fill_halo_regions!(v, halo_args...)

    viscosity_args = (fields, grid, rheology, u, v, lbc)
    stress_args = (fields, grid, rheology, u, v, fields.h, fields.ℵ, fields.ρ, Δt, lbc)
    common = (grid, Δt, rheology, fields, clock, dynamics.coriolis, dynamics.minimum_mass, dynamics.minimum_concentration)
    u_args = (common..., u_immersed_bc, τᵀ, τᴮ, dynamics.basal_stress, model.forcing.u)
    v_args = (common..., v_immersed_bc, τᵀ, τᴮ, dynamics.basal_stress, model.forcing.v)

    evp_substep_pairs!(grid, dynamics.solver.substeps ÷ 2,
                       (arch, grid, evp_stress_parameters(grid), viscosity_args, stress_args, u, v, u_args, v_args, halo_args))

    finalize_rheology!(fields, rheology)
    FREE_DRIFT_DERIVATIVE[] && take_free_drift_derivative!(model, dynamics)

    return nothing
end

const FREE_DRIFT_DERIVATIVE = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether the ice velocity of the elasto-visco-plastic dynamics takes the derivative of the free-drift balance
(`true`) or of its own subcycle (`false`). In compact, slowly deforming ice the subcycle answers a small change of
the wind with one of fixed size, so its derivative is not the slope of a finite response. The forward model is
unchanged. The choice is read when a model step is traced, so it must be set before `@compile`. Returns `flag`.
"""
free_drift_derivative!(flag::Bool) = (FREE_DRIFT_DERIVATIVE[] = flag; flag)

# u = uᵉ + (uᶠ - constant(uᶠ)): the subcycle's value uᵉ with the derivative of the free drift uᶠ.
function take_free_drift_derivative!(model, dynamics)
    velocities = map(parent, model.velocities)
    subcycled = map(u -> ignore_derivatives(copy(u)), velocities)
    free_drift_velocities!(model, dynamics)
    for (u, uᵉ) in zip(velocities, subcycled)
        u .= uᵉ .+ (u .- ignore_derivatives(u))
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Elasto-visco-plastic dynamics for sea ice on `grid` above `ocean`, as OMIPSimulations' `sea_ice_dynamics`: the
rheology of ClimaSeaIce's `ElastoViscoPlasticRheology`, the Coriolis force of the ocean, the tilt of the ocean
surface, the atmosphere stress that the coupler writes into the dynamics' top stress, the drag
`ρₒ Cᴰ √(|uₒ - u|² + u₀²) (uₒ - u)` of the ocean's top-cell velocity, for `u₀` the `minimum_relative_speed` (m s⁻¹),
and the landfast basal stress, subcycled `substeps` times per time step by a `NonsingularSplitExplicitSolver`.
The substep's relaxation parameter is `√(relaxation_strength ζ Δt / (m Az))`, at most `maximum_relaxation_parameter`;
where that bound cuts it the subcycle amplifies small changes of the ice velocity.
"""
function evp_dynamics(grid, ocean; drag_coefficient = 5.5e-3, minimum_relative_speed = 1e-2, substeps = 150,
                      maximum_relaxation_parameter = 300, relaxation_strength = π^2)
    FT = eltype(grid)
    uₑ, vₑ = ocean_surface_velocities(ocean)
    drag = SemiImplicitStress(FT; uₑ, vₑ, ρₑ = reference_density(ocean), Cᴰ = drag_coefficient)
    τᵀ = (u = Field{Face, Center, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :u)),
          v = Field{Center, Face, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :v)))
    return SeaIceMomentumEquation(grid; coriolis = ocean.model.coriolis,
                                  rheology = ElastoViscoPlasticRheology(FT; relaxation_strength,
                                                                        max_relaxation_parameter = maximum_relaxation_parameter),
                                  solver = NonsingularSplitExplicitSolver(substeps),
                                  top_momentum_stress = τᵀ,
                                  bottom_momentum_stress = NonsingularSemiImplicitStress(drag, FT(minimum_relative_speed)),
                                  basal_stress = LandfastBasalStress(FT),
                                  ocean_surface_height = ocean.model.free_surface.displacement)
end
