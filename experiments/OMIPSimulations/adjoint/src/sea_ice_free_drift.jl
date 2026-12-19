#####
##### Free-drift sea ice dynamics whose derivatives stay finite
#####
# TODO: ClimaSeaIce. Its free drift has finite values but derivatives that reverse-mode differentiation turns into NaN,
# even in discarded `ifelse` branches:
#   - the explicit momentum step evaluates the dynamic velocity everywhere, dividing by the ice mass, which is zero over
#     open water and land;
#   - `StressBalanceFreeDrift` takes √|τ| of the top stress, infinite in derivative where τ = 0;
#   - `SemiImplicitStress`'s drag coefficient ρₑ Cᴰ |uₑ - u| is infinite in derivative where uₑ = u (land).
# And `StressBalanceFreeDrift` cannot be a model's dynamics on its own (no `prognostic_fields(model, ::StressBalanceFreeDrift)`).
# So free drift here is a `SeaIceMomentumEquation` with its own solver and drag, by dispatch on the types below. The
# values equal ClimaSeaIce's free drift exactly for a drag without a minimum speed.

"""
    FreeDriftSolver

A solver for `SeaIceMomentumEquation` that sets the ice velocity to the free-drift balance between the top (atmosphere)
stress `τ` and the bottom (ocean) drag, `τ = ρₑ Cᴰ √(|uₑ - u|² + u₀²) (uₑ - u)`, wherever there is ice, and to zero
elsewhere: no inertia, rheology, Coriolis or surface tilt.
"""
struct FreeDriftSolver end

"""
    NonsingularSemiImplicitStress(stress, minimum_speed)

A `SemiImplicitStress` with the drag coefficient `ρₑ Cᴰ √(|uₑ - u|² + u₀²)`, for `u₀` the `minimum_speed` (m s⁻¹): the
ice velocity's response to a change of stress is at most `1 / (ρₑ Cᴰ u₀)`.
"""
struct NonsingularSemiImplicitStress{S, FT}
    stress :: S
    minimum_speed :: FT
end

Adapt.adapt_structure(to, τ::NonsingularSemiImplicitStress) =
    NonsingularSemiImplicitStress(Adapt.adapt(to, τ.stress), τ.minimum_speed)

SeaIceDynamics.materialize_stress(τ::NonsingularSemiImplicitStress, grid) =
    NonsingularSemiImplicitStress(materialize_stress(τ.stress, grid), τ.minimum_speed)

SeaIceDynamics.update_external_stress!(τ::NonsingularSemiImplicitStress, grid) = update_external_stress!(τ.stress, grid)

# |(a, b)|, with the root taken of a positive stand-in where a = b = 0.
@inline function nonsingular_norm(a, b)
    s = a^2 + b^2
    positive = s > 0
    return ifelse(positive, sqrt(ifelse(positive, s, one(s))), zero(s))
end

@inline function SeaIceDynamics.implicit_τx_coefficient(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    u₀ = τ.minimum_speed
    τ = τ.stress
    Δu = @inbounds τ.uₑ[i, j, k] - fields.u[i, j, k]
    Δv = ℑxyᶠᶜᵃ(i, j, k, grid, τ.vₑ) - ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return τ.ρₑ * τ.Cᴰ * sqrt(Δu^2 + Δv^2 + u₀^2)
end

@inline function SeaIceDynamics.implicit_τy_coefficient(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    u₀ = τ.minimum_speed
    τ = τ.stress
    Δu = ℑxyᶜᶠᵃ(i, j, k, grid, τ.uₑ) - ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    Δv = @inbounds τ.vₑ[i, j, k] - fields.v[i, j, k]
    return τ.ρₑ * τ.Cᴰ * sqrt(Δu^2 + Δv^2 + u₀^2)
end

const FreeDriftMomentumEquation = SeaIceMomentumEquation{<:FreeDriftSolver}

# The top stress is explicit (it does not depend on the ice velocity), so the balance τ = ρₑ Cᴰ s (uₑ - u), with
# s = √(|uₑ - u|² + u₀²), has a closed form: s² (s² - u₀²) = |τ|² / (ρₑ Cᴰ)².
@inline function drift_velocity(uₑ, τ, τ⊥, ρₑCᴰ, u₀)
    s² = (u₀^2 + sqrt(u₀^4 + 4 * (τ^2 + τ⊥^2) / ρₑCᴰ^2)) / 2
    return uₑ - τ / (ρₑCᴰ * sqrt(s²))
end

@inline has_ice(m, ℵ) = (m > eps(typeof(m))) & (ℵ > eps(typeof(ℵ)))

@kernel function _free_drift_velocities!(u, v, grid, τᵀ, τᴮ, u₀, clock, fields)
    i, j = @index(Global, NTuple)
    k = size(grid, 3)

    ρₑCᴰ = τᴮ.ρₑ * τᴮ.Cᴰ
    τˣᶠᶜ = explicit_τx(i, j, k, grid, τᵀ, clock, fields)
    τʸᶠᶜ = ℑxyᶠᶜᵃ(i, j, k, grid, explicit_τy, τᵀ, clock, fields)
    τˣᶜᶠ = ℑxyᶜᶠᵃ(i, j, k, grid, explicit_τx, τᵀ, clock, fields)
    τʸᶜᶠ = explicit_τy(i, j, k, grid, τᵀ, clock, fields)

    mᶠᶜ = ℑxᶠᵃᵃ(i, j, k, grid, ice_mass, fields.h, fields.ℵ, fields.ρ)
    mᶜᶠ = ℑyᵃᶠᵃ(i, j, k, grid, ice_mass, fields.h, fields.ℵ, fields.ρ)
    ℵᶠᶜ = ℑxᶠᵃᵃ(i, j, k, grid, fields.ℵ)
    ℵᶜᶠ = ℑyᵃᶠᵃ(i, j, k, grid, fields.ℵ)

    @inbounds begin
        uᶠ = drift_velocity(τᴮ.uₑ[i, j, k], τˣᶠᶜ, τʸᶠᶜ, ρₑCᴰ, u₀)
        vᶠ = drift_velocity(τᴮ.vₑ[i, j, k], τʸᶜᶠ, τˣᶜᶠ, ρₑCᴰ, u₀)
        u[i, j, 1] = ifelse(has_ice(mᶠᶜ, ℵᶠᶜ), uᶠ, zero(uᶠ))
        v[i, j, 1] = ifelse(has_ice(mᶜᶠ, ℵᶜᶠ), vᶠ, zero(vᶠ))
    end
end

# The external stresses are refreshed with the tendencies, as for ClimaSeaIce's explicit solver.
function SeaIceDynamics.compute_momentum_tendencies!(model, dynamics::FreeDriftMomentumEquation, Δt)
    update_external_stress!(dynamics.external_momentum_stresses.top, model.grid)
    update_external_stress!(dynamics.external_momentum_stresses.bottom, model.grid)
    return nothing
end

SeaIceDynamics.time_step_momentum!(model, dynamics::FreeDriftMomentumEquation, Δt) = free_drift_velocities!(model, dynamics)

function free_drift_velocities!(model, dynamics)
    grid = model.grid
    u, v = model.velocities
    τᵀ = dynamics.external_momentum_stresses.top
    τᴮ = dynamics.external_momentum_stresses.bottom
    fields = (; u, v, h = model.ice_thickness, ℵ = model.ice_concentration, ρ = model.sea_ice_density)

    launch!(architecture(grid), grid, :xy, _free_drift_velocities!,
            u, v, grid, τᵀ, τᴮ.stress, τᴮ.minimum_speed, model.clock, fields)
    fill_halo_regions!(u, model.clock, Oceananigans.fields(model))
    fill_halo_regions!(v, model.clock, Oceananigans.fields(model))

    return nothing
end

"""
$(TYPEDSIGNATURES)

Free-drift dynamics for sea ice on `grid` above `ocean`: the ice velocity balances the atmosphere stress, which the
coupler writes into the dynamics' top stress, against the drag `ρₒ Cᴰ √(|uₒ - u|² + u₀²) (uₒ - u)` of the ocean's
top-cell velocity, wherever there is ice, for `u₀` the `minimum_relative_speed` (m s⁻¹).
"""
function free_drift_dynamics(grid, ocean; drag_coefficient = 5.5e-3, minimum_relative_speed = 1e-2)
    FT = eltype(grid)
    uₑ, vₑ = ocean_surface_velocities(ocean)
    drag = SemiImplicitStress(FT; uₑ, vₑ, ρₑ = reference_density(ocean), Cᴰ = drag_coefficient)
    τᵀ = (u = Field{Face, Center, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :u)),
          v = Field{Center, Face, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :v)))
    return SeaIceMomentumEquation(grid; rheology = nothing, solver = FreeDriftSolver(),
                                  top_momentum_stress = τᵀ,
                                  bottom_momentum_stress = NonsingularSemiImplicitStress(drag, FT(minimum_relative_speed)))
end
