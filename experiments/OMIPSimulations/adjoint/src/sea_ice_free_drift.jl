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
# values equal ClimaSeaIce's free drift exactly.

"""
    FreeDriftSolver

A solver for `SeaIceMomentumEquation` that sets the ice velocity to the free-drift balance between the top (atmosphere)
stress and the bottom (ocean) drag, `u = uₑ - τ / √(ρₑ Cᴰ |τ|)`, wherever there is ice, and to zero elsewhere: no
inertia, rheology, Coriolis or surface tilt.
"""
struct FreeDriftSolver end

"""
    NonsingularSemiImplicitStress

A `SemiImplicitStress` whose drag coefficient `ρₑ Cᴰ |uₑ - u|` has a finite derivative where the relative velocity
vanishes.
"""
struct NonsingularSemiImplicitStress{S}
    stress :: S
end

Adapt.adapt_structure(to, τ::NonsingularSemiImplicitStress) = NonsingularSemiImplicitStress(Adapt.adapt(to, τ.stress))

SeaIceDynamics.materialize_stress(τ::NonsingularSemiImplicitStress, grid) =
    NonsingularSemiImplicitStress(materialize_stress(τ.stress, grid))

SeaIceDynamics.update_external_stress!(τ::NonsingularSemiImplicitStress, grid) = update_external_stress!(τ.stress, grid)

# |(a, b)|, with the root taken of a positive stand-in where a = b = 0.
@inline function nonsingular_norm(a, b)
    s = a^2 + b^2
    positive = s > 0
    return ifelse(positive, sqrt(ifelse(positive, s, one(s))), zero(s))
end

@inline function SeaIceDynamics.implicit_τx_coefficient(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    τ = τ.stress
    Δu = @inbounds τ.uₑ[i, j, k] - fields.u[i, j, k]
    Δv = ℑxyᶠᶜᵃ(i, j, k, grid, τ.vₑ) - ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return τ.ρₑ * τ.Cᴰ * nonsingular_norm(Δu, Δv)
end

@inline function SeaIceDynamics.implicit_τy_coefficient(i, j, k, grid, τ::NonsingularSemiImplicitStress, clock, fields)
    τ = τ.stress
    Δu = ℑxyᶜᶠᵃ(i, j, k, grid, τ.uₑ) - ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    Δv = @inbounds τ.vₑ[i, j, k] - fields.v[i, j, k]
    return τ.ρₑ * τ.Cᴰ * nonsingular_norm(Δu, Δv)
end

const FreeDriftMomentumEquation = SeaIceMomentumEquation{<:FreeDriftSolver}

# The top stress is explicit (it does not depend on the ice velocity), so the balance has a closed form:
# u = uₑ - τ / √(ρₑ Cᴰ |τ|), with the roots taken of a positive stand-in where τ = 0.
@inline function drift_velocity(uₑ, τ, τ⊥, ρₑCᴰ)
    τ² = τ^2 + τ⊥^2
    stressed = τ² > 0
    τ²⁺ = ifelse(stressed, τ², one(τ²))
    return uₑ - ifelse(stressed, τ / sqrt(ρₑCᴰ * sqrt(τ²⁺)), zero(τ²))
end

@inline has_ice(m, ℵ) = (m > eps(typeof(m))) & (ℵ > eps(typeof(ℵ)))

@kernel function _free_drift_velocities!(u, v, grid, τᵀ, τᴮ, clock, fields)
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
        uᶠ = drift_velocity(τᴮ.uₑ[i, j, k], τˣᶠᶜ, τʸᶠᶜ, ρₑCᴰ)
        vᶠ = drift_velocity(τᴮ.vₑ[i, j, k], τʸᶜᶠ, τˣᶜᶠ, ρₑCᴰ)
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

function SeaIceDynamics.time_step_momentum!(model, dynamics::FreeDriftMomentumEquation, Δt)
    grid = model.grid
    u, v = model.velocities
    τᵀ = dynamics.external_momentum_stresses.top
    τᴮ = dynamics.external_momentum_stresses.bottom.stress
    fields = (; u, v, h = model.ice_thickness, ℵ = model.ice_concentration, ρ = model.sea_ice_density)

    launch!(architecture(grid), grid, :xy, _free_drift_velocities!, u, v, grid, τᵀ, τᴮ, model.clock, fields)
    fill_halo_regions!(u, model.clock, Oceananigans.fields(model))
    fill_halo_regions!(v, model.clock, Oceananigans.fields(model))

    return nothing
end

"""
$(TYPEDSIGNATURES)

Free-drift dynamics for sea ice on `grid` above `ocean`: the ice velocity balances the atmosphere stress, which the
coupler writes into the dynamics' top stress, against the drag `ρₒ Cᴰ |uₒ - u| (uₒ - u)` of the ocean's top-cell
velocity, wherever there is ice.
"""
function free_drift_dynamics(grid, ocean; drag_coefficient = 5.5e-3)
    FT = eltype(grid)
    uₑ, vₑ = ocean_surface_velocities(ocean)
    drag = SemiImplicitStress(FT; uₑ, vₑ, ρₑ = reference_density(ocean), Cᴰ = drag_coefficient)
    τᵀ = (u = Field{Face, Center, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :u)),
          v = Field{Center, Face, Nothing}(grid; boundary_conditions = default_sea_ice_boundary_conditions(grid, :v)))
    return SeaIceMomentumEquation(grid; rheology = nothing, solver = FreeDriftSolver(),
                                  top_momentum_stress = τᵀ,
                                  bottom_momentum_stress = NonsingularSemiImplicitStress(drag))
end
