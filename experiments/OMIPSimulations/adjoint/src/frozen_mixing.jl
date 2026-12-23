#####
##### Frozen vertical mixing for the adjoint
#####
# With `freeze_mixing!(true)` the CATKE viscosity and diffusivities are computed as usual in the forward
# pass but enter the derivative as constants: each is passed through `ignore_derivatives` (a stop-gradient
# in the traced graph) right after `compute_closure_fields!` writes it. The tracer and momentum fluxes read
# these stored fields, so no derivative reaches the TKE equation or the mixing-length computation, and
# Enzyme drops their reverse pass. The forward model, hence the objective, is unchanged.
#
# TODO: an Oceananigans option (e.g. a closure keyword) instead of this method override.

const FROZEN_DIFFUSIVITIES = Ref{Tuple{Vararg{Symbol}}}(())

"""
$(TYPEDSIGNATURES)

Choose whether the CATKE viscosity and diffusivities are held constant in derivatives (`true`) or
differentiated (`false`). The choice is read when a model step is traced, so it must be set before
`@compile`. Returns `flag`.
"""
freeze_mixing!(flag::Bool) = (freeze_mixing!(flag ? (:κu, :κc, :κe) : ()); flag)

"""
$(TYPEDSIGNATURES)

Hold only the named CATKE closure fields (any of `:κu`, `:κc`, `:κe`) constant in derivatives; the others are
differentiated. The choice is read when a model step is traced, so it must be set before `@compile`. Returns `names`.
"""
freeze_mixing!(names::Tuple{Vararg{Symbol}}) = (FROZEN_DIFFUSIVITIES[] = names; names)

const FREEZE_ENTRAINMENT = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether CATKE's entrainment length enters the tracer diffusivity `κc` as a constant in derivatives (`true`)
or is differentiated (`false`): the derivative of `κc` is then that of the closure with `Cᵉc = 0`. The forward
model is unchanged to rounding. The choice is read when a model step is traced, so it must be set before
`@compile`. Returns `flag`.
"""
freeze_entrainment!(flag::Bool) = (FREEZE_ENTRAINMENT[] = flag; flag)

const WEAK_STRATIFICATION_THRESHOLD = Ref(0.0)

"""
$(TYPEDSIGNATURES)

Hold the stored vertical buoyancy gradient ∂zb (of a `BuoyancyForce` built with `materialize_gradients = true`)
constant in the derivatives of the CATKE viscosity and diffusivities in every cell where its magnitude is below
`threshold` (s⁻²). It is differentiated in the other cells, in the TKE equation and outside CATKE, and everywhere
when `threshold` is 0. The forward model is unchanged. The choice is read when a model step is traced, so it
must be set before `@compile`. Returns `threshold`.
"""
freeze_weak_stratification!(threshold::Real) = (WEAK_STRATIFICATION_THRESHOLD[] = threshold; threshold)

function without_entrainment(closure::CATKEVerticalDiffusivity{TD}) where TD
    ℓ = closure.mixing_length
    lengths = NamedTuple(name => getfield(ℓ, name) for name in fieldnames(typeof(ℓ)))
    return CATKEVerticalDiffusivity{TD}(CATKEMixingLength(; lengths..., Cᵉc = zero(ℓ.Cᵉc)),
                                        closure.turbulent_kinetic_energy_equation,
                                        closure.maximum_tracer_diffusivity,
                                        closure.maximum_tke_diffusivity,
                                        closure.maximum_viscosity,
                                        closure.minimum_tke,
                                        closure.minimum_convective_buoyancy_flux,
                                        closure.negative_tke_damping_time_scale,
                                        closure.tke_time_step,
                                        closure.penetrative_radiation)
end

function TurbulenceClosures.compute_closure_fields!(closure_fields, closure::FlavorOfCATKE,
                                                    model::HydrostaticFreeSurfaceModel; parameters = :xyz)
    # In a near-neutral layer the stratification length w★ / N and the stability function of Ri = N² / S² have
    # derivatives in N² that diverge as N² → 0, where the forward diffusivity only switches branch.
    N²ʳ = WEAK_STRATIFICATION_THRESHOLD[]
    if N²ʳ > 0
        N² = parent(model.buoyancy.gradients.∂z_b)
        N²ᵈ = copy(N²)
        N² .= ifelse.(abs.(N²) .< N²ʳ, ignore_derivatives(N²), N²)
    end
    invoke(TurbulenceClosures.compute_closure_fields!, Tuple{Any, FlavorOfCATKE, Any},
           closure_fields, closure, model; parameters)
    # The entrainment length Cᵉ Jᵉ / (w★ N² + Jᵇᵋ) has a derivative in N² that diverges as N² → 0: at a
    # mixed-layer base dκc/dT ~ 10³ m² s⁻¹ K⁻¹, a slope that holds only for perturbations below ~1e-5 K.
    if FREEZE_ENTRAINMENT[]
        κc = parent(closure_fields.κc)
        κcᵉ = ignore_derivatives(copy(κc))
        invoke(TurbulenceClosures.compute_closure_fields!, Tuple{Any, FlavorOfCATKE, Any},
               closure_fields, without_entrainment(closure), model; parameters)
        κc .= κc .+ (κcᵉ .- ignore_derivatives(κc))
    end
    N²ʳ > 0 && (N² .= N²ᵈ)
    for name in FROZEN_DIFFUSIVITIES[]
        κ = getproperty(closure_fields, name)
        parent(κ) .= ignore_derivatives(parent(κ))
    end
    return nothing
end

const FREEZE_CONVECTIVE_FLUX = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether CATKE's averaged surface buoyancy flux and its radiative part (`Jᵇ`, `Jʳ`) are held constant in
derivatives (`true`) or differentiated (`false`). The choice is read when a model step is traced, so it must be set
before `@compile`. Returns `flag`.
"""
freeze_convective_flux!(flag::Bool) = (FREEZE_CONVECTIVE_FLUX[] = flag; flag)

const SMALL_TKE_THRESHOLD = Ref(0.0)

"""
$(TYPEDSIGNATURES)

Hold the turbulent kinetic energy `e` constant in derivatives in every cell where it is below `threshold`, right
after each TKE step; `e` is differentiated elsewhere, and everywhere when `threshold` is 0. The forward model is
unchanged. The choice is read when a model step is traced, so it must be set before `@compile`. Returns `threshold`.
"""
freeze_small_tke!(threshold::Real) = (SMALL_TKE_THRESHOLD[] = threshold; threshold)

# The convective layer depth w★³ / (Jᵇ - Jʳ + Jᵇᵋ) and the entrainment length Cᵉ Jᵉ / (w★ N² + Jᵇᵋ) are regularized
# only by the tiny minimum flux Jᵇᵋ, so their derivatives in Jᵇ are near-singular where the flux is small.
# Just above CATKE's `minimum_tke`, the TKE step's implicit term wb⁻ / e and the diffusivities' √e have derivatives
# ∝ 1 / e and ∝ 1 / √e: one step's adjoint grows by ~10³ in such cells while the forward stays bounded.
function TurbulenceClosures.step_closure_prognostics!(closure_fields, closure::FlavorOfCATKE,
                                                      model::HydrostaticFreeSurfaceModel, Δt)
    invoke(TurbulenceClosures.step_closure_prognostics!, Tuple{Any, FlavorOfCATKE, Any, Any},
           closure_fields, closure, model, Δt)
    if FREEZE_CONVECTIVE_FLUX[]
        for J in (closure_fields.Jᵇ, closure_fields.Jʳ)
            parent(J) .= ignore_derivatives(parent(J))
        end
    end
    eʳ = SMALL_TKE_THRESHOLD[]
    if eʳ > 0
        e = parent(model.tracers.e)
        e .= ifelse.(e .< eʳ, ignore_derivatives(e), e)
    end
    return nothing
end

const FREEZE_BUOYANCY_GRADIENTS = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether stored buoyancy gradients (∂xᵣb, ∂yᵣb, ∂zb of a `BuoyancyForce` built with
`materialize_gradients = true`) are held constant in derivatives (`true`) or differentiated (`false`). Every
isopycnal slope, slope taper and stratification test then enters the derivative as a constant, while the
fluxes stay linear in the tracer they carry. The choice is read when a model step is traced, so it must be set
before `@compile`. Returns `flag`.
"""
freeze_buoyancy_gradients!(flag::Bool) = (FREEZE_BUOYANCY_GRADIENTS[] = flag; flag)

function BuoyancyFormulations.compute_buoyancy_gradients!(buoyancy::BuoyancyForce{<:Any, <:Any, <:NamedTuple}, grid,
                                                         tracers; parameters = :xyz)
    invoke(BuoyancyFormulations.compute_buoyancy_gradients!, Tuple{Any, Any, Any}, buoyancy, grid, tracers;
           parameters)
    if FREEZE_BUOYANCY_GRADIENTS[]
        for g in buoyancy.gradients
            parent(g) .= ignore_derivatives(parent(g))
        end
    end
    return nothing
end

# CATKE's TKE equation is stepped after each stage's tracer update and before `update_state!` refreshes stored
# gradients, so it would read the stage's starting N² where inline gradients give the updated one. Recomputing them
# first keeps the forward model of stored gradients the same as that of inline ones, to rounding.
# TODO: Oceananigans' `step_closure_prognostics!` for `HydrostaticFreeSurfaceModel` should refresh materialized
# buoyancy gradients itself; `materialize_gradients = true` otherwise changes the CATKE forward model.
const StoredBuoyancyGradientsModel =
    HydrostaticFreeSurfaceModel{<:Any, <:Any, <:AbstractArchitecture, <:Any, <:Any, <:Any, <:Any,
                                <:BuoyancyForce{<:Any, <:Any, <:NamedTuple}}

function TurbulenceClosures.step_closure_prognostics!(model::StoredBuoyancyGradientsModel, Δt::Number)
    grid = model.grid
    BuoyancyFormulations.compute_buoyancy_gradients!(model.buoyancy, grid, model.tracers;
                                                     parameters = volume_kernel_parameters(grid))
    TurbulenceClosures.step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    return nothing
end

const FREEZE_EDDY_STRATIFICATION = Ref(false)

"""
$(TYPEDSIGNATURES)

Choose whether the stored vertical buoyancy gradient ∂zb (of a `BuoyancyForce` built with
`materialize_gradients = true`) is held constant in the derivatives of the tracer tendencies and of every closure
but CATKE (`true`) or differentiated there (`false`). Isopycnal slopes, their tapers and the vertical isopycnal
diffusivity then depend on the horizontal buoyancy gradients alone in the derivative, while CATKE's diffusivities
and TKE equation keep their dependence on stratification. The forward model is unchanged. The choice is read when
a model step is traced, so it must be set before `@compile`. Returns `flag`.
"""
freeze_eddy_stratification!(flag::Bool) = (FREEZE_EDDY_STRATIFICATION[] = flag; flag)

# Runs `f` with ∂zb a constant in derivatives, then restores the differentiated ∂zb.
function with_constant_stratification(f, model)
    N² = parent(model.buoyancy.gradients.∂z_b)
    N²ᵈ = copy(N²)
    N² .= ignore_derivatives(N²)
    f()
    N² .= N²ᵈ
    return nothing
end

# Isopycnal slopes ∇ₕb / N² and the vertical isopycnal diffusivity ∝ slope² have derivatives ∝ 1 / N² and 1 / N⁴:
# in a near-neutral layer one step multiplies a 1e-8 K perturbation by 15 while a 1e-3 K one stays bounded.
# CATKE keeps the differentiated N², whose effect on the TKE equation damps perturbations elsewhere.
function TurbulenceClosures.compute_closure_fields!(closure_fields, closures::Tuple, model::StoredBuoyancyGradientsModel;
                                                    parameters = :xyz)
    function compute(catke)
        for (K, closure) in zip(closure_fields, closures)
            (closure isa FlavorOfCATKE) == catke &&
                TurbulenceClosures.compute_closure_fields!(K, closure, model; parameters)
        end
    end
    FREEZE_EDDY_STRATIFICATION[] ? with_constant_stratification(() -> compute(false), model) : compute(false)
    compute(true)
    return nothing
end

function HydrostaticFreeSurfaceModels.compute_tracer_tendencies!(model::StoredBuoyancyGradientsModel)
    tendencies() = invoke(HydrostaticFreeSurfaceModels.compute_tracer_tendencies!,
                          Tuple{HydrostaticFreeSurfaceModel}, model)
    FREEZE_EDDY_STRATIFICATION[] ? with_constant_stratification(tendencies, model) : tendencies()
    return nothing
end
