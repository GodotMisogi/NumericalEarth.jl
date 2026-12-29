# %%
# ==============================================================================
# Differentiable OMIP ocean test: Reactant + Enzyme gradient of the AMOC at 26.5°N with respect to
# the 10-m winds for the ocean-only 2° OMIP model.
# Optional `forcing` (default "jra55"): "ecco4" drives the ocean with ECCO4's monthly wind stress, net heat
# flux and net freshwater flux for `n_months` from 1993-01 (`ecco_adjoint_setup`) instead of the JRA55
# atmosphere and bulk formulae for `n_atmosphere_slices`; the gradient is then with respect to the eastward
# and northward stress.
#
#   julia --project=adjoint adjoint/test_omip_adjoint.jl adjoint/configs/<config>.json
#
# Stages (config `stages`, comma separated):
#   cpu       build the model on CPU(), step it, record the host objective (the forward twin)
#   primal    compile the window objective on ReactantState(), compare with the CPU twin, check repeats
#   gradient  compile the gradient, evaluate twice, shadow census, Taylor remainder check (when the config
#             gives `taylor_h0` and `taylor_nh`)
#   fd_scan   finite differences of the primal window along a saved gradient (`fd_gradient`, a results file
#             of the same configuration) for `fd_nh` step sizes halving from `fd_h0`; needs `primal`, or with
#             `average_days` the window average from the checkpointed steps. Optional `fd_controls` (default
#             ["u", "v"]) names the forcing controls perturbed; optional `fd_directions` ({label: results file})
#             scans along each file's `gradient_<control>` instead of the gradient's own direction, and `fd_h0`
#             may then be {label: h0}. Optional `fd_regions` (list of {label, boxes, days, speed}) scans instead along
#             wind-speed perturbations (`wind_speed_direction`): `boxes` as for `objective_boxes`, `days` the window
#             days [d₁, d₂), `speed` (m s⁻¹) the change at the largest step h0; with `warming` (K) in place of `speed`,
#             along a uniform change of the air temperature (`fd_controls` ["air_temperature"])
#             Optional `fd_compare` ({name: results file}) prints each file's gᵀd along every scanned direction
#   step_jacobian  leading growth of one step's adjoint at the states `jacobian_steps` (step indices) by
#             `jacobian_iterations` of power iteration (`step_adjoint_growth`; honors `split_stages`)
#   step_dot  one-step dot-product test of the reverse pass at the states `dot_steps` (`step_dot_products`), with
#             input perturbation amplitudes `dot_scales` ({field: amplitude}) and step factors `dot_epsilons`;
#             optional `dot_gc_every` (default 20) steps between host garbage collections
# Optional `excluded_passes`: pattern names left out of Reactant's rewrite lists (default none).
# Optional `while_unroll_threshold` (default 0, every loop rolled): Reactant's unroll pattern acts on
# loops of at most this many iterations in every rewrite application, before and after Enzyme.
# Optional `frozen_mixing` (default false): the CATKE viscosity and diffusivities enter the gradient as
# constants (`freeze_mixing!`); the forward model is unchanged, so the Taylor check then measures the
# frozen-mixing approximation, not the adjoint's exactness.
# `frozen_mixing` may instead list the CATKE fields to freeze (e.g. ["κc", "κe"]); the rest are differentiated.
# Optional `small_tke_gradient_threshold` (default 0): CATKE's TKE enters the gradient as a constant in cells where it
# is below this value (`freeze_small_tke!`); the forward model is unchanged.
# Optional `frozen_skin_temperature_guess` (default false; with `sea_ice`): the skin temperature the atmosphere–sea ice
# flux solver starts from enters the gradient as a constant (`freeze_skin_temperature_guess!`); the forward model is unchanged.
# Optional `frozen_ice_viscosities` (default false; with `sea_ice_dynamics` `evp`): the rheology's viscosities enter the
# gradient as constants (`freeze_ice_viscosities!`); the forward model is unchanged.
# Optional `free_drift_derivative` (default false; with `sea_ice_dynamics` `evp`): the ice velocity enters the gradient
# with the derivative of the free-drift balance (`free_drift_derivative!`); the forward model is unchanged.
# Optional `unroll_steps` (default false): unroll the time-step loop at trace time instead of tracing
# it, so Enzyme's reverse pass is straight-line too (no loop-carried shadow state).
# Optional `checkpoints`: compile one step and its reverse pass instead of the whole window, and run them on
# Revolve's binomial schedule with this many stored model copies (`build_checkpointed_gradient`);
# `unroll_steps` then does not apply.
# Optional `Nx`, `Ny` (default 180, 60): the tripolar grid size.
# Optional (jra55 only) `multi_year` (default false): JRA55-do's own dates instead of its repeat year, read from
# `forcing_dir`; `bulk_fluxes` (default "ncar"): "corrected" for OMIPSimulations' COARE fluxes; `climatology_months`
# (default 3): months the chlorophyll and salinity climatologies are averaged over.
# Optional `mesh` (default "tripolar"): "orca" is the eORCA1 mesh, whose size replaces `Nx`, `Ny`;
# `dz_top` (jra55 on "orca" only; m; default none): the top cell's thickness, which sets the exponential spacing;
# `shortwave_penetration` (default false): ECCO4's net shortwave is absorbed over depth; `salinity_piston_velocity`
# (m day⁻¹; default none): surface salinity restoring to the WOA monthly climatology; `temperature_floor` (ecco4 only; °C;
# default none): colder water is set to this after every step.
# Optional `eddy_diffusivity` (default 800 m² s⁻¹): the GM/Redi skew and symmetric diffusivity; null turns
# GM/Redi off.
# Optional `horizontal_diffusivity` (m² s⁻¹; default none): Laplacian horizontal diffusion of every tracer.
# Optional `biharmonic_tracer_timescale` (days; default none): biharmonic tracer diffusion Az² / λ, the form of the
# biharmonic viscosity.
# Optional `advection` (default "weno"): "upwind3" replaces the WENO schemes with linear third-order upwind.
# Optional `convective_adjustment` (m² s⁻¹; default none): implicit convective adjustment of tracers where N² < 0.
# Optional `laplacian_viscosity` (m² s⁻¹; default none): Laplacian horizontal viscosity on top of the biharmonic one.
# Optional `viscous_velocity` (m s⁻¹; default none): grid-scaled Laplacian viscosity, velocity × √Az / 2, instead.
# Optional `frozen_buoyancy_gradients` (default false): store the buoyancy gradients in fields and hold them
# constant in derivatives (`freeze_buoyancy_gradients!`), so the GM/Redi slopes and tapers enter the gradient as
# constants; the forward model is unchanged.
# Optional `frozen_eddy_stratification` (default false): store the buoyancy gradients in fields and hold ∂zb constant in
# the derivatives of the tracer tendencies and of every closure but CATKE (`freeze_eddy_stratification!`), so isopycnal
# slopes and tapers are differentiated in the horizontal gradients only; the forward model is unchanged. With
# `weak_stratification_gradient_threshold` (s⁻²) this holds only in the cells where ∂zb is below the threshold.
# Optional `frozen_entrainment` (default false): CATKE's entrainment length enters the tracer diffusivity as a
# constant in derivatives (`freeze_entrainment!`); the forward model is unchanged to rounding.
# Optional `frozen_convective_flux` (default false): CATKE's averaged surface buoyancy flux enters the gradient as a
# constant (`freeze_convective_flux!`); the forward model is unchanged.
# Optional `sea_ice` (jra55 only; default false): couple the ocean to thermodynamic sea ice (`OceanSeaIceModel`), with
# the ocean and the ice initialized from ECCO4's month `initial_date` (ISO date, required then).
# Optional `sea_ice_dynamics` (default "none"; needs `sea_ice`): with "free_drift" or "evp" (elasto-visco-plastic
# rheology) the ice also moves, advected by first-order upwinding. Optional `sea_ice_dynamics_keywords` (object) are
# keyword arguments of `free_drift_dynamics` or `evp_dynamics`, e.g. {"maximum_relaxation_parameter": 2000}.
# Optional `atmosphere_ocean_flux_iterations` (default 5) and `atmosphere_ocean_flux_relaxation` (default 1; jra55 with
# "ncar" fluxes): the fixed iteration count of the atmosphere–ocean flux solver and the fraction of each iterate it takes
# (`UnderRelaxedTransferCoefficients`). These change the forward model.
# Optional `objective` (default "amoc"): "sea_ice_volume" and "sea_ice_area" are the ice volume and area (`SeaIceVolume`,
# `SeaIceArea`, need `sea_ice`) over `objective_boxes` (list of [[λ₁, λ₂], [φ₁, φ₂]] in degrees; default the northern
# hemisphere). "heat_content" is the heat content in ZJ above `heat_content_depth` (m; default 700) over
# `objective_boxes` (default the globe) or the named `region`, one of `ocean_regions`.
# Optional `initial_state_adjoint` (default false): save the gradient with respect to the initial ocean T and S (and the
# ice thickness and concentration) as `initial_state_adjoint`.
# Optional `start_date` (ISO date, e.g. "1993-11-01"): the window's first day, for the initial state and the forcing.
# Optional `initial_state`: a restart file of forward_health.jl (relative to adjoint/) whose prognostic fields the
# window starts from, instead of the model's own initial state.
# Optional `remapped_state`: a file of remap_checkpoint.jl (relative to adjoint/) whose ocean and sea ice fields
# replace the model's own initial ones; the fields it does not hold keep their initial values.
# Optional `eddy_diffusivity_fields` (ecco4 only; default false): hold the GM/Redi diffusivities in uniform fields, so
# the gradient also has ∂J/∂κ_skew and ∂J/∂κ_symmetric; with `eddy_taylor_h0` and `eddy_taylor_nh` (m² s⁻¹) the gradient
# stage then runs a Taylor remainder check of each (`eddy_diffusivity_taylor_check`).
# Optional `adjoint_viscosity` and `adjoint_diffusivity` (m² s⁻¹; need `checkpoints`): adjoint-only horizontal Laplacian
# damping of the adjoint velocities and tracers after each reverse step (`AdjointDamping`); the gradient is then
# approximate, so the Taylor check is refused.
# Optional `adjoint_trace_every` (steps; needs `checkpoints`): record per-field summaries of the ocean adjoint every
# this many steps of the reverse sweep (`AdjointTrace`), saved as `adjoint_trace`.
# Optional `adjoint_snapshot_depths` (m; default [0, 1000]; checkpointed gradients only): the levels nearest these
# depths on which the adjoints of u, v, T and S are saved once a day, with the free surface's, the sea ice thickness's
# and concentration's (with `sea_ice`) and the levels' thicknesses, in `<output>_adjoint_snapshots.jld2`.
# Optional `repeat_evaluation` (default true): evaluate the gradient a second time and require the same result.
# Optional `flux_smoothing_passes` (default 0): the heat- and freshwater-flux controls are c with Q = Q₀ + S c, S that many
# passes of `smooth_flux_controls`; the gradient stage saves ∂J/∂c = Sᵀ ∂J/∂Q, and `fd_scan` moves the fluxes along S d.
# Optional `average_days` (needs `checkpoints`): the objective is averaged over the window's last
# `average_days` instead of taken at its end; the primal stage evaluates the end value, so it does not apply.
# Optional `gpu_memory_fraction` (default 0.75, Reactant's): the fraction of GPU memory XLA's pool reserves.
# Optional `split_stages` (needs `checkpoints`; default false): compile and reverse each Runge-Kutta stage on its own.
# ==============================================================================

using OMIPAdjoint
using OMIPAdjoint: restore_state!, refresh_diagnostics!
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth.DataWrangling.JRA55: MultiYearJRA55
using Reactant
using JSON
using JLD2
using Printf
using Test
using Dates: now, format, DateTime

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"   # the WOA download goes through DataDeps, which otherwise prompts

config_path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "configs", "twodegree_nz20_1step.json")
P = JSON.parsefile(config_path)
stages = Symbol.(strip.(split(P["stages"], ",")))
# Read when Reactant first creates its GPU client, which no call before this one has.
haskey(P, "gpu_memory_fraction") && (Reactant.XLA.XLA_REACTANT_GPU_MEM_FRACTION[] = P["gpu_memory_fraction"])
Nz, n_steps, Δt, substeps = P["Nz"], P["steps"], Float64(P["dt"]), P["substeps"]
Nx, Ny = get(P, "Nx", 180), get(P, "Ny", 60)   # 2° tripolar by default
forcing = get(P, "forcing", "jra55")
κ_eddy = get(P, "eddy_diffusivity", 800)   # GM/Redi skew and symmetric diffusivity (m² s⁻¹); null turns GM/Redi off
advection = Symbol(get(P, "advection", "weno"))
κ_horizontal = get(P, "horizontal_diffusivity", nothing)   # Laplacian tracer diffusivity (m² s⁻¹)
# Biharmonic tracer diffusion timescale, days → s
λ_tracer = haskey(P, "biharmonic_tracer_timescale") ? P["biharmonic_tracer_timescale"] * 86400.0 : nothing
κ_convective = get(P, "convective_adjustment", nothing)   # convective adjustment diffusivity (m² s⁻¹)
ν_laplacian = get(P, "laplacian_viscosity", nothing)   # Laplacian horizontal viscosity (m² s⁻¹)
viscous_velocity = get(P, "viscous_velocity", nothing)   # grid-scaled Laplacian viscosity, velocity × √Az / 2 (m s⁻¹)
no_slip_sides = get(P, "no_slip_sides", false)   # zero tangential velocity at side walls
frozen_gradients = get(P, "frozen_buoyancy_gradients", false)   # stored buoyancy gradients, constant in derivatives
frozen_eddy_stratification = get(P, "frozen_eddy_stratification", false)
stored_gradients = frozen_gradients || frozen_eddy_stratification
date_kwargs = haskey(P, "start_date") ? (; start_date = DateTime(P["start_date"])) : (;)
dataset_kwargs = get(P, "multi_year", false) ? (; dataset = MultiYearJRA55(), forcing_dir = P["forcing_dir"]) : (;)
eddy_fields = get(P, "eddy_diffusivity_fields", false)   # GM/Redi diffusivities as fields, with a gradient
section_width = get(P, "section_width", 0)   # AMOC averaged over a latitude band this wide (degrees); 0 is the staircase
with_sea_ice = get(P, "sea_ice", false)
sea_ice_dynamics = Symbol(get(P, "sea_ice_dynamics", "none"))
sea_ice_dynamics != :none && !with_sea_ice && error("sea_ice_dynamics needs sea_ice")
sea_ice_dynamics_keywords = (; (Symbol(key) => value for (key, value) in get(P, "sea_ice_dynamics_keywords", Dict()))...)
interface_keywords = (; (Symbol(key) => P[key] for key in ("atmosphere_ocean_flux_iterations", "atmosphere_ocean_flux_relaxation")
                                 if haskey(P, key))...)
objective_kind = get(P, "objective", "amoc")
objective_name, objective_units = objective_kind == "sea_ice_volume" ? ("ice volume", "10³ km³") :
                                  objective_kind == "sea_ice_area"   ? ("ice area", "10⁶ km²")   :
                                  objective_kind == "heat_content"   ? ("heat content", "ZJ")    :
                                  objective_kind == "amoc"           ? ("AMOC", "Sv")            :
                                  error("objective must be \"amoc\", \"heat_content\", \"sea_ice_volume\" or \"sea_ice_area\", got \"$objective_kind\"")
startswith(objective_kind, "sea_ice") && !with_sea_ice && error("the $objective_kind objective needs sea_ice")
read_boxes(boxes) = [(Float64.(Tuple(λ)), Float64.(Tuple(φ))) for (λ, φ) in boxes]
objective_boxes = haskey(P, "region") ? ocean_regions[Symbol(P["region"])] :
                  read_boxes(get(P, "objective_boxes", [[[0, 360], [objective_kind == "heat_content" ? -90 : 0, 90]]]))
build_objective(cpu_grid, model) = objective_kind == "heat_content" ?
                                OceanHeatContent(cpu_grid, model.ocean; depth = get(P, "heat_content_depth", 700),
                                                 boxes = objective_boxes) :
                            objective_kind == "sea_ice_volume" ? SeaIceVolume(cpu_grid; boxes = objective_boxes) :
                            objective_kind == "sea_ice_area"   ? SeaIceArea(cpu_grid; boxes = objective_boxes)   :
                            iszero(section_width)              ? OverturningStrength(cpu_grid) :
                                                                 BandOverturningStrength(cpu_grid; width = section_width)
flux_smoothing_passes = get(P, "flux_smoothing_passes", 0)   # flux controls c with Q = Q₀ + S c
if forcing == "ecco4"
    n_months = P["n_months"]
    (n_months - 1) * 28 * 86400 > n_steps * Δt || error("$(n_months) monthly slices do not cover $(n_steps) steps of $(Δt) s")
    model_setup = arch -> ecco_adjoint_setup(arch; Nx, Ny, Nz, Δt, substeps, n_months,
                                             κ_skew = κ_eddy, κ_symmetric = κ_eddy, advection,
                                             mesh = Symbol(get(P, "mesh", "tripolar")),
                                             shortwave_penetration = get(P, "shortwave_penetration", false),
                                             salinity_piston_velocity = get(P, "salinity_piston_velocity", nothing),
                                             temperature_floor = get(P, "temperature_floor", nothing),
                                             horizontal_diffusivity = κ_horizontal,
                                             biharmonic_tracer_timescale = λ_tracer,
                                             convective_adjustment = κ_convective, laplacian_viscosity = ν_laplacian, viscous_velocity, no_slip_sides,
                                             materialize_buoyancy_gradients = stored_gradients,
                                             eddy_diffusivity_fields = eddy_fields, date_kwargs...)
    with_sea_ice && error("sea_ice needs the jra55 forcing")
    gradient_units = "$objective_units per N m⁻²"
elseif forcing == "jra55"
    eddy_fields && error("eddy_diffusivity_fields needs the ecco4 forcing")
    n_slices = P["n_atmosphere_slices"]
    n_slices * 3 * 3600 > n_steps * Δt || error("$(n_slices) three-hourly slices do not cover $(n_steps) steps of $(Δt) s")
    model_setup = arch -> omip_adjoint_setup(arch; Nx, Ny, Nz, Δt, substeps, n_atmosphere_slices = n_slices,
                                             κ_skew = κ_eddy, κ_symmetric = κ_eddy, advection,
                                             horizontal_diffusivity = κ_horizontal,
                                             biharmonic_tracer_timescale = λ_tracer,
                                             convective_adjustment = κ_convective, laplacian_viscosity = ν_laplacian, viscous_velocity, no_slip_sides,
                                             materialize_buoyancy_gradients = stored_gradients,
                                             sea_ice = with_sea_ice,
                                             sea_ice_dynamics, sea_ice_dynamics_keywords, interface_keywords,
                                             initial_date = haskey(P, "initial_date") ? DateTime(P["initial_date"]) : nothing,
                                             mesh = Symbol(get(P, "mesh", "tripolar")), Δz_top = get(P, "dz_top", nothing),
                                             bulk_fluxes = Symbol(get(P, "bulk_fluxes", "ncar")),
                                             shortwave_penetration = get(P, "shortwave_penetration", false),
                                             salinity_piston_velocity = get(P, "salinity_piston_velocity", nothing),
                                             climatology_months = get(P, "climatology_months", 3),
                                             dataset_kwargs..., date_kwargs...)
    gradient_units = "$objective_units per m/s"
else
    error("forcing must be \"jra55\" or \"ecco4\", got \"$forcing\"")
end

damped = haskey(P, "adjoint_viscosity") || haskey(P, "adjoint_diffusivity")
damped && !haskey(P, "checkpoints") && error("adjoint damping needs the checkpointed gradient (config `checkpoints`)")
damped && haskey(P, "taylor_h0") && error("the damped adjoint is not the exact gradient; drop taylor_h0")
haskey(P, "adjoint_trace_every") && !haskey(P, "checkpoints") &&
    error("adjoint_trace_every needs the checkpointed gradient (config `checkpoints`)")
# The recorder of a checkpointed gradient: summaries every `adjoint_trace_every` steps and daily snapshots.
function build_adjoint_trace(cpu_grid)
    haskey(P, "checkpoints") || return nothing
    z = znodes(cpu_grid, Center())
    levels = unique([argmin(abs.(z .+ depth)) for depth in get(P, "adjoint_snapshot_depths", [0, 1000])])
    return AdjointTrace(get(P, "adjoint_trace_every", typemax(Int)); snapshot_every = round(Int, 86400 / Δt),
                        snapshot_levels = levels)
end

# Snapshots of the adjoint, oldest state first, scaled like the gradient: `η` (Nx, Ny, Nt), `u`, `v`, `T`, `S`
# (Nx, Ny, levels, Nt) and with sea ice `h`, `ℵ` (Nx, Ny, Nt), the sensitivity of the objective to each cell's value
# at `days` after the window's start.
function save_adjoint_snapshots(trace, cpu_grid, path)
    snapshots = sort(trace.snapshots; by = s -> s.step)
    jldopen(path, "w") do file
        file["days"] = [s.step * Δt / 86400 for s in snapshots]
        file["depths"] = -znodes(cpu_grid, Center())[trace.snapshot_levels]
        file["thickness"] = diff(znodes(cpu_grid, Face()))[trace.snapshot_levels]
        for name in filter(!=(:step), keys(first(snapshots)))
            file[String(name)] = stack([s[name] for s in snapshots]) ./ Float32(average_steps)
        end
    end
    return nothing
end

average_steps = haskey(P, "average_days") ? round(Int, P["average_days"] * 86400 / Δt) : 1
if average_steps > 1
    haskey(P, "checkpoints") || error("average_days needs the checkpointed gradient (config `checkpoints`)")
    :primal in stages && error("the primal stage evaluates the window's end, not the average over average_days")
end

stamp(msg...) = (println("[", format(now(), "HH:MM:SS"), "] ", msg...); flush(stdout))
elapsed(t) = @sprintf("%.1f s", time() - t)

results = Dict{String, Any}("config" => P)
output_path = joinpath(@__DIR__, P["output"])
function save_results()
    mkpath(dirname(output_path))
    jldopen(output_path, "w") do file
        for (key, value) in results
            file[key] = value
        end
    end
    return nothing
end

# %%
##### CPU forward twin

# The state a window starts from; with `initial_state` or `remapped_state`, the model is set to that file's fields first.
function window_state(model)
    state = snapshot_state(model)
    if haskey(P, "initial_state")
        state = (; state..., fields = load(joinpath(@__DIR__, P["initial_state"]), "fields"))
    elseif haskey(P, "remapped_state")
        remapped = load(joinpath(@__DIR__, P["remapped_state"]))
        state = OMIPAdjoint.overlay_state(state, (; fields = remapped["fields"], sea_ice = remapped["sea_ice"]))
    else
        return state
    end
    restore_state!(model, state)
    return state
end

J_cpu = NaN
if :cpu in stages
    t0 = time()
    cpu = model_setup(CPU())
    window_state(cpu.model)
    refresh_diagnostics!(cpu.model)
    obj_cpu = build_objective(cpu.cpu_grid, cpu.model)
    stamp("CPU model built in ", elapsed(t0), "; initial ", objective_name, " ",
          @sprintf("%.4f", objective_host(obj_cpu, cpu.model)), " ", objective_units)
    t1 = time()
    for _ in 1:n_steps
        time_step!(cpu.model, Δt)
    end
    J_cpu = objective_host(obj_cpu, cpu.model)
    stamp(@sprintf("CPU twin: %d steps in %s, %s %.4f %s", n_steps, elapsed(t1), objective_name, J_cpu, objective_units))
    @test isfinite(J_cpu)
    results["J_cpu"] = J_cpu
    save_results()
end

# %%
##### Reactant model

reactant_stages = (:primal, :fd_scan, :gradient, :step_jacobian, :step_dot)
if any(in(stages), reactant_stages)
    :NVPTX in Reactant.LLVM.backends() ||
        error("Reactant lowers Oceananigans kernels through NVPTX; this Julia's LLVM lacks it (macOS). Run on the GPU cluster.")
    Reactant.set_default_backend(P["backend"])
    roll_barotropic_substeps!(P["roll_barotropic_substeps"])
    frozen_mixing = get(P, "frozen_mixing", false)
    freeze_mixing!(frozen_mixing isa Bool ? frozen_mixing : Tuple(Symbol.(frozen_mixing)))
    freeze_buoyancy_gradients!(frozen_gradients)
    freeze_entrainment!(get(P, "frozen_entrainment", false))
    freeze_eddy_stratification!(frozen_eddy_stratification;
                                threshold = get(P, "weak_stratification_gradient_threshold", Inf))
    freeze_convective_flux!(get(P, "frozen_convective_flux", false))
    freeze_small_tke!(get(P, "small_tke_gradient_threshold", 0.0))
    freeze_skin_temperature_guess!(get(P, "frozen_skin_temperature_guess", false))
    freeze_ice_viscosities!(get(P, "frozen_ice_viscosities", false))
    free_drift_derivative!(get(P, "free_drift_derivative", false))
    unroll_threshold = get(P, "while_unroll_threshold", 0)
    options = haskey(P, "excluded_passes") ?
        adjoint_compile_options(; unroll_threshold, excluded_passes = String.(P["excluded_passes"])) :
        adjoint_compile_options(; unroll_threshold)
    unroll_steps = get(P, "unroll_steps", false)

    t0 = time()
    setup = model_setup(ReactantState())
    model = setup.model
    obj = build_objective(setup.cpu_grid, setup.model)
    adjoint_damping = damped ? AdjointDamping(setup.cpu_grid; viscosity = get(P, "adjoint_viscosity", 0),
                                              diffusivity = get(P, "adjoint_diffusivity", 0), Δt) : nothing
    state = window_state(model)
    results["geometry"] = surface_geometry(setup.cpu_grid)
    wet = .!results["geometry"].land
    results["slice_times"] = Array(setup.times)   # a device array under ReactantState
    results["window_seconds"] = n_steps * Δt
    results["average_seconds"] = average_steps * Δt
    stamp("Reactant model built in ", elapsed(t0), "; initial ", objective_name, " ",
          @sprintf("%.4f", objective_host(obj, model)), " ", objective_units)
end

if :primal in stages
    t0 = time()
    primal! = build_primal(model, state, obj; n_steps, Δt, compile_options = options, unroll_steps)
    stamp("primal window compiled in ", elapsed(t0))
    t1 = time(); J1 = primal!(); stamp(@sprintf("primal 1: %s %.4f %s in %s", objective_name, J1, objective_units, elapsed(t1)))
    t2 = time(); J2 = primal!(); stamp(@sprintf("primal 2: %s %.4f %s in %s, repeat |ΔJ| %.2e", objective_name, J2, objective_units, elapsed(t2), abs(J2 - J1)))
    @test isfinite(J1)
    @test abs(J2 - J1) <= 1e-10 * max(abs(J1), 1)
    if isfinite(J_cpu)
        rel = abs(J1 - J_cpu) / max(abs(J_cpu), 1e-12)
        stamp(@sprintf("primal vs CPU twin: %.4f vs %.4f, relative difference %.2e", J1, J_cpu, rel))
        @test rel < 5e-2
    end
    results["J_primal"] = J1; results["J_primal_repeat"] = J2; results["primal_compile_seconds"] = time() - t0
    save_results()
end

if :fd_scan in stages
    if average_steps > 1
        t0 = time()
        thunks = compile_checkpointed_thunks(model, obj; Δt, compile_options = options,
                                             split_stages = get(P, "split_stages", false))
        stamp("checkpointed steps compiled in ", elapsed(t0))
        objective! = () -> window_average_objective!(thunks, model, state, obj; n_steps, Δt, average_steps)
    else
        :primal in stages || error("the fd_scan stage evaluates the compiled primal window; add \"primal\" to stages")
        objective! = primal!
    end
    controls = Tuple(Symbol.(get(P, "fd_controls", ["u", "v"])))
    read_controls(path) = jldopen(joinpath(@__DIR__, path)) do f
        NamedTuple{controls}(map(c -> f["gradient_$c"], controls))
    end
    g = read_controls(P["fd_gradient"])
    J_saved = jldopen(f -> f["J"], joinpath(@__DIR__, P["fd_gradient"]))
    scans = if haskey(P, "fd_regions")
        map(P["fd_regions"]) do r
            region = (boxes = read_boxes(r["boxes"]), days = Float64.(r["days"]))
            times = results["slice_times"]
            direction, amplitude = haskey(r, "warming") ?
                (air_temperature_direction(setup.forcing_grid, times; region...), r["warming"]) :
                (wind_speed_direction(model, setup.forcing_grid, times; region...), r["speed"])
            # The direction's entries are unit wind vectors or ones, so a step h along its normalization moves each by h / √n.
            n = sum(a -> sum(abs2, a), direction)
            (label = r["label"], direction = direction[controls], h0 = amplitude * sqrt(n))
        end
    else
        [(; label, direction = read_controls(path), h0 = P["fd_h0"] isa AbstractDict ? P["fd_h0"][label] : P["fd_h0"])
         for (label, path) in get(P, "fd_directions", Dict("" => P["fd_gradient"]))]
    end
    for (; label, direction, h0) in scans
        t0 = time()
        stamp("finite-difference scan ", label)
        scan = finite_difference_scan(model, objective!, g; direction, h0, nh = P["fd_nh"],
                                      map_direction = d -> smooth_flux_controls(d, wet; passes = flux_smoothing_passes))
        stamp(@sprintf("finite-difference scan in %s; f0 vs the saved gradient's J: relative difference %.2e",
                       elapsed(t0), abs(scan.f0 - J_saved) / abs(J_saved)))
        results[isempty(label) ? "fd_scan" : "fd_scan/$label"] = scan
        # Other gradients' gᵀd along the same direction, against the central difference at the smallest h.
        last_row = scan.rows[end]
        central = (last_row.Δplus - last_row.Δminus) / 2last_row.h
        magnitude = sqrt(sum(a -> sum(abs2, a), direction))
        for (name, path) in get(P, "fd_compare", Dict())
            gd = sum(map((a, b) -> sum(a .* b), values(read_controls(path)), values(direction))) / magnitude
            stamp(@sprintf("  %s: gᵀd %+.8e, central/gᵀd − 1 %+.4e", name, gd, central / gd - 1))
            results[join(filter(!isempty, ["fd_compare", name, label]), "/")] = gd
        end
        save_results()
    end
end

if :gradient in stages
    t0 = time()
    checkpoints = get(P, "checkpoints", nothing)
    # The ocean at the end of the window, for maps of the forward run (checkpointed gradients only).
    rows = row_overturning_geometry(setup.cpu_grid)
    results["row_latitude"] = rows.latitude; results["depth"] = rows.depth
    save_final_state(model) = (results["final_state"] = forward_state(model, rows); nothing)
    adjoint_trace = build_adjoint_trace(setup.cpu_grid)
    evaluate! = checkpoints === nothing ?
        build_gradient(model, state, obj; n_steps, Δt, compile_options = options, unroll_steps) :
        build_checkpointed_gradient(model, state, obj; n_steps, Δt, checkpoints, average_steps, adjoint_damping,
                                    adjoint_trace, split_stages = get(P, "split_stages", false),
                                    compile_options = options, at_window_end = save_final_state)
    compile_seconds = time() - t0
    stamp(@sprintf("COMPILED %d-step gradient in %.1f min", n_steps, compile_seconds / 60))

    stamp("evaluating gradient 1...")
    t1 = time(); J, g, dmodel = evaluate!(); first_seconds = time() - t1
    finite = all(a -> all(isfinite, a), g)
    max_g = max(maximum(abs, g.u), maximum(abs, g.v))
    stamp(@sprintf("gradient 1 in %.1f s: %s %.4f %s, max|g| %.3e %s, finite %s", first_seconds, objective_name, J,
                   objective_units, max_g, gradient_units, finite))
    if haskey(results, "J_primal")
        rel = abs(J - results["J_primal"]) / max(abs(results["J_primal"]), 1e-12)
        stamp(@sprintf("gradient vs primal objective: relative difference %.2e", rel))
        results["J_gradient_vs_primal"] = rel
        rel < 1e-8 || @warn "gradient's objective differs from the primal window's" rel
    end
    haskey(g, :κ_skew) && stamp(@sprintf("∂J/∂κ_skew %+.6e, ∂J/∂κ_symmetric %+.6e Sv per m² s⁻¹", g.κ_skew, g.κ_symmetric))
    if haskey(g, :κ_skew)
        dclosure = OMIPAdjoint.eddy_closure(dmodel)
        stamp(@sprintf("interior sums of the κ shadows: κ_skew %+.6e, κ_symmetric %+.6e",
                       sum(Array(interior(dclosure.κ_skew))), sum(Array(interior(dclosure.κ_symmetric)))))
    end
    census = shadow_census(dmodel; cpu_grid = setup.cpu_grid)
    print_shadow_census(census); flush(stdout)

    # Saved before the repeat evaluation, which can fail on its own (out of memory, time limit).
    results["J"] = J
    g = smooth_flux_controls(g, wet; passes = flux_smoothing_passes, transpose = true)
    for (name, value) in pairs(g)
        results["gradient_$name"] = value
    end
    results["compile_seconds"] = compile_seconds; results["first_seconds"] = first_seconds
    results["census"] = census
    adjoint_trace === nothing || (results["adjoint_trace"] = copy(adjoint_trace.records))
    adjoint_trace === nothing ||
        save_adjoint_snapshots(adjoint_trace, setup.cpu_grid,
                               replace(output_path, r"\.jld2$" => "_adjoint_snapshots.jld2"))
    get(P, "initial_state_adjoint", false) && (results["initial_state_adjoint"] = initial_state_adjoint(dmodel))
    save_results()

    repeat_evaluation = get(P, "repeat_evaluation", true)
    J2, second_seconds = J, NaN
    if repeat_evaluation
        stamp("evaluating gradient 2...")
        t2 = time(); J2, g2, _ = evaluate!(); second_seconds = time() - t2
        stamp(@sprintf("gradient 2 in %.2f s: repeat |ΔJ| %.2e, max|Δg| %.2e", second_seconds, abs(J2 - J),
                       max(maximum(abs, g2.u .- g.u), maximum(abs, g2.v .- g.v))))
        results["second_seconds"] = second_seconds
        save_results()
    end
    @test finite
    @test abs(J2 - J) <= 1e-10 * max(abs(J), 1)

    if finite && haskey(P, "taylor_h0")
        stamp("Taylor remainder check...")
        taylor = taylor_remainder_check(model, evaluate!; h0 = P["taylor_h0"], nh = P["taylor_nh"])
        results["taylor"] = taylor
        save_results()
        @test taylor.verified
    end

    if finite && haskey(P, "eddy_taylor_h0")
        eddy_taylor = map((:κ_skew, :κ_symmetric)) do name
            stamp("Taylor remainder check of ", name, "...")
            check = eddy_diffusivity_taylor_check(model, evaluate!, name; h0 = P["eddy_taylor_h0"], nh = P["eddy_taylor_nh"])
            results["eddy_taylor_$name"] = check
            save_results()
            check
        end
        @test all(c -> c.verified, eddy_taylor)
    end
end

if :step_jacobian in stages
    t0 = time()
    jacobian = step_adjoint_growth(model, state; steps = P["jacobian_steps"], iterations = P["jacobian_iterations"], Δt,
                                   compile_options = options, split_stages = get(P, "split_stages", false))
    for r in jacobian
        n = length(r.growth)
        stamp(@sprintf("step %d: growth per step %.4g after %d iterations (previous %.4g)", r.step, r.growth[n], n,
                       r.growth[max(n - 1, 1)]))
    end
    stamp("step Jacobian stage in ", elapsed(t0))
    results["step_jacobian"] = jacobian
    save_results()
end

if :step_dot in stages
    t0 = time()
    scales = Dict(Symbol(k) => Float64(v) for (k, v) in P["dot_scales"])
    epsilons = Tuple(Float64.(P["dot_epsilons"]))
    results["step_dot"] = step_dot_products(model, state; steps = P["dot_steps"], Δt, scales, names = Tuple(keys(scales)),
                                            epsilons, gc_every = get(P, "dot_gc_every", 20), compile_options = options)
    stamp("step dot-product stage in ", elapsed(t0))
    save_results()
end

stamp("saved ", output_path)
