# %%
# ==============================================================================
# Cost of the checkpointed gradient against the forward window, and its memory, for one window length. Builds the
# ECCO4 prescribed-flux ocean on ReactantState and compiles the checkpointed thunks, then measures, in this order:
#   1. each compiled piece (forward and reverse stages, a checkpoint store and restore), timed to its outputs'
#      completion with a collection before each, after a first call; the peak after them is live data plus the
#      largest piece's temporaries;
#   2. the forward window (`window_average_objective!`, whole steps) and
#   3. the gradient (`checkpointed_gradient`), each after a first call, with the gradient's own collection policy.
# XLA's peak never resets, so each phase's peak is the largest so far: run one window length per job. The Revolve
# schedule is replayed without compute for its action counts, which with the piece times predict the gradient.
#
#   SCRIPT=adjoint/gradient_benchmark.jl CONFIG=adjoint/configs/<config>.json sbatch -A ADCIRC adjoint/omip_adjoint.slurm
#
# Config keys: Nx, Ny, Nz, dt, substeps, n_months, eddy_diffusivity, advection, backend, roll_barotropic_substeps,
# frozen_mixing, frozen_buoyancy_gradients, split_stages, steps, checkpoints, average_days, gpu_memory_fraction
# (as in test_omip_adjoint.jl, ECCO4 forcing only), plus
#   repeats  calls per piece timed after the first (default 3; the minimum is kept)
#   output   the results file (relative to adjoint/)
# ==============================================================================

using OMIPAdjoint
using OMIPAdjoint: restore_state!, device_arrays, memory_snapshot, memory_snapshot!, restore_memory!
using Oceananigans.Architectures: ReactantState
using Checkpointing: Checkpointing, Revolve, next_action!
using Enzyme: make_zero
using Reactant
using JSON
using JLD2
using Printf
using Dates: now, format

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: gradient_benchmark.jl <config.json>")
P = JSON.parsefile(config_path)
Nx, Ny, Nz = P["Nx"], P["Ny"], P["Nz"]
n_steps, Δt, substeps, checkpoints = P["steps"], Float64(P["dt"]), P["substeps"], P["checkpoints"]
average_steps = round(Int, get(P, "average_days", Δt / 86400) * 86400 / Δt)
κ_eddy = get(P, "eddy_diffusivity", 800)
advection = Symbol(get(P, "advection", "weno"))
frozen_gradients = get(P, "frozen_buoyancy_gradients", false)
repeats = get(P, "repeats", 3)

:NVPTX in Reactant.LLVM.backends() ||
    error("Reactant lowers Oceananigans kernels through NVPTX; this Julia's LLVM lacks it (macOS). Run on the GPU cluster.")
1 <= average_steps <= n_steps || error("average_days gives $average_steps steps, outside 1:$n_steps")
haskey(P, "gpu_memory_fraction") && (Reactant.XLA.XLA_REACTANT_GPU_MEM_FRACTION[] = P["gpu_memory_fraction"])

stamp(msg...) = (println("[", format(now(), "HH:MM:SS"), "] ", msg...); flush(stdout))
gib(bytes) = bytes / 2^30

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

function record_memory(label)
    stats = Reactant.XLA.allocatorstats()
    record = (; label, bytes_in_use = stats.bytes_in_use, peak_bytes_in_use = stats.peak_bytes_in_use,
                bytes_limit = something(stats.bytes_limit, -1), host_max_rss = Sys.maxrss())
    push!(get!(results, "memory", NamedTuple[]), record)
    stamp(@sprintf("%-22s device in use %6.2f GiB, peak %6.2f GiB; host max RSS %6.2f GiB", label,
                   gib(record.bytes_in_use), gib(record.peak_bytes_in_use), gib(record.host_max_rss)))
    save_results()
    return record
end

# Seconds of `f()` until `arrays` are computed: the minimum over `repeats` calls after a first one, each after a collection.
function piece_seconds(f, arrays)
    seconds = map(0:repeats) do _
        GC.gc()
        t = time(); f(); foreach(Reactant.synchronize, arrays)
        time() - t
    end
    return minimum(seconds[2:end])
end

# Actions of `revolve_sweep!`'s schedule over `n_pieces` pieces: pieces stepped forward (the first u-turn's included),
# pieces reversed, stores and restores (the first u-turn's snapshot and restore included).
function revolve_counts(n_pieces, checkpoints)
    schedule = Revolve{Nothing}(n_pieces, min(checkpoints, n_pieces))
    counts = Dict("forward" => 0, "reverse" => 0, "store" => 0, "restore" => 0)
    while true
        action = next_action!(schedule)
        flag = action.actionflag
        flag == Checkpointing.done && return counts
        flag == Checkpointing.store && (counts["store"] += 1)
        flag == Checkpointing.restore && (counts["restore"] += 1)
        flag == Checkpointing.forward && (counts["forward"] += action.iteration - action.startiteration)
        if flag == Checkpointing.firstuturn
            counts["forward"] += 1; counts["store"] += 1; counts["restore"] += 1
        end
        flag in (Checkpointing.firstuturn, Checkpointing.uturn) && (counts["reverse"] += 1)
    end
end

# %%
##### Model and compiled pieces

Reactant.set_default_backend(P["backend"])
roll_barotropic_substeps!(P["roll_barotropic_substeps"])
freeze_mixing!(get(P, "frozen_mixing", false))
freeze_buoyancy_gradients!(frozen_gradients)

t0 = time()
setup = ecco_adjoint_setup(ReactantState(); Nx, Ny, Nz, Δt, substeps, n_months = P["n_months"],
                           κ_skew = κ_eddy, κ_symmetric = κ_eddy, advection,
                           materialize_buoyancy_gradients = frozen_gradients)
model = setup.model
obj = OverturningStrength(setup.cpu_grid)
state = snapshot_state(model)
results["build_seconds"] = time() - t0
arrays = device_arrays(model)
results["checkpoint_bytes"] = sum(a -> length(a) * sizeof(eltype(a)), arrays)
stamp(@sprintf("%d × %d × %d model built in %.1f min; checkpoint %.2f GiB", Nx, Ny, Nz, results["build_seconds"] / 60,
               gib(results["checkpoint_bytes"])))

t0 = time()
thunks = compile_checkpointed_thunks(model, obj; Δt, split_stages = get(P, "split_stages", false),
                                     compile_options = adjoint_compile_options())
results["compile_seconds"] = time() - t0
stamp(@sprintf("checkpointed thunks compiled in %.1f min", results["compile_seconds"] / 60))
record_memory("after compile")

# %%
##### Pieces

S = length(thunks.stages)
restore_state!(model, state)
thunks.refresh(model)
dmodel = make_zero(model)
shadow_arrays = device_arrays(dmodel)
slot = memory_snapshot(model, arrays)
pieces = (step = piece_seconds(() -> thunks.step(model, Δt), arrays),
          stages = [piece_seconds(() -> stage!(model, Δt), arrays) for stage! in thunks.stages],
          reverse_stages = [piece_seconds(() -> reverse!(model, dmodel, Δt), shadow_arrays) for reverse! in thunks.reverse_stages],
          store = piece_seconds(() -> memory_snapshot!(slot, model, arrays), ()),
          restore = piece_seconds(() -> restore_memory!(model, arrays, slot), arrays),
          objective = piece_seconds(() -> OMIPAdjoint.host_number(thunks.objective(model, obj)), ()))
results["piece_seconds"] = pieces
stamp(@sprintf("step %.3f s; stages %s s; reverse stages %s s; store %.3f s, restore %.3f s, objective %.3f s",
               pieces.step, join((@sprintf("%.3f", t) for t in pieces.stages), ", "),
               join((@sprintf("%.3f", t) for t in pieces.reverse_stages), ", "), pieces.store, pieces.restore,
               pieces.objective))
dmodel = shadow_arrays = slot = nothing
GC.gc()
record_memory("after pieces")

# %%
##### Forward window and gradient

forward! = () -> window_average_objective!(thunks, model, state, obj; n_steps, Δt, average_steps)
forward!()
t0 = time(); J_forward = forward!(); foreach(Reactant.synchronize, arrays)
results["forward_seconds"] = time() - t0
results["J_forward"] = J_forward
stamp(@sprintf("forward window, %d steps: %.2f s, J %.6f", n_steps, results["forward_seconds"], J_forward))
record_memory("after forward window")

evaluate! = checkpointed_gradient(thunks, model, state, obj; n_steps, Δt, checkpoints, average_steps)
t0 = time(); evaluate!(); results["first_gradient_seconds"] = time() - t0
GC.gc()
t0 = time(); J, gradient, dmodel = evaluate!(); foreach(Reactant.synchronize, device_arrays(dmodel))
results["gradient_seconds"] = time() - t0
results["J_gradient"] = J
stamp(@sprintf("gradient, %d steps on %d checkpoints: %.2f s (first %.2f s), J %.6f, ratio to forward %.2f",
               n_steps, checkpoints, results["gradient_seconds"], results["first_gradient_seconds"], J,
               results["gradient_seconds"] / results["forward_seconds"]))
record_memory("after gradient")

# %%
##### Schedule prediction

counts = revolve_counts(S * n_steps, checkpoints)
results["revolve_counts"] = counts
mean_stage = sum(pieces.stages) / S
predicted = (forward = counts["forward"] * mean_stage, reverse = n_steps * sum(pieces.reverse_stages),
             store = counts["store"] * pieces.store, restore = counts["restore"] * pieces.restore,
             objective = (average_steps + 1) * pieces.objective)
results["predicted_seconds"] = predicted
stamp(@sprintf("Revolve over %d pieces on %d checkpoints: %d forward (%.2f per piece), %d reverse, %d stores, %d restores",
               S * n_steps, checkpoints, counts["forward"], counts["forward"] / (S * n_steps), counts["reverse"],
               counts["store"], counts["restore"]))
stamp(@sprintf("predicted: forward %.1f s, reverse %.1f s, store %.1f s, restore %.1f s, objective %.1f s; sum %.1f of %.1f s measured",
               predicted..., sum(predicted), results["gradient_seconds"]))
stamp("saved ", output_path)
