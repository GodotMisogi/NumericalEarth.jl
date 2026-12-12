# %%
# ==============================================================================
# Predicted time of the checkpointed gradient against the number of checkpoints, from a gradient_benchmark.jl results
# file: Revolve's action counts for each number, times the benchmark's piece times. Needs no GPU.
#
#   julia --project=adjoint adjoint/checkpoint_sweep.jl adjoint/configs/<config>.json
#
# Config keys (paths relative to adjoint/): benchmark (results file), checkpoints (the numbers to predict), output.
# ==============================================================================

using OMIPAdjoint: revolve_counts
using JSON
using JLD2

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: checkpoint_sweep.jl <config.json>")
P = JSON.parsefile(config_path)
benchmark = load(joinpath(@__DIR__, P["benchmark"]))
pieces = benchmark["piece_seconds"]
n_steps = benchmark["config"]["steps"]
S = length(pieces.stages)

# %%
##### Seconds of each part of the gradient on `checkpoints` checkpoints

function predicted_seconds(checkpoints)
    counts = revolve_counts(S * n_steps, checkpoints)
    return (forward = counts["forward"] * sum(pieces.stages) / S, reverse = n_steps * sum(pieces.reverse_stages),
            store = counts["store"] * pieces.store, restore = counts["restore"] * pieces.restore)
end

checkpoints = Int.(P["checkpoints"])
predicted = map(predicted_seconds, checkpoints)
measured_checkpoints = benchmark["config"]["checkpoints"]
unaccounted = benchmark["gradient_seconds"] - sum(predicted_seconds(measured_checkpoints))

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
jldsave(output_path; checkpoints, unaccounted, measured_checkpoints, measured = benchmark["gradient_seconds"],
        checkpoint_bytes = benchmark["checkpoint_bytes"], forward = map(p -> p.forward, predicted),
        reverse = map(p -> p.reverse, predicted), store = map(p -> p.store, predicted),
        restore = map(p -> p.restore, predicted))
for (c, p) in zip(checkpoints, predicted)
    println(c, " checkpoints: ", round(sum(p) + unaccounted, digits = 1), " s; without copies ",
            round(p.forward + p.reverse + unaccounted, digits = 1), " s")
end
println("saved ", output_path)
