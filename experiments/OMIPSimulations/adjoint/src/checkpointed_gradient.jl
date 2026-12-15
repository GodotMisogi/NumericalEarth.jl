#####
##### Step-by-step gradient on a binomial checkpoint schedule
#####
# The window gradient differentiates all the window's steps as one module, so its compile time grows with
# the step count. Here each piece is compiled once, whatever the window length: the diagnostic refresh that
# starts the window, one coupled time step, and the reverse passes of the refresh, the step and the
# objective. The host runs them on the Revolve schedule of Griewank and Walther (2000), taken from
# Checkpointing.jl: the reverse sweep visits the steps last to first, recomputing each step's input from
# the nearest checkpoint, and the shadow model carries the adjoint from one step's reverse pass to the next,
# accumulating the wind gradient in its atmosphere shadows.
#
# A checkpoint holds every device array of the model except the grids and the prescribed forcing. The
# prognostic snapshot is not enough mid-window: the coupled step computes the ocean's stage-1 tendencies
# and CATKE's diffusivities before it updates the interface fluxes, so they carry the previous step's fluxes.

# Grids and forcing time series do not change during a step.
skip_in_checkpoint(x) = x isa Union{AbstractGrid, FieldTimeSeries, Number, Function, Module, Type, Symbol, AbstractString}

function collect_device_arrays!(arrays, visited, x)
    T = typeof(x)
    (isbitstype(T) || skip_in_checkpoint(x)) && return arrays
    if ismutable(x)
        x in visited && return arrays
        push!(visited, x)
    end
    if x isa Reactant.AbstractConcreteArray
        push!(arrays, x)
    elseif x isa DenseArray   # host containers; wrappers (offset arrays, views) are walked by their fields
        isbitstype(eltype(x)) && return arrays
        for i in eachindex(x)
            isassigned(x, i) && collect_device_arrays!(arrays, visited, x[i])
        end
    else
        for name in fieldnames(T)
            isdefined(x, name) && collect_device_arrays!(arrays, visited, getfield(x, name))
        end
    end
    return arrays
end

"""
$(TYPEDSIGNATURES)

Every Reactant device array reachable from `model`, each once, except those of grids and field time
series (the prescribed forcing).
"""
device_arrays(model) = collect_device_arrays!(Reactant.AbstractConcreteArray[], Base.IdSet{Any}(), model)

# Each compiled step returns new device buffers. The ones it replaces are freed by finalizers, which run only when the
# host heap triggers a collection, and a loop of steps allocates almost nothing on the host: collect once the device
# pool is half full.
function collect_device_garbage()
    stats = device_pool_stats()
    stats === nothing || 2 * stats.bytes_in_use < stats.bytes_limit || GC.gc()
    return nothing
end

# XLA's device pool statistics, or `nothing` for the CPU client, which keeps none.
function device_pool_stats()
    backend = Reactant.XLA.default_backend()
    Reactant.XLA.platform_name(backend) == "cpu" && return nothing
    stats = Reactant.XLA.allocatorstats()
    return stats.bytes_limit === nothing ? nothing : stats
end

# A reverse pass needs about ten times the device memory of a forward step, so the half pool of garbage that
# `collect_device_garbage` allows can leave too little room for one. Collect before `reverse!` unless the bytes in
# use plus `need[]`, the most a reverse pass was seen to need, fit the pool. XLA's peak never resets, so the peak
# after a pass that follows a collection, minus the bytes in use after it, bounds the need from above. `need[] < 0`
# is unmeasured.
function reverse_step_collecting!(reverse!, model, dmodel, Δt, need)
    stats = device_pool_stats()
    if stats === nothing || 0 <= need[] && stats.bytes_in_use + need[] < stats.bytes_limit
        reverse!(model, dmodel, Δt)
    else
        GC.gc()
        in_use = Reactant.XLA.allocatorstats().bytes_in_use
        reverse!(model, dmodel, Δt)
        need[] = Reactant.XLA.allocatorstats().peak_bytes_in_use - in_use
    end
    return nothing
end

memory_snapshot(model, arrays) = (arrays = map(Array, arrays), clocks = map(clock_snapshot, component_clocks(model)))

# The same, into the host arrays of an earlier `snapshot`.
function memory_snapshot!(snapshot, model, arrays)
    foreach(copyto!, snapshot.arrays, arrays)
    return (arrays = snapshot.arrays, clocks = map(clock_snapshot, component_clocks(model)))
end

function restore_memory!(model, arrays, snapshot)
    foreach(copyto!, arrays, snapshot.arrays)
    foreach(restore_clock!, component_clocks(model), snapshot.clocks)
    return nothing
end

objective_value(model, obj) = obj(model)

reverse_refresh!(model, dmodel) =
    autodiff(set_strong_zero(Reverse), refresh_diagnostics!, Const, Duplicated(model, dmodel))

reverse_step!(model, dmodel, Δt) =
    autodiff(set_strong_zero(Reverse), window_step!, Const, Duplicated(model, dmodel), Const(Δt))

reverse_stage!(model, dmodel, Δt, stage) =
    autodiff(set_strong_zero(Reverse), time_step_stage!, Const, Duplicated(model, dmodel), Const(Δt), Const(stage))

reverse_objective!(model, dmodel, obj) =
    autodiff(set_strong_zero(ReverseWithPrimal), objective_value, Active, Duplicated(model, dmodel), Const(obj))

# Reverse piece p, which the model holds the input of: stage s of step n, each step being `S` pieces. Once a step's
# first stage is reversed, `dmodel` is the adjoint of the step's input xₙ₋₁: apply the adjoint damping, if any (the
# adjoint of a damping step between steps n - 1 and n), then seed it when xₙ₋₁ is averaged. The seed must come after
# the reverse pass, which turns the adjoint of xₙ into that of xₙ₋₁. By then the model no longer holds xₙ₋₁, but the
# objective is linear in the velocities, so its gradient (the seed) does not depend on the state; its value is taken
# from xₙ₋₁ before the reverse pass. Returns ψ(xₙ₋₁) when averaged, else 0.
function reverse_piece!(model, dmodel, thunks, obj, Δt, p, S, first_averaged, need, trace, n_steps)
    n, s = fldmod1(p, S)
    averaged = s == 1 && n - 1 >= first_averaged
    ψ = averaged ? host_number(thunks.objective(model, obj)) : 0.0
    reverse_step_collecting!(thunks.reverse_stages[s], model, dmodel, Δt, need)
    if s == 1
        thunks.damp(dmodel)
        averaged && thunks.reverse_objective(model, dmodel, obj)
        record_adjoint!(trace, dmodel, n, n_steps)
    end
    return ψ
end

# Run the steps forward on the Revolve schedule, then back through their reverse passes, a compiled piece (a whole
# step, or one of its stages) at a time. The model starts at the window's first step input; `dmodel` ends as the
# adjoint of that input, seeded with a unit weight for each of the last `average_steps` states. Returns the sum of
# the objective over those states.
function revolve_sweep!(model, dmodel, arrays, thunks, obj, n_steps, Δt, checkpoints, slots, average_steps, trace,
                        need, at_window_end)
    S = length(thunks.stages)
    n_pieces = S * n_steps
    schedule = Revolve{Nothing}(n_pieces, min(checkpoints, n_pieces))
    first_averaged = n_steps - average_steps + 1    # states xₙ with n ≥ first_averaged enter the average
    p = n_pieces                                    # the piece reversed next
    J = NaN
    while true
        action = next_action!(schedule)
        flag = action.actionflag
        if flag == Checkpointing.store
            slots[action.cpnum] = haskey(slots, action.cpnum) ? memory_snapshot!(slots[action.cpnum], model, arrays) :
                                                                memory_snapshot(model, arrays)
        elseif flag == Checkpointing.restore
            restore_memory!(model, arrays, slots[action.cpnum])
        elseif flag == Checkpointing.forward
            for j in action.startiteration:(action.iteration - 1)    # piece j + 1
                thunks.stages[mod1(j + 1, S)](model, Δt)
                collect_device_garbage()
            end
        elseif flag == Checkpointing.firstuturn
            # The model holds the last piece's input: step to the end, seed the adjoint with the objective's.
            input = memory_snapshot(model, arrays)
            thunks.stages[S](model, Δt)
            at_window_end(model)
            J = host_number(thunks.reverse_objective(model, dmodel, obj)[2])
            restore_memory!(model, arrays, input)
            J += reverse_piece!(model, dmodel, thunks, obj, Δt, p, S, first_averaged, need, trace, n_steps)
            p -= 1
        elseif flag == Checkpointing.uturn
            J += reverse_piece!(model, dmodel, thunks, obj, Δt, p, S, first_averaged, need, trace, n_steps)
            p -= 1
        elseif flag == Checkpointing.done
            p == 0 || error("Revolve reversed $(n_pieces - p) of $n_pieces pieces")
            return J
        else
            error("unexpected Revolve action $flag")
        end
    end
end

"""
$(TYPEDSIGNATURES)

Action counts of the checkpointed gradient's schedule over `n_pieces` pieces on `checkpoints` checkpoints: the pieces
stepped `"forward"` and reversed (`"reverse"`), and the checkpoints written (`"store"`) and read (`"restore"`).
"""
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
        if flag == Checkpointing.firstuturn    # the last piece's input is saved, stepped from and written back
            counts["forward"] += 1; counts["store"] += 1; counts["restore"] += 1
        end
        flag in (Checkpointing.firstuturn, Checkpointing.uturn) && (counts["reverse"] += 1)
    end
end

"""
$(TYPEDSIGNATURES)

Compile the gradient of the `n_steps`-step window objective one step at a time and return `evaluate!()`,
which restores the snapshot `state`, evaluates, and returns `(J, gradient, dmodel)` as from
[`build_gradient`](@ref). The objective is `obj` averaged over the window's last `average_steps` states (1, the
default, is the final state alone); averaging needs `obj` linear in the model state. `gradient` holds every
forcing gradient from [`forcing_gradient`](@ref) and, for GM/Redi diffusivity fields, the gradients from
[`eddy_diffusivity_gradient`](@ref), averaged likewise, and `dmodel` the unscaled sum. The forward
and reverse steps run on Revolve's binomial schedule with at most `checkpoints` stored copies of the model's
device arrays (host memory), so the compile cost does not depend on `n_steps` and the recomputation grows only
logarithmically with it. With `adjoint_damping`, an [`AdjointDamping`](@ref), the adjoint is damped after each
step's reverse pass, so the result approximates the gradient; the forward trajectory is unchanged. With
`adjoint_trace`, an [`AdjointTrace`](@ref), each evaluation records per-field summaries of the adjoint during
the reverse sweep. With `split_stages`, each Runge-Kutta stage of a step is compiled and reversed on its own, which
needs about a stage's device memory instead of a step's. `at_window_end(model)` is called in each evaluation
when the forward sweep reaches the window's last state.
"""
function build_checkpointed_gradient(model, state, obj; Δt, adjoint_damping = nothing, split_stages = false,
                                     compile_options = adjoint_compile_options(), while_unroll_threshold = 0,
                                     kwargs...)
    thunks = compile_checkpointed_thunks(model, obj; Δt, adjoint_damping, split_stages, compile_options,
                                         while_unroll_threshold)
    return checkpointed_gradient(thunks, model, state, obj; Δt, kwargs...)
end

# Compile with `thunk` and report the time under `name`.
function timed_compile(thunk, name)
    seconds = @elapsed compiled = thunk()
    println("compiled ", name, " in ", round(seconds; digits = 1), " s")
    flush(stdout)
    return compiled
end

# The pieces one time step is reversed in and their reverse passes: the compiled `step` itself, or with `split_stages`
# each of its Runge-Kutta stages.
function compile_step_pieces(model, dmodel, step; Δt, split_stages, compile_options)
    if split_stages
        n_stages = ocean_model(model).timestepper.Nstages
        # A compiled thunk takes every argument it was compiled with, so each stage closes over its `Val`
        stages = ntuple(n_stages) do s
            stage! = timed_compile("stage $s") do
                @compile(compile_options = compile_options, time_step_stage!(model, Δt, Val(s)))
            end
            (model, Δt) -> stage!(model, Δt, Val(s))
        end
        reverse_stages = ntuple(n_stages) do s
            reverse! = timed_compile("reverse of stage $s") do
                @compile(compile_options = compile_options, reverse_stage!(model, dmodel, Δt, Val(s)))
            end
            (model, dmodel, Δt) -> reverse!(model, dmodel, Δt, Val(s))
        end
    else
        stages = (step,)
        reverse_stages = (timed_compile("reverse of the step") do
            @compile(compile_options = compile_options, reverse_step!(model, dmodel, Δt))
        end,)
    end
    return stages, reverse_stages
end

"""
$(TYPEDSIGNATURES)

The compiled pieces of [`build_checkpointed_gradient`](@ref): the diagnostic refresh, one time step, the pieces a
step is reversed in (`stages`, and their reverse passes `reverse_stages`: the step itself, or with `split_stages`
each of its Runge-Kutta stages), the reverse passes of the refresh and the objective `obj`, the objective itself,
and the adjoint damping. `obj` may hold device arrays, which are inputs of the compiled objective and can be
overwritten between calls.
"""
function compile_checkpointed_thunks(model, obj; Δt, adjoint_damping = nothing, split_stages = false,
                                     compile_options = adjoint_compile_options(), while_unroll_threshold = 0)
    return with_while_unroll_threshold(while_unroll_threshold) do
        dmodel = make_zero(model)
        step = timed_compile(() -> @compile(compile_options = compile_options, window_step!(model, Δt)), "step")
        stages, reverse_stages = compile_step_pieces(model, dmodel, step; Δt, split_stages, compile_options)
        (refresh = timed_compile("refresh") do
             @compile(compile_options = compile_options, refresh_diagnostics!(model))
         end,
         step, stages, reverse_stages,
         reverse_refresh = timed_compile("reverse of the refresh") do
             @compile(compile_options = compile_options, reverse_refresh!(model, dmodel))
         end,
         reverse_objective = timed_compile("reverse of the objective") do
             @compile(compile_options = compile_options, reverse_objective!(model, dmodel, obj))
         end,
         objective = timed_compile("objective") do
             @compile(compile_options = compile_options, objective_value(model, obj))
         end,
         damp = compile_adjoint_damping(model, dmodel, adjoint_damping, compile_options))
    end
end

"""
$(TYPEDSIGNATURES)

`evaluate!()` of [`build_checkpointed_gradient`](@ref) from already compiled `thunks`
([`compile_checkpointed_thunks`](@ref)).
"""
function checkpointed_gradient(thunks, model, state, obj; n_steps, Δt, checkpoints, average_steps = 1,
                               adjoint_trace = nothing, at_window_end = Returns(nothing))
    n_steps >= 1 || throw(ArgumentError("n_steps must be at least 1, got $n_steps"))
    checkpoints >= 1 || throw(ArgumentError("checkpoints must be at least 1, got $checkpoints"))
    1 <= average_steps <= n_steps ||
        throw(ArgumentError("average_steps must be between 1 and n_steps = $n_steps, got $average_steps"))
    arrays = device_arrays(model)
    slots = Dict{Int, Any}()   # Revolve's checkpoints, kept across evaluations and overwritten at each store
    need = Ref(-1)             # device bytes a reverse step needs (`reverse_step_collecting!`)

    function evaluate!()
        dmodel = make_zero(model)
        restore_state!(model, state)
        start = memory_snapshot(model, arrays)     # the refresh's reverse pass runs from here
        adjoint_trace === nothing || (empty!(adjoint_trace.records); empty!(adjoint_trace.snapshots))
        thunks.refresh(model)
        J = revolve_sweep!(model, dmodel, arrays, thunks, obj, n_steps, Δt, checkpoints, slots, average_steps,
                           adjoint_trace, need, at_window_end)
        restore_memory!(model, arrays, start)
        thunks.reverse_refresh(model, dmodel)
        gradient = map(g -> g ./ average_steps, (; forcing_gradient(dmodel)..., eddy_diffusivity_gradient(dmodel)...))
        return J / average_steps, gradient, dmodel
    end
    return evaluate!
end

"""
$(TYPEDSIGNATURES)

Forward window from the snapshot `state` with the compiled `thunks` ([`compile_checkpointed_thunks`](@ref)): the
objective `obj` averaged over the last `average_steps` of `n_steps` states, the `J` that the checkpointed gradient
returns.
"""
function window_average_objective!(thunks, model, state, obj; n_steps, Δt, average_steps)
    restore_state!(model, state)
    thunks.refresh(model)
    J = 0.0
    for n in 1:n_steps
        thunks.step(model, Δt)
        collect_device_garbage()
        n > n_steps - average_steps && (J += host_number(thunks.objective(model, obj)))
    end
    return J / average_steps
end
