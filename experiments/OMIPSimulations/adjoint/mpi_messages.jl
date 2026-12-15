# %%
# Differentiable MPI halo messages for OMIPAdjoint models divided over ranks under Reactant. Included by the MPI driver
# (`mpi_gradient.jl`), never by the package: it replaces methods of Reactant's compiler and Oceananigans' distributed
# requests for the whole session, which single-device runs must not see.
#
# Covers a grid divided into a southern and a northern part over two ranks, where every exchange is one message each way.
# TODO: the traced messages belong in OceananigansReactantExt (CliMA/Oceananigans.jl#6541 traces them as Reactant MPI
# operations, which Enzyme cannot differentiate), and more than two ranks need stand-ins that carry their partner rank.
#
# Differentiable neighbor messages under Reactant. Enzyme-JAX has no derivative of its MPI operations, so a message is
# traced as a stand-in it can differentiate, and the stand-ins become MPI after Enzyme has run.
#
# The stand-in of "every rank receives the buffer of the rank `shift` to its east" is a rotation of the (flattened)
# buffer by `shift`: both are cyclic shifts, so Enzyme's reverse of it, the opposite rotation, stands for the reverse
# exchange, in which every rank returns the sensitivities of what it received to the rank that sent it.
using Reactant, MPI
using Reactant: MLIR, TracedRArray
const IR = MLIR.IR
const MPIOps = Base.get_extension(Reactant, :ReactantMPIExt).Ops

# Rotations found in each compile, as ring shifts, and their lengths: what the swap did, for the caller to check.
const swapped_shifts, swapped_lengths = Vector{Int}[], Vector{Int}[]

"""The buffer `x` of the rank `shift` places to the east on the ring of ranks (west where `shift` is negative)."""
function ring_shift(x::TracedRArray, shift)
    v = Reactant.Ops.reshape(x, [length(x)])
    # Shifts in (-n/4, n/4) can be told from their opposites, and from each other after Enzyme's additions
    4abs(shift) < length(v) || error("a buffer of $(length(v)) elements is too short for a shift of $shift ranks")
    y = Reactant.Ops.rotate(v, mod(shift, length(v)); dimension = 1)
    return Reactant.Ops.reshape(y, collect(size(x)))
end

function collect_operations!(found, op, name)
    IR.name(op) == name && push!(found, op)
    for region in op, block in region, inner in block
        collect_operations!(found, inner, name)
    end
    return found
end

function next_operation(op)
    raw = MLIR.API.mlirOperationGetNextInBlock(op)
    return IR.mlirIsNull(raw) ? nothing : IR.Operation(raw)
end

# Runs `emit()` with its operations placed just before `op`.
function emit_before(emit, op)
    block = IR.block(op)
    last_op = IR.terminator(block)
    result = IR.@with_block block emit()
    new_op = next_operation(last_op)
    while new_op !== nothing
        following = next_operation(new_op)
        IR.move_before!(new_op, op)
        new_op = following
    end
    return result
end

# Paired isend and irecv, the form Reactant's NCCL lowering takes; NCCL matches messages by order, which is the same on
# every rank because all compile the same program.
function emit_exchange(x, shift)
    comm = MPI.COMM_WORLD
    rank, n_ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    i32(v) = Reactant.Ops.constant(Int32(v))
    source, destination, tag = i32(mod(rank + shift, n_ranks)), i32(mod(rank - shift, n_ranks)), i32(1000 + shift)
    y = Reactant.Ops.fill(zero(eltype(x)), size(x))
    send = MPIOps.isend(x, destination, tag, MPIOps.constant(comm))
    receive = MPIOps.irecv!(y, source, tag, MPIOps.constant(comm))
    MPIOps.waitall([send, receive])
    return y.mlir_data
end

function swap_in_messages!(mlir_module)
    rotations = collect_operations!(IR.Operation[], IR.Operation(mlir_module), "enzymexla.rotate")
    lengths = [size(IR.type(IR.result(op)), 1) for op in rotations]
    shifts = map(rotations) do op
        type = IR.type(IR.result(op))
        ndims(type) == 1 || error("a pass reshaped the stand-in of a message: $op")
        n = size(type, 1)
        amount = mod(Int(Int64(IR.getattr(op, "amount"))), n)
        shift = amount < n - amount ? amount : amount - n
        x = TracedRArray{Reactant.unwrapped_eltype(IR.julia_type(eltype(type))), 1}((), IR.operand(op), (n,))
        y = emit_before(() -> emit_exchange(x, shift), op)
        MLIR.API.mlirValueReplaceAllUsesOfWith(IR.result(op), y)
        IR.rmfromparent!(op)
        shift
    end
    isempty(shifts) || (push!(swapped_shifts, shifts); push!(swapped_lengths, lengths))
    return mlir_module
end

# The compiler's single pipeline, stopped after Enzyme for the swap.
function Reactant.Compiler.run_pass_pipeline!(mlir_module, pipeline::String, key::String; kw...)
    run(passes) = invoke(Reactant.Compiler.run_pass_pipeline!, Tuple{Any, Any, Any}, mlir_module, passes, key; kw...)
    enzyme = Reactant.Compiler.enzyme_pass
    key == "all" && occursin(enzyme, pipeline) || return run(pipeline)
    before, after = split(pipeline, enzyme; limit = 2)
    # Up to the swap a rotation is a message, which no pattern may lower, fold, or make out of a local shift
    before = replace(before, r"\b\w*rotate\w*(<\d+>)?(\(\d+\))?;?" => "")
    run(String(before * enzyme))
    IR.@with_module mlir_module swap_in_messages!(mlir_module)
    return run(String(lstrip(after, ',')))
end

using Oceananigans, OMIPAdjoint
using Oceananigans.Architectures: ReactantState
using Oceananigans.DistributedComputations: DistributedComputations as DC

# An untraced message goes through host arrays (Oceananigans' Reactant extension); a traced one waits among its side's
# requests as one of these for its pair.
struct TracedMessage
    sent :: Bool
    buffer :: Reactant.TracedRArray
end

const ReactantRequests = Base.get_extension(Oceananigans, :OceananigansReactantExt).Architectures.ReactantRequests

DC.isend!(state, buffer::Reactant.TracedRArray, rank, tag, comm, side::ReactantRequests) = push!(side.requests, TracedMessage(true, buffer))
DC.irecv!(state, buffer::Reactant.TracedRArray, rank, tag, comm, side::ReactantRequests) = push!(side.requests, TracedMessage(false, buffer))

# More specific than the extension's method (a field has eight sides), which completes the untraced messages.
function DC.waitall_requests!(sides::NTuple{8, Union{Nothing, ReactantRequests}})
    messages = [message for side in sides if side !== nothing for message in side.requests if message isa TracedMessage]
    isempty(messages) &&
        return invoke(DC.waitall_requests!, Tuple{Tuple{Vararg{Union{Nothing, ReactantRequests}}}}, sides)
    sent, received = [m.buffer for m in messages if m.sent], [m.buffer for m in messages if !m.sent]
    length(sent) == length(received) == 1 || error("expected one message each way, got $(length(sent)) and $(length(received))")
    size(sent[1]) == size(received[1]) || error("messages of different sizes: $(size(sent[1])), $(size(received[1]))")
    Reactant.TracedUtils.set_mlir_data!(received[1], ring_shift(sent[1], 1).mlir_data)
    arrived[] += sum(abs2, received[1])
    foreach(side -> side === nothing || empty!(side.requests), sides)
    return nothing
end

# A rank that does not use what it receives in a message would have the compiler delete the rotation standing for it, and
# with it the send the other rank waits for. So everything that arrives in a step enters the corner halo of T under a
# condition that is never true, which the compiler cannot know: T because it is differentiated, so that the reverse
# messages stay too, and squared because the reverse of the square needs the values, so that the forward ones do.
const arrived = Ref{Any}(0.0)

function OMIPAdjoint.keep_messages!(model::Oceananigans.HydrostaticFreeSurfaceModel)
    arrived[] isa Reactant.TracedRNumber || return nothing
    T = parent(model.tracers.T)
    T[1:1, 1:1, 1:1] = T[1:1, 1:1, 1:1] .+ ifelse(model.clock.iteration < 0, arrived[], 0.0)
    arrived[] = 0.0
    return nothing
end

# The free surface widens the halos between ranks. Taken from the global host grid instead of Oceananigans' way, which
# rebuilds an analytic tripolar grid and fills the new halos by messages. Replaces Oceananigans' method.
Oceananigans.Grids.with_halo(halo, grid::DC.DistributedImmersedBoundaryGrid) =
    OMIPAdjoint.grid_on(Oceananigans.Architectures.architecture(grid),
                        Oceananigans.Grids.with_halo(halo, OMIPAdjoint.global_cpu_grid[]))
