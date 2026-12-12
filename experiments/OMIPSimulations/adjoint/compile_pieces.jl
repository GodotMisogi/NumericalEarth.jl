# %%
# ==============================================================================
# Where each piece of the checkpointed gradient spends its compile time. Runs test_omip_adjoint.jl on
# the given config and, after every compiled piece, prints
#   the wall time of each MLIR pass pipeline and of what is outside them (Julia tracing),
#   the wall time of XLA's code generation,
#   an op histogram of the module handed to XLA.
# MLIR's per-pass timing report of every pipeline goes to stderr.
#
#   julia --project=adjoint adjoint/compile_pieces.jl adjoint/configs/compile_pieces_jra55_orca_nz70.json
#
# Uses Reactant 0.2.313 internals (`MLIR.IR.run!`, `MLIR.IR.try_compile_dump_mlir`).
# ==============================================================================

using OMIPAdjoint
using Printf
include("mlir_diagnostics.jl")
time_passes[] = true

const xla_seconds = Ref(0.0)
const xla_ops = Ref(Dict{String, Int}())   # op histogram of the last module handed to XLA
const xla_megabytes = Ref(0.0)
const census_seconds = Ref(0.0)

function census_before_xla(mod)
    path = tempname()
    open(io -> show(io, mod), path, "w")
    xla_ops[], _ = module_census(path)
    xla_megabytes[] = filesize(path) / 2^20
    rm(path)
    return nothing
end

# A timed copy of Reactant's wrapper around the XLA compile call, without its module dumps.
@eval Reactant.MLIR.IR function try_compile_dump_mlir(f, mod::Module, pm=nothing)
    $census_seconds[] += @elapsed $census_before_xla(mod)
    t0 = time()
    try
        return f()
    finally
        $xla_seconds[] += time() - t0
    end
end

function print_piece(name, seconds)
    println("compiled ", name, " in ", round(seconds; digits = 1), " s; XLA ", round(xla_seconds[]; digits = 1), " s")
    print_pipeline_times(stdout, seconds - xla_seconds[] - census_seconds[])
    ops = xla_ops[]
    top = first(sort(collect(ops); by = last, rev = true), 12)
    println("  module to XLA: ", n_ops(ops), " ops, ", round(xla_megabytes[]; digits = 1), " MB, while ",
            get(ops, "stablehlo.while", 0), ", kernel_call ", get(ops, "enzymexla.kernel_call", 0),
            "; top: ", join(("$k $v" for (k, v) in top), ", "))
    println(stderr, "==== end of ", name)
    flush(stdout); flush(stderr)
    return nothing
end

@eval OMIPAdjoint function timed_compile(thunk, name)
    empty!($pass_seconds); $xla_seconds[] = 0.0; $census_seconds[] = 0.0
    seconds = @elapsed compiled = thunk()
    $print_piece(name, seconds)
    return compiled
end

include("test_omip_adjoint.jl")
