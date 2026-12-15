# %%
# The two ranks' results of mpi_gradient.jl against the one-process run's, from experiments/OMIPSimulations:
#   julia --project=adjoint adjoint/compare_mpi_gradient.jl <config name>
using JLD2, Printf
name = ARGS[1]
result(n_ranks, rank) = load(joinpath(@__DIR__, "results", "mpi_gradient_$(name)_$(n_ranks)ranks_$(rank).jld2"))
one = result(1, 0)
two = [result(2, r) for r in 0:1]
for key in sort([k for k in keys(one) if one[k] isa Dict && k != "config" && all(haskey(t, k) for t in two)])
    for f in sort(collect(keys(one[key])))
        a = one[key][f]
        # the northern rank's y-face fields have the fold row too, as the whole grid's do
        if key == "gradient_J"
            @printf("%-9s %-4s %.16g on one process, %.16g on two: relative difference %.2e\n", key, f, a[1], two[1][key][f][1], abs(two[1][key][f][1] / a[1] - 1))
            continue
        end
        part = two[1][key][f]
        whole = size(part) == size(a)   # a gradient on the atmosphere's grid, summed over the ranks already
        joined = whole ? part : cat(part, two[2][key][f]; dims = 2)
        size(joined) == size(a) || (println(key, " ", f, ": sizes ", size(joined), " and ", size(a)); continue)
        d = abs.(joined .- a)
        m, at = findmax(d)
        Ny = size(part, 2)
        @printf("%-14s %-17s max difference %.2e at %s, %.2e in the 3 rows either side of the cut; max %.2e\n", key, f, m,
                Tuple(at), whole ? NaN : maximum(d[:, Ny-2:Ny+3, axes(d)[3:end]...]), maximum(abs, a))
    end
end
