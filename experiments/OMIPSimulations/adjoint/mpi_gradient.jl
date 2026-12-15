# %%
# The eORCA1 ocean on one process or split south/north over two MPI ranks, under prescribed ECCO4 fluxes or under JRA55
# bulk fluxes with or without thermodynamic sea ice: builds the model and, as the config's "stages" say, steps it and
# takes its checkpointed gradient. Saves per-rank results for compare_mpi_gradient.jl.
# From experiments/OMIPSimulations:
#   mpiexec -n <1 or 2> julia --project=adjoint -O0 adjoint/mpi_gradient.jl adjoint/configs/<config>.json        (CPU)
#   CONFIG=adjoint/configs/<config>.json SCRIPT=adjoint/mpi_gradient.jl sbatch -N 2 adjoint/calibrate_mpi.slurm   (two GPUs)
#   CONFIG=adjoint/configs/<config>.json SCRIPT=adjoint/mpi_gradient.jl sbatch adjoint/omip_adjoint.slurm         (one GPU)
# -O0: at higher levels Julia spends tens of minutes compiling the functions Reactant generates to unpack kernel arguments.
# At -O0 the compiled gradient of the coupled model on two ranks overflows an 8 MB stack: `ulimit -s 65520` first on a Mac.
# Config keys: name, backend, Nz, dt, substeps, steps, checkpoints, frozen, roll_barotropic_substeps, stages ("step",
# "gradient"), objective ("overturning", "energy_at_cut" or "sea_ice_volume"); optional gpu_memory_fraction, split_stages.
# With forcing "jra55" (default "ecco4"): n_atmosphere_slices, and optional sea_ice with initial_date, viscous_velocity,
# no_slip_sides, dz_top.
using CUDA
include(joinpath(@__DIR__, "mpi_messages.jl"))
using OMIPAdjoint, JSON, JLD2, Printf
using Dates: now, format, DateTime

const P = JSON.parsefile(ARGS[1])
MPI.Init()
const comm = MPI.COMM_WORLD
const rank, n_ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
n_ranks in (1, 2) || error("one or two ranks, got $n_ranks")
haskey(P, "gpu_memory_fraction") && (Reactant.XLA.XLA_REACTANT_GPU_MEM_FRACTION[] = P["gpu_memory_fraction"])
P["backend"] == "gpu" && n_ranks > 1 ? Reactant.initialize_nccl_comm!(comm) : Reactant.set_default_backend(P["backend"])
say(msg...) = (println("rank $rank [", format(now(), "HH:MM:SS"), "] ", msg...); flush(stdout))
const results_directory = joinpath(@__DIR__, "results")

roll_barotropic_substeps!(P["roll_barotropic_substeps"])
freeze_mixing!(P["frozen"])
freeze_buoyancy_gradients!(P["frozen"])

# %%
arch = n_ranks == 1 ? ReactantState() : Distributed(ReactantState(); partition = Partition(1, n_ranks), communicator = comm)
start = time()
common = (; mesh = :orca, Nz = P["Nz"], Δt = Float64(P["dt"]), substeps = P["substeps"], advection = :upwind3,
            materialize_buoyancy_gradients = P["frozen"])
setup = if get(P, "forcing", "ecco4") == "jra55"
    omip_adjoint_setup(arch; common..., n_atmosphere_slices = P["n_atmosphere_slices"], sea_ice = get(P, "sea_ice", false),
                       initial_date = haskey(P, "initial_date") ? DateTime(P["initial_date"]) : nothing,
                       viscous_velocity = get(P, "viscous_velocity", nothing), no_slip_sides = get(P, "no_slip_sides", false),
                       Δz_top = get(P, "dz_top", nothing))
else
    ecco_adjoint_setup(arch; common..., n_months = 2)
end
model, Δt = setup.model, setup.Δt
ocean = model.ocean.model
say(@sprintf("model built in %.0f s: %s", time() - start, summary(ocean.grid)))
ocean.clock.time isa Reactant.ConcreteRNumber || error("the clock is not on the device")
say("free surface: ", summary(ocean.free_surface), ", halos ", size(parent(ocean.free_surface.displacement)))

# %%
# The ranks hold different halves and so compile different programs, whose messages must pair up in order: otherwise
# the run hangs or, worse, exchanges the wrong buffers.
function check_messages(label)
    mine = (copy(swapped_shifts), copy(swapped_lengths))
    empty!(swapped_shifts); empty!(swapped_lengths)
    say(label, ": messages per compile ", length.(mine[1]), ", elements sent ", sum.(mine[2]))
    all_ranks = MPI.gather(mine, comm; root = 0)
    same = rank == 0 ? all(==(all_ranks[1]), all_ranks) : true
    if !MPI.bcast(same, comm; root = 0)
        if rank == 0
            for c in 1:minimum(r -> length(r[1]), all_ranks)
                lists = [collect(zip(r[1][c], r[2][c])) for r in all_ranks]
                d = findfirst(i -> !allequal(get(l, i, nothing) for l in lists), 1:maximum(length, lists))
                d === nothing || say("compile $c differs from message $d on (shift, length): ", [l[d:min(end, d + 5)] for l in lists])
            end
        end
        open(io -> JSON.print(io, mine), joinpath(results_directory, "messages_$(P["name"])_$(label)_$rank.json"), "w")
        MPI.Barrier(comm)
        error("$label: the ranks' messages do not match")
    end
    return nothing
end

# The overturning objective on this rank's rows: all of the section, or none of it.
function local_objective(obj::OverturningStrength)
    j₀, Ny = rank * size(ocean.grid, 2), size(ocean.grid, 2)
    inside = [j₀ < j <= j₀ + Ny for j in obj.rows]
    all(inside) || !any(inside) || error("the section crosses the cut between the ranks")
    rows, w = all(inside) ? (obj.rows .- j₀, 1) : (1:length(obj.rows), 0)
    return OverturningStrength(rows, w .* obj.v_weight, w .* obj.u_weight, obj.section_area, obj.cumulative,
                               obj.level_selector, obj.mode, obj.latitude, obj.reference_depth)
end

# The ice volume on this rank's rows.
local_objective(obj::SeaIceVolume) =
    SeaIceVolume(obj.weight[:, rank * size(ocean.grid, 2) .+ (1:size(ocean.grid, 2)), :], obj.boxes)

# The kinetic energy (m² s⁻², unweighted) of the `rows` of this rank nearest the cut: unlike the overturning, whose section
# lies 47 rows north of it, its gradient crosses the cut within a step.
struct EnergyAtCut
    rows :: UnitRange{Int}
end

function (o::EnergyAtCut)(model)
    u, v = OMIPAdjoint.ocean_model(model).velocities
    Nx, Ny, Nz = size(u.grid)
    Hx, Hy, Hz = u.grid.Hx, u.grid.Hy, u.grid.Hz
    i, j, k = Hx+1:Hx+Nx, o.rows .+ Hy, Hz+1:Hz+Nz
    return sum(abs2, parent(u)[i, j, k]) + sum(abs2, parent(v)[i, j, k])
end

# On one process the cut is where it would be on two ranks.
function energy_at_cut(width = 8)
    Ny = size(ocean.grid, 2)
    cut = n_ranks == 1 ? Ny ÷ 2 : Ny
    return EnergyAtCut(n_ranks == 1 ? (cut-width+1:cut+width) : rank == 0 ? (Ny-width+1:Ny) : (1:width))
end

host_value(o::EnergyAtCut, model) =
    sum(sum(abs2, Array(interior(q))[:, o.rows, :]) for q in (ocean.velocities.u, ocean.velocities.v))
host_value(o, model) = objective_host(o, model)

total(x) = MPI.Allreduce(x, +, comm)
objective = get(P, "objective", "overturning") == "energy_at_cut"  ? energy_at_cut() :
            get(P, "objective", "overturning") == "sea_ice_volume" ? local_objective(SeaIceVolume(setup.cpu_grid)) :
                                                                     local_objective(OverturningStrength(setup.cpu_grid))
state = snapshot_state(model)
results = Dict{String, Any}("config" => P, "rank" => rank, "n_ranks" => n_ranks)
save() = jldopen(f -> foreach(((k, v),) -> f[k] = v, pairs(results)),
                 joinpath(results_directory, "mpi_gradient_$(P["name"])_$(n_ranks)ranks_$(rank).jld2"), "w")
host(f) = Array(interior(f))
ice_fields() = get(P, "sea_ice", false) ? ("ice_thickness" => host(model.sea_ice.model.ice_thickness),
                                           "ice_concentration" => host(model.sea_ice.model.ice_concentration)) : ()
fields() = Dict("u" => host(ocean.velocities.u), "v" => host(ocean.velocities.v), "T" => host(ocean.tracers.T),
                "S" => host(ocean.tracers.S), "eta" => host(ocean.free_surface.displacement), ice_fields()...)
mkpath(results_directory)
results["initial"] = fields()
save()
empty!(swapped_shifts); empty!(swapped_lengths)
MPI.Barrier(comm)

if "step" in P["stages"]
    options = adjoint_compile_options()
    global start = time()
    refresh, step = OMIPAdjoint.with_while_unroll_threshold(0) do
        (Reactant.@compile(compile_options = options, OMIPAdjoint.refresh_diagnostics!(model)),
         Reactant.@compile(compile_options = options, OMIPAdjoint.window_step!(model, Δt)))
    end
    say(@sprintf("refresh and step compiled in %.0f s", time() - start))
    check_messages("step")
    refresh(model)
    for n in 1:P["steps"]
        local start = time()
        step(model, Δt)
        results["step_$n"] = fields()
        J = total(host_value(objective, model))
        say(@sprintf("step %d in %.1f s: J %.15g, max|u| %.6g, max|η| %.6g", n, time() - start, J,
                     maximum(abs, results["step_$n"]["u"]), maximum(abs, results["step_$n"]["eta"])))
    end
    save()
end

# %%
# Gradients with respect to the surface fluxes. At the cut a rank's first faces read stresses in its halo, copies of the
# other rank's rows: the gradient that lands there belongs to the other rank.
function forcing_gradients(dmodel::PrescribedFluxOcean)
    north, south = rank + 1 < n_ranks ? rank + 1 : MPI.PROC_NULL, rank > 0 ? rank - 1 : MPI.PROC_NULL
    grid = ocean.grid
    Nx, Ny, Hx, Hy = size(grid, 1), size(grid, 2), grid.Hx, grid.Hy
    return Dict(map(collect(pairs(OMIPAdjoint.forcing_fields(dmodel)))) do (name, shadow)
        a = Array(parent(shadow))
        for (rows, to, from, target) in ((1:Hy, south, north, Ny+1:Ny+Hy), (Ny+Hy+1:Ny+2Hy, north, south, Hy+1:2Hy))
            sent = a[:, rows, :, :]
            received = zero(sent)
            MPI.Sendrecv!(sent, received, comm; dest = to, source = from)
            a[:, target, :, :] .+= received
        end
        String(name) => a[Hx+1:Hx+Nx, Hy+1:Hy+Ny, 1, :]
    end)
end

# Gradients with respect to the atmosphere, which every rank holds whole: each rank's is its part of the sum.
forcing_gradients(dmodel) =
    Dict(String(name) => total(OMIPAdjoint.interior_slices(shadow)) for (name, shadow) in pairs(OMIPAdjoint.forcing_fields(dmodel)))

if "gradient" in P["stages"]
    start = time()
    evaluate! = build_checkpointed_gradient(model, state, objective; n_steps = P["steps"], Δt, checkpoints = P["checkpoints"],
                                            split_stages = get(P, "split_stages", false))
    say(@sprintf("gradient compiled in %.0f s", time() - start))
    check_messages("gradient")
    for evaluation in 1:2
        global start = time()
        J, _, dmodel = evaluate!()
        seconds = time() - start
        J = total(J)
        evaluation == 1 || J == results["gradient_J"]["J"][1] || say("the evaluations' J differ")
        results["gradient_J"] = Dict("J" => [J])
        results["gradient"] = forcing_gradients(dmodel)
        results["state_gradient"] = Dict(String(k) => v for (k, v) in pairs(initial_state_adjoint(dmodel)))
        largest = join((@sprintf("%s %.6g", k, maximum(abs, v)) for (k, v) in sort(collect(results["gradient"]); by = first)), ", ")
        say(@sprintf("gradient %d in %.1f s: J %.15g, max|gradient| ", evaluation, seconds, J), largest)
        stats = OMIPAdjoint.device_pool_stats()
        stats === nothing || say(@sprintf("device memory: peak %.1f GiB of a pool of %.1f", stats.peak_bytes_in_use / 2^30, stats.bytes_limit / 2^30))
    end
    save()
end
MPI.Finalize()
