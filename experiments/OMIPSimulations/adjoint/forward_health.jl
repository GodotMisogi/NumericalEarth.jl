# %%
# ==============================================================================
# Forward health check of an OMIP adjoint window: step the compiled model forward (the same Reactant
# `time_step!` the checkpointed gradient runs) and record, every `snapshot_days`, the quantities that can make
# the linearized model unstable while the forward model stays bounded.
#
#   SCRIPT=adjoint/forward_health.jl CONFIG=adjoint/configs/<config>.json sbatch adjoint/omip_adjoint.slurm
#
# Config keys: those of test_omip_adjoint.jl that set up the model (forcing, n_months or n_atmosphere_slices,
# Nx, Ny, Nz, dt, substeps, eddy_diffusivity, horizontal_diffusivity, advection, backend,
# roll_barotropic_substeps, and for ECCO4 forcing mesh, shortwave_penetration, salinity_piston_velocity,
# temperature_floor), plus
#   architecture   optional "reactant" (default) or "cpu" (the plain CPU model, to check the diagnostics locally)
#   steps          number of steps
#   snapshot_days  interval between diagnostics
#   field_depths   optional (m): every snapshot also keeps T, S, u and v on the levels nearest these depths
#   sea_ice, sea_ice_dynamics, sea_ice_dynamics_keywords, atmosphere_ocean_flux_iterations,
#                  atmosphere_ocean_flux_relaxation  optional (jra55), as in test_omip_adjoint.jl: every snapshot also
#                  keeps the ice thickness and concentration
#   output         the diagnostics file (relative to adjoint/)
#   initial_state  optional restart file (relative to adjoint/) whose prognostic fields the run starts from
#   remapped_state optional file of remap_checkpoint.jl, as in test_omip_adjoint.jl
#   forcing_period optional (ecco4): the forcing repeats with this period in months (needs n_months > forcing_period).
#                  After each period the clock returns to the start and the prognostic fields are saved as a restart
#                  to `restart_output`, a path (relative to adjoint/) with a %d for the number of periods run
#   multi_year, forcing_dir, bulk_fluxes, climatology_months, initial_date, dz_top  optional (jra55), as in
#                  test_omip_adjoint.jl
#   start_date     optional ISO date of the run's and the forcing's start (default 1993-01-01)
#   segments       optional (jra55, multi_year): ISO dates that split the run into segments, the last one its end. At
#                  each segment's end the clock returns to the start, the next segment's forcing is loaded and the
#                  prognostic fields are saved as a restart to `restart_output`, a path with two %d for the cycle and
#                  the segment just run. `cycles` (default 1) repeats the segments; they replace `steps` and `start_date`.
#   objective      optional "heat_content": also records the heat content in ZJ above `heat_content_depth` (m, default 700)
#                  in the named `region` (default "global_ocean")
#
# Per snapshot: the objective; the largest vertical and horizontal advective CFL numbers (|w| Δt / Δz,
# |u| Δt / Δx, |v| Δt / Δy) and their cells; grid-scale noise of surface T, S, u, v (the rms of the field minus the
# mean of its four neighbors, over cells whose neighbors are all wet) and its worst cell; the count of statically
# unstable interfaces and the most negative N² (TEOS-10 densities of both cells at the interface depth); the
# largest CATKE tracer diffusivity; and, for ECCO4 forcing, the rms SST difference from ECCO4's monthly mean. Each
# snapshot also stores 2-D maps (column maxima of the CFL numbers, surface noise, surface κ, unstable interfaces per
# column and the most negative N² per column) and the ocean's surface fields and overturning (`forward_state`, the
# objective's `overturning_profile`) for plotting.
# ==============================================================================

using OMIPAdjoint
using OMIPAdjoint: ocean_model, sea_ice_snapshot, refresh_diagnostics!, restore_state!, host_number, ecco_to_teos10!,
                   component_clocks, restore_clock!, overlay_state
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.Grids: inactive_node, znode, λnode, φnode
using Oceananigans.Operators: Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δzᶜᶜᶠ
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth.DataWrangling: Metadatum
using NumericalEarth.DataWrangling.JRA55: MultiYearJRA55
using NumericalEarth.DataWrangling.ECCO: ECCO4Monthly
using SeawaterPolynomials: ρ
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState
using Reactant
using JSON
using JLD2
using Printf
using Dates: DateTime, Second, format, now, year, month

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

config_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: forward_health.jl <config.json>")
P = JSON.parsefile(config_path)
Nx, Ny, Nz = get(P, "Nx", 180), get(P, "Ny", 60), P["Nz"]
Δt, substeps = Float64(P["dt"]), P["substeps"]
κ_eddy = get(P, "eddy_diffusivity", 800)
advection = Symbol(get(P, "advection", "weno"))
κ_horizontal = get(P, "horizontal_diffusivity", nothing)   # Laplacian tracer diffusivity (m² s⁻¹)
# Biharmonic tracer diffusion timescale, days → s
λ_tracer = haskey(P, "biharmonic_tracer_timescale") ? P["biharmonic_tracer_timescale"] * 86400.0 : nothing
κ_convective = get(P, "convective_adjustment", nothing)   # convective adjustment diffusivity (m² s⁻¹)
ν_laplacian = get(P, "laplacian_viscosity", nothing)   # Laplacian horizontal viscosity (m² s⁻¹)
viscous_velocity = get(P, "viscous_velocity", nothing)   # grid-scaled Laplacian viscosity, velocity × √Az / 2 (m s⁻¹)
no_slip_sides = get(P, "no_slip_sides", false)   # zero tangential velocity at side walls
forcing = get(P, "forcing", "jra55")
segments = DateTime.(get(P, "segments", String[]))
segment_steps = [Int(Second(b - a).value ÷ Δt) for (a, b) in zip(segments[1:end-1], segments[2:end])]
cycles = get(P, "cycles", 1)
n_steps = isempty(segments) ? P["steps"] : cycles * sum(segment_steps)
start_date = isempty(segments) ? DateTime(get(P, "start_date", "1993-01-01")) : first(segments)
# (cycle, segment) ending at each step that ends one
segment_ends = Dict((c - 1) * sum(segment_steps) + sum(segment_steps[1:s]) => (c, s)
                    for c in 1:cycles for s in eachindex(segment_steps))

stamp(msg...) = (println("[", format(now(), "HH:MM:SS"), "] ", msg...); flush(stdout))

# %%
##### Model on ReactantState and the compiled step

keywords(d) = (; (Symbol(key) => value for (key, value) in d)...)
# `architecture = "cpu"` steps the plain CPU model instead (for checking the diagnostics locally).
dataset_kwargs = get(P, "multi_year", false) ? (; dataset = MultiYearJRA55(), forcing_dir = P["forcing_dir"]) : (;)
on_reactant = get(P, "architecture", "reactant") == "reactant"
arch = on_reactant ? ReactantState() : CPU()
if on_reactant
    Reactant.set_default_backend(P["backend"])
    roll_barotropic_substeps!(get(P, "roll_barotropic_substeps", true))
end
t0 = time()
setup = forcing == "ecco4" ?
    ecco_adjoint_setup(arch; Nx, Ny, Nz, Δt, substeps, n_months = P["n_months"],
                       κ_skew = κ_eddy, κ_symmetric = κ_eddy, advection, start_date,
                       mesh = Symbol(get(P, "mesh", "tripolar")),
                       shortwave_penetration = get(P, "shortwave_penetration", false),
                       salinity_piston_velocity = get(P, "salinity_piston_velocity", nothing),
                       forcing_period = get(P, "forcing_period", nothing),
                       temperature_floor = get(P, "temperature_floor", nothing),
                       horizontal_diffusivity = κ_horizontal, biharmonic_tracer_timescale = λ_tracer,
                       convective_adjustment = κ_convective, laplacian_viscosity = ν_laplacian, viscous_velocity, no_slip_sides) :
    omip_adjoint_setup(arch; Nx, Ny, Nz, Δt, substeps, n_atmosphere_slices = P["n_atmosphere_slices"],
                       mesh = Symbol(get(P, "mesh", "tripolar")),
                       bulk_fluxes = Symbol(get(P, "bulk_fluxes", "ncar")),
                       shortwave_penetration = get(P, "shortwave_penetration", false),
                       salinity_piston_velocity = get(P, "salinity_piston_velocity", nothing),
                       climatology_months = get(P, "climatology_months", 3), start_date, dataset_kwargs...,
                       sea_ice = get(P, "sea_ice", false), Δz_top = get(P, "dz_top", nothing),
                       sea_ice_dynamics = Symbol(get(P, "sea_ice_dynamics", "none")),
                       sea_ice_dynamics_keywords = keywords(get(P, "sea_ice_dynamics_keywords", Dict())),
                       interface_keywords = keywords(filter(startswith("atmosphere_ocean_flux_") ∘ first, P)),
                       initial_date = haskey(P, "initial_date") ? DateTime(P["initial_date"]) : nothing,
                       κ_skew = κ_eddy, κ_symmetric = κ_eddy, advection, horizontal_diffusivity = κ_horizontal,
                       biharmonic_tracer_timescale = λ_tracer,
                       convective_adjustment = κ_convective, laplacian_viscosity = ν_laplacian, viscous_velocity, no_slip_sides)
model, cpu_grid = setup.model, setup.cpu_grid
stamp(@sprintf("model built in %.1f min", (time() - t0) / 60))
heat_content = get(P, "objective", "amoc") == "heat_content" ?
    OceanHeatContent(cpu_grid, model.ocean; depth = get(P, "heat_content_depth", 700),
                     boxes = ocean_regions[Symbol(get(P, "region", "global_ocean"))]) : nothing
Nx, Ny, _ = size(cpu_grid)   # the mesh's own size when it is not Nx × Ny
obj = OverturningStrength(cpu_grid)
period_steps = haskey(P, "forcing_period") ? round(Int, Array(setup.times)[P["forcing_period"] + 1] / Δt) : typemax(Int)
if on_reactant
    options = adjoint_compile_options()
    t0 = time()
    refresh = @compile compile_options = options refresh_diagnostics!(model)
    step = @compile compile_options = options time_step!(model, Δt)
    stamp(@sprintf("compiled refresh and step in %.1f min", (time() - t0) / 60))
else
    refresh, step = refresh_diagnostics!, time_step!
end

# %%
##### Host-side geometry

wet = [!inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
Δzᶠ = [Δzᶜᶜᶠ(1, 1, k, cpu_grid) for k in 1:Nz+1]      # spacing around w-points
zᶠ = [znode(1, 1, k, cpu_grid, Center(), Center(), Face()) for k in 1:Nz+1]
Δx = [Δxᶠᶜᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny]
Δy = [Δyᶜᶠᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny]
λ = [λnode(i, j, Nz, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny]
φ = [φnode(i, j, Nz, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny]
zᶜ = [znode(1, 1, k, cpu_grid, Center(), Center(), Center()) for k in 1:Nz]
levels = unique(Int[argmin(abs.(zᶜ .+ depth)) for depth in get(P, "field_depths", [])])
eos = TEOS10EquationOfState()
rows = row_overturning_geometry(cpu_grid)

# Interior of a (device) field on the host.
function host_interior(f)
    a = Array(parent(f))
    Hx, Hy, Hz = f.grid.Hx, f.grid.Hy, f.grid.Hz
    nx, ny, nz = size(f)
    return a[Hx .+ (1:nx), Hy .+ (1:ny), Hz .+ (1:nz)]
end

where(i, j) = @sprintf("%.0fE %.0fN", mod(λ[i, j] + 180, 360) - 180, φ[i, j])

# Field minus the mean of its four horizontal neighbors (periodic in x), where all five cells are wet.
function grid_scale_residual(f, mask)
    r = fill(NaN, Nx, Ny)
    for j in 2:Ny-1, i in 1:Nx
        ip, im = mod1(i + 1, Nx), mod1(i - 1, Nx)
        (mask[i, j] && mask[ip, j] && mask[im, j] && mask[i, j+1] && mask[i, j-1]) || continue
        r[i, j] = f[i, j] - (f[ip, j] + f[im, j] + f[i, j+1] + f[i, j-1]) / 4
    end
    return r
end

rms(x) = (y = filter(isfinite, x); isempty(y) ? NaN : sqrt(sum(abs2, y) / length(y)))

function argmax_finite(a)
    best, idx = -Inf, CartesianIndex(1, 1)
    for I in CartesianIndices(a)
        v = a[I]
        isfinite(v) && v > best && ((best, idx) = (v, I))
    end
    return best, idx
end

# ECCO4 monthly mean SST (Conservative Temperature), cached per month.
ecco_sst_cache = Dict{DateTime, Matrix{Float64}}()
function ecco_sst(date)
    first_day = DateTime(year(date), month(date), 1)
    get!(ecco_sst_cache, first_day) do
        T = CenterField(cpu_grid); S = CenterField(cpu_grid)
        set!(T, Metadatum(:temperature; dataset = ECCO4Monthly(), date = first_day))
        set!(S, Metadatum(:salinity; dataset = ECCO4Monthly(), date = first_day))
        ecco_to_teos10!(T, S)
        Array(interior(T, :, :, Nz))
    end
end

# The SST comparison is a diagnostic: a month ECCO4's server cannot deliver gives NaN instead of ending the run.
const ecco_unavailable = Set{DateTime}()
function ecco_sst_or_nothing(date)
    first_day = DateTime(year(date), month(date), 1)
    first_day in ecco_unavailable && return nothing
    try
        return ecco_sst(date)
    catch err
        push!(ecco_unavailable, first_day)
        @warn "ECCO4 SST for $first_day unavailable; its SST error is NaN" exception = (err, catch_backtrace())
        return nothing
    end
end

# CATKE's tracer diffusivity among the model's closure fields (one entry per closure).
catke_κc(om) = only(c.κc for c in om.closure_fields if hasproperty(c, :κc))

# %%
##### One snapshot

function snapshot(n)
    om = ocean_model(model)
    u, v, w = host_interior(om.velocities.u), host_interior(om.velocities.v), host_interior(om.velocities.w)
    T, S = host_interior(om.tracers.T), host_interior(om.tracers.S)
    κ = host_interior(catke_κc(om))
    J = host_number(objective_host(obj, model))
    H = isnothing(heat_content) ? NaN : objective_host(heat_content, model)

    cfl_w = [maximum(abs(w[i, j, k]) * Δt / Δzᶠ[k] for k in 2:Nz; init = 0.0) for i in 1:Nx, j in 1:Ny]
    cfl_h = [max(abs(u[i, j, Nz]) * Δt / Δx[i, j], abs(v[i, j, Nz]) * Δt / Δy[i, j]) for i in 1:Nx, j in 1:Ny]

    # Interfaces k | k+1 (k+1 above): stable when the lower cell is denser at the interface depth.
    unstable, N²min, N²at = 0, Inf, (1, 1, 1)
    unstable_columns = zeros(Int16, Nx, Ny)     # statically unstable interfaces per column
    N²min_columns = fill(NaN32, Nx, Ny)         # most negative N² per column
    for k in 1:Nz-1, j in 1:Ny, i in 1:Nx
        (wet[i, j, k] && wet[i, j, k+1]) || continue
        z = zᶠ[k+1]
        Δρ = ρ(T[i, j, k], S[i, j, k], z, eos) - ρ(T[i, j, k+1], S[i, j, k+1], z, eos)
        N² = 9.81 * Δρ / 1026 / Δzᶠ[k+1]
        if N² < 0
            unstable += 1
            unstable_columns[i, j] += 1
        end
        N² < N²min && ((N²min, N²at) = (N², (i, j, k)))
        (isnan(N²min_columns[i, j]) || N² < N²min_columns[i, j]) && (N²min_columns[i, j] = N²)
    end

    surface = wet[:, :, Nz]
    noise = Dict(name => grid_scale_residual(f[:, :, Nz], surface)
                 for (name, f) in (("T", T), ("S", S), ("u", u), ("v", v)))
    sst_rms = NaN
    if forcing == "ecco4"
        date = start_date + Second(round(Int, (n % period_steps) * Δt))
        reference = ecco_sst_or_nothing(date)
        isnothing(reference) || (sst_rms = rms(ifelse.(surface, T[:, :, Nz] .- reference, NaN)))
    end

    cw, Iw = argmax_finite(cfl_w); ch, Ih = argmax_finite(cfl_h); κmax, Iκ = argmax_finite(κ[:, :, Nz])
    nT, InT = argmax_finite(abs.(noise["T"]))
    @printf("day %6.1f  J %+8.3f Sv | heat %.3f ZJ, T %.2f to %.2f, max |u| %.2f | CFL w %.3f at %s, h %.3f at %s | noise rms T %.2e S %.2e u %.2e v %.2e, max |T| %.2e at %s | unstable %d, min N² %.2e at %s k=%d | κc max %.2e at %s | SST rms %.2f\n",
            n * Δt / 86400, J, H, minimum(T[wet]), maximum(T[wet]), maximum(abs, u), cw, where(Iw[1], Iw[2]), ch, where(Ih[1], Ih[2]),
            rms(noise["T"]), rms(noise["S"]), rms(noise["u"]), rms(noise["v"]), nT, where(InT[1], InT[2]),
            unstable, N²min, where(N²at[1], N²at[2]), N²at[3], κmax, where(Iκ[1], Iκ[2]), sst_rms)
    flush(stdout)

    return (; day = n * Δt / 86400, J, heat_content = H, cfl_w_max = cw, cfl_h_max = ch,
              noise_rms = Dict(k => rms(v) for (k, v) in noise), unstable, N²min, κc_max = κmax, sst_rms,
              cfl_w = Float32.(cfl_w), cfl_h = Float32.(cfl_h), noise_T = Float32.(noise["T"]),
              noise_u = Float32.(noise["u"]), κc_surface = Float32.(κ[:, :, Nz]), unstable_columns, N²min_columns,
              fields = forward_state(model, rows), section_streamfunction = overturning_profile(obj, model),
              sea_ice = sea_ice_snapshot(model),
              level_fields = (temperature = Float32.(T[:, :, levels]), salinity = Float32.(S[:, :, levels]),
                              u = Float32.(u[:, :, levels]), v = Float32.(v[:, 1:Ny, levels])))
end

# %%
##### Run

state = snapshot_state(model)
haskey(P, "initial_state") && (state = (; state..., fields = load(joinpath(@__DIR__, P["initial_state"]), "fields")))
if haskey(P, "remapped_state")
    remapped = load(joinpath(@__DIR__, P["remapped_state"]))
    state = overlay_state(state, (; fields = remapped["fields"], sea_ice = remapped["sea_ice"]))
end
restore_state!(model, state)
refresh(model)
every = round(Int, P["snapshot_days"] * 86400 / Δt)
records = [snapshot(0)]
t0 = time()
for n in 1:n_steps
    step(model, Δt)
    # Device buffers of earlier steps are freed by finalizers, and the loop allocates too little on the host to
    # trigger a collection before the device pool fills.
    n % 100 == 0 && GC.gc()
    if n % period_steps == 0
        foreach(restore_clock!, component_clocks(model), state.clocks)
        restart_path = joinpath(@__DIR__, Printf.format(Printf.Format(P["restart_output"]), n ÷ period_steps))
        jldsave(restart_path; fields = snapshot_state(model).fields)
        stamp("saved ", restart_path)
    end
    if haskey(segment_ends, n)
        cycle, segment = segment_ends[n]
        foreach(restore_clock!, component_clocks(model), state.clocks)
        restart_path = joinpath(@__DIR__, Printf.format(Printf.Format(P["restart_output"]), cycle, segment))
        jldsave(restart_path; fields = snapshot_state(model).fields)
        stamp("saved ", restart_path)
        if n < n_steps
            next_start = segments[mod1(segment + 1, length(segment_steps))]
            load_jra55_forcing!(model; dataset = dataset_kwargs.dataset, dir = dataset_kwargs.forcing_dir,
                                start_date = next_start)
            stamp("loaded the forcing from ", next_start)
        end
    end
    n % every == 0 || continue
    push!(records, snapshot(n))
    isfinite(records[end].J) || (stamp("non-finite objective at step $n; stopping"); break)
end
stamp(@sprintf("%d steps in %.1f min", n_steps, (time() - t0) / 60))

output_path = joinpath(@__DIR__, P["output"])
mkpath(dirname(output_path))
jldsave(output_path; config = P, records, λ, φ, surface_wet = wet[:, :, Nz],
        row_latitude = rows.latitude, depth = rows.depth, geometry = surface_geometry(cpu_grid),
        field_depths = -zᶜ[levels], field_wet = wet[:, :, levels])
stamp("saved ", output_path)
