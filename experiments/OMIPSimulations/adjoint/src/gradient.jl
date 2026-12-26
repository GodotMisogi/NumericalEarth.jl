#####
##### Reactant + Enzyme gradient of a short window of the coupled model
#####
# The differentiated function recomputes the diagnostic state (interface fluxes included) from the
# prognostic state and the forcing, then runs a loop of `time_step!` followed by the objective: a
# `@trace` loop (one traced step, Enzyme's reverse pass is a loop too) or, with `unroll_steps`, a plain
# Julia loop unrolled at trace time, so both the forward and the reverse code are straight-line.
# Recomputing inside the window puts the first step's fluxes in the gradient graph. Before every
# evaluation the prognostic fields and clocks are written back to their snapshot on the host.

"""
$(TYPEDSIGNATURES)

Compile options for the gradient: kernel raising on, `reshape_propagate = :none` and
`transpose_propagate = :up` by default. At least one propagation option must be `:up`. Traced loops of at most
`unroll_threshold` iterations are unrolled; by default every loop stays rolled. Other keywords, such as
`excluded_passes`, go to `Reactant.CompileOptions`.
"""
function adjoint_compile_options(; reshape_propagate = :none, transpose_propagate = :up, unroll_threshold = 0, kw...)
    transpose_propagate == :up || reshape_propagate == :up ||
        throw(ArgumentError("one of transpose_propagate and reshape_propagate must be :up"))
    return Reactant.CompileOptions(; raise = true, raise_first = true, transpose_propagate, reshape_propagate,
                                   unroll_threshold, kw...)
end

host_number(x::Number) = x
host_number(x::Reactant.ConcreteRNumber) = Reactant.to_number(x)

clock_snapshot(clock) = (time = host_number(clock.time), iteration = host_number(clock.iteration),
                         last_Δt = host_number(clock.last_Δt), last_stage_Δt = host_number(clock.last_stage_Δt),
                         stage = clock.stage)

# Plain numbers only: a `ConcreteRNumber` in the snapshot would alias the buffer the compiled step mutates.
function restore_clock!(clock, from)
    clock.time = from.time
    clock.iteration = from.iteration
    clock.last_Δt = from.last_Δt
    clock.last_stage_Δt = from.last_stage_Δt
    clock.stage = from.stage
    return clock
end

component_clocks(model) = (model.clock, ocean_model(model).clock, model.atmosphere.clock, model.radiation.clock)

"""
$(TYPEDSIGNATURES)

Host-side snapshot of the state a gradient evaluation starts from: the ocean's prognostic fields
(velocities, tracers, closure fields, free surface, tendencies), the sea ice state when the ice is prognostic,
and every component clock.
"""
function snapshot_state(model)
    om = ocean_model(model)
    fields = (velocities = prognostic_state(om.velocities),
              tracers = prognostic_state(om.tracers),
              closure_fields = prognostic_state(om.closure_fields),
              timestepper = prognostic_state(om.timestepper),
              free_surface = prognostic_state(om.free_surface))
    return (; fields, sea_ice = sea_ice_state(model), clocks = map(clock_snapshot, component_clocks(model)))
end

# Writes the host snapshot straight into the device buffers; no compile needed.
function restore_state!(model, state)
    om = ocean_model(model)
    restore_prognostic_state!(om.velocities, state.fields.velocities)
    restore_prognostic_state!(om.tracers, state.fields.tracers)
    restore_prognostic_state!(om.closure_fields, state.fields.closure_fields)
    restore_prognostic_state!(om.timestepper, state.fields.timestepper)
    restore_prognostic_state!(om.free_surface, state.fields.free_surface)
    restore_sea_ice_state!(model, state.sea_ice)
    foreach(restore_clock!, component_clocks(model), state.clocks)
    return nothing
end

"""
    overlay_state(state, partial)

`state` with the arrays that `partial`, a nested `NamedTuple` of the same shape holding some of its entries,
names replaced by `partial`'s. A part of the state that is `nothing` (the sea ice of an ocean-only model) stays so.
"""
overlay_state(state::NamedTuple, partial::NamedTuple) =
    merge(state, NamedTuple(name => overlay_state(getproperty(state, name), value) for (name, value) in pairs(partial)))

overlay_state(::Nothing, partial::NamedTuple) = nothing

function overlay_state(state::AbstractArray, partial::AbstractArray)
    size(state) == size(partial) ||
        throw(DimensionMismatch("the state holds an array of size $(size(state)), its replacement is $(size(partial))"))
    return convert(typeof(state), partial)
end

# Interface fluxes first: the ocean tendencies read them. The ocean's own `update_state!` refreshes the
# diagnostics and the SplitRK3 stage-1 tendencies, which `prognostic_state` does not cover.
function refresh_diagnostics!(model)
    # A coupler reads surface T and S in the halos too. Filled inside the window, their gradients return to the cells
    # they copy; left as the caller filled them, those gradients would stay in the halos.
    ocean = ocean_model(model)
    fill_halo_regions!((ocean.tracers.T, ocean.tracers.S))
    update_state!(model)
    update_state!(ocean)
    keep_messages!(ocean)
    return nothing
end

# Keeps the traced MPI messages of a model divided over ranks in the compiled program; nothing to keep otherwise.
keep_messages!(model) = nothing

# A time step of the window, as the gradient compiles and reverses it.
function window_step!(model, Δt)
    time_step!(model, Δt)
    keep_messages!(ocean_model(model))
    return nothing
end

function window_objective(model, obj, n_steps, Δt)
    refresh_diagnostics!(model)
    @trace mincut = true checkpointing = true track_numbers = false for _ in 1:n_steps
        window_step!(model, Δt)
    end
    return obj(model)
end

# Same window with the steps unrolled while tracing (n_steps is a Julia integer here).
function unrolled_window_objective(model, obj, n_steps, Δt)
    refresh_diagnostics!(model)
    for _ in 1:n_steps
        window_step!(model, Δt)
    end
    return obj(model)
end

window_function(unroll_steps) = unroll_steps ? unrolled_window_objective : window_objective

function gradient_core!(window, model, dmodel, obj, n_steps, Δt)
    return autodiff(set_strong_zero(ReverseWithPrimal), window, Active,
                    Duplicated(model, dmodel), Const(obj), Const(n_steps), Const(Δt))
end

# The wind controls: the 10-m velocity slices of the in-memory atmosphere (the stress of a `PrescribedFluxOcean`).
wind_fields(model) = (u = model.atmosphere.velocities.u, v = model.atmosphere.velocities.v)

# The forcing controls by name.
forcing_fields(model) = wind_fields(model)

# Interior parent index ranges of a surface field time series.
function interior_ranges(fts)
    Nx, Ny, _ = size(fts.grid)
    Hx, Hy = fts.grid.Hx, fts.grid.Hy
    return (Hx + 1 : Hx + Nx, Hy + 1 : Hy + Ny)
end

# Interior entries of a surface field time series as a host array `(Nx, Ny, 1, Nt)`.
function interior_slices(f)
    ix, iy = interior_ranges(f)
    return Array(parent(f))[ix, iy, :, :]
end

"""
$(TYPEDSIGNATURES)

Gradient of the objective with respect to the 10-m winds, read from the atmosphere shadows of
`dmodel`: `(u, v)` host arrays of size `(Nx, Ny, 1, Nt)` over the forcing slices.
"""
wind_gradient(dmodel) = map(interior_slices, wind_fields(dmodel))

"""
$(TYPEDSIGNATURES)

Gradient of the objective with respect to the forcing controls of `dmodel`'s model, as host arrays of size
`(Nx, Ny, 1, Nt)`: `u` and `v` from [`wind_gradient`](@ref), plus the heat and freshwater flux for a
[`PrescribedFluxOcean`](@ref).
"""
forcing_gradient(dmodel) = map(interior_slices, forcing_fields(dmodel))

# Interior temperature and salinity of the ocean shadows: after a gradient evaluation, the gradient with respect to
# the window's initial state.
ocean_initial_state_adjoint(dmodel) = (T = Array(interior(ocean_model(dmodel).tracers.T)),
                                       S = Array(interior(ocean_model(dmodel).tracers.S)))

"""
$(TYPEDSIGNATURES)

The gradient of the objective with respect to the window's initial state, read from `dmodel` after a gradient
evaluation: ocean temperature and salinity, and the ice thickness and concentration when the model has sea ice.
"""
initial_state_adjoint(dmodel) = ocean_initial_state_adjoint(dmodel)

# The cells of `forcing_grid` inside `boxes` and the slices whose `times` (s) lie in `days`, `(Nx, Ny, 1, Nt)`.
function forcing_region(forcing_grid, times; boxes, days)
    Nx, Ny, Nz = size(forcing_grid)
    inside = [in_boxes(λnode(i, j, Nz, forcing_grid, Center(), Center(), Center()),
                       φnode(i, j, Nz, forcing_grid, Center(), Center(), Center()), boxes) for i in 1:Nx, j in 1:Ny]
    window = [days[1] * 86400 <= t < days[2] * 86400 for t in times]
    return reshape(inside, Nx, Ny, 1, 1) .* reshape(window, 1, 1, 1, :)
end

"""
$(TYPEDSIGNATURES)

A wind-speed perturbation as forcing controls `(u, v)` of size `(Nx, Ny, 1, Nt)`: the unit vector along the 10-m wind
of `model`'s atmosphere at the cells of `forcing_grid` inside `boxes` (as for [`SeaIceVolume`](@ref)) and the slices
whose `times` (s from the window's start) lie in `days`, zero elsewhere. Moving the controls by `h` along it raises the
wind speed by `h` there and keeps the direction.
"""
function wind_speed_direction(model, forcing_grid, times; boxes, days)
    u, v = map(interior_slices, wind_fields(model))
    mask = forcing_region(forcing_grid, times; boxes, days)
    speed = max.(hypot.(u, v), eps())
    return (u = mask .* u ./ speed, v = mask .* v ./ speed)
end

"""
$(TYPEDSIGNATURES)

A uniform air-temperature perturbation as the forcing control `air_temperature`, over the same `boxes` and `days` as
[`wind_speed_direction`](@ref): moving the control by `h` along it warms the air by `h` there.
"""
air_temperature_direction(forcing_grid, times; boxes, days) =
    (; air_temperature = Float64.(forcing_region(forcing_grid, times; boxes, days)))

# The GM/Redi closure of the ocean model, or nothing.
function eddy_closure(model)
    closures = ocean_model(model).closure
    i = findfirst(c -> c isa IsopycnalSkewSymmetricDiffusivity, closures)
    return isnothing(i) ? nothing : closures[i]
end

"""
$(TYPEDSIGNATURES)

Gradient of the objective with respect to uniform GM/Redi diffusivities, read from the shadows of `dmodel`'s
diffusivity fields (an ocean built with `eddy_diffusivity_fields = true`): `(; κ_skew, κ_symmetric)`, each the
sum of its shadow over every cell, halos included, which is the derivative with respect to one value held in all
of them. Empty when the diffusivities are numbers.
"""
function eddy_diffusivity_gradient(dmodel)
    closure = eddy_closure(dmodel)
    (isnothing(closure) || !(closure.κ_skew isa Field)) && return (;)
    return (κ_skew = sum(Array(parent(closure.κ_skew))), κ_symmetric = sum(Array(parent(closure.κ_symmetric))))
end

"""
$(TYPEDSIGNATURES)

The uniform value of the GM/Redi diffusivity field `name` (`:κ_skew` or `:κ_symmetric`) of `model`.
"""
eddy_diffusivity(model, name) = first(Array(parent(getproperty(eddy_closure(model), name))))

"""
$(TYPEDSIGNATURES)

Set the GM/Redi diffusivity field `name` (`:κ_skew` or `:κ_symmetric`) of `model` to `value` in every cell,
halos included.
"""
set_eddy_diffusivity!(model, name, value) = (fill_everywhere!(getproperty(eddy_closure(model), name), value); nothing)

"""
$(TYPEDSIGNATURES)

Compile the `n_steps`-step window objective (no derivatives) and return `primal!()`, which restores
the snapshot `state` and returns the objective as a host number. `unroll_steps` unrolls the steps at
trace time instead of tracing one loop.
"""
function build_primal(model, state, obj; n_steps, Δt, compile_options = adjoint_compile_options(),
                      unroll_steps = false)
    window = window_function(unroll_steps)
    compiled = @compile compile_options = compile_options window(model, obj, n_steps, Δt)
    return () -> (restore_state!(model, state); host_number(compiled(model, obj, n_steps, Δt)))
end

"""
$(TYPEDSIGNATURES)

Compile the reverse-mode gradient of the `n_steps`-step window objective and return `evaluate!()`,
which restores the snapshot `state`, evaluates, and returns `(J, gradient, dmodel)`: the objective,
the wind gradient from [`wind_gradient`](@ref) and the full shadow model (for [`shadow_census`](@ref)).
`unroll_steps` unrolls the steps at trace time instead of tracing one loop.
"""
function build_gradient(model, state, obj; n_steps, Δt, compile_options = adjoint_compile_options(),
                        unroll_steps = false)
    window = window_function(unroll_steps)
    compiled = @compile(compile_options = compile_options,
                        gradient_core!(window, model, make_zero(model), obj, n_steps, Δt))
    function evaluate!()
        restore_state!(model, state)
        dmodel = make_zero(model)      # fresh zero shadows each call; `make_zero!` does not trace
        result = compiled(window, model, dmodel, obj, n_steps, Δt)
        return host_number(result[2]), wind_gradient(dmodel), dmodel
    end
    return evaluate!
end

#####
##### Shadow census: where a non-finite gradient comes from
#####

function field_census(name, f, wet)
    a = Array(parent(f))
    nan = isnan.(a)
    n_nan = count(nan)
    levels = Int[]
    columns = Tuple{Int, Int}[]
    nan_wet = nan_dry = 0
    if n_nan > 0 && size(a, 3) > 1
        Hx, Hy, Hz = f.grid.Hx, f.grid.Hy, f.grid.Hz
        levels = [k - Hz for k in axes(a, 3) if any(view(nan, :, :, k))]   # interior k; ≤ 0 or > Nz is halo
        columns = [(i - Hx, j - Hy) for i in axes(a, 1), j in axes(a, 2) if any(view(nan, i, j, :))]
    elseif n_nan > 0 && wet !== nothing && size(wet) == size(a)[1:2]
        nan_wet = count(view(nan, :, :, 1) .& wet)
        nan_dry = n_nan - nan_wet
    end
    return (; name, size = size(a), n_nan, n_inf = count(isinf, a),
              n_nonzero = count(x -> isfinite(x) && x != 0, a), levels, columns, nan_wet, nan_dry)
end

# Wet surface cells of the ocean grid on its parent (halo-inclusive) index range.
function surface_wet_mask(cpu_grid)
    Nx, Ny, Nz = size(cpu_grid)
    Hx, Hy = cpu_grid.Hx, cpu_grid.Hy
    wet = falses(Nx + 2Hx, Ny + 2Hy)
    for j in 1:Ny, i in 1:Nx
        wet[i + Hx, j + Hy] = !inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center())
    end
    return wet
end

"""
$(TYPEDSIGNATURES)

Surface geometry of `cpu_grid` for maps of surface fields: cell-corner longitudes and latitudes, `(Nx + 1, Ny + 1)`
in degrees, and the cell areas (m²) and land mask, `(Nx, Ny)`.
"""
function surface_geometry(cpu_grid)
    Nx, Ny, Nz = size(cpu_grid)
    λ = [λnode(i, j, Nz, cpu_grid, Face(), Face(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
    φ = [φnode(i, j, Nz, cpu_grid, Face(), Face(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
    area = [Azᶜᶜᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny]
    land = [inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny]
    return (; λ, φ, area, land)
end

forcing_shadows(dmodel) = (("atmosphere.u", dmodel.atmosphere.velocities.u), ("atmosphere.v", dmodel.atmosphere.velocities.v),
                           ("atmosphere.T", dmodel.atmosphere.temperature), ("atmosphere.q", dmodel.atmosphere.specific_humidity),
                           ("atmosphere.p", dmodel.atmosphere.pressure),
                           ("radiation.sw", dmodel.radiation.downwelling_shortwave),
                           ("radiation.lw", dmodel.radiation.downwelling_longwave))

sea_ice_shadows(dmodel) = ()

"""
$(TYPEDSIGNATURES)

Per-field census of the Enzyme shadows in `dmodel`: ocean velocities, tracers and free-surface
displacement, the GM/Redi diffusivity fields when present, the sea ice state when present, and the forcing slices (atmosphere and radiation, or
prescribed fluxes). Each entry holds
the counts of NaN, Inf and non-zero finite entries, the vertical levels and `(i, j)` columns holding NaN
(3-D fields, interior indices; out-of-range ones are halo) and, for ocean surface fields with `cpu_grid`
given, the wet/dry split of the NaN cells.
"""
function shadow_census(dmodel; cpu_grid = nothing)
    wet = cpu_grid === nothing ? nothing : surface_wet_mask(cpu_grid)
    om = ocean_model(dmodel)
    out = NamedTuple[]
    for (group, nt) in ((:velocities, om.velocities), (:tracers, om.tracers))
        for (name, f) in pairs(nt)
            push!(out, field_census("$group.$name", f, wet))
        end
    end
    push!(out, field_census("free_surface.η", om.free_surface.displacement, wet))
    closure = eddy_closure(dmodel)
    if !isnothing(closure) && closure.κ_skew isa Field
        push!(out, field_census("closure.κ_skew", closure.κ_skew, wet))
        push!(out, field_census("closure.κ_symmetric", closure.κ_symmetric, wet))
    end
    for (name, f) in sea_ice_shadows(dmodel)
        push!(out, field_census(name, f, wet))
    end
    for (name, f) in forcing_shadows(dmodel)
        push!(out, field_census(name, f, nothing))
    end
    return out
end

function print_shadow_census(io::IO, census)
    for c in census
        (c.n_nan > 0 || c.n_inf > 0) || continue
        where = !isempty(c.levels) ? "levels $(first(c.levels)):$(last(c.levels)) ($(length(c.levels)) of them)" :
                (c.nan_wet + c.nan_dry > 0 ? "wet $(c.nan_wet), dry $(c.nan_dry)" : "")
        println(io, "  ", rpad(c.name, 20), " NaN ", lpad(c.n_nan, 8), "  Inf ", lpad(c.n_inf, 8),
                "  nonzero ", lpad(c.n_nonzero, 9), "  of ", prod(c.size), "  ", where)
        isempty(c.columns) || println(io, "    columns (i, j): ", join(first(c.columns, 20), " "),
                                      length(c.columns) > 20 ? " … ($(length(c.columns)) in all)" : "")
    end
    bad = count(c -> c.n_nan > 0 || c.n_inf > 0, census)
    finite = [c.name for c in census if c.n_nan == 0 && c.n_inf == 0 && c.n_nonzero > 0]
    println(io, "  shadow census: $bad of $(length(census)) fields hold NaN/Inf; finite non-zero fields: ",
            join(finite, ", "))
end
print_shadow_census(census) = print_shadow_census(stdout, census)

#####
##### Finite-difference verification of the compiled gradient
#####

# The control vector: interior entries of every slice of each forcing series in `fields`, in order.
control_vector(fields) = mapreduce(f -> vec(interior_slices(f)), vcat, fields)

function set_control!(fields, x)
    offset = 0
    for f in fields
        ix, iy = interior_ranges(f)
        a = Array(parent(f))
        n = length(ix) * length(iy) * size(a, 3) * size(a, 4)
        a[ix, iy, :, :] .= reshape(view(x, offset + 1 : offset + n), length(ix), length(iy), size(a, 3), size(a, 4))
        parent(f) .= a     # halos keep the values set at construction
        offset += n
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Taylor-remainder check of the compiled gradient `evaluate!` (from [`build_gradient`](@ref)) along
the gradient direction: for `h = h0 / 2ⁱ`, `i = 0:nh-1`, compares `Δf = f(x₀ + h d) − f(x₀)` with
`h gᵀd`. The slope `g` of the cubic `Δf = g h + q h² + c h³` through the three smallest `h` must match a
non-zero `gᵀd` to `tolerance` ("GRADIENT VERIFIED").
Returns the rows and the verdict.
"""
function taylor_remainder_check(model, evaluate!; h0 = 1.0, nh = 6, tolerance = 1e-3)
    nh >= 3 || throw(ArgumentError("the cubic fit needs nh ≥ 3 step sizes, got nh = $nh"))
    winds = wind_fields(model)
    x0 = control_vector(winds)
    set_control!(winds, x0)
    f0, g, _ = evaluate!()
    gvec = vcat(vec(g.u), vec(g.v))
    d = gvec ./ max(sqrt(sum(abs2, gvec)), eps())
    gd = sum(gvec .* d)
    println("taylor_remainder_check (h0 = $h0, nh = $nh):")
    result = taylor_remainder(f0, gd; h0, nh, tolerance) do h
        set_control!(winds, x0 .+ h .* d)
        first(evaluate!())
    end
    set_control!(winds, x0)
    return result
end

"""
$(TYPEDSIGNATURES)

Taylor-remainder check of the compiled gradient `evaluate!` with respect to the uniform GM/Redi diffusivity
`name` (`:κ_skew` or `:κ_symmetric`) of an ocean built with `eddy_diffusivity_fields = true`: compares
`Δf = f(κ₀ + h) − f(κ₀)` with `h ∂f/∂κ` for `h = h0 / 2ⁱ` (m² s⁻¹), `i = 0:nh-1`, as
[`taylor_remainder_check`](@ref) does along the wind gradient. Restores κ₀ and returns the rows and the verdict.
"""
function eddy_diffusivity_taylor_check(model, evaluate!, name; h0, nh = 6, tolerance = 1e-3)
    nh >= 3 || throw(ArgumentError("the cubic fit needs nh ≥ 3 step sizes, got nh = $nh"))
    κ₀ = eddy_diffusivity(model, name)
    f0, g, _ = evaluate!()
    haskey(g, name) || throw(ArgumentError("the gradient has no $name; build the ocean with eddy_diffusivity_fields = true"))
    println("eddy_diffusivity_taylor_check of $name (κ₀ = $κ₀ m² s⁻¹, h0 = $h0, nh = $nh):")
    result = taylor_remainder(f0, g[name]; h0, nh, tolerance) do h
        set_eddy_diffusivity!(model, name, κ₀ + h)
        first(evaluate!())
    end
    set_eddy_diffusivity!(model, name, κ₀)
    return result
end

# Δf = f(h) − f0 against h gᵀd for h = h0 / 2ⁱ, with `objective_at(h)` the objective at the perturbed control.
function taylor_remainder(objective_at, f0, gd; h0, nh, tolerance)
    @printf("  f0 = %.8e   gᵀd = %+.8e\n", f0, gd)
    @printf("  %12s  %15s  %14s  %8s\n", "h", "Δf", "|Δf - h gᵀd|", "rate")
    rows = NamedTuple[]
    previous = NaN
    for i in 0:(nh - 1)
        h = h0 / 2.0^i
        Δf = objective_at(h) - f0
        R1 = abs(Δf - h * gd)
        rate = isnan(previous) ? NaN : previous / R1
        @printf("  %12.4e  %+15.6e  %14.6e  %8.3f\n", h, Δf, R1, rate)
        push!(rows, (; h, Δf, R1, rate))
        previous = R1
    end
    # Only the smallest h: over a wide range of h the higher-order terms of the largest h dominate a fit.
    smallest = rows[end-2:end]
    hs = [r.h for r in smallest]
    slope, _, _ = [hs hs .^ 2 hs .^ 3] \ [r.Δf for r in smallest]
    relative_error = abs(slope - gd) / max(abs(gd), eps())
    verified = gd != 0 && relative_error < tolerance   # a zero gradient gives d = 0, so Δf = 0 proves nothing
    @printf("  FD slope = %+.8e   adjoint gᵀd = %+.8e   rel_err = %.3e\n", slope, gd, relative_error)
    println("  => ", verified ? "GRADIENT VERIFIED" : "MISMATCH")
    return (; rows, slope, gd, relative_error, verified)
end

"""
$(TYPEDSIGNATURES)

Finite differences of the objective `objective!()` (e.g. a compiled primal window) along `direction` for
`h = h0 / 2ⁱ`, `i = 0:nh-1`: the forward slope `(f(x₀ + h d) − f(x₀)) / h` and the central slope
`(f(x₀ + h d) − f(x₀ − h d)) / 2h`, each relative to `gᵀd`, with `d = direction / |direction|`. `g` and
`direction` are named tuples of `(Nx, Ny, 1, Nt)` arrays over the same forcing controls (`u`, `v`,
`heat_flux`, `freshwater_flux`, as from [`forcing_gradient`](@ref)). The controls move along `map_direction(d)`, a
linear map of the scanned space onto the forcing (for smoothed flux controls, S of
[`smooth_flux_controls`](@ref)); `gᵀd` is taken in the scanned space. Unlike [`taylor_remainder_check`](@ref) it
needs no gradient evaluations, so `h` can span many octaves; it shows where the objective stops being smooth
along `d`. Returns `f0`, `gᵀd` and the rows.
"""
function finite_difference_scan(model, objective!, g; direction = g, map_direction = identity, h0 = 1.0, nh = 25)
    fields = forcing_fields(model)[keys(g)]
    x0 = control_vector(fields)
    magnitude = sqrt(sum(a -> sum(abs2, a), direction))
    magnitude > 0 || throw(ArgumentError("the direction is zero"))
    unit = map(a -> a ./ magnitude, direction)
    gd = sum(map((a, b) -> sum(a .* b), values(g), values(unit)))
    d = mapreduce(vec, vcat, map_direction(unit))
    length(d) == length(x0) ||
        throw(DimensionMismatch("direction has $(length(d)) entries, the control $(length(x0))"))
    set_control!(fields, x0)
    f0 = objective!()
    println("finite_difference_scan (h0 = $h0, nh = $nh):")
    @printf("  f0 = %.12e   gᵀd = %+.8e\n", f0, gd)
    @printf("  %12s  %16s  %16s  %12s  %12s\n", "h", "f(x₀ + h d) − f0", "f(x₀ − h d) − f0", "fwd/gᵀd − 1", "ctr/gᵀd − 1")
    rows = NamedTuple[]
    for i in 0:(nh - 1)
        h = h0 / 2.0^i
        set_control!(fields, x0 .+ h .* d); Δplus = objective!() - f0
        set_control!(fields, x0 .- h .* d); Δminus = objective!() - f0
        forward = Δplus / h / gd - 1
        central = (Δplus - Δminus) / 2h / gd - 1
        @printf("  %12.4e  %+16.8e  %+16.8e  %+12.4e  %+12.4e\n", h, Δplus, Δminus, forward, central)
        push!(rows, (; h, Δplus, Δminus, forward, central))
    end
    set_control!(fields, x0)
    return (; f0, gd, rows)
end
