# OMIP adjoint logbook

Reverse-mode gradient (Reactant + Enzyme) of the AMOC at 26.5°N with respect to the JRA55 10-m winds, for the
2° ocean-only OMIP model, package `OMIPAdjoint` in `experiments/OMIPSimulations/adjoint/` (all paths below are relative to it), branch `ajs/omip-adjoint` (Oceananigans 0.113.5), since 11-12 `ajs/omip-adjoint-oc117` (0.117.2). `PROGRESS.md`
holds the detailed record and tables; this logbook lists the decisions, the parameter values, what was tried
and dropped, and what is open. Dates are 2026.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 10-12 | Move the ReactOcean AMOC-inversion work into NumericalEarth as `experiments/OMIPSimulations/adjoint/` with its own `Project.toml` | Differentiate through NumericalEarth's own coupling (`OceanOnlyModel`, `PrescribedAtmosphere`) instead of ReactOcean's bare ocean with a frozen atmosphere; ReactOcean's 1-step gradient was NaN |
| 10-12 | Ocean-only with real data (tripolar 2°, ETOPO, WOA, JRA55 repeat-year), no sea ice | User's scope choice |
| 10-12 | Pin Reactant to 0.2.290; select the CUDA 12.9 `Reactant_jll` build | The CUDA 13.1 build fails to load on the GH200 nodes; 12.9 also runs on LS6's 570 driver |
| 10-12 | Hold the JRA55 forcing in memory on a regular 640×320 latitude-longitude grid, 16 three-hourly slices | No file I/O and no Gaussian-latitude search inside the traced step |
| 10-12 | Close the Central American isthmus (λ ∈ [276, 284], φ ∈ [7, 12]) and define the AMOC section by longitude span 80°W–14°W | The 2° bathymetry leaves Panama open; `atlantic_ocean_basin` does not cut this grid (longitudes run 73°–433°, the Cape Agulhas barrier never lands) |
| 10-12 | Reset also runs the ocean model's `update_state!` (`433b2d12`) | SplitRK3 stage 1 reads tendencies that are not in the prognostic snapshot; without it the first primal gave −1.92 Sv and the repeat −1.38 Sv |
| 10-12 | Compile options `raise = true, raise_first = true, reshape_propagate = :none, transpose_propagate = :up` ("noreshape"), `WHILE_UNROLL_THRESHOLD = 0`, barotropic substeps rolled into one traced loop | Inherited from ReactOcean: the gradient compiled only with `reshape_propagate = :none`; `:none`/`:down` for both propagation options miscompiles the forward step; rolling the substeps halves the graph |
| 10-13 | Run on Vista GH200 and LS6 A100 from one worktree shared through `/work`, one Slurm script, per-cluster plain `julia:1.12.7` containers | Same code and depot on both clusters |
| 10-14 | Move the gradient rung to LS6 (x86_64) | The first gradient call dies on aarch64 with LLVM `fixup value out of range` after 88 min at 0% GPU (see dead ends) |
| 10-15 | A zero `gᵀd` is no longer reported as "GRADIENT VERIFIED" (`1535df3a`) | The 1-step Taylor check passed vacuously with g = 0 |
| 10-15 | Build diagnostics before optimizing: `compile_attribution.jl` (MLIR vs XLA stage per window variant), then per-pass timing and stage dumps, then `pass_bisect.jl` on a dumped module | The 122-min gradient compile had no measured breakdown; the bisect runs the pipeline in segments without a model build |
| 10-17 | Exclude Reactant's `while_deadresult` rewrite pattern by default in `adjoint_compile_options` (`b697ddf7`) | One pattern cost 25 of the 26 min of the first post-Enzyme rewrite and ~100 s in every later fixed-point application, to remove ~250 of 430k ops; the module changes by 0.06% without it |
| 10-17 | Diagnose the 2-step memory blow-up from XLA's HLO dump rather than from the MLIR module | The MLIR tensor census showed nothing above 20 MiB; the estimate is XLA's live-buffer view |
| 10-17 | Run the 2-step rung with the time-step loop unrolled before differentiation (`while_unroll_threshold = 2`) | Rolled, Enzyme's reverse step loop carries 72.9 GiB of zero-in/zero-out shadow state (see findings); unrolled, those are locals, as at 1 step |
| 10-27 | Unroll the window at trace time (`unroll_steps`, a plain Julia loop) instead of through Reactant's threshold | The threshold never unrolled the forward loop and blew up the post-Enzyme rewrite (dead ends); a trace-time unroll makes both the forward and the reverse code straight-line by construction |
| 10-30 | Update to Reactant 0.2.303 (Reactant_jll 0.0.436, EnzymeCore 0.8.26, Enzyme_jll 0.0.303+1; Enzyme already the newest, 0.13.216) and re-time the compile (`017f6230`) | User's request. Only the Reactant/Enzyme packages move (`Pkg.update(...; preserve = PRESERVE_ALL)`): the Oceananigans `ss/for-omip` branch is now at 0.117.0 and a fresh resolve fails on OMIPSimulations' compat. The 12.9 CUDA build and `while_deadresult` (526 patterns, 525 excluded) are still there |
| 11-07 | Move `refresh_diagnostics!` into the differentiated window (`4cc69c3e`) | Finding 4; first verified gradient 3560476 |
| 11-07 | AMOC section as a staircase of faces along 26.5°N, rows 38–40 (`b0660e21`) | Row 41 curves from 28°N to 34°N across the Atlantic on the tripolar grid |
| 11-08 | Device clocks for the coupled model and the prescribed components (`afcb086f`); Float64 forcing in memory (`1da8855f`) | Host clocks were baked into the compiled functions (entry 11-07 to 11-10) |
| 11-08 | Checkpointed gradient: one compiled step and its reverse pass, run on Revolve's schedule (Checkpointing.jl) | Compile time flat in the window length; unrolled windows grow with the step count |
| 11-08 | ECCO4 prescribed-flux ocean (`PrescribedFluxOcean`) with monthly stress, net heat and net freshwater flux as controls | Pillar et al. (2016)'s controls; each monthly slice is one lead |
| 11-10 | `frozen_mixing`: CATKE's diffusivities enter the adjoint through `ignore_derivatives` | The full CATKE adjoint is NaN at 90 days; FD scans show a piecewise-smooth objective (CATKE's switches) |
| 11-11 | Objective averaged over the window's last 30 days; Pillar-style lead maps | Pillar et al. (2016) |
| 11-11 | LS6 jobs charge `ADCIRC` (user) | Transfer-of-ECCO-glo nearly spent |
| 11-12 | Merge upstream `ss/omip-prototype` (`f9d52dcb`): Oceananigans 0.117.2, branch `ajs/omip-adjoint-oc117` | `ss/for-omip` deleted upstream; same Oceananigans as ReactOcean |
| 11-14 | Every Slurm job mails ajseth@utexas.edu (user) | |
| 11-14 | Stay on Julia 1.12.7 | Reactant 0.2.303 leaves `arith.uitofp` at the XLA export under Julia 1.13.3 |
| 11-16 | Adjoint-only damping is the intended long-window remedy; forward-viscosity runs only as diagnostics (user) | Standard practice (Hoteit et al. 2005) |
| 11-17 | Test Reactant main (0.2.309, git `2bb32e28`, Reactant_jll 0.0.445) on its own branch and worktree `ajs/omip-adjoint-r309` | Leaves the jobs queued in the shared worktree on 0.2.303 |
| 11-19 | Move `ajs/omip-adjoint-oc117` to Reactant 0.2.309 (`8cfba671`); keep the `cse_reduce_transposed` exclusion | 0.2.309 reproduces 0.2.303's gradients and removes the first-call cost; dropping the exclusion needs its own compile-time check |
| 11-26 | Heat- and freshwater-flux controls through the smoothing S, `flux_smoothing_passes` (default 0; use 2) (user) | Their sensitivities are grid-scale but real; 2 passes bring them to the stress's smoothness (finding 28) |
| 11-26 | Accept the frozen-CATKE adjoint's bias in convecting columns (user) | Exact along stress and stable-column fluxes; the alternatives are a stable-column control mask or smoothed CATKE switches, a physics change |
| 11-26 | Pause sharding within a window; calibrate with windows over MPI (user) | Two Reactant gaps block the sharded build, and IFRT, the only runtime where sharding works, makes each gradient ~4× slower (finding 27) |
| 11-26 | Test the frozen κ gradient against the misfit surface J(κ) from forward windows (user) | Finding 22's unfrozen reference is wrong past ~120 steps (finding 24); forward runs need no adjoint |
| 12-01 | S2 ice dynamics: free drift as a `SeaIceMomentumEquation` with our own `FreeDriftSolver` and `NonsingularSemiImplicitStress` (`adjoint/src/sea_ice_free_drift.jl`), first-order upwind advection (not incremental remapping: it does not compile, 1185672), config `sea_ice_free_drift` | ClimaSeaIce 0.7.3 cannot step a bare `StressBalanceFreeDrift` (no `prognostic_fields`), and its free drift, explicit step and drag have NaN derivatives (finding 43); the container keeps the coupler unchanged |
| 12-01 | NaN-safe derivatives: the friction velocity in NumericalEarth `src/`; ClimaSeaIce's three by dispatch on our types in `adjoint/src`, TODO upstream (user: "Mixed") | Same forward values; the friction velocity is our code, ClimaSeaIce is not |
| standing | Manifests and `../omip_adjoint_handoff/` stay uncommitted | Local manifests |
| standing | Scripts take a JSON config, never environment variables | Project convention |

## Parameter values

Current rung (`configs/twodegree_nz20_*.json`):

| Parameter | Value |
|---|---|
| Grid | tripolar 180 × 60 × Nz, Nz = 20 (target 70) |
| Δt | 7200 s |
| Barotropic substeps | 50, rolled into one traced loop |
| Steps in the window | 1 (first rung), 2 (second rung; smallest window with a non-zero wind gradient) |
| Atmosphere slices in memory | 16 three-hourly JRA55 slices (covers 48 h) |
| Closure | CATKE, GM/Redi 800, biharmonic 50 days, Henyey background |
| Advection / time stepping | split WENO, explicit vertical, split-explicit free surface, SplitRK3 |
| Initial state | WOA annual T/S converted to TEOS-10 |
| Objective | AMOC at row 41 (26.4°N, 31 wet columns), 1000 m, 80°W–14°W |
| Enzyme mode | `set_strong_zero(ReverseWithPrimal)`, `Duplicated(model, dmodel)`, wind gradient from the 10-m velocity slices |
| `@trace` loop flags | `mincut = true, checkpointing = true, track_numbers = false` |
| Taylor check | `h0 = 1.0`, `nh = 6`, along `d = g/|g|` on interior wind entries |
| Reactant compile options | `raise`, `raise_first`, `reshape_propagate = :none`, `transpose_propagate = :up`, `excluded_passes = ["while_deadresult"]` |
| While-unroll threshold | 0 for the 1-step rung; 2 (= steps) for the unrolled 2-step run |
| Cluster | LS6 `gpu-a100-dev` (≤ 2 h, ~3 jobs queued per user) or `gpu-a100`; allocation `Transfer-of-ECCO-glo`; GPU 0 only |

Reference numbers (LS6 A100, Nz = 20):

| Quantity | Value |
|---|---|
| AMOC after 1 step, CPU twin and Reactant primal | −1.3433 Sv (relative difference 3.47e-9, repeat drift 0) |
| AMOC after 2 steps | −5.3233 Sv (4.71e-9) |
| Model build | ~1120 s, ~92% Julia method compile (interfaces + `OceanOnlyModel` 629 s) |
| Primal compile + first call | 524 + 461 s |
| 1-step gradient compile | 122.8 min → 33.8 min after the `while_deadresult` exclusion |
| 1-step gradient first / second call | 903 s / 1.73 s |
| 1-step coupled gradient module | 439k StableHLO ops, 14 while loops, largest tensor 20 MiB |
| 2-step coupled gradient MLIR stage | 6320 s (old default) → 961 s |

## Dead ends and false leads

- **Vista (aarch64) for the gradient.** Compiles in 96 min, then the first call dies with LLVM
  `fixup value out of range` (job 1068827): the thunk that unpacks the whole model and its shadow exceeds
  AArch64's ±1 MB fixup range. Not fixed; the lever is a smaller thunk (pass only controls and state).
- **ReactOcean's compile fixes as the explanation of the 20× compile gap.** `WHILE_UNROLL_THRESHOLD = 0` and
  the rolled substeps were already in; the gap was elsewhere.
- **"A dead trailing `update_state!` inflates the coupled module."** The coupled gradient's MLIR stage took
  twice the ocean-only one for a module 2% larger; the cause was `while_deadresult` scaling worse on the
  coupled module. Without it both take ~900 s.
- **"XLA code generation dominates the compile."** ReactOcean's earlier diagnosis; here the MLIR pattern
  rewriting was 75% of the MLIR stage and 51 of 69 min of the ocean gradient compile. After the exclusion,
  XLA (19 min) is the larger half and remains unattributed.
- **Chunking the pattern list to find the slow pattern.** Applying the 482 patterns in 8 chunks made the
  following lowering set take 78 min instead of 2.5: the cost sat in the convergence chain between pattern
  groups, so chunk timings alone misled. Control runs (whole list minus a range) located it: minus chunk 3
  (121:181) 41 s instead of 1570 s; minus 159:166 55 s; `while_deadresult` alone 147 s.
- **Vacuous Taylor check.** With g = 0 the direction is 0 and Δf = 0 = h gᵀd; "GRADIENT VERIFIED" meant nothing.
- **Finding the 145 GiB in the MLIR module's tensor types.** The 2-step modules (ocean-only 429,595 ops,
  coupled 438,775) have the same tensor types as at 1 step, all ≤ 20 MiB; the per-iteration caches (leading
  dimension 2) sum to ~1.5 GiB. The static census cannot see loop-state growth.
- **Disabling XLA's `rematerialization` pass to reach buffer assignment.** With it off, XLA still ran past
  the 2 h limit after autotuning (job 3516453); the HLO dumps before optimization and before config
  assignment were enough instead.
- **`--xla_dump_to` via `XLA_FLAGS`.** Not used (no environment variables); the attribution script maps a
  config's `xla_debug_options` onto Reactant's `CompileOptions(xla_debug_options=...)` → `DebugOptions` proto.
- **`while_unroll_threshold = steps` as "unroll before differentiation".** The pattern never touched the
  forward `@trace` loop (bisect 3530023: the module into Enzyme equals the rolled one) and instead fired
  post-Enzyme on the trip-count-2 reverse loops, where the first pattern application ran > 1 h 46 min
  (90 s with threshold 0). Jobs 3516665, 3520928, 3520929, 3530023 all timed out there.
- Jobs cancelled as redundant: `gpu-a100` twins of dev runs (3515268, 3515590, 3515917, 3516059, 3516090,
  3516092) and the 1-step per-pass run 3515042 once its question was answered.
- **Static instability as the cause of the long-window blow-up (11-15/16).** All 20 largest heat-flux
  sensitivities of the 1-year adjoints lay in statically unstable columns (100 % against 14–17 % of wet columns,
  1145882–4), but convective adjustment at 10 m²/s (1146808) moved the blow-up to the Agulhas region (2e20)
  instead of removing it.
- **Grid-scale noise and horizontal dissipation.** Laplacian (1000 m²/s) and biharmonic (λ = 50 days) tracer
  diffusion cut the forward grid-scale noise but not the adjoint growth; forward Laplacian viscosity 10⁴ and
  5×10⁴ m²/s (1147584, 1147586) leave its rate unchanged (3e13 and 2e17, moving to the Southern Ocean);
  adjoint-only damping at 10⁴ and 5×10⁴ m²/s is NaN at 1 year (3588713/4) and only ~17× smaller at 90 days.
- **Time step, GM/Redi, WENO (on 0.113.5).** Δt = 1 h (3576780), no GM/Redi (3576463) and linear third-order
  upwind advection for momentum and tracers (3576772, 1.5e161) all blow up at 1 year.
- **Forward drift.** 60 days from ECCO's own 1993-11 state (1149976) blows up within a month.
- **"The 90-day window is healthy."** True only on 0.113.5 (3574422); on 0.117.2 it is 1e23 (3588711). The
  seasonal reading (January bounded, November not) compared runs on different Oceananigans versions.

## Findings

1. **The 1-step wind gradient is exactly zero by construction.** `time_step!(::EarthSystemModel)` steps the
   ocean with the fluxes already in place, then computes the fluxes for the next step; a 1-step window uses
   fluxes from the reset, outside the differentiated region. Two steps is the smallest window that can see the
   winds. The ocean-state shadows carry NaN (40 `u` entries over all levels, 116 `S` entries over 8 levels);
   the census prints their `(i, j)` columns to separate the tripolar fold, the closed isthmus and coasts.
2. **Compile time.** Enzyme's output is 7× the primal (71k → 513k ops, 18 loops). The greedy rewriter costs
   ~100 s per application on the 430k-op module even at a fixed point, and `while_deadresult` drove the first
   application to 1570 s. Remaining after the exclusion (coupled 1-step): Enzyme 310 s, tracing ~70–210 s,
   Julia compile ~180 s, XLA 19 min, model build 19 min.
3. **The 2-step memory blow-up** (job 3511683: "only reduced to 144 GiB from 145.59 GiB"). In the HLO,
   Enzyme's reverse step loop (`while.24`, trip count 2, 294k-instruction body) carries 64,134 state
   elements, 72.9 GiB: 34,369 × `f64[20,60,180]`, 4,749 × `f64[20,62,182]`, ... About 62,700 are initialized
   with `broadcast(0)` and yielded as `broadcast(0)`: the shadow of one forward intermediate each, read once
   by an `add`, consumed, and reset. These are body-local gradients promoted to iteration arguments by the
   enzyme-ops remover; their value at every iteration boundary is zero. The checkpoint loop around it carries
   the same tuple (72.6 GiB). XLA holds the while operand and result: 145.8 GiB. At 1 step the loop has trip
   count 1 and XLA inlines it before buffer assignment, which is why that gradient fit in 40 GB. Neither
   Enzyme's `while_simplify`/`while_deadresult` nor XLA's `WhileLoopSimplifier` removes a zero-in/zero-out
   element. Candidate upstream fix: a while canonicalization replacing an iteration argument whose init and
   yield are the same splat constant by that constant in the body.

4. **The Taylor check and the adjoint differentiate different functions (job 3536598).** `evaluate!()` runs
   `reset!` (restore the snapshot, then the separately compiled `refresh_diagnostics!`, i.e. the coupled
   `update_state!`, which computes the interface fluxes from the *current* winds) and then the differentiated
   window. The check sets the winds before `evaluate!()`, so the finite difference sees the winds through the
   step-1 fluxes (computed in the reset) and the step-2 fluxes (computed inside the window), while the adjoint
   sees only the latter. At 2 steps: FD slope 2.872e-2, adjoint 1.911e-2, residual |Δf − h gᵀd| exactly
   first order in h (ratio 2.00 per halving), Δf/h constant to 1e-4. The 1-step zero (finding 1) is the same
   defect at the limit. Everything else about the unrolled 2-step gradient is as hoped: it fits in 40 GB,
   compiles in 53.2 min (34 at 1 step), first call 965 s, second 0.45 s, gradient finite, non-zero, repeat
   drift 0; the NaN census is unchanged (40 `u`, 116 `S`), with the NaN columns at i ∈ {1, 90, 91, 180},
   j ∈ {59, 60, 61} (the seam columns), and they do not reach the wind gradient.

5. **The adjoint is the exact local derivative (11-10 FD scans, 8/84/360 steps).** The objective is
   piecewise smooth: jumps of 1e-7 to 1e-3 Sv appear as h grows (none at 8 steps), from discrete switches in
   the forward model; small-h Taylor checks fail on the jumps, not on the gradient. Large-h secants match
   gᵀd to 0.05–2 % at 30 days.
6. **Long windows: the adjoint grows by about one e-fold per 17 h** and reaches 1e13–1e23 or NaN within one
   to three months of the window's start, near coasts and fronts (NE Atlantic, Grand Banks, Agulhas, the
   Antarctic margin), whatever the dissipation, Δt or advection scheme (dead ends above).
7. **The forward model does not have that growth (11-18, `perturbation_growth.jl`).** Twin runs of the
   compiled step with 1e-6 K noise in T: rms ΔT grows ×60 (from 1993-11, 1150762) and ×110 (from 1993-01,
   1150763) in 60 days, an e-fold of 12–15 days; 1e-3 K saturates (×4–9); the ε = 0 twins are bitwise
   identical. Single cells jump 100× within 3 days: the forward map has steep switches. So the adjoint
   explosion is an artifact of differentiating something steep, not physical sensitivity, and damping can
   only mask it.
8. **The Oceananigans 0.117.2 migration made it worse.** Same 90-day January window: J 16.71 → 17.91 Sv and
   max|∂J/∂τx| 3.9 → 1.2e23, hot spot at 50°W 42–48°N next to the coast. The migration changed WENO's
   near-land treatment (`boundary_scheme` → `minimum_buffer_upwind_order`, 3 for tracers, 1 for momentum),
   the Zipper (#6396) and the fold halos. The near-boundary advection is the prime suspect; the late-year
   blow-up predates the migration. **Refuted 11-19 (finding 10):** without WENO the window still explodes.
9. **Reactant 0.2.309 removes the first-call cost (1150765, Julia 1.12).** 2-step test: primal first call
   68.8 → 4.3 s, gradient first call 3095 s → 19.1 s; compiles unchanged (6.2 and 20.2 min); Taylor verified
   (2.2e-4). Under Julia 1.13 the same Reactant stalls in the first compile for > 3 h 49 min at 0 % GPU
   (1147598), so the stall is Julia 1.13's.
10. **The 90-day adjoint grows in bursts at two places, whatever the advection (11-19, `AdjointTrace`).** Same
   1993-01 window on 0.117.2 and Reactant 0.2.309, ocean shadows summarized daily in the reverse sweep. WENO
   (1153999; J 17.9094 Sv as 3588711): baseline about 2e4 until day 85 of the window, then 2e4 → 5e19 in about
   four days at the Kuroshio separation (145.7°E 39.2°N, top two levels; S and the v tendency lead), a plateau
   near 1e14 over days 77–57, and a second burst at the Grand Banks (310.7°E 43.4°N, near the surface) to 4e26
   by day 51. Linear third-order upwind (1154000; J 15.0931 Sv): bounded until day 69, then the same two
   places in the same order (Kuroshio Extension 160°E 42.5°N days 69–66, Grand Banks from day 64), ending at
   2.3e101. So the near-boundary WENO change is not needed for the 0.117.2 explosion; the hot spots are the
   wintertime western-boundary-current separations near the surface, with growth of several decades per
   day in short bursts rather than a steady e-fold. Both branches build GM/Redi with `FluxTapering(1e-2)`
   through `omip_closure`, so the 0.113.5 → 0.117.2 change is not in OMIPSimulations' closure setup.
11. **GM/Redi drives the 90-day explosion on 0.117.2, and one step's linearization is unstable at single cells
   (11-19).** The traced WENO window with GM/Redi off (1155069) stays bounded: the adjoint peaks at 1.25e5
   (day 70) and settles near 1e4, max|∂J/∂τx| 2.7 (with GM/Redi: 8.8e27 and 4.1e21); J 18.2888 Sv. Power
   iteration of one step's reverse pass at fixed states (`step_jacobian` stage, 1155076; noise seed in u, v, T,
   S; 60 iterations, converged by about 10) gives a leading growth of 16.2 per step at x₉₇₈ (inside the
   sweep's Kuroshio burst) and 3.99 per step at x₁₀₄₄ (where the sweep grows 1.2 per day). Both modes sit in
   one cell at level 18 of 20 (S leads, then the u tendency): the Barents Sea (35.2°E 69.7°N) and the Grand
   Banks (313.0°E 43.7°N); the shadow of Redi's `ϵκR₃₃` peaks in the same cells. The tangent-linear step
   has the same eigenvalue, so this is the linearization, not the reverse pass. Frozen mixing freezes only
   CATKE's κu, κc, κe: the isopycnal slopes in the GM/Redi fluxes and in `ϵκR₃₃` (stored for the implicit
   vertical solve) are still differentiated, and their derivative scales with 1/N², large in weakly
   stratified winter cells. Caveats: the fixed-state growth is not the sweep's (the sweep grows only where
   its adjoint already is, on a moving state), and the 1-year blow-up on 0.113.5 is NaN without GM/Redi too
   (3576463), so it has another cause as well.
12. **Holding the buoyancy gradients constant in derivatives bounds the 90-day adjoint (11-20).** Config key
   `frozen_buoyancy_gradients` (`7f69e3bd`) stores ∂xᵣb, ∂yᵣb, ∂zb in the `BuoyancyForce` and stop-gradients
   them after each `compute_buoyancy_gradients!`, so the triad slopes, tapers, stratification masks and N²
   are constant in the adjoint; the GM/Redi fluxes are still differentiated in the tracer they carry.
   One-step growth: x₉₇₈ 16.2 → 1.00 per step, x₁₀₄₄ 3.99 → 0.99 (1156065); with GM/Redi off instead,
   1.21 and 1.30 (1156053), u and v modes at level 17 near the equator at 319–321°E. The
   90-day traced window (1156066) stays bounded: prognostic adjoint ≤ 4.9e3 (GM/Redi off 1.25e5, on 8.8e27),
   max|g| 3.9; the u tendency shadow peaks at 3.2e7 for one sample (state 996, 50.6°E 13.8°S, level 18). Its
   gradients differ from the GM/Redi-off run's by 30–98 % of max, as expected for different physics; the
   frozen gradient is an approximation (it drops the sensitivity through the slopes), like frozen mixing.
   The J of 1156066 (17.9075 Sv, 1.1e-4 from 1153999) came from a forward-model change, not rounding:
   CATKE's TKE equation (`step_closure_prognostics!`) runs after each stage's tracer update and before
   `update_state!`, so with stored gradients it read the stage's starting N² (CPU, `buoyancy_gradient_check.jl`:
   e differs in every wet cell after stage 1, κc by up to 1.04 m²/s, T by 0.22 K after one step). `6df20f28`
   recomputes stored gradients before the TKE step; the CPU models then agree to 4.4e-16 after one step and
   1.4e-14 after four. Rerun 1157589: J 17.90934 Sv (2.1e-6 from 1153999's 17.90938), prognostic adjoint
   ≤ 2.8e3, max|g| 3.9; its flux gradients differ from 1156066's by 26–34 % of max (stress 2–4 %).
   Stored gradients still differ from inline ones in the vertical halos (k = 0, Nz + 1) and the fold's top halo,
   which nothing reads beyond rounding. The final shadow S also holds 4 NaN in the top halo at the fold
   (j = 61), next to the u, v fold-halo NaN already there with GM/Redi off; the gradient is finite.
13. **With frozen buoyancy gradients the 1-year adjoint is finite but still bursts (11-20).** 1157526 (1993-01
   start, 4380 steps, frozen mixing and gradients, traced daily, `6df20f28`): J 21.2056 Sv, gradient finite,
   max|∂J/∂τx| 7.6e5 at 129°E 1°S (month 5), freshwater flux 3.9e7 at 121°E 23°N; every earlier 1-year
   variant was NaN or ≥ 1e13. The prognostic adjoint is ≤ 7e3 from day 365 back to day 242 (one u spike of
   2.5e6 on day 240 at 36.5°E 27°S, level 14, gone the next sample), then S grows
   1.8e5 → 2.7e11 within days 206–204 in one column at 296–298°E 61°S (west of the Antarctic Peninsula),
   levels 6–8, and stays at 0.5–2e9 in that column back to day 0 (no decay, as for a tracer adjoint with
   little mixing). One-sample u, v spikes of 1e9–1.5e11 in the tropics (days 145, 137, 98, 74) do not persist.
14. **At 1° the barotropic substep sets stability (11-21).** Forward-only health runs, 90 days from 1993-01,
   360 × 180 × 20, ECCO4 fluxes, daily snapshots: Δt = 2 h with 50 substeps (144 s) is NaN by day 1
   (1158106), so 3591885 failed in its first day, not late in the window. Δt = 2 h with 100 substeps (72 s,
   1158107) and Δt = 1 h with 50 substeps (72 s, 1158108) both run 90 days and agree: J 15.35 and 15.40 Sv on
   day 90, SST rms 1.89 K for both, max vertical CFL 0.08–0.16 (2 h) and 0.04–0.08 (1 h) at 125°E 5°N, κc max 3.00 m²/s
   throughout. Both start with a transient, J 34 → 45 Sv over days 1–3, then settle. Halving the
   barotropic substep is enough, so Δt = 2 h with 100 substeps is the cheaper setting (3.1 min per 90 days,
   the same as 50 substeps; Δt = 1 h takes 4.2 min). A barotropic CFL limit on the finer grid would explain
   it; not checked.
15. **At 1° frozen buoyancy gradients do not bound the 90-day adjoint (11-21).** 1158947 (Δt = 2 h, 100
   substeps, frozen mixing and gradients, traced daily): J 16.3630 Sv, compile 16.6 min, gradient 585 s, every
   forcing gradient NaN. The prognostic adjoint is 4e1–4e3 over days 90–86, then 2.2e6 on day 85 (u at 36°E
   26°S, level 18), 4e7–1e15 over days 84–80 (S and u at 45°E 41°S, levels 7–12), 1e17–2e35 over days 78–71
   (u, v, S at 51°E 11°S, levels 5–20), and overflows by day 69: two to five decades per day, all in the
   southwest Indian Ocean (Mozambique Channel, Agulhas Return Current, north of Madagascar), not only near
   the surface.
16. **The 2° 90-day frozen-gradient adjoint matches finite-amplitude secants to 0.2–0.6 % (11-22).** 1159299
   (frozen mixing and buoyancy gradients, same window as 1157589; J 17.9093 Sv, max|g| 3.901): along the
   stress-gradient direction gᵀd = 18.8228; secants Δf/h = 18.9268, 18.9426, 18.8652 at h = 0.1, 0.05, 0.025
   (gᵀd lower by 0.55 %, 0.63 %, 0.22 %). The secants are not monotone in h (jumps in J), so the script's
   extrapolated slope 19.129 (rel. error 1.6 %) and its "MISMATCH" verdict are the small-h Taylor criterion,
   not a gradient error; the job is FAILED for that `@test` only. One direction tested.

17. **At 1° the one-step Jacobian is unstable in momentum, with or without GM/Redi (11-22).** `step_jacobian`
   at states 1002 and 1026 (days 83.5, 85.5) of the 1° 90-day window, 60 iterations, converged by iteration 10.
   Frozen mixing and buoyancy gradients (1160770, 1160771): 23.7 per step (42°E 3°S, level 15) and 19.2
   (45°E 42°S, level 12, the Agulhas Return Current site of 1158947's sweep). GM/Redi off, inline gradients
   (1160555): 10.3 (154°E 35°S, level 16) and 6.46 (346°E 51°S, level 11). Every mode is led by u, v and
   their tendencies, 87–90 % of its sum of squares in a 3×3×3 box. At 2° the same tests gave 1.00/0.99 and
   1.21/1.30 (finding 12), so 1° has another unstable term, not GM/Redi and not the buoyancy gradients;
   unidentified (untested: momentum advection, vertical friction, Δt = 1 h).
18. **At 1° WENO's weights carry the one-step growth (11-22).** Same window and model days as finding 17,
   frozen mixing and buoyancy gradients. Linear third-order upwind advection (1161247): 0.99 per step at
   both states, the mode spread over the domain (largest 3×3×3 box < 1 % of its sum of squares). WENO at
   Δt = 1 h, 50 substeps (1161248, states 2004 and 2052): 2.91 (358°E 44°S, level 16) and 4.66 (6°E 55°N,
   level 20, with η and the barotropic transports), i.e. 8.5 and 22 per 2 h against 23.7 and 19.2: not a
   time-step effect. Each variant has its own forward trajectory. Not yet run: the 1° 90-day sweep with
   upwind3 and frozen gradients. At 2° upwind3 alone did not bound the sweep (1154000), but that run
   differentiated the slopes.
19. **At 1° the 90-day adjoint is bounded with upwind3 advection (11-22).** 1161433: 1158947's window (Δt = 2 h,
   100 substeps, frozen mixing and buoyancy gradients, traced daily) with linear third-order upwind advection.
   J 14.5108 Sv (16.3630 with WENO), max|∂J/∂τx| 1.198, compile 12.8 min, gradient 437 s. Prognostic adjoint
   4.2e1 at day 90, then 3e2–7.2e2 over the whole sweep (peak 7.23e2 on day 60), led by S in the subtropical
   North Atlantic (343°E 26°N level 8–9; 282–287°E 26–35°N near the surface; 341°E 11°N). Only u, v and S at the
   fold row (j = 181) are NaN, as in every run. So at 1° WENO's weights are the remaining linearization
   instability; why they are benign at 2° is open.
20. **At 2° WENO is not benign in every month (11-22).** The January frozen-gradient window (1157589) repeated
   from 1993-04, 07 and 10 (1161899–1161901; J 17.61, 18.72, 23.05 Sv). All three burst in the momentum
   tendencies Gⁿ.u, Gⁿ.v, not in tracers: April to 3.3e8 on day 79 (32–34°E, 27–30°S, level 12), October to
   1.5e9 on day 43 (32°E 36°S, level 13), both decaying within two days to ≤ 1e5 (max|∂J/∂τx| 4.5 and 4.4);
   July to 8.5e14 on day 74 at 73°W 32°N at the surface, staying near 1e10 to day 0 (max|∂J/∂τx| 2.8e7). The
   1° mechanism (finding 18) therefore exists at 2° too, intermittently. With upwind3 (1162458–1162461) all four
   start months are bounded: adjoint ≤ 2.5e4 over the whole sweep (the seed's peak on day 88 and 1.8e4 on day 58,
   the same cells in every month), max|∂J/∂τx| 3.9–4.6, J 15.09, 14.75, 15.79, 19.96 Sv. Calibration windows use
   upwind3.
21. **The NaN beside the fold is 0 × NaN from zero metrics (11-23).** `TripolarGrid` sets Δxᶠᶜᵃ, Δyᶠᶜᵃ, Azᶠᶜᵃ to
   zero (inverses Inf) at the fold's singular u-points (1, Ny) and (Nx/2 + 1, Ny). Every cell there is land, so the
   forward model masks the NaN that forms in Gⁿ.u (all levels), ∂xᵣb and Gⁿ.T, S, e (levels 1 and Nz at i = 1, 90,
   91, 180), and the state stays finite; reverse mode multiplies zero adjoints by it. That is the NaN in the u, v,
   S shadows of every run, harmless for the forcing gradients, but ∂J/∂κ sums the κ shadow, NaN at exactly those
   16 cells (1162370's κ census). `regularize_fold_metrics!` (`d5421ded`) gives the singular points their eastern
   neighbor's metrics: on the CPU the 2° model is bit-identical after 3 steps and the interior NaN is gone. The
   southern halo rows (j ≤ 0) have zero metrics too (w is NaN there) but no shadow is NaN there.
22. **The frozen adjoint underestimates ∂J/∂κ over 90 days (11-23).** Twin calibration on the 2° 90-day upwind3
   window (1164314, frozen mixing and buoyancy gradients; misfit of the last-30-day mean T, S at all 112,082 wet
   cells, σ 0.1 K and 0.01 g kg⁻¹, truth κ = 1000, 1000): at κ = 600, 600 the adjoint ∂J/∂log κ is 0.31
   (κ_skew) and 0.76 (κ_symmetric) times the central difference (h = 0.05). The central difference is right:
   BFGS's first step lowered J by 4.7e4, more than the adjoint's linear prediction (2.1e4), which a J convex
   along the step forbids; the central difference predicts 6.8e4. Both switches only drop derivatives
   (`ignore_derivatives`), so the forward run is exact and the adjoint misses how κ's change of T and S feeds
   back through the isopycnal slopes and CATKE. In a twin both gradients vanish at the truth, so BFGS still
   recovers κ: 1000.5, 999.7 after 9 iterations (J 7.1e4 → 2.1). With real observations the zero of the frozen
   gradient is not the minimum. The 8-step Kap8 κ Taylor check (1164313) cannot test this: 8-step AMOC moves
   by ≤ 5e-4 Sv for Δκ ≤ 64 m² s⁻¹ and its differences change sign with h. The κ shadows themselves are finite.
   Attribution (11-24, ratio adjoint / central difference at h = 0.05, κ_skew and κ_symmetric): 90 days with
   CATKE differentiated, adjoint NaN (1165326); 14 days frozen 0.38 and −0.39 (1165327), slopes differentiated
   0.45 and −0.12 (1165328), nothing frozen 1.22 and 1.60 (1165329). So the freeze bias appears within 14 days
   (freezing changes GM's own response to T and S, and gets ∂J/∂κ_symmetric's sign wrong), and CATKE cannot be
   differentiated over 90 days. With nothing frozen the central differences do not converge (1166153): for κ_skew
   −8.8e3, −1.59e4, −1.54e4, −1.39e4, −1.24e4, −1.00e4 at h = 0.8 to 7.8e-4 (÷4 each), drifting away from the
   adjoint's −1.87e4; for κ_symmetric 475, 140, 154, 152, 165, 414 against 247. The 14-day misfit is rough in κ
   below h ≈ 0.2 (the forward map's steep switches, finding 9), so no single derivative exists to verify; the
   unfrozen adjoint is within 18 % of the h = 0.2 secant for κ_skew, the frozen ones are 1.4–2.7× smaller than
   the secants at h ≤ 0.2. κ_symmetric's gradient is 1 % of κ_skew's and is at the roughness level.
23. **The heat and freshwater flux sensitivities are grid-scale noise, frozen or not (11-24).** Measure: the
   energy share of the three alternating components (checker, stripes in i and j) of each 2×2 block, Atlantic
   260–380°E, by latitude band; white noise gives 0.75, a smooth field near 0. 1° 90-day frozen upwind3 map
   (1161433): heat flux 0.60–0.85 north of 45°N, rising to 0.63–0.92 at 0–22°N toward the objective time; stress
   0.06–0.45; 57 % of the last slice's checker energy in the box at 282°E 24°N (Florida Straits). 2° 90-day maps
   0.4–0.9, as noisy with GM/Redi off. 14-day 2° upwind3 gradients from 1993-01 (slice 1, then 2): nothing frozen
   0.63–0.79, 0.67–0.84 (1167067); CATKE frozen 0.58–0.94, 0.60–0.96 (1167068); CATKE and slopes frozen the same
   to two digits (1167069). Split by the forward run's convection (1167070, mean unstable interfaces per column
   over days 0–14): nothing frozen, 0.77 in convecting blocks and 0.95 in stable ones; CATKE frozen, 0.88 and
   0.75. The largest 100 heat-flux sensitivities lie in convecting columns (79–83 %, against 16 % of wet
   columns) in all three. So freezing CATKE moves the noise into the convecting columns but does not cause it:
   the exact adjoint is already at the white-noise level. The forward run's surface T has a grid-scale residual
   of 0.26 K rms on day 1, growing to 0.35 K by day 14 (max 13 K at 119°E 8°N).
24. **The CATKE-differentiated adjoint is wrong from about step 120; the frozen-CATKE adjoint is right (11-24 to
   11-26, `adjoint/handoffs/checkerboard.md` at `74d7eb5c`).** Central differences of the 14-day window along flux and stress
   directions (`fd_scan` over any forcing control, ChkFD2 1168469): the frozen-CATKE adjoint matches to 0.1–0.3 %;
   the unfrozen adjoint gives FD/adjoint 0.889 along stress and 0.16 for one heat-flux cell. Unfrozen, the
   end-of-window AMOC is exact at 8, 42 and 84 steps (0.99–1.01; ChkFD8 1168601, ChkB42 1168771, ChkB84 1168772)
   and wrong at 168 (0.07–0.82, ChkB168 1169004). A one-step dot-product test (`step_dot` stage) finds step 120:
   v-input adjoint 7.1e-5 against FD 4.8e-3 (ChkDot 1168959, ChkDot120 1169075; not GC, ChkDotGC7 1169296). One
   cell at the mixed-layer base where e is near its floor (314.7°E 46.7°N, level 16, e 6e-8 under 1e-4 m² s⁻²)
   gets a reverse-pass value 60× its neighbors' and cancels the step's inner product (ChkDotF120 1169321); the
   next anomalies have the same structure at the Kuroshio Extension, the sites of the long-window bursts.
   Holding e constant in derivatives after each TKE step (`frozen_tke`) removes the spike and is right along
   stress (1.015) and in stable columns (1.02), but along convecting directions gives −0.19 to 0.03 (ChkTke168
   1170952, ChkTke14 1170953); also freezing κ where κc ≥ 0.1 m² s⁻¹ (`frozen_mixing_above`) does not help
   (0.10, −1.7; ChkTkeA01 1171105). The rest is CATKE's convective and near-neutral switches; no stop-gradient
   mask fixes it. Both flags stay on `ajs/omip-adjoint-checkerboard` (`17ae1305`, `180dc3be`), not on `oc117`.
   Finding 22's unfrozen 14-day κ ratios (1165329) are therefore suspect too.
25. **The flux sensitivities' grid-scale part is real; the stress gradient is filtered by construction (11-25 to
   11-26).** 2° 14 days, frozen CATKE: FD/adjoint 0.997 along the grid-scale heat-flux part in never-convecting
   blocks. 1° 90 days (1161433's window, ChkFD1deg 1171121): 1.00 ± 0.03 along the same part, 1.003 along stress
   (converged); in convecting blocks the model responds about 2× the frozen adjoint (1.8–3.2, rough).
   `_prescribe_surface_fluxes!` interpolates the cell-center stress to faces (`ℑxᶠᵃᵃ`, `ℑyᵃᶠᵃ`), so ∂J/∂τx has
   no component alternating in i and ∂J/∂τy none alternating in j (0.00–0.04 in every run); the fluxes enter at
   centers and keep all three. The surviving stress stripe is as large as the flux's at 2° (0.27–0.45 against
   0.32–0.41) and smaller at 1° (0.11–0.25 against 0.14–0.33). At 1° the stable columns, not the convecting
   ones, are the most grid-scale near the objective (0.91 against 0.66; ChkH1deg 1171100), so convection does not
   carry it. Advection barely matters (2° 90-day upwind3 1162458 against WENO). Biharmonic tracer diffusion at
   50 days lowers the 14-day share only to 0.53–0.73 (ChkBh50 1168067); the forward surface-T residual 0.26 K is
   already in the ECCO4 initial state (ChkBh50H 1168467).
26. **Windows over MPI scale: one iteration of N windows costs one window (11-24 to 11-26,
   `adjoint/handoffs/parallelization.md` at `14c43725`).** The 3× slowdown of 1166675 was MPICH_jll's collectives progressing
   only when a rank next calls MPI (ParTime4 1168099: reductions released exactly when rank 0 re-entered MPI);
   `MPIR_CVAR_ASYNC_PROGRESS=1` and `MPI.Init(threadlevel = :multiple)` fix it (ParTime4b 1168552: 2.2 min per
   4-window iteration, J identical to 1166675). Revolve's checkpoint slots allocated once and overwritten
   (`76710bdd`): bit-identical, gradient 120 → 78 s, GC 38 → 1–2 s, host allocation 110 → 0.6 GiB, iteration
   2.2 → 1.5 min (ParSlot1 1170932); 4 windows 1.55–1.73 min (ParSlot4 1170933). No cheap compile sharing: XLA's
   kernel cache saves nothing and reuses a wrong kernel (`CUDA_ERROR_ILLEGAL_INSTRUCTION`, ParKc2 1168843);
   Reactant's `persistent_kernel_cache_enabled` sets a removed XLA option (Reactant.jl #3845).
27. **Sharding needs Reactant's IFRT runtime (11-25).** The sharded 2° build fails in `set_bottom_height!` with
   a `TypeError` from a broadcast between views of sharded PJRT arrays (LS6 ParShard2 3612502), and
   `copyto!(::ConcretePJRTArray, ::Array)` writes a host array into the first shard's buffer only, corrupting
   memory; Oceananigans' `set!` and checkpoint restore make that call (Reactant.jl #3844). With
   `xla_runtime = "IFRT"` both are correct, including the failing build step (CPU, two virtual devices).
   Environment `adjoint/ifrt` (same packages, the preference added). Single-device 8-step reference on two A100s:
   J 24.1308164238 Sv, gradient compile 26.5 min. Under IFRT the sharded build still fails, and the gradient call
   is ~4× slower (11-26, `adjoint/handoffs/parallelization.md` at `14c43725`). Two processes on two Vista nodes (ParShardV
   1171559): `copyto!(::ConcreteIFRTArray, ::Array)` puts the host array on the mesh's first device, which the
   other process cannot address (`regularize_fold_metrics!`). One process with two A100s (ParShardI 3615047): the
   first kernel on the sharded grid, `compute_numerical_heights!`, receives one field by two paths and needs a
   reshard, which Reactant does not implement (`codegen_unflatten_aliased_args!`, `TODO(#2234)`). Single device
   under IFRT: J and gradients identical to PJRT, compile times the same, gradient 82.8 s against 18.9 s (LS6)
   and 81.7 against 27 s (Vista).
28. **Smoothed flux controls make the flux gradients as smooth as the stress's (11-26,
   `adjoint/handoffs/checkerboard.md` at `74d7eb5c`).** Controls c with Q = Q₀ + S c, so ∂J/∂c = Sᵀ ∂J/∂Q; S is `passes`
   passes of a 1-2-1 average in i (periodic) and then in j, over wet–wet edges only, closed at the southern
   boundary and the fold (`smooth_flux_controls`, `flux_smoothing_passes`, `1bc70878`). Dot test
   ⟨S x, y⟩ = ⟨x, Sᵀ y⟩ to ≤ 5.5e-15 (CPU, 2° and 1° masks). Grid-scale share of the heat-flux sensitivity, raw /
   1 pass / 2 passes against stress-x: 2° 14 days (1167068) 0.58–0.96 / 0.24–0.56 / 0.12–0.31 against
   0.28–0.84; 1° 90 days (1161433) 0.17–0.92 / 0.07–0.52 / 0.04–0.29 against 0.06–0.45. GPU check, 1 pass
   (ChkSmooth 1171615): FD / adjoint 0.86 ± 0.02 over 6 octaves for one smoothed cell, whose S d reaches a row of
   convecting columns (the raw cell, in stable columns, gave 0.999); along white heat- and freshwater-flux
   directions the central differences do not converge (5× spread over h), so those two say nothing. The accuracy
   limit is the frozen-CATKE adjoint in convecting columns (findings 24–25), with or without S.
29. **J(κ) has a derivative at h ≥ 0.0125; the frozen adjoint is 0.25–0.6 of it in κ_skew (11-27).** Twin
   misfit surfaces (truth 1000, 1000; frozen mixing and buoyancy gradients, upwind3) on a 17 × 17 log grid from 250
   to 4000 m² s⁻¹ and on cuts through 600, 600 in log steps of 0.0125, by forward windows (`scan` stage of
   `calibrate.jl`; KapScan14 1172435, KapScan90 1172436). The grid minimum is the truth; the surface is a bowl,
   steeper above the truth than below. At 600, 600, central differences of ∂J/∂log κ_skew agree within ±10 % from
   h = 0.0125 to 0.35: −1.39e4 to −1.67e4 (14 days), −1.88e5 to −2.27e5 (90 days); one-step slopes scatter ±30 %
   (14 days) and ±50 % (90 days), so the roughness is below h ≈ 0.01, not 0.2 as finding 22 read it. Adjoint /
   central difference for κ_skew 0.35–0.42 (14 days) and 0.31–0.37 (90 days), steady over h. κ_symmetric: 90 days
   0.57–0.90 (settling at 0.82–0.90 for h ≥ 0.1); 14 days its slope is 1 % of κ_skew's and rough, with the
   adjoint's sign wrong. At the other points (against the nearest grid node, h = 0.17–0.35): κ_skew 0.25–0.6,
   κ_symmetric 0.6–0.9, signs right. The bias differs per component, so the frozen gradient points in a rotated
   direction and its zero is not J's minimum away from a twin. Cost per gradient: adjoint 17 s (14 days) and
   93 s (90 days); central differences with 4 forward windows 6 s and 36 s.
30. **The flux sensitivities' grid-scale structure is the section, the boundary paths, and a row-to-row stripe in
   convecting columns at 2° and 1° (11-27).** Alternation is flagged by 5 × 5-window lag-1 correlations (ρy < −0.4
   alternates in rows, ρx < −0.4 in columns, both a checker) where the local energy is in the Atlantic's top 40 %;
   the 2 × 2 share (finding 23) scores a single spike like noise and cannot tell the two apart. 2° 14 days, frozen
   CATKE (1167068): 334 heat-flux cells alternate in rows, 1 in columns, 3 as a checker; of the slice-summed
   heat-flux energy, 7 % is in the staircase corners, 23 % in the section line's dipole, 55 % in the coastal end
   cells and 13 % in convecting columns. A 3° Hann band-averaged AMOC (`BandOverturningStrength`, `section_width`,
   prototype; 1174907, J 15.02 against 15.56 Sv) removes the corners (0.00) and halves the line (0.11) but raises
   the ends to 0.78 and the 22–32°N share (0.75, 0.84 → 0.83, 0.87); the row stripe away from the section is
   unchanged. Atlantic beyond 5° of the section, heat flux by slice: ρy −0.30, −0.48 (2° 14 days); +0.04 to −0.18
   (2° 90 days from 1993-01, upwind3); +0.66 to +0.44 (1° 1161433, same window and objective). At 1° the corners and
   coastal ends hold 91 % of the last slice's heat-flux energy: the Florida Straits and the Gulf Stream to 42°N, and
   the African coast to the equator and the Gulf of Guinea (Jan, Feb slices), one or two cells wide. The basin
   average hides the 1° stripe: in 60–10°W, 30–65°N per unit area (the lead figure's region; 81 % of the cells
   convect), heat-flux ρy −0.37, −0.30, −0.01 at leads 31, 59, 90 days with ρx +0.58 to +0.67, share 0.62–0.78,
   91–98 % of the box's energy in convecting columns, 1–4 % of the Atlantic energy at 4–19 % of its peak;
   freshwater flux likewise, weaker (ρy −0.26 to +0.36). Through S (finding 28) the box's share is 0.22–0.24
   (1 pass) and 0.11–0.12 (2 passes), ρy +0.66 and +0.86. So the stripe sits where the frozen-CATKE adjoint is
   biased (findings 24–25), at both resolutions; S takes it out of the controls without changing that bias.
   Unexplained, 1° only: a column-to-column stripe at 5–24°N, 20–45°W, west of the African coastal column in the
   Mar and Apr slices (~10 % of the coastal peak; ρx −0.33 beyond 5° of the section).
31. **Along smoothed regional flux directions the frozen-CATKE adjoint is within the finite differences' noise,
   ±5–25 %, convecting columns included (11-27).** 1° 90 days (1161433's window and gradient), 2 passes of S:
   central differences along the gradient restricted to a box and to convecting columns (mean unstable
   interfaces ≥ 1 over days 0–90) or stable ones (none), moved through S (`region_directions.jl`, ChkFDSm2
   1175918, six halvings of h). FD / adjoint, central: heat flux in convecting columns 30–70°N 1.04, 1.04 at
   h₀/4 and h₀/8 (0.92–1.46 over the six); heat flux in stable columns 18–70°N 1.03 at the smallest h, 1.16–3.1
   above it; Labrador Sea (65–45°W, 50–66°N) 0.98 at the smallest h, its backward differences 1.00–1.07 at every
   h; eastern subpolar gyre (45–10°W, 45–65°N) 0.89–1.23 with one-sided 0.2–2.3, not converged; freshwater flux
   in convecting columns 0.99, 0.94, 0.89 at h₀/2 to h₀/8; in stable columns 0.93 at the smallest h, 1.08–3.5
   above. The scatter is discrete, not curvature: single perturbed runs land 1e-4 to 4e-3 Sv off the linear
   response, of either sign and at no consistent h (in the stable directions at every h but the smallest), the
   live forward model's CATKE switches (finding 24), as large as the response at the small steps. So the 2× of
   finding 25 (grid-scale parts of convecting blocks) and the 0.86 of finding 28 (one smoothed cell) do not show
   along region-wide smoothed directions, to the noise's ±5–10 % (heat and freshwater in convecting columns,
   Labrador) and ±25 % (eastern subpolar gyre).
32. **A reverse step needs ~11 kB of device memory per cell; 0.5° fits one GH200 at Nz = 20, not at Nz = 40
   (11-27).** `memory_probe.jl` (`789c085b`): ECCO4 prescribed fluxes, upwind3, frozen mixing and buoyancy
   gradients, a collection before every compiled call. Reverse-step working set above model, shadow and forcing:
   2° 2.12 GiB (1174929), 1° 13.15 GiB (1174928), 0.5° Nz = 20 57.33 GiB (1174926; peak 62.30 of the 71.34 GiB
   XLA pool), i.e. 10.5, 10.9, 11.9 kB per cell. 0.5° Nz = 40 (1174927) asks for one 102.94 GiB buffer in the
   reverse step and fails (`RESOURCE_EXHAUSTED`), more than the GH200's 96 GB. Checkpoint (host copy, 55
   arrays) 0.12, 0.62, 2.33, 3.61 GiB; the node has ~100 GiB free, so ~30 slots at 0.5° Nz = 20. Thunk compile
   12.2–12.9 min at Nz = 20 for every grid, 21.0 min at Nz = 40; build 6.1–6.4 min. The probe's step times are
   not valid (no synchronization: 0.02 and 0.04 s at every size). In a gradient, the half-pool collection
   (`collect_device_garbage`) leaves up to ~36 GiB of garbage, so at 0.5° Nz = 20 it would have to collect
   before every reverse step.
33. **At 0.5° Δt = 2 h runs 90 days; 3 h is NaN within 10 days (11-28).** Forward health, 720 × 360, ECCO4,
   upwind3, 90 days from 1993-01, barotropic substep 36 s (Δt / substeps 3600/100, 7200/200, 10800/300). Nz = 20:
   1 h (1174921) and 2 h (1174922) finish, J on day 90 15.65 and 15.56 Sv, SST rms 1.26 and 1.31 K; 3 h (1174920)
   NaN between days 8 and 9. Nz = 40: 1 h (1174924) and 2 h (1174925) finish, J 15.82 and 15.78 Sv, SST rms
   2.30 and 2.32 K; 3 h (1174923) NaN between days 9 and 10. The 3 h runs fail on the explicit vertical
   advection: daily maximum |w| Δt / Δz 2.28 (day 4, 18°E 36°N) at Nz = 20 and 2.84 (day 9, 38°E 36°S) at
   Nz = 40. At 2 h the daily maxima are 1.44 (Nz = 20, day 4, 18°E 36°N; otherwise < 0.5) and 0.67 (Nz = 40,
   day 1); daily snapshots, so instantaneous peaks may be higher. Horizontal CFL ≤ 0.29. Same day-1 transient
   as at 1° (J ~30 Sv). Wall time per 90 days with daily diagnostics: Nz = 20 11.1 min (1 h), 8.7 min (2 h);
   Nz = 40 20.2 and 15.7 min.
34. **The 0.5° 8-step frozen gradient runs on one GH200 and agrees with secants to 0.3 % (11-29).** 720 × 360 × 20,
   ECCO4, upwind3, frozen mixing and buoyancy gradients, Δt = 2 h (200 substeps), 8 steps on 3 checkpoints
   (`ecco4_halfdegree_nz20_8step_upwind3_frozen_checkpointed.json`). Build 3.5 min, primal compile 4.2 min,
   gradient compile 10.9 min; first evaluation 36.5–40.1 s, repeat 19.4–19.6 s (identical), J 22.9200 Sv equal to
   the primal window's to 3.5e-12, max|g| 0.4447 Sv per N m⁻², shadow census 0 of 11 non-finite. With XLA's
   default pool (0.75 of the GPU, 71.34 GiB), 1177633 ran out of memory at the Taylor check's first evaluation, on
   one 60.91 GiB allocation (the reverse step's temporaries; 57.33 GiB at 100 substeps in finding 32), after two
   evaluations had fit: the pool's other ~10 GiB was presumably fragmented. With `gpu_memory_fraction` 0.9
   (1178569; nvidia-smi 88–92 GiB reserved) every evaluation fits. Taylor along the stress gradient: gᵀd 6.4735,
   secants Δf/h 6.4935, 6.4941, 6.5016, 6.5103, 6.5345, 6.4997 at h = 0.1 / 2ⁱ (0.31–0.94 % above gᵀd). The
   remainder halves with h at the two largest h (first order, a gradient bias of ~0.3 %, the frozen mixing and
   gradients' as in finding 16), then reaches the noise in J; the extrapolated slope 6.652 (2.8 %) and the
   MISMATCH verdict are the small-h criterion, and the job is FAILED for that `@test` only. One direction tested.
35. **Ocean coupled to thermodynamic sea ice: the 2-step gradient of ice volume is exact (11-28).** Stage S1 of
   the differentiable ocean–sea-ice model (`src/ocean_sea_ice_model.jl`, config key `sea_ice`). Simone's forward
   OMIP ice (`build_sea_ice` in `src/omip_simulation.jl`) without dynamics, advection and snow: ClimaSeaIce 0.7.3
   slab thermodynamics, conductivity 2, salinity 4, h and ℵ from ECCO4 at `initial_date`; JRA55 atmosphere, NCAR
   bulk fluxes with 5 fixed iterations for the atmosphere–ice solver, `SeaIceAlbedo`, `OceanSeaIceModel`. Objective
   `SeaIceVolume` (northern hemisphere, 10³ km³). 2° × 20 levels, Δt = 2 h, upwind3, nothing frozen, 2 steps on 2
   checkpoints (`sea_ice_thermodynamic_nz20_2step_checkpointed.json`, 1178719): compile 19.2 min, gradient 48.7 s
   then 0.78 s, repeat identical (max|Δg| 1.7e-21), J 18.2366, max|g| 4.519e-5 per m s⁻¹, 0 of 14 shadows
   non-finite, ocean and all atmosphere and radiation shadows non-zero. Taylor along the 10-m wind gradient:
   finite-difference slope 1.21151306e-4, adjoint 1.21151265e-4 (3.3e-7), remainder rate ≈ 4: VERIFIED. Reactant
   primal against the CPU twin 1.08e-6 (1178716); not compared with the ocean-only residual. What it took:
   - ClimaSeaIce has no Reactant extension: its `time_step!` is overridden for a traced clock (tendencies, ice
     thermodynamics, `tick!`, `update_state!`; TODO upstream), and the ice clock and fields join the snapshot.
   - The frazil heat flux reads the ice simulation's Δt (`sea_ice_ocean_fluxes.jl`), which Reactant's compiled
     `time_step!(sim, Δt)` does not store: with the 5-min default the primal was 18.5716 against 18.2366 on the
     CPU (1178565). `sea_ice_simulation` now gets the model's Δt (`af7fbc20`). The forward `build_sea_ice` also
     leaves the default, which on the CPU affects only the first flux evaluation.
   - The fused window (`build_gradient`, one traced loop) does not compile with ice: MLIR pipeline "all" fails
     with `operand #0 does not dominate this use` on an `enzyme.get` of a `tensor<1x76x196xf64>` gradient in the
     window's `traced_while` (1178565, 1178716). The per-step checkpointed gradient compiles. No MWE yet.
   - `update_state!` is not idempotent with a fixed-iteration flux solver (the skin temperature is its first
     guess), so a restore refreshes ice, coupler and ocean diagnostics in that order (`refresh_diagnostics!`).
   Not tested: more than 2 steps, any control but the winds, the southern hemisphere, the adjoint's growth
   through freezing and melting switches.
36. **With thermodynamic ice the 14-day frozen adjoint is bounded (11-29).** Finding 35's model, 168 steps from
   1993-01 on 14 checkpoints, upwind3, CATKE and buoyancy gradients frozen, northern ice volume at the window's
   end (`sea_ice_thermodynamic_nz20_14day_upwind3_frozen.json`, 1179928): build 9.9 min, compile 14.0 min,
   gradient 62.9 s; J 20.9570 (18.1949 initially), max|g| 3.445e-5 per m s⁻¹, 0 of 14 shadows non-finite, no
   non-finite trace entry. Trace every 12 steps (ice shadows included since `323eee95`): ocean adjoint flat
   (T ≤ 2.6e-2, S ≤ 2.7e-3, u, v ≤ 9.2e-4, Gⁿ ≤ 0.15); ice thickness shadow 0.083–0.090 throughout; top surface
   temperature ≤ 1.1e-5. The concentration shadow is 0.24–0.29 back to step 72, then rises to 0.62, 1.8, 3.5,
   4.5, 5.2 and 8.5 at steps 60, 48, 36, 24, 12 and 0, with its largest entry at (150, 56) at step 0: ×30 in
   five days, in ℵ only. Not explained; not Taylor-checked (frozen); no CPU twin for this window. The job ran
   with the uncommitted `split_stages` refactor of `checkpointed_gradient.jl` in the checkout, `split_stages`
   off.
37. **Reversing each RK3 stage on its own halves the reverse working set; 0.5° Nz = 40 fits one GH200 (11-29).**
   The 0.5° 90-day trace (1178767, pool 0.9) ran out of device memory after 21 min on one 60.89 GiB reverse-step
   buffer: the BFC map held live buffers near 70 % and 91–99 % of the 86 GiB pool, so no free run reached 61 GiB.
   Reactant's GPU client sets only `preallocate` and `memory_fraction` (Enzyme-JAX `ReactantExtra/API.cpp`), so the
   allocator cannot be changed. `split_stages` (config key) compiles `time_step_stage!` and its reverse pass
   for each of the three stages and runs Revolve over 3 × steps pieces; a stage restarts from the fields cached at
   tⁿ, so stage s > 1 recovers tⁿ from the clock as `clock.time - Δt / β[s - 1]`. On the CPU (2°, Kaimon) six
   stages give two `time_step!`s exactly (u, v, T, S, η, time, iteration). 2° 8-step frozen twin, unsplit
   (1179887) against split (1180170): J differs by 3.3e-12, gradients by ≤ 2.2e-12 relative (u 1.9e-13 of 3.74,
   freshwater 4.1e-11 of 18.5), the 195 trace maxima by ≤ 3.0e-13 at the same cells, Taylor rows identical to
   seven digits (rel_err 8.139e-4, VERIFIED in both). Split costs: compile 15.6 against 13.0 min, repeat 2.07
   against 1.78 s (more pieces to recompute on 3 checkpoints). 0.5° probes, Δt = 2 h, 200 substeps, default
   71.34 GiB pool (`memory_probe_ecco4_halfdegree_nz{20,40}_split_stages.json`): reverse working set 26.44 GiB at
   Nz = 20 (1180171, peak 31.42; unsplit ~61 GiB, finding 34) and 42.79 GiB at Nz = 40 (1180172, peak 50.40;
   unsplit 102.9 GiB at 100 substeps, finding 32), 5.5 and 4.4 kB per cell. Synchronized step times: forward
   0.09 and 0.17 s, reverse (three stages) 0.51 and 0.96 s; compile 14.2 and 22.9 min. The first split jobs
   (1179888–90) failed on calling the compiled stages without their `Val` argument.
38. **The 14-day frozen ice-volume wind gradient against the full model: right sign everywhere; exact to a few
   percent over the ice pack and the Fram Strait edge, 20–40 % high where the ocean is open (11-29).** 1180381
   (`IceFDreg`, `68b1a21f`): central differences of the 14-day forward window (1.1 s each, J equal to the gradient
   run's to 1.7e-16) along 1 m s⁻¹ more wind speed (unit vectors along the local wind) in six regions, h for 1, ½,
   ¼, ⅛ m s⁻¹, against gᵀd of 1179928's frozen gradient. Central difference ÷ gᵀd:
   central Arctic (north of 83°N) days 0–4: 0.97, 0.98, 0.97, 0.96 (gᵀd > 0); days 9–14: 0.89, 0.96, 1.00, 1.00
   (gᵀd < 0); Fram Strait and Greenland Sea (15°W–25°E, 72–82°N): 0.98, 0.98, 1.00, 0.96 (gᵀd < 0); Barents
   (30–60°E, 68–78°N): 0.75, 0.74, 0.74, 0.78; Labrador Sea and Baffin Bay: 0.62, 0.63, 0.80, 0.58; north of
   45°N: 0.15, 0.76, 0.79, 0.81. The early over-ice sensitivity, where the ice-concentration adjoint grows ×30
   (finding 36), is therefore real in aggregate, and so is the sign change after day 9. The bias is steady in h,
   not noise, in Barents and north of 45°N, and noisier in the Labrador box (one-sided differences differ by up
   to 10× at the smallest h: a switch). First guess, the frozen CATKE (stronger wind deepens open-water mixing),
   is ruled out by finding 39.
39. **Over open water the ice-volume response to wind is weaker than its derivative; freezing CATKE is not why
   (11-30).** 7-day (84-step) twins from 1993-01 with the same forward model: frozen CATKE and buoyancy gradients
   (1180941) and nothing frozen (1180816, the TKE shadow non-zero); both J 19.6641, max|g| 4.02e-5 and 4.04e-5,
   0 of 14 shadows non-finite, compile 14.3 and 19.2 min, gradient 57 and 59 s. Along six regional wind-speed
   directions (gᵀd computed in Kaimon from the CPU model's winds, equal to the GPU run's printed gᵀd to all eight
   digits) the frozen gradient is 0.98–1.04 of the unfrozen. Central differences of the full model (1180940;
   h for 1, ½, ¼, ⅛ m s⁻¹) ÷ the unfrozen gᵀd: central Arctic days 0–3 0.97, 0.97, 0.96, 0.93; Barents 0.82, 0.79,
   0.82, 0.96; Fram Strait and Greenland Sea 0.90, 0.96, 1.05, 0.87; Labrador and Baffin 0.76, 0.74, 0.85, 0.67;
   north of 45°N 0.83, 0.87, 0.88, 0.88 (central Arctic days 4–7: gᵀd 1.2e-7, ratios 0.9–1.6, no signal). So the
   open-water shortfall is in the forward map, not the adjoint's freezing: the response to ⅛–1 m s⁻¹ is 12–35 %
   below the local derivative there (threshold processes: freezing at T_f, ℵ bounds). For wind errors of
   0.5–0.9 m s⁻¹ (Fenty and Heimbach's prior) the linear prediction overstates the open-water ice response by
   ~20 %; over the pack it holds to a few percent. Small-h scan (1181054, 1/16–1/512 m s⁻¹, four regions): rows
   whose two one-sided differences are mirror images match the unfrozen gᵀd to 0.04–0.2 % (Barents at 1/256 and
   1/512 m s⁻¹: 0.998, 1.000; central Arctic at 1/32 and 1/128: 0.998, 0.999); the other rows carry jumps of
   1–5 × 10⁻⁵ (10³ km³, ~0.01–0.05 km³, 5e-7 to 2.5e-6 of J) that do not scale with h, so J is piecewise smooth
   (thermodynamic switches: thin-ice cutoff, ℵ bounds, freezing onset). The adjoint is the exact derivative of
   the smooth pieces; at ⅛–1 m s⁻¹ the response sums many jumps, which over open water lower it by 12–35 %.
40. **The 0.5° 90-day frozen adjoint is bounded (11-30).** 1180253: 720 × 360 × 20, ECCO4, upwind3, frozen mixing
   and buoyancy gradients, Δt = 2 h (200 substeps), 1080 steps from 1993-01 on 24 checkpoints with `split_stages`,
   AMOC averaged over the last 30 days, pool 0.9 (`ecco4_halfdegree_nz20_90day_upwind3_frozen_trace.json`). Build
   3.5 min, compile 14.7 min, one gradient 2308 s (38.5 min, first call). J 16.8927 Sv, max|g| 0.437 Sv per N m⁻²,
   0 of 11 shadows non-finite, no non-finite trace entry. Prognostic adjoint (max over u, v, T, S, η, traced every
   12 steps): 29 at the last step, 116–324 at the daily-sampled steps back to day 0 (143 there), peak 367 in S at
   step 840 (day 70, 338°E 10°N, surface; T 101 in the same cell); u, v ≤ 31 at 343–344°E 26°N, levels 8–9 (day
   59); Gⁿ.u, Gⁿ.v ≤ 1.1e4 at the seed's step (289°E 26°N, surface). The same size and region as at 1° (finding
   19: peak 7.2e2, S in the subtropical North Atlantic near 343°E 26°N). Not Taylor-checked.
41. **Labrador Sea and Baffin Bay ice area after 30 days of thermodynamic ice: sensitive to the top 30 m only, not
   to the Irminger Water layer (11-30).** 1180942 (`labrador_ice_area_nz20_30day_upwind3_frozen.json`): 2°, from
   ECCO4 1993-01, repeat-year JRA55, 360 steps on 19 checkpoints, frozen; compile 14.2 min, gradient 82.9 s, 0 of 14
   shadows non-finite. Reduced on LS6 (3625466, `reduce_labrador_ice_area_30day.json`). The box's ice area grows
   1.24 → 2.00 × 10⁶ km², 92 % of its 2.17 × 10⁶ km² of ocean (Fenty and Heimbach's 1996/97 maximum over their
   domain: 1.31 × 10⁶ km²): without ice motion nothing converges into warm water to melt, so the box fills.
   ∂A/∂T₀ summed over the region (km² per K, per level): −27.6 at 10 m, −19.4 at 31 m, −1.1 at 57 m, |·| ≤ 0.04
   at 130–530 m, +0.1 to +1.3 below 1000 m; largest cells in northern Baffin Bay (72–76°N, 60–76°W, surface
   −1.8 °C, S 32–33), the Labrador Sea edge near zero. ∂A/∂S₀ negative through the upper 180 m (−18 to −30 per
   level, about −130 km² per g/kg in total; fresher, more ice, the direction of their preconditioning result),
   ≈ 0 at 200–500 m. ∂A/∂h₀ −965 km² per m, ∂A/∂ℵ₀ +1.3 × 10⁴ km² per unit; air temperature over the 30 days
   −2.3 × 10³ km² per K (a 2 °C bias, their prior: −0.2 % of A). So this model has no route from the subsurface
   heat to the ice edge within a month, which is their mechanism (ice converging on Irminger Water); expected
   without advection (their question 1). Next for the comparison: ice advection (S2), and an objective that
   does not saturate (the ice edge or the area south of the front, at their quasi-equilibrium date).
42. **The gradient costs 8–10 forward windows at 2° and 16–19 at 0.5°, nearly flat in window length; the device
   need does not grow with the window and the host holds the checkpoints (11-30).** `gradient_benchmark.jl`
   (`b56ae6ff`): ECCO4, upwind3, frozen mixing and buoyancy gradients, Δt = 2 h, AMOC averaged over the last day,
   windows of 1, 7, 30 and 90 days from 1993-01, repeat-call times; the forward window steps whole steps with the
   same thunks. Gradient ÷ forward window: 2° on 24 checkpoints (1180569, 1181135–37) 7.7, 8.2, 8.6, 8.3 (forward
   0.12, 0.75, 3.0, 9.9 s); 2° on one checkpoint per day (1181138–41) 10.0, 8.5, 9.0, 8.3; 0.5° Nz = 20,
   `split_stages`, 24 checkpoints (1181142–45) 16.4, 17.0, 18.2, 18.7 (forward 1.16, 8.5, 34.8, 105 s; gradient
   19.0, 144, 635, 1969 s). Pieces, synchronized: 2° step 0.012 s, reverse 0.026 s, store and restore 0.012 s;
   0.5° step 0.091 s, stage 0.034 s, reverse stage 0.17 s, store 0.175 s and restore 0.166 s of 2.33 GiB
   (13–14 GiB/s). Revolve's action counts times these predict every gradient to within 10 % (0.5° 90 days: 1873 of
   1969 s), split there as reverse passes 28 %, restores 27 %, stores 23 %, recomputed stages 17 % (2.99 per piece),
   other 5 %. So host copies are half the 0.5° gradient (a quarter at 2°), a reverse pass alone costs 5.6 forward
   steps at 0.5° and 2.2 at 2°, and the only window dependence is Revolve's recomputation (1.3 to 3.0 forward pieces
   per piece on 24 checkpoints). Device memory: XLA's peak rises with the window (2°: 2.8, 6.2, 20.5, 37.8 GiB;
   0.5°: 39.8, 61.0, 60.9, 60.9 GiB) but follows the collection policy, not need: the 2° 90-day forward window alone
   reaches 35.9 GiB, the half-pool collection point. The need, the peak of the pieces with a collection before each,
   is 2.4 GiB at 2° and 31.4 GiB at 0.5° (2.5 GiB live, the rest the reverse stage's temporaries); every window runs
   the same compiled pieces on the same model, so it does not depend on the window. Host max RSS: 2° 17.7–19.4 GiB
   on 24 checkpoints whatever the window, 16.6, 17.2, 20.1, 27.4 GiB on 1, 7, 30, 90 (0.12 GiB each); 0.5° 77–80 GiB
   on 24 (2.33 GiB each, 56 GiB). The gradient's J equals the forward window's to the printed digits except at 0.5°
   over 30 and 90 days (6e-8 and 3.8e-6 relative), where the gradient steps by separately compiled stages.
43. **Free-drift ice: ClimaSeaIce's free drift has NaN derivatives; ours does not, with the same values (12-01, CPU,
   Kaimon).** Stage S2. ClimaSeaIce 0.7.3 cannot step a bare `StressBalanceFreeDrift` (MethodError in
   `prognostic_fields`). As a `SeaIceMomentumEquation` (explicit solver, no rheology, `minimum_concentration = 2` so
   every ice face drifts), an Enzyme gradient of one momentum step on a 6 × 5 grid is NaN in 57 of 120 entries: in
   every ice-free cell (the discarded dynamic velocity divides by zero mass) and where the top stress is zero (√|τ|).
   The coupler adds two more once the ice moves: the drag's |uₒ - u| on land and the friction velocity (τ²)^¼ where
   τ = 0. `FreeDriftSolver` and `NonsingularSemiImplicitStress` (`sea_ice_free_drift.jl`) and the friction velocity
   take the roots of a positive stand-in there: velocities bit-identical to ClimaSeaIce's, gradient finite, ∂u/∂τ
   = −½/√(ρC|τ|) and ∂u/∂uₒ = 1 on ice faces (0 at τ = 0, where the true derivative is infinite). 2° CPU twin from
   ECCO4 1993-01, 2 steps: ice volume 18.1949 → 18.2234 (18.2366 without motion), ice speed on cells with ℵ > 0.15
   (660 cells) 0.019, 0.15, 0.38, 0.78 m s⁻¹ at the 10th, 50th, 90th percentiles and maximum (no rheology, so fast),
   ice–ocean stress ≤ 2.2 N m⁻², nothing non-finite. Restores are deterministic; a step after
   `restore_state!` + `refresh_diagnostics!` differs from the continued step (ice thickness 0.05 m, ocean T 1.4e-3 K)
   because the refresh is not idempotent (fixed-iteration skin temperature, frazil heat), as in S1. The checkpointed
   gradient is unaffected: Revolve restores every device array, and the refresh runs only at the window's start, in
   the primal and the gradient alike. On CPU, `snapshot_state` aliases the live arrays (copy it before stepping).
   Vista 1185672 (gh-dev, `sea_ice_free_drift_nz20_2step_checkpointed.json`, incremental remapping): CPU twin 18.2234,
   then the primal step fails to compile, "cannot raise op to stablehlo llvm.intr.trap" in the remapping's quadrature loop
   over a tuple (`incremental_remapping.jl:320`, `:360`; unrolled it would not trap, but the job runs at -O0). The ice
   is advected by `UpwindBiased(order = 1)` in flux form instead (CPU twin 18.2232, nothing non-finite). Its
   `ifelse(ℵᶠ > 0, 𝓋ᶠ / ℵᶠ, 0)` and ClimaSeaIce's `h = 𝓋 / ℵ` divide by zero in discarded branches, which the
   strong-zero reverse mode of the checkpointed gradient absorbs (why S1, with the same division, was finite).
   Vista 1185791 (the same config, upwind, `c4351438`): CPU twin 18.2232; the 2-step gradient compiles in 19.8 min
   and runs in 54.5 s (0.75 s repeated, bit-identical J, max|Δg| 1.7e-21); max|g| 4.5e-5 10³ km³ per m s⁻¹, no NaN or
   Inf in the 14 ocean and forcing shadows; Taylor slope 1.78369961e-4 against gᵀd 1.78369855e-4, rel_err 5.9e-7,
   VERIFIED. The census did not yet include the ice shadows (added in `f7f05b63`).
44. **The 14-day frozen free-drift gradient is finite and bounded but misses the central differences by factors of
   −4 to 5 (12-01).** Stage S2, gates 3 and 4. 1186036 (`sea_ice_free_drift_nz20_14day_upwind3_frozen.json`): build
   10.8 min, compile 15.0 min, gradient 67.4 s; J 19.9354 (S1 20.9570, both from 18.1949); max|g| 2.441e-3 (S1
   3.445e-5), ‖g‖ 5.61e-3 (×14), Σ∂J/∂u −0.0027, Σ∂J/∂v +0.062 (northward wind, more ice); cosine with S1's
   gradient 0.058, its component along S1's direction 0.81 of S1's (LS6 3630065, `reduced_sea_ice_14day_free_drift.jld2`).
   0 of 18 shadows (ice h, ℵ, u, v included) and no trace entry non-finite. Trace: S1's ×30 growth of the ℵ shadow
   is gone (0.21–0.49), but single-cell ℵ spikes at ice-edge cells (rss = max) appear at single traced states and
   are gone by the next: 265 at step 96 (3.6°E, 73°N), 5.4 at 36 (177°E, 56°N), 1.75, 0.93, 0.75 around 330°E,
   54–60°N; presumably ∂(𝓋/ℵ)/∂ℵ = −h/ℵ where ℵ is tiny (not checked). Ocean S and u shadows ×10 S1's; h shadow
   0.076–0.09 as in S1. 1186285 (`sea_ice_free_drift_nz20_14day_upwind3_fd_regions.json`, S1's regions): the central
   differences are clean (linear from 1 to ⅛ m s⁻¹, symmetric) but their ratio to the frozen gᵀd is 0.77–1.04 for
   the central Arctic on days 0–4, −0.35 to −0.41 on days 9–14, 2.6–3.0 Barents, 2.4–2.7 Fram Strait and Greenland
   Sea, 4.7–5.0 Labrador and Baffin, −2.3 to −4.4 north of 45°N (S1: within a few percent over the pack). Gate 2's
   Taylor check does not cover this: upwind advection conserves volume, so 2 steps of drift barely move J. Freezing
   (κu sets the top-cell velocity the ice drifts with) or a wrong derivative in the drift path; 7-day tests
   1186391–3 separate the two.
45. **With the ice in free drift the unfrozen adjoint is exact and freezing CATKE is not (12-02).** 7-day (84-step)
   twins from 1993-01: nothing frozen (1186391; J 19.0030, max|g| 2.53e-4, ‖g‖ 2.73e-3, compile 20.2 min, gradient
   63.6 s) and CATKE and buoyancy gradients frozen (1186392; J 19.0029, max|g| 1.74e-4, ‖g‖ 2.75e-3, 14.5 min, 61.5 s);
   0 of 18 shadows non-finite in both. Taylor along the unfrozen gradient: Δf/h ÷ gᵀd 0.993, 0.995, 1.010 at h = 1,
   ½, ¼, then 0.93–1.09 (J's jumps of ~1e-5); reported MISMATCH (the slope fit), so the job exits 1 after saving.
   Regional central differences (1187771, S1's 7-day regions) ÷ the unfrozen gᵀd at the smallest clean steps:
   central Arctic days 0–3 0.89–1.05, days 4–7 0.99–1.01, Barents 0.99–1.06, Fram Strait and Greenland Sea 0.96–0.98,
   Labrador and Baffin 0.91–0.95, north of 45°N 0.97–1.10. The frozen gᵀd along the same directions (1187866) ÷ the
   unfrozen: 1.75, 0.62, 0.28, 0.57, 0.37, 0.16 (S1: 0.98–1.04), though the whole gradients have cosine 0.957 and norm
   ratio 1.009 (LS6 3631415); the frozen Σ∂J/∂v is 0.031 against 0.048. So finding 44's 14-day misfit is the freezing:
   the drift follows the top-cell ocean velocity, whose wind response goes through CATKE's viscosity. The forward J
   of the frozen setup differs by 4.6e-6 relative (stored buoyancy gradients change the forward at rounding, which
   the thermodynamic switches amplify).
46. **The 14-day unfrozen free-drift adjoint is bounded and matches the central differences in five of six regions
   (12-02).** 1187921 (`sea_ice_free_drift_nz20_14day_upwind3_unfrozen.json`): compile 21.8 min, gradient 73.5 s,
   J 19.9361, max|g| 2.37e-3, 0 of 18 shadows non-finite; against the frozen 14-day gradient cosine 0.979, norm ratio
   1.026, Σ∂J/∂v 0.090 against 0.062 (LS6 3631743). Trace: T 0.023–0.062, S ≤ 0.77, u ≤ 0.015, η ≤ 0.006, ice h
   0.076–0.09, ice u, v ≤ 0.0074; ℵ single-cell edge spikes (370 at step 96); the TKE shadow 370–3400 through the
   window, then 9.3e5 at step 0 (rss 1.35e6) at 303.9°E, 59.2°N, k = 17 (the initial-TKE adjoint, not a control).
   One central-difference row at 1 m s⁻¹ (1187922, the unfrozen forward) ÷ the unfrozen gᵀd: central Arctic days 0–4
   1.02, Barents 0.93, Fram Strait and Greenland Sea 0.99, Labrador and Baffin 1.09, north of 45°N 1.22 (frozen:
   0.77, 2.6, 2.7, 5.0, −3.5). Central Arctic days 9–14: −1.17; the frozen-setup scan (1186285) has both one-sided
   differences negative down to ⅛ m s⁻¹ (slope ≈ −2.6e-6), the unfrozen gᵀd is +2.2e-6 (frozen +7.3e-6), a small
   residual of cancelling terms over the pack. Small-step scan 1188322 (1/16 to 1/512 m s⁻¹, unfrozen forward):
   central differences −3.3e-6, −3.6e-6, −4.6e-6 at 1/16, 1/32, 1/64 m s⁻¹, both one-sided slopes negative (−3.8e-6,
   −2.8e-6 at 1/16); below 1/64 the jumps (1e-5–3e-5 absolute) swamp h gᵀd, and the days 0–4 control scatters
   0.57–1.37 there too. So over days 9–14 the response is negative from 1 down to 1/16 m s⁻¹ and the adjoint is
   positive. Candidate, not checked: in pack cells ClimaSeaIce's dynamic step caps ℵ at 1 under convergence while
   divergence opens refreezing leads, so volume growth is ~max(0, ∇·u) per cell, a kink a finite change crosses in
   many cells. The 1187922 job hit its 1 h limit after printing all six scans.
47. **Gate 5: the Labrador Sea ice-area adjoint with free drift, unfrozen, is finite and bounded but, before day 16,
   is one spurious mode at Flemish Cap (12-02).** 1188774, 1188775 (`labrador_sea_ice_area_free_drift_nz20_{30,75}day_
   upwind3_unfrozen.json`; 65–45°W, 50–66°N, from 1993-01-01): compile 20.1 and 19.4 min, gradient 92.7 and 149.8 s,
   0 of 18 shadows non-finite. Area 0.6426 → 0.6338 (day 30) → 0.5496 × 10⁶ km² (16 March): no saturation, but the
   box loses ice through winter (observed: grows to a March maximum). Reduced on LS6 3634124. Trace: no field grows;
   TKE spikes at the window start (2.7e7 at 30 d, 6.4e6 at 75 d) and step 96. But ∂A/∂T₀, ∂A/∂S₀ and the wind
   gradient are one pattern: two columns at 316°E, 45.5 and 48.2°N, 30–180 m, ∂A/∂T₀ up to ±6.7e6 km² per K per
   cell, ∂A/∂S₀ ±2.6e7 km² per g/kg; 63 % of the wind gradient's norm² is in 50–38°W, 42–50°N. The 75-day gradient is
   the 30-day one × 0.24 (cosine 0.9999 for T₀ and S₀, 0.999 for winds). In the reverse sweep the T shadow jumps from
   0.017 (step 216) to 6.8 (step 192, 316°E 45.5°N, 180 m) and stays there to step 0. Central differences at 1 m s⁻¹
   halved to ⅛ (1189687) ÷ gᵀd: Flemish Cap days 0–15 ≈ 0 (adjoint −4.6e-3, forward changes 1e-4–7e-3 erratic, no
   h scaling), Labrador days 0–15 ≈ 0 (adjoint +6.6e-4), Labrador days 20–30 1.09, 1.31, 0.71, 0.50, north of 40°N
   −0.41 to −0.13; Flemish Cap days 18–30 is below the forward noise. So the adjoint after day 18 is a derivative and
   the jump at days 16–18 is not. Every-step trace (1189826, reduced on LS6 3634759): the mode is born in 4 reverse
   steps, 204 → 200 (day 17), in one cell, 316°E 48.2°N, 130 m (j = 46, k = 16): the T shadow 0.15, 0.98, 11, 110,
   1.5e3 (S likewise, ×6), then relaxes to ≈ 7 by step 196 and stays; the CATKE κc and GM/Redi ϵκR₃₃ shadows grow
   in lockstep (0.063/0.066, 0.63/0.63, 5.0/4.9, 46/45), so the total vertical diffusivity there closes a T → κ → T
   loop of gain ≈ 10 per step. Candidates: the FluxTapering(1e-2) Redi term κ min(S², S_max²), ∂/∂b_z ∝ b_z⁻³ in
   weak stratification, or CATKE's stable length ∝ N⁻¹. Frozen buoyancy gradients (GM/Redi slopes and CATKE's N²),
   CATKE otherwise live (1189889, 1189891; LS6 3635376): far worse, max|g| 3.2e3 (cosine with the unfrozen gradient
   3e-5); the Flemish Cap mode is gone but new ones appear in the Kuroshio (128–152°E, 30–40°N) and the Norwegian Sea
   (9°E 67.8°N, ∂A/∂T₀ 2e10 km² per K), each led by the Jᵇ shadow (to 2.3e10); central differences ≈ 0 against
   gᵀd in every early region and north of 40°N. So not the Redi taper, and not N² alone: CATKE's convective branch,
   whose layer depth w★³ / (Jᵇ − Jʳ + Jᵇᵋ) and entrainment length Cᵉ Jᵉ / (w★ N² + Jᵇᵋ) are regularized only by the
   minimum flux Jᵇᵋ, so ∂/∂Jᵇ is near-singular where the averaged surface buoyancy flux is small; which cells sit
   near the pole changes with a 5e-6 change of the forward. `freeze_convective_flux!` (`ce1b03a5`) stops the
   gradient through Jᵇ and Jʳ; tested alone (1190022, 1190023) and with frozen buoyancy gradients (1190024, 1190026).
   It refutes the hypothesis: alone, nothing changes (max|g| 7.9e-2 against 8.1e-2, the same early central
   differences ≈ 0 against gᵀd, Labrador days 20–30 0.93–1.05 at the two largest steps); with frozen buoyancy
   gradients, worse again (max|g| 1.7e4, north of 40°N gᵀd −35 against a forward change of ~1e-2). Reading: freezing
   N² removes the negative feedback of convective mixing on stratification and keeps the positive one of the TKE
   buoyancy production (−κc N² with N² < 0) in e, so the frozen tangent grows in convecting columns; a partial freeze
   must not cut a feedback loop in half. Also, the early-window forward changes at 1 m s⁻¹ are erratic in h (both
   signs of h raise the area, no scaling) and two compilations of the same forward differ by 3.8e-5 of J with Jᵇ
   frozen: the 30-day area has kinks at that scale, so the 1 m s⁻¹ scans cannot tell a large but valid tangent
   from a wrong one. Small-amplitude scans (1e-2 to 1e-6 m s⁻¹, Flemish Cap and Labrador days 0–15; 1190435): the
   forward changes by 1e-6–4e-4 (×10⁶ km²) at every amplitude down to 1e-6 m s⁻¹, with no h scaling and often the
   same sign for ±h (at 1e-4 m s⁻¹ every +h step lowers the area by 4e-4): jumps from switches that any perturbation
   trips, as in finding 39 but 10–400 times larger. The smooth part rises above them only at h ≥ 0.2 (Flemish Cap,
   1e-2 m s⁻¹), where gᵀd h = −1e-3 to −9e-3 against a response of ~1e-4. So the early adjoint is at least 10–50
   times the smooth response at any amplitude the forward can resolve: either wrong, or the tangent of a loop that
   saturates below 1e-3 m s⁻¹. Either way it is not a usable sensitivity, and days 0–15 need a regularized adjoint.
   User chose freezing CATKE's κc and κe, κu live (`freeze_mixing!((:κc, :κe))`; 1190574, 1190575; LS6 3636005):
   worse. max|g| 0.48 (cosine with the unfrozen gradient 0.002); central differences ≈ 0 against gᵀd at Flemish Cap
   and Labrador days 0–15 as before, and Labrador days 20–30 now 3.6–7.9 (0.5–1.3 unfrozen): the late window's area
   needs κc's response to the state. The mode moves to the East China Sea (∂A/∂T₀ ±2.7e7 km² per K at 132°E 28.2°N,
   31–57 m; wind gradient at 134–139°E 28–32°N) and the western equatorial Pacific (κu shadow 2.3e3 at 128°E 0°N,
   κc 1.3e3), neither of which can reach the Labrador Sea in 30 days. Score of whole-field freezes: N² worse, Jᵇ
   no change, N² + Jᵇ worse, κc + κe worse and spoils the late window. CATKE's tangent has several local loops with
   gain above one; cutting one field globally exposes the next.
   Step-Jacobian power iteration, unfrozen, at states 190, 199–203, 210 (1191565): leading growth 650–3500 per step
   at every state, controls included, and the mode is pure TKE (share of the shadow norm 1.0; T, S, u, v < 1e-9) in
   one near-surface cell (k = 17–18) that moves with the state (167°E 51°S, 93°E 19°N, 41°E 66°S, …). At the window
   start 87 % of active cells hold e < 1e-8, i.e. below CATKE's `minimum_tke` (1e-9) where √max(eᵐⁱⁿ, e) is flat,
   but ~3400 sit between 1e-9 and 1e-6, where the TKE step's implicit term wb⁻ / e and the diffusivities' √e have
   derivatives ∝ 1 / e and ∝ 1 / √e. The trace's e shadow peak (5.5e6) is at Flemish Cap at 130 m, so the T → κc →
   T loop closes through e in such a cell. `freeze_small_tke!` (`3ba34bd9`) holds e constant in derivatives where
   e < threshold, after each TKE step; forward unchanged (Reactant + Enzyme check: zero gradient below, exact above).
   With 1e-6: step Jacobian (1191892), 30-day gradient (1191893) and its regional central differences (1191894).
   Result with 1e-6 (LS6 3642346): max|g| 2.4e-2 (8.1e-2), cosine with the unfrozen gradient 0.956, norm ratio 1 / 3.4:
   the same Flemish Cap mode, weaker (∂A/∂T₀ ≤ 1.1e6 km² per K per cell, 6.7e6 unfrozen); the e shadow still peaks in
   its column (6.4e4 at 316°E 45.5°N, 242 m). Central differences ÷ gᵀd: Labrador days 20–30 1.22, 1.47, 0.79, 0.56
   (kept), Flemish Cap and Labrador days 0–15 still ≈ 0, with gᵀd 15× and 4× smaller (the adjoint now predicts ~30×,
   not ~500×, what the forward shows). Step Jacobian: 203 drops from 993 to 15 per step, 199/201/210 to 230–280, but
   200 and 202 are unchanged: a one-step test starts from an unfrozen eⁿ, so a cell where e rises off the floor keeps
   its eⁿ⁺¹ / eⁿ gain there, which the chained gradient cuts; at 201 the leading mode is Jᵇ (236). The gradient's J
   differs from the forward's f0 by 3.8e-5 whenever a stop-gradient is active (a one-cell switch tripped by rounding).
   Thresholds 1e-5 and 1e-4 (1192451–54): max|g| 1.7e-2 and 3.8e-3. Central differences ÷ gᵀd, Labrador days 20–30:
   1.30, 1.56, 0.84, 0.59 and 1.70, 2.04, 1.10, 0.77 (kept at both; 1e-4 matches the smallest amplitudes best). gᵀd on
   Flemish Cap days 0–15, unfrozen → 1e-6 → 1e-5 → 1e-4: ≈ −4.5e-3, −3.0e-4, +2.9e-5, +1.6e-3; the forward there is
   switch noise, ≲ 1e-5 per unit h. 1e-5 is within ~5× of that bound; 1e-4 flips sign and grows 50×, a new early mode.
   Labrador days 0–15: 1.6e-4, 1.0e-4, −6.8e-5 against ±5e-6. North of 40°N, gᵀd 4–6e-5 has the wrong sign at every
   threshold (forward −4e-6 to −1.2e-5). Reduced (LS6 3642710): 1e-5 is the 1e-6 mode 1.4× weaker (cosine 0.995;
   0.92 with unfrozen); 1e-4 a different one (cosine 0.19 with 1e-5, −0.20 with unfrozen). Both still peak in the same
   Flemish Cap columns (∂A/∂T₀ +4.6e5 and −1.4e6 at 316°E 45.5°N, 57 m). But the e shadow's peak falls to 2.4 (6.4e4 at
   1e-6, 2.7e7 unfrozen), and every shadow decays from mid-window back to step 0 (T: 2.4 at step 168, 0.43 at step 0;
   unfrozen 7.8 and 6.2): with 1e-5 the backward growth is gone; the bounded T/S sensitivity in that column from days
   12–16 remains, which central differences cannot check through the forward's switch noise.
48. **At 0.5° the gradient time is flat from 12 checkpoints up, and the restores are a fixed quarter of it (12-04,
   predicted, not run).** `checkpoint_sweep.jl`: Revolve's action counts for the 0.5° 90-day gradient (3240 pieces)
   times the piece times of 1181145, plus the 96 s that prediction misses on 24 checkpoints. On 4, 6, 8, 12, 17, 24, 30
   checkpoints: 2573, 2189, 2090, 1907, 1949, 1969 (measured), 1977 s. Every reversed piece needs one restore (the
   reverse pass overwrites its input): 3240 restores, 537 s, on any number. A store with its restore (0.34 s) costs
   ten forward stages, so more checkpoints trade recomputation for copies one for one: 12 checkpoints store 1432
   times and recompute 13821 stages, 24 store 2601 and recompute 9685. So 12 checkpoints should cost the same on
   28 GiB of host memory instead of 56. Without the copies: 1121, 1046, 979 s on 12, 17, 24 (finding 42's device
   estimate, 1040 s on 17). Device checkpoints, from Reactant 0.2.309's source (not tried): `copyto!` between two
   device arrays compiles a program on every call, `copy` is a device-to-device buffer copy, so `restore_memory!`
   cannot be reused; compiled calls donate the buffers of the arguments they overwrite (`donated_args = :auto`), so
   a checkpoint has to be a copy; with ~40 GiB of checkpoints the pool is always more than half full and
   `collect_device_garbage` would collect after every forward stage; and the pool fragmentation of findings 34 and
   37 gets more likely. `gradient_benchmark.jl` never saved its `revolve_counts` and `predicted_seconds` (set after
   the last save); fixed.

49. **The 0.5° 90-day frozen adjoint is ~2 % below the central differences; 12 checkpoints run as fast as 24 on
   28 GiB less host memory (12-04).** 1192773: central differences of the 30-day-mean AMOC along 1180253's stress
   gradient (unit direction over u and v), h = 0.4 / 2ⁱ, i = 0…6 (`ecco4_halfdegree_nz20_90day_upwind3_fd.json`).
   f0 16.8927 Sv, 1180253's J to 1.8e-7; gᵀd 6.8243. Central ÷ gᵀd − 1: −21.4, −13.1, −4.6, +0.3, +1.8, +2.1,
   +1.5 % (Δf 2.12 to 0.043 Sv). Down to h = 0.05 the response saturates; below it the ratio stays at +1.5–2.1 %
   instead of falling as h², and jumps in J would grow as 1/h, so the adjoint is ~2 % low along this direction:
   the same sign as at 2° (0.2–0.6 %, finding 16) and for 8 steps at 0.5° (0.3 %, finding 34), larger. The frozen
   mixing and buoyancy gradients are the likely cause (finding 22); not tested. One direction; compile 13 min,
   scan 26 min. 1192774: `gradient_benchmark.jl` on 12 checkpoints (`benchmark_halfdegree_nz20_90day_c12_split.json`):
   gradient 1939.5 s against 1968.7 s on 24 (1181145) and finding 48's 1907 s; forward 105.5 s, ratio 18.38;
   13821 forward stages, 1432 stores, 3240 restores, as finding 48 counted. Host max RSS 49.3 GiB against 77.2;
   device peak 60.6 GiB, unchanged.

50. **The 0.5° 90-day AMOC sensitivity maps have the 1° patterns and magnitudes, with sharper boundary paths
   (12-04).** Lead maps of 1180253 at −31, −59 and −90 days (`plot_lead_sensitivity.jl`,
   `plot_lead_ecco4_halfdegree_nz20_90day_upwind3_frozen{,_smoothed2}.json`), against 1161433's at 1°: every column's
   color ceiling (99.5th percentile, per unit area) is the same power of ten at both resolutions (stress 1e-10 Sv
   N⁻¹, heat 1e-15 Sv W⁻¹, freshwater 1e-9 Sv (kg s⁻¹)⁻¹), and the large-scale signs agree in every panel. The
   unsmoothed flux gradients carry finding 30's row-to-row stripe over the subtropical gyre; two passes of Sᵀ,
   applied offline to the saved gradient (`results/ecco4_adjoint_halfdegree_nz20_90day_upwind3_frozen_smoothed2.jld2`),
   remove it, as at 1°. Not checked against finite differences beyond finding 49's stress direction.

## Tooling added

| File | Purpose |
|---|---|
| `compile_attribution.jl` + `mlir_diagnostics.jl` | Model build by stage; per window variant (`fluxes`, `ocean`, `coupled`) and mode, the MLIR stage vs XLA stage, Julia compile inside each, op histogram and largest tensor types; switches `pass_timing`, `dump_stages`, `excluded_passes`, `xla_debug_options` |
| `pass_bisect.jl` | Runs Reactant's `all` pipeline on a dumped module in named segments (`pipeline`, `patterns: [i, j]`, `patterns_except`, `patterns_split`, per-segment `module` restart) with time and op count per segment |
| `test_omip_adjoint.jl` | Stages `cpu`, `primal`, `gradient`; config keys `excluded_passes`, `while_unroll_threshold` |
| `omip_adjoint.slurm` | One script for Vista and LS6; `SCRIPT=` and `CONFIG=` select the run |
| Session scratch (not in the repo) | `hlo_census.py`, `while_state.py`, `while_sample.py`: computation output bytes, while-state histograms and body classification on an XLA HLO text dump |
| `src/checkpointed_gradient.jl` | Revolve sweep of the compiled step and reverse-step thunks; objective averaged over the last `average_steps`; optional adjoint damping |
| `src/prescribed_flux_ocean.jl` | ECCO4 prescribed-flux ocean, `ecco_adjoint_setup` (`start_date`, `n_months`, closure and advection options) |
| `src/adjoint_damping.jl`, `test_adjoint_damping.jl` | `AdjointDamping`: forward damping step D on scratch fields, its transpose by Enzyme after each reverse step; forward check and dot-product test |
| `forward_health.jl`, `plot_forward_health.jl`, `plot_convection_vs_adjoint.jl` | Forward diagnostics of an adjoint window (CFL, grid-scale noise, unstable columns, κ, SST against ECCO4) and their maps |
| `perturbation_growth.jl` | Twin forward runs: growth of ε × noise added to T |
| `step_jacobian` stage (`src/step_jacobian.jl`, configs `jacobian_steps`, `jacobian_iterations`) | Power iteration of one step's reverse pass at fixed states of the window: leading growth per step, per-field summaries per iteration, final shadow u, v, T, S |
| `frozen_buoyancy_gradients` config key (`src/frozen_mixing.jl`, `freeze_buoyancy_gradients!`; `materialize_buoyancy_gradients` keyword of the setups) | Stores the buoyancy gradients and holds them constant in derivatives: GM/Redi slopes, tapers and N² frozen like CATKE's diffusivities |
| `buoyancy_gradient_check.jl` (config `buoyancy_gradient_check_jan1993.json`) | CPU: stored against inline buoyancy gradients at every stencil index (interior and halos), then both models stepped side by side with per-step u, v, T, S, η differences |
| `AdjointTrace` (`src/adjoint_trace.jl`, config `adjoint_trace_every`) | Per-field summaries of the ocean adjoint (largest finite entry and its indices, root sum of squares, non-finite count) every N reversed steps, saved as `adjoint_trace` |
| `reduce_gradients.jl`, `omip_cpu.slurm`, `plots/` | Reduction on LS6 CPU nodes; plots locally (`plot_lead_sensitivity.jl`, Pillar maps) |
| `grid_scale_share.jl`, `grid_scale_directions.jl` | Grid-scale share of the forcing sensitivities by band, convecting/stable split for stress and heat flux; alternating and smooth parts of a gradient as scan directions |
| `fd_scan` and `step_dot` stages of `test_omip_adjoint.jl` | Central differences along any forcing direction (`fd_controls`, `fd_directions`, per-label `fd_h0`); one compiled step's central difference against its reverse pass at saved states (`gc_every`) |
| `calibrate.jl`, `calibrate_mpi.slurm`, `sharding_probe.jl`, `adjoint/ifrt/` | Per-rank evaluation, GC and reduction times; MPICH progress thread; `PROJECT=`/`SCRIPT=`; multi-process sharding probe (`distributed` key) under the IFRT environment; `scan` stage (J on κ grids, adjoint at chosen points) |
| `src/flux_control_smoothing.jl`, `flux_smoothing_passes` key | Flux controls through the smoothing S: gradient stage saves Sᵀ g, `fd_scan` moves along S d |
| `checkpoint_sweep.jl`, `plot_checkpoint_sweep.jl`, `plot_gradient_benchmark.jl` | Predicted gradient time against the number of checkpoints from a benchmark results file (`revolve_counts`, now in `src/checkpointed_gradient.jl`), its stacked-bar figure, and the benchmark's cost and memory against the window length |
| `test_omip_adjoint.jl` keys since 11-07 | `checkpoints`, `average_days`, `frozen_mixing`, `eddy_diffusivity`, `advection`, `Nx`/`Ny`, `horizontal_diffusivity`, `biharmonic_tracer_timescale`, `convective_adjustment`, `laplacian_viscosity`, `adjoint_viscosity`/`adjoint_diffusivity`, `start_date`, `repeat_evaluation` |

## Jobs (LS6 unless noted)

| Job | What | Outcome |
|---|---|---|
| Vista 1068543 / 1068827 | primal / gradient | primal passes; gradient first call dies (aarch64 fixup) |
| 3506971 | primal | −1.3433 Sv |
| 3509300, 3510442 | 1-step gradient | runs; gradient exactly zero; compile 122.8 min |
| 3511683 | 2-step gradient (rolled) | out of memory in XLA (145.6 GiB), 5 h limit |
| 3512868 | compile attribution, 1 step | MLIR 3093 / 6272 s, XLA ~1050 s |
| 3515041 | per-pass timing, 1-step ocean | post-Enzyme rewriting 1940 s of 3338 s |
| 3515386, 3515623, 3515916, 3516058 | pass bisect: segments, chunks, chunk 3, singles | `while_deadresult` |
| 3516091 | attribution without `while_deadresult` | MLIR 883 / 909 s |
| 3516163 | 1-step gradient test, new default | compile 33.8 min, same zero gradient and census; Taylor MISMATCH as intended |
| 3514047 | 2-step MLIR-only attribution (old default) | ocean 3370 s, coupled 6320 s; no oversized tensor type |
| 3516453 | 2-step XLA stage, remat off, HLO dump | timed out in XLA; dumps gave finding 3 |
| 3516665 | 2-step gradient, loop unrolled (`gpu-a100`, 5 h) | primal −5.3233 Sv; gradient compile still running at the 5 h limit (4 h 18 min in, 0% GPU, 31.6 GiB held = XLA's reservation); no module dump (time limit, not a failure) |
| 3520928 / 3520929 | MLIR-stage attribution of the unrolled coupled 2-step gradient, per-pass timing + stage dumps (`gpu-a100-dev` 2 h / `gpu-a100` 5 h twin) | both TIMEOUT inside the `all` pipeline: tracing 4 min, then > 4 h 29 min in `all` (732 s at 1 step, 961 s rolled 2-step); traced module dumped, identical in size to the 1-step coupled one |
| 3536598 | 2-step gradient, steps unrolled at trace time (`unroll_steps`; `gpu-a100`, 8 h) | ran 10-30 11:11–13:13 (c310-003): **fits** (31.6 GiB held = XLA's reservation), gradient compile 53.2 min, first call 965 s, second 0.45 s, primal −5.3233 Sv, gradient finite and non-zero (max 4.97e-3 Sv per m/s), repeat drift 0; Taylor MISMATCH: FD slope 2.872e-2 vs adjoint 1.911e-2 (ratio 1.503, residual first order). Cause: the check's perturbation also enters the reset's flux computation, outside the window (finding 4) |
| 3543329 | update the LS6 adjoint manifest to Reactant 0.2.303 (`gpu-a100-dev`, 45 min; one-off script `/scratch/09603/ajseth/omip_adjoint_update/update_reactant_enzyme.jl`; old manifest kept as `logs/Manifest.before_reactant_0.2.303.toml`) | FAILED in 5 min: LS6's registry knows Reactant only up to 0.2.295. Julia 1.12's `Pkg.update` refreshes registries in the first depot only (`depots = [depots1()]`), and General lives in the second, Vista's, depot (packed, last refreshed 10-18). Manifest unchanged |
| 3543579 | the update again, with `Pkg.Registry.update(; depots = <depots holding General>)` first | COMPLETED 10-30 23:02–23:11 (9 min, c301-001): Reactant 0.2.303, ReactantCore 0.1.26, Reactant_jll 0.0.436+0, Enzyme 0.13.216, EnzymeCore 0.8.26, Enzyme_jll 0.0.303+1; Oceananigans stays 0.113.5; OMIPAdjoint precompiled (43 packages, 220 s) |
| 3543330 | 1-step test on Reactant 0.2.303 (vs 3516163) | FAILED 10-30 23:37, 49 min. CPU twin −1.3433 Sv; Reactant model built in 809.5 s; primal compiled in 476.8 s, first call 428.8 s, −1.3433 Sv (rel. diff 1.58e-7 vs CPU), repeat drift 0. Gradient compile: `could not compute the adjoint for this operation "enzymexla.jit_call"` (15×, all one kernel: `gpu__compute_y_bcs` for the (Face, Center, Center) tendency, south `Flux{Nothing}`, north `Zipper`) |
| 3543331 | 1-step attribution on 0.2.303 (vs 3516091) | FAILED 10-31 03:17, 27 min: build grid 70.7 s, ocean 222.6 s, forcing 53.8 s, model 512.2 s; same `jit_call` error on the ocean gradient |
| 3543332 | 2-step unrolled on 0.2.303 (vs 3536598, `gpu-a100` 8 h) | ran 11-04 13:07–15:46 on c317-010, exit 1 at the Taylor `@test` only. Environment 5.8 min, model build 928.6 s (1246), primal compile 823.5 s (925), primal first call 430.1 s (457), −5.3233 Sv, **gradient compile 99.6 min (53.2)**, first call 817.9 s (965), second 0.49 s. Gradient, census (40 `u`, 116 `S`), gᵀd 1.91137470e-2 and FD slope 2.87207311e-2 identical to 3536598 |
| 3548754 | 2-step unrolled, gradient stage only (`twodegree_nz20_2step_unrolled_gradient.json`, `87499032`), `gpu-a100-dev` 2 h | FAILED 11-03 04:26 in 17 s on c301-004: apptainer `squashfuse_ll failed to mount` the container (node fault) |
| 3548900 | 3548754 again with `--exclude=c301-004` | FAILED 11-03 06:14 in 15 s on c301-001, the same `squashfuse_ll failed to mount … in 10s`; so not one node. Image unchanged since 10-13; copying it off `/work` ran at ~5 MB/s (327 MB in 64 s), so `/work` is slow |
| 3548971 | again with `SIF=/scratch/09603/ajseth/containers/julia_1.12_ls6.sif` (copy, `cmp`-verified) | TIMEOUT 11-03 06:52–08:52 on c301-001 (mount fine): environment 7.3 min, Reactant model built in 913.1 s, 2-step gradient compiled in **81.7 min** (0.2.290, after the primal compile: 53.2), killed in the first call |
| 3555512 | 2-step `unroll_steps` coupled-gradient attribution on 0.2.303 (`gpu-a100-dev`) | COMPLETED 11-05, 110 min: MLIR 3361.7 s (`all` 1846.4, `post_op_transpose_reshape` 1331.4, tracing 178.5) + XLA 1538.3 s = 81.7 min; 464,435 ops, 12 while loops |
| 3555511 | the same on `gpu-a100`, 4 h | cancelled 11-05 (3555512 completed) |
| 3555525 | the same on 0.2.290 (worktree `/scratch/09603/ajseth/NumericalEarth-0290`, `gpu-a100-dev`) | COMPLETED 11-05, 84 min: MLIR 1550.4 s (`all` 1152.9, `post_op_transpose_reshape` 180.4, tracing 211.5) + XLA 1691.9 s = 54.0 min; 460,379 ops, 12 while loops |
| 3544007 | 1-step test, 0.2.303 + `cd417288` (vs 3516163) | exit 1 at the Taylor `@test` only, as on 0.2.290. Reactant model build 841.7 s, primal compile 466.1 s, primal first call 429.6 s, −1.3433 Sv (rel. diff 1.58e-7), gradient compile **29.9 min** (33.8), first call **778.1 s** (903), second 0.42 s, gradient zero (by construction), repeat drift 0; census unchanged (40 `u`, 116 `S` NaN, seam columns) |
| 3544008 | 1-step attribution, 0.2.303 + `cd417288` (vs 3516091) | COMPLETED, 77.5 min (88). Ocean MLIR 724.5 s (883) + XLA 918.0 s (1092). Coupled MLIR 806.9 s (909) + XLA 959.6 s (1124); inside: `all` 615.7 s (732), `post_op_transpose_reshape` 119.0 s (97), tracing 59.6 s (69). Module 438,905 ops (438,915), 14 while loops, no kernel_call |
| 3530023 / 3530024 | `all` bisect on the dumped unrolled 2-step traced module, 10 segments, threshold 2, `while_deadresult` excluded (`gpu-a100-dev` 2 h / `gpu-a100` 5 h twin) | dev run TIMEOUT: segments 1–5 in 7 min with the 1-step op counts and loop counts (the forward loop was **not** unrolled), then segment 6 `post_enzyme_main_patterns` ran 1 h 46 min to the cut (90 s at 1 step). Twin (10-25, c305-002) TIMEOUT too: segments 1–5 identical, segment 6 ran 4 h 47 min without finishing |
| 3557933 / 3557934 | 2-step `unroll_steps` MLIR stage with stage dumps, no XLA (`compile_attribution_nz20_2step_unroll_steps_dump.json`), 0.2.290 worktree / 0.2.303 | COMPLETED 11-05/06, 63 / 85 min: MLIR 1635.8 / 3487.8 s; modules `module_002_8Gmb_pre_all`, `module_004_T6dv_pre_post_op_transpose_reshape` under `logs/attribution_stages_coupled_gradient_2step_unrolled/` |
| 3558732 / 3558733 | `pass_bisect` on those (`pass_bisect_coupled_2step_unrolled_{290,303}.json`, `1ec855b9`) | COMPLETED 11-06, 40 / 88 min. `post_op_transpose_reshape` own module 150.6 / 1188.9 s, other version's module 154.1 / 1503.4 s; pre-Enzyme 280.3 / 297.8 s; Enzyme 532.2 / 247.5 s; post-Enzyme `opt_passes2` 107.6 / 821.4 s, again 52.0 / 401.5 s |
| local (Mac CPU, 11-06) | single main-list applications on the dumped modules, 0.2.290 and 0.2.303 envs | **`cse_reduce_transposed`** is the regression: excluding it alone 24.1 s vs 161.8 s full (0.2.290 7.9 s), identical output; whole `post_op_transpose_reshape` 68.6 s without vs 574.9 s with; post-Enzyme `opt_passes2` 43.6 vs 313.4 s |

### Jobs since 11-11 (2°, ECCO4 forcing, frozen mixing, AMOC averaged over the last 30 days unless noted)

| Job | What | Outcome |
|---|---|---|
| 3574422 / 3574421 | 90 days from 1993-01, frozen / full CATKE (0.113.5) | frozen bounded (max 3.9, J 16.7094 Sv); full NaN |
| 3576176, 3576763 | 1 year, 180 days (0.113.5) | NaN (J 20.13, 15.70 Sv) |
| 3576463, 3576772, 3576780 | 1 year without GM/Redi, with upwind3 advection, at Δt = 1 h (0.113.5) | NaN, 1.5e161, NaN (then out of memory in the repeat) |
| 3577970 | 8-step checkpointed gradient on 0.117.2 | verified; the reference for the damping checks |
| Vista 1144920 | 2-step gradient on Vista (aarch64) | verified; first call 52 min |
| Vista 1145882–4 | 1-year forward health (no / Laplacian 1000 / biharmonic λ = 50 tracer diffusion) | forward bounded; adjoint hot spots all in unstable columns |
| Vista 1146807 / 1146808 | convective adjustment 10 m²/s: health / 1-year gradient | worst N² 34× weaker; adjoint 2e20 at the Agulhas |
| Vista 1147583–6 | forward Laplacian viscosity 10⁴ / 5×10⁴: health and 1-year gradients | forward bounded; adjoint 3e13 / 2e17 |
| Vista 1147598 | Reactant 0.2.309, Julia 1.13.3, 2-step test | primal compile stalled > 3 h 49 min (TIMEOUT) |
| LS6 3587706, Vista 1147994 | damping dot-product test | 2.6e-15, 3.9e-14 |
| Vista 1148278 / 1148279 | 8-step gradient, damping 0 / 10⁴ m²/s | 2e-12 / 0.6–2.4 % from 3577970 |
| LS6 3588711 / 3588712 | 90 days from 1993-01, damping 0 / 10⁴ (0.117.2) | 1.2e23 / 7e21 (J 17.9094 Sv) |
| LS6 3588713 / 3588714 | 1 year, damping 10⁴ / 5×10⁴ | NaN |
| Vista 1149976 | 60 days from 1993-11 (`start_date`) | 8.9e18 at 60°W 43°N |
| Vista 1150762 / 1150763 | twin forward runs from 1993-11 / 1993-01 | e-fold 15 / 12 days (finding 7) |
| Vista 1150765 | Reactant 0.2.309, Julia 1.12.7, 2-step test | verified; gradient first call 19.1 s |
| Vista 1153869 | Reactant 0.2.309 on `oc117`, 2-step ECCO4 test | primal 8.1e-13 from the CPU twin; Taylor verified; first gradient call 19.5 s |
| Vista 1153870 | Reactant 0.2.309 on `oc117`, 8-step gradient with `adjoint_trace_every = 4` | J 4.6e-14, stress gradients 1.7e-12, flux gradients 5e-10 from 3577970; same Taylor rows; first call 27.1 s |
| Vista 1153999 / 1154000 | 90 days from 1993-01, frozen, traced daily: WENO / upwind3 (0.117.2, 0.2.309) | 1.3e22 (J 17.9094 Sv) / 2.3e101 (J 15.0931 Sv); finding 10 |
| Vista 1155069 | 90 days from 1993-01, frozen, traced daily, GM/Redi off (WENO) | bounded: adjoint ≤ 1.25e5, max\|∂J/∂τx\| 2.7, J 18.2888 Sv; finding 11 |
| Vista 1155076 | `step_jacobian` at x₉₇₈ and x₁₀₄₄ of the 90-day window, 60 iterations | 16.2 and 3.99 per step, single-cell modes (Barents Sea, Grand Banks, level 18); finding 11 |
| Vista 1156053 | `step_jacobian` as 1155076, GM/Redi off | 1.21 and 1.30 per step; finding 12 |
| Vista 1156065 | `step_jacobian` as 1155076, `frozen_buoyancy_gradients` | 1.00 and 0.99 per step; finding 12 |
| Vista 1156066 | 90 days traced as 1153999, `frozen_buoyancy_gradients` | bounded: prognostic adjoint ≤ 4.9e3, max\|g\| 3.9, J 17.9075 Sv (1.1e-4 from 1153999; lagged N² in CATKE's TKE step); finding 12 |
| Vista 1157589 | 1156066 rerun with `6df20f28` | prognostic adjoint ≤ 2.8e3, max\|g\| 3.9, J 17.90934 Sv (2.1e-6 from 1153999); finding 12 |
| Vista 1157526 | 1 year from 1993-01, traced daily, frozen mixing and gradients (`6df20f28`) | finite; S burst to 2.7e11 at 297°E 61°S on day 204, max\|g\| 7.6e5, J 21.2056 Sv; finding 13 |
| LS6 3578000, 3580072 | 1° 1 year and 90 days (H100) | node c318-002 could not create a CUDA context |
| LS6 3591885 | 1° 90 days (H100, c318-001) | forward NaN at Δt = 2 h, 50 substeps |
| Vista 1158106 | 1° forward health, 90 days, Δt = 2 h, 50 substeps | NaN by day 1; finding 14 |
| Vista 1158107 | as 1158106, 100 substeps | finite 90 days, J 15.353 Sv on day 90; finding 14 |
| Vista 1158108 | as 1158106, Δt = 1 h, 50 substeps | finite 90 days, J 15.396 Sv on day 90; finding 14 |
| Vista 1158947 | 1° 90 days traced, 100 substeps, frozen mixing and gradients | adjoint NaN, growth from day 85 in the SW Indian Ocean; J 16.3630 Sv; finding 15 |
| Vista 1159299 | 90 days, frozen mixing and gradients, secant check (h = 0.1, 0.05, 0.025) | gᵀd 18.823 vs secants 18.93, 18.94, 18.87 (0.2–0.6 %); `@test taylor.verified` fails on the small-h criterion; finding 16 |
| Vista 1159828, 1159829 | 1° `step_jacobian`, frozen gradients / GM/Redi off | failed at once: `jacobian_steps` not ascending (config error) |
| Vista 1160555 | 1° `step_jacobian` at 1002, 1026, GM/Redi off | 10.28 and 6.462 per step, momentum-led; finding 17 |
| Vista 1160554, 1160721, 1160722 | 1° `step_jacobian`, frozen gradients (both states; one state each) | GPU out of memory in the forward steps; fixed by `GC.gc()` every 20 steps (`be2f14a4`) |
| Vista 1160770, 1160771 | 1° `step_jacobian` at 1002 / 1026, frozen mixing and gradients | 23.7 and 19.2 per step, momentum-led; finding 17 |
| Vista 1161247 | 1° `step_jacobian` at 1002, 1026, frozen mixing and gradients, upwind3 | 0.99 per step at both, diffuse mode; finding 18 |
| Vista 1161248 | 1° `step_jacobian` at 2004, 2052, frozen mixing and gradients, Δt = 1 h | 2.91 and 4.66 per step; finding 18 |
| Vista 1161433 | 1° 90 days traced, frozen mixing and gradients, upwind3 | bounded: adjoint ≤ 7.2e2, max\|g\| 1.198, J 14.5108 Sv; finding 19 |
| Vista 1161897 | 2° 8 steps, κ as fields, Taylor check in κ | J and forcing gradients equal 1153870's; ∂J/∂κ NaN (sum over the parent array includes the fold's NaN shadow); rerun with the κ census as 1162370 |
| Vista 1161899–1161901 | 2° 90 days traced, frozen mixing and gradients, from 1993-04, 07, 10 | momentum bursts: 3.3e8 and 1.5e9 (recovering), July 8.5e14 (max\|g\| 2.8e7); finding 20 |
| Vista 1162370 | Kap8 rerun with the κ census | κ shadow NaN at i = 1, 90, 91, 180, j = 60, k = 0, 1, 20, 21: interior; finding 21; rerun with the fold fix as 1164017 |
| Vista 1162458–1162461 | 2° 90 days traced, frozen mixing and gradients, upwind3, from 1993-01, 04, 07, 10 | all bounded, ≤ 2.5e4, max\|g\| 3.9–4.6; compile 12.2–12.6 min, gradient 159–165 s; finding 20 |
| Vista 1161912 | MPI probe, 2 nodes, MPICH_jll with `srun --mpi=pmi2` | cross-node Allreduce and bcast correct; PMIx unsupported |
| Vista 1164017 | Kap8 with the fold fix | census 0 of 13 NaN; ∂J/∂κ_skew −3.24e-7, ∂J/∂κ_symmetric −7.03e-7 Sv per m² s⁻¹; stopped at the known 8-step forcing Taylor mismatch (4.255e-3, as 1153870) |
| Vista 1164313 | Kap8, κ Taylor checks only | κ shadows finite and equal to ∂J/∂κ; both checks MISMATCH: 8-step AMOC differences are noise in κ (finding 22) |
| Vista 1164260–1164263 | 8-step gradient with both patterns excluded, `while_deadresult` re-enabled, `cse_reduce_transposed` re-enabled, all patterns | compile 21.3, 21.8, 21.4, 21.4 min; identical J, gradient and Taylor table: both exclusions dropped |
| Vista 1165326–1165329 | Calibration gradient checks: 90 days CATKE differentiated; 14 days frozen, slopes differentiated, nothing frozen | NaN; 0.38/−0.39; 0.45/−0.12; 1.22/1.60 (finding 22) |
| Vista 1166153 | 14-day check, nothing frozen, h = 0.8 to 7.8e-4 | central differences do not converge: rough misfit (finding 22) |
| Vista 1165330 | Calibration phase 2: 4 windows (1993-01, 04, 07, 10), 4 nodes, MPI, frozen | compile 12.5 min; κ 600, 600 → 1000.0, 1000.0 at iteration 8 (J 3.2e5 → 6.1 at iteration 10); then out of GPU memory after 11 gradients despite `GC.gc()` in `evaluate!`, other ranks hung to the 3 h limit; memory traced in 1166395 |
| Vista 1166395 | Phase 1 rerun logging device memory per BFGS iteration | 1.0–1.1 GiB in use after every iteration, 0.15 GiB after GC: no held buffers; still out of memory in the forward window of iteration 10 (XLA's pool is ~72 GB). Garbage of the forward window's steps outran the host-triggered GC; stepping loops now collect when the pool is half full |
| Vista 1166514 | 1166395 with the half-pool collection (`2aa9e25b`) | peak 35.9 of 71.3 GiB, iterations unchanged (~2.2 min); κ 1000.5, 999.7 after 9 iterations; iteration 10's line search found no decrease (J 2.1, the frozen gradient at the misfit's roughness) and BFGS stopped |
| Vista 1166675 | Calibration phase 2 rerun with the half-pool collection: 4 windows, 4 nodes | κ 600, 600 → 1000.0, 1000.0 at iteration 8, J 3.2e5 → 6.1 at iteration 10; device memory peak 35.9 of 71.3 GiB, 0.15 GiB after GC every iteration; 1 h 39 min. ~7 min per iteration against ~2.2 min with one window (1166514), and rank 0's GPU at 0 % in 17 of 20 five-minute samples: the ranks wait (`adjoint/handoffs/parallelization.md` at `14c43725`) |
| Vista 1167067–1167069 | 2° 14 days traced from 1993-01, upwind3: nothing frozen, CATKE frozen, CATKE and slopes frozen | compile 17.2, 16.9, 12.4 min; gradient 48–52 s; J 15.5628 Sv; max\|g\| 5.74, 4.56, 4.56; heat and freshwater flux sensitivities grid-scale in all three (finding 23) |
| Vista 1167070 | forward_health, 2° 14 days from 1993-01, upwind3 | 1947–2389 unstable interfaces; surface T grid-scale residual 0.26 → 0.35 K rms; daily maps for finding 23 |
| Vista 1168067–1171121 (`Chk…`) | Checkerboard agent: biharmonic, flux finite differences, step bisection, `step_dot`, `frozen_tke`, 1° scans; table in `adjoint/handoffs/checkerboard.md` at `74d7eb5c` | findings 24, 25 |
| Vista 1168099–1170933, LS6 3612502 (`Par…`) | Parallel agent: per-rank timing, MPICH progress thread, kernel cache, sharding probe, preallocated slots; `adjoint/handoffs/parallelization.md` at `14c43725` | findings 26, 27 |
| Vista 1171559, LS6 3615047 | `ParShardV` (2 nodes, IFRT, multi-process), `ParShardI` (two A100s, IFRT) | both fail in the sharded build (finding 27) |
| Vista 1171615 | `ChkSmooth`: central differences along smoothed flux directions, 1 pass | finding 28 |
| Vista 1172435, 1172436 | `KapScan14`, `KapScan90`: J on κ grids (17 × 17 from 250 to 4000 m² s⁻¹, cuts through 600, 600 in log steps of 0.0125) and the frozen adjoint at five points, 14- and 90-day twins (`calibration_twin_ecco4_nz20_{14,90}day_scan.json`, `50fd79d6`) | finding 29 |
| Vista 1175918 | `ChkFDSm2`: central differences along six regional flux directions through 2 passes of S, 1° 90 days (`ecco4_onedegree_nz20_90day_upwind3_smoothed2_fd.json`, `b36cb06a`) | finding 31 |
| Vista 1174926–29 | `Mem*`: `memory_probe.jl`, 0.5° Nz = 20 and 40, 1° and 2° Nz = 20 (`memory_probe_ecco4_*.json`, `789c085b`) | finding 32; 0.5° Nz = 40 out of device memory |
| Vista 1174920–25 | `H05*`: forward health, 0.5° Nz = 20 and 40, Δt = 1, 2, 3 h (`health_ecco4_halfdegree_nz*_90day_upwind3_dt*.json`, `789c085b`) | finding 33 |
| Vista 1177633 | `G05z20`: 0.5° Nz = 20 8-step frozen gradient, Δt = 2 h, Taylor check (`ecco4_halfdegree_nz20_8step_upwind3_frozen_checkpointed.json`) | two evaluations fine; out of device memory (one 60.91 GiB allocation) at the Taylor check; finding 34 |
| Vista 1178569 | `G05z20m9`: the same with `gpu_memory_fraction` 0.9 | finding 34; Taylor 0.3 % at large h, MISMATCH on the small-h criterion |
| Vista 1178565 | S1: ocean + thermodynamic sea ice, 2 steps, cpu/primal/gradient (`sea_ice_thermodynamic_nz20_2step.json`, `1bbaf6de`) | primal 18.5716 against CPU 18.2366 (frazil Δt); fused gradient fails in MLIR; finding 35 |
| Vista 1178716 | the same after `af7fbc20` | primal matches the CPU to 1.08e-6; fused gradient fails as before |
| Vista 1178719 | the same, checkpointed (`sea_ice_thermodynamic_nz20_2step_checkpointed.json`, `e9238108`) | Taylor 3.3e-7, VERIFIED; finding 35 |
| Vista 1179928 | `Ice14d`: 14-day frozen ice-volume gradient with the adjoint trace (`sea_ice_thermodynamic_nz20_14day_upwind3_frozen.json`, `323eee95`) | bounded; ℵ shadow ×30 over the first five days; finding 36 |
| Vista 1180381 | `IceFDreg`: central differences along regional wind-speed perturbations against 1179928's gradient (`sea_ice_thermodynamic_nz20_14day_upwind3_fd_regions.json`, `68b1a21f`) | finding 38: 0.96–1.00 over the pack and the Fram Strait edge, 0.6–0.8 over open water |
| Vista 1180816, 1180941 | `Ice7dU`, `Ice7dF`: 7-day ice-volume wind gradients, nothing frozen and frozen (`sea_ice_thermodynamic_nz20_7day_upwind3_{unfrozen,frozen}.json`, `c43016eb`) | equal to 4 % along six regional directions; finding 39 |
| Vista 1180942, LS6 3625466 | `Lab30d`: Labrador Sea and Baffin Bay ice-area gradient, 30 days from 1993-01 (`labrador_ice_area_nz20_30day_upwind3_frozen.json`, `68b1a21f`); its reduction (`reduce_gradients.jl`, `b40606ab`) | finding 41 |
| Vista 1180940 | `Ice7dFD`: regional central differences of the 7-day window against the unfrozen gradient (`sea_ice_thermodynamic_nz20_7day_upwind3_fd_regions.json`) | finding 39: 0.93–0.97 over the pack, 0.67–0.96 over open water |
| Vista 1177634 | `Mem2sync`: 2° `memory_probe.jl` with synchronized step times | as 1174929; 0.02 and 0.04 s per forward and reverse step are then real at 2° |
| Vista 1178767 | `T05z20`: 0.5° Nz = 20 90-day frozen adjoint trace, pool 0.9 (`ecco4_halfdegree_nz20_90day_upwind3_frozen_trace.json`, `83ce9367`) | out of device memory after 21 min (one 60.89 GiB reverse-step buffer, fragmented pool); finding 37 |
| Vista 1179887, 1180170 | `G2ref`, `G2split`: 2° 8-step frozen gradient, unsplit and `split_stages` (`twodegree_nz20_8step_average4_upwind3_frozen{,_split_stages}.json`) | equal to round-off (≤ 3.3e-12); finding 37 |
| Vista 1180171, 1180172 | `Mem05z{20,40}s`: `memory_probe.jl` with `split_stages`, 0.5° Nz = 20 and 40 (`memory_probe_ecco4_halfdegree_nz{20,40}_split_stages.json`) | reverse working set 26.44 and 42.79 GiB; both fit the default pool; finding 37 |
| Vista 1179888–90 | the split jobs above, first attempt | stage thunks called without their `Val`; fixed |
| Vista 1180253 | `T05z20s`: 1178767 with `split_stages` | bounded; 38.5 min per gradient; finding 40 |
| Vista 1180569 | `B2d1c24`: `gradient_benchmark.jl`, 2° 1-day window on 24 checkpoints (`benchmark_twodegree_nz20_1day_c24.json`) | gradient 0.93 s against forward window 0.12 s (7.7×); pieces predict 0.8 s |
| Vista 1185672 | `IceFD2`: S2 free drift, 2-step gradient with nothing frozen, incremental remapping (`sea_ice_free_drift_nz20_2step_checkpointed.json`, `e6d99fe0`) | primal fails to compile (`llvm.intr.trap` in the remapping); finding 43 |
| Vista 1185791 | `IceFD2`: 1185672 with first-order upwind advection (`c4351438`) | Taylor rel_err 5.9e-7, no NaN shadows; finding 43 |
| Vista 1186036 | `IceFD14`: S2 14-day frozen traced window (`sea_ice_free_drift_nz20_14day_upwind3_frozen.json`, `f7f05b63`) | finite, bounded; finding 44 |
| LS6 3630065 | `Ice14red`: S1 and S2 14-day gradients reduced and compared (`reduce_sea_ice_14day_free_drift.json`) | cosine 0.058, norm ×14; finding 44 |
| Vista 1186285 | `IceFDregD`: S2 regional central differences against 1186036 (`sea_ice_free_drift_nz20_14day_upwind3_fd_regions.json`) | ratios −4.4 to 5.0; finding 44 |
| Vista 1186391, 1186392 | `IceD7U`, `IceD7F`: S2 7-day gradient unfrozen with Taylor along the gradient, and frozen (`sea_ice_free_drift_nz20_7day_upwind3_{unfrozen,frozen}.json`) | Δf/h within 1 % of gᵀd (MISMATCH from J's jumps, exit 1); finding 45 |
| Vista 1186393, 1187771 | `IceD7FD`: S2 7-day regional central differences against the unfrozen gradient (`sea_ice_free_drift_nz20_7day_upwind3_fd_regions.json`); 1186393 never ran (afterok on 1186391's exit 1) | 0.89–1.10; finding 45 |
| Vista 1187866 | `IceD7FDf`: the frozen gradient's gᵀd along the same directions (`…_fd_regions_frozen.json`) | 0.16–1.75 of the unfrozen; finding 45 |
| Vista 1187921 | `IceD14U`: S2 14-day unfrozen gradient with trace (`sea_ice_free_drift_nz20_14day_upwind3_unfrozen.json`) | bounded; finding 46 |
| Vista 1187922 | `IceD14FDu`: its gᵀd along the 14-day regions, one row at 1 m s⁻¹ (`…_fd_regions_unfrozen.json`) | five of six regions 0.93–1.22, central Arctic days 9–14 −1.17; TIMEOUT after the scans; finding 46 |
| LS6 3631743 | `Ice14red`: S1, S2 frozen, S2 unfrozen 14-day gradients reduced | cosine unfrozen/frozen 0.979 |
| Vista 1188322 | `IceD14FDs`: small-step central Arctic scans (`…_fd_regions_small_h.json`) | days 9–14 negative to 1/64 m s⁻¹, jumps below; finding 46 |
| Vista 1188774, 1188775 | `LabD30`, `LabD75`: S2 gate 5, Labrador Sea ice area (65–45°W, 50–66°N) on day 30 and day 75 (16 March), free drift, unfrozen, traced, initial-state adjoint (`labrador_sea_ice_area_free_drift_nz20_{30,75}day_upwind3_unfrozen.json`) | finding 47 |
| LS6 3634124 | `LabFDred`: their reduction (`reduce_labrador_sea_ice_area_free_drift.json`) | finding 47 |
| Vista 1189687 | `LabD30FD`: central differences of the 30-day area along Flemish Cap and Labrador Sea wind directions (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_fd_regions.json`) | finding 47 |
| Vista 1189826 | `LabD30T1`: the 30-day gradient traced every step (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_unfrozen_trace1.json`); trace reduced on LS6 3634759 | finding 47 |
| Vista 1189889, 1189891 | `LabD30S`, `LabD30SFD`: the same with the GM/Redi slopes frozen, CATKE differentiated, and its regional central differences (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_frozen_slopes{,_fd_regions}.json`); reduced on LS6 3635376 | finding 47 |
| Vista 1190022–24, 1190026 | `LabD30frozen_flux{,_slopes}{,FD}`: the same with CATKE's Jᵇ frozen, alone and with frozen buoyancy gradients, and their central differences (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_frozen_flux{,_slopes}{,_fd_regions}.json`) | finding 47 |
| Vista 1190574, 1190575 | `LabD30frozen_tm{,FD}`: the 30-day gradient with CATKE's κc and κe frozen, κu live, and its regional central differences at 1 m s⁻¹ (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_frozen_tracer_mixing{,_fd_regions}.json`); reduced on LS6 3636005 | finding 47 |
| Vista 1192451–54 | `LabD30tke{5,4}{,FD}`: the same with thresholds 1e-5 and 1e-4 (`..._small_tke1e-{5,4}{,_fd_regions}.json`); reduced on LS6 3642710 | finding 47 |
| Vista 1191892–94 | `LabD30SJtke`, `LabD30tke{,FD}`: step Jacobian, 30-day gradient and regional central differences with TKE below 1e-6 held constant in derivatives (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_small_tke{_step_jacobian,,_fd_regions}.json`); reduced on LS6 3642346 | finding 47 |
| Vista 1191565 | `LabD30SJ`: step-Jacobian power iteration, unfrozen, at states 190, 199–203, 210 of the 30-day Labrador window, 30 iterations (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_step_jacobian.json`) | finding 47 |
| Vista 1190435 | `LabD30FDsmall`: the early-window regional central differences at 1e-2 to 1e-6 m s⁻¹ (`labrador_sea_ice_area_free_drift_nz20_30day_upwind3_fd_small.json`) | finding 47 |
| LS6 3631415 | `Ice7red`: the 7-day pair reduced (`reduce_sea_ice_7day_free_drift.json`) | cosine 0.957, norm ratio 1.009 |
| Vista 1181135–45 | `B2d*`, `B05d*`: `gradient_benchmark.jl`, 2° on 24 checkpoints and on one per day, 0.5° Nz = 20 `split_stages` on 24, windows of 7–90 and 1–90 days (`benchmark_*.json`, `b56ae6ff`) | gradient 8–10 (2°) and 16–19 (0.5°) forward windows; finding 42 |
| Vista 1192773 | `FD05d90`: 0.5° 90-day central differences along 1180253's stress gradient, h = 0.4 / 2ⁱ (`ecco4_halfdegree_nz20_90day_upwind3_fd.json`) | adjoint ~2 % low at h ≤ 0.025; finding 49 |
| Vista 1192774 | `B05d90c12`: `gradient_benchmark.jl`, 0.5° 90 days on 12 checkpoints (`benchmark_halfdegree_nz20_90day_c12_split.json`) | 1939.5 s (1968.7 on 24), host 49.3 GiB (77.2); finding 49 |
| Vista 1164314 | Calibration phase 1: twin, 2° 90 days from 1993-01, upwind3, frozen | compile 12.8 min, window 16 s, gradient ~130 s; check ratios 0.31, 0.76 (finding 22); BFGS 600, 600 → 1000.5, 999.7 in 9 iterations, then out of GPU memory (discarded shadow models; `GC.gc()` before each evaluation) |

## Open

- 1-year window with frozen buoyancy gradients (finding 13): find what grows S 1e6× in two days at 297°E
  61°S on day 204 (e.g. `step_jacobian` at states 2448–2472). Also diff the closure between 0.113.5 and 0.117.2.
- Oceananigans: `step_closure_prognostics!` should refresh materialized buoyancy gradients itself (TODO in
  `src/frozen_mixing.jl`); with `materialize_gradients = true` CATKE otherwise reads lagged N².
- 1°: the 90-day adjoint explodes with frozen mixing and gradients (finding 15); the one-step Jacobian is
  unstable in momentum with or without GM/Redi (finding 17) and neutral with upwind3 advection (finding 18).
  The 1° 90-day adjoint with upwind3 and frozen gradients is bounded (finding 19). Open: why WENO is benign at
  2°; holding WENO's weights constant in derivatives.
- JAMES manuscript draft `adjoint/papers/differentiable_ocean_manuscript.tex`: placeholders in red.
- Julia 1.13 compile stall with 0.2.309: rerun with the SIGUSR1 profile for an upstream report.
- Upstream reports still open: Enzyme-JAX #3965 (batch fission); Oceananigans #6529, #6530, PR #6531 (posted
  from ReactOcean).
- Calibration: the frozen adjoint's κ gradient is biased over 90 days, and the 14-day misfit is rough in κ
  (finding 22; its unfrozen reference is itself wrong past ~120 steps, finding 24). Twin recovery works with 1
  and 4 windows (1166514, 1166675). The J(κ) scans (finding 29): the frozen adjoint is 0.25–0.9 of the true
  slope, and central differences in log κ (h ≈ 0.1–0.2) are exact and cheaper for the two κ.
- Flux controls: smoothing merged (finding 28); `calibrate.jl` does not use flux controls yet.
- κ gradient: central differences in log κ (`gradient` key of `calibrate.jl`) proposed after finding 29;
  deferred by the user (11-27).
- 0.5° (findings 32–34, 37, 40): Nz = 20 at Δt = 2 h runs 90 days forward, and its 90-day frozen adjoint is
  bounded on one GH200 with `split_stages` (26 GiB per reverse step; 43 GiB at Nz = 40). Next: Nz = 40 gradients
  and its 90-day trace. Half the 0.5° gradient is host checkpoint copies at 13–14 GiB/s (finding 42): keep
  checkpoints on the device (~17 fit beside a reverse stage) or copy through pinned host buffers. Predicted, to
  check with one benchmark job: 12 checkpoints instead of 24 cost the same time on half the host memory (finding 48).
- Sea ice (findings 35, 36): S1 (thermodynamics only) verified over 2 steps and bounded over 14 days. Open: the
  concentration shadow's ×30 rise over the window's first five days (which cells, which switch; a longer window);
  secants along the wind gradient for the 14-day window. Then S2, ice advection in free drift; S3,
  EVP with rolled substeps or a frozen rheology. Report the fused-window `enzyme.get` dominance failure upstream
  with an MWE; move the traced `time_step!` to a ClimaSeaIce Reactant extension; `AdjointTrace` and the damping
  cover the ocean fields only.
- Sharding: paused 11-26 (finding 27). Resume when a window no longer fits on one GPU, after the two Reactant
  gaps are fixed and IFRT's per-call cost is understood; then `Partition(3, 1)`, 1°, and windows × shards.
  Proposed on `ajs/omip-adjoint-parallel`, not applied: the distributed probe rethrows a failure instead of
  leaving the other process to hang; our host-to-sharded writes (`regularize_fold_metrics!`,
  `fill_everywhere!`, `restore_memory!`) through `to_rarray(a; sharding)`; Oceananigans' own
  `copyto!(parent(field), host)` still needs #3847 fixed or a local method; shard the bottom height like the
  grid to avoid the #2234 branch.
- Unfrozen CATKE adjoint: would need smoothed switches in the forward model (finding 24), a physics change;
  not pursued (bias accepted 11-26).
- Upstream: Reactant.jl #3844 (sharded PJRT `copyto!`), #3845 (kernel-cache preference), filed 11-26.
  Reactant.jl #3847 (multi-process IFRT `copyto!`) and an MWE on #2234 (aliased reshard), posted 11-26.
- Resolved since 11-06: finding 4 (`4cc69c3e`); `cse_reduce_transposed` excluded (`fb295782`) and fixed upstream
  (Enzyme-JAX #3970); zero shadow carries (#3971) and `uitofp` (#3969) fixed upstream, in Reactant 0.2.309;
  the Vista first-call failure (gone with per-step thunks); `atlantic_ocean_basin` avoided by the staircase
  section; `oc117` on Reactant 0.2.309 (11-19); `while_deadresult` and `cse_reduce_transposed` run again (11-23).

## Entries

### 2026-10-17, 23:35

- Collected job 3514047 (2-step MLIR-only attribution, old default): ocean-only 3370 s / 429,595 ops, coupled
  6320 s / 438,775 ops; every tensor type ≤ 20 MiB in both, so the MLIR census could not locate the 145.6 GiB.
- Added `xla_debug_options` to `compile_attribution.jl` (`7109a76b`) and ran the 2-step coupled XLA stage with
  `rematerialization` disabled and `xla_dump_to` on (job 3516453, dev queue). MLIR 961 s with the new default.
  XLA passed autotuning at 10:51 and was still compiling at the 2 h limit; buffer assignment never ran.
- Censused the two HLO dumps (`before_optimizations`, `before_config_assignment`): the reverse step loop's
  state is 72.9 GiB (64,134 elements, ~62,700 of them zero-in/zero-out shadow slots of forward intermediates),
  held twice by XLA = 145.8 GiB. Recorded in `PROGRESS.md` ("The 2-step gradient") and in Findings above.
- Added `while_unroll_threshold` to `test_omip_adjoint.jl` and `configs/twodegree_nz20_2step_unrolled.json`
  (`bb7d80d2`); submitted as job 3516665 on `gpu-a100`, 5 h, stages `primal,gradient`. Still pending at
  23:33 (reason Priority; 253 jobs pending in the partition). The dev queue was not used: the unrolled
  2-step compile plus the first call is expected to exceed 2 h.
- Nothing reported upstream yet; the Enzyme-JAX report text is drafted in `PROGRESS.md` (ways out, item 2).

### 2026-10-19, 16:20

- Collected job 3516665 (unrolled 2-step gradient, `gpu-a100`, ran 2026-10-18 20:02 to 01:02 on c302-004,
  TIMEOUT). Model build 1180 s, primal compile 494 s, primal 1 in 468 s: −5.3233 Sv, repeat drift 0 (same as
  the rolled run 3511683). The gradient `@compile` started at 20:43 and had not finished at the 5 h limit
  (01:02): 4 h 18 min, against 34 min for the 1-step gradient and the expected ~2×. GPU at 0% throughout,
  31.6 GiB held (XLA's 29.6 GiB reservation plus the model), so no sign of the 145 GiB blow-up, and no
  memory error. No Reactant dump (the job was killed, not failed). Logs: `adjoint/logs/OMIPUnroll2.{o,e}3516665`.
- Where the time went is not visible from the logs (see Open). `WHILE_UNROLL_THRESHOLD` enters every
  Reactant pattern set (`EnzymeXLATransformPassesOptions`), so the unroll runs inside the greedy rewriter,
  pre- and post-Enzyme, on a module that then doubles to ~860k ops; the fixed-point rewriter costs and
  Enzyme's `DifferentiatePass` scale with that, but nothing measured says which stage blew up.
- `compile_attribution.jl` takes `while_unroll_threshold` from the config (`2c8ff3df`; the tag of the kept
  module and stage dumps gains `_unroll<n>` so the rolled 2-step module stays). Config
  `compile_attribution_nz20_2step_unrolled.json`: coupled 2-step gradient, MLIR stage only, per-pass
  timing and stage dumps. Submitted 16:35 as 3520928 (`gpu-a100-dev`, 2 h) and 3520929 (`gpu-a100`, 5 h
  twin), both pending.

### 2026-10-22

- Collected 3520928 (ran 10-19 19:39 to 21:39, c301-001) and 3520929 (10-22 03:32 to 08:32, c315-010): both
  TIMEOUT. Model build 627–631 s; tracing done ~4 min after "attributing coupled gradient" (stage dumps
  `pre_raise_triton`, `post_raise_triton`, `pre_all` written at 04:03 in the twin); then the `all`
  pipeline ran until the limit, 4 h 29 min in the twin, without writing its `post_all` dump. The only
  per-pass report on stderr is the 11.8 s `raise_triton` pipeline. So the whole excess is inside `all`
  (pre-Enzyme patterns including the unroll, Enzyme, post-Enzyme patterns), which took 732 s at 1 step and
  961 s for the rolled 2-step. GPU 0% throughout, 30.8 GiB held (reservation only).
- The traced module `logs/attribution_stages_coupled_gradient_2step_unroll2/module_002_8Gmb_pre_all_pm.mlir`
  (75.3 MB, 244,600 assignments, 1 `enzyme.autodiff`) is the same size as the traced 1-step coupled module
  (75.3 MB, 244,600): the unroll happens inside `all`, not at trace time, so the rolled 2-step and the
  unrolled 2-step start from the same module and differ only in the unroll threshold seen by the patterns.
- Next: `pass_bisect.jl` on that dumped module with the `all` pipeline in segments (as
  `pass_bisect_ocean_1step_all.json`), to see whether the pre-Enzyme unroll, Enzyme's `DifferentiatePass`
  on the doubled module, or the post-Enzyme rewriter is the cost. The script hard-codes
  `WHILE_UNROLL_THRESHOLD[] = 0` and builds `CompileOptions` without the `while_deadresult` exclusion, so
  both need config keys first.
- `pass_bisect.jl` takes `while_unroll_threshold` and `excluded_passes` from the config (`4165f876`).
  Config `pass_bisect_coupled_2step_unroll2_all.json`: the 10 segments of the 1-step `all` bisect on
  `module_002_8Gmb_pre_all_pm.mlir` with threshold 2 and `while_deadresult` excluded. Submitted as
  3530023 (`gpu-a100-dev`, 2 h) and 3530024 (`gpu-a100`, 5 h twin), both pending.

### 2026-10-24

- Collected 3530023 (ran 10-23 04:00 to 06:00, c301-001, TIMEOUT). Parsed the traced module (173,479
  ops, 4 while loops) in 2.7 s. Segments, with the 1-step ocean bisect (job 3515386) for comparison:

  | Segment | Time | Ops after | While loops | 1-step: time, ops |
  |---|---|---|---|---|
  | `memory_effects_opt` | 33 s | 66,425 | 4 | 33 s, 64,241 |
  | `kernel_raise` | 73 s | 72,734 | 4 | 71 s, 71,048 |
  | `batch_opt2` | 3 s | 72,625 | 4 | 3 s, 70,944 |
  | `enzyme` | 285 s | 523,574 | 18 | 282 s, 512,567 |
  | `post_enzyme_inline` | 8 s | 451,030 | 14 | 8 s, 441,697 |
  | `post_enzyme_main_patterns` | **> 1 h 46 min, cut** | | | 1570 s with `while_deadresult`, ~90 s without |

  So `while_unroll_threshold = 2` did **not** unroll the forward time-step loop: the module entering
  Enzyme has the same 4 loops and 2% more ops than at 1 step, exactly the rolled 2-step module. The
  whole excess is the first post-Enzyme pattern application with the threshold at 2.
- Reactant's main pattern list (481 entries, built locally with threshold 2) holds `enzyme_hlo_unroll(2)`
  at index 257, in both the pre- and the post-Enzyme applications. Pre-Enzyme it left the `@trace`
  loop alone (reason not yet checked: the loop's form under `checkpointing = true`, or its trip count
  not visible to the pattern). Post-Enzyme it meets the reverse loops with trip count 2, 64k iteration
  arguments and 294k-op bodies (finding 3), and the greedy driver does not return in 1 h 46 min.
- Conclusion: "unroll before differentiation" through `WHILE_UNROLL_THRESHOLD` does not do that here; it
  unrolls (or tries to) after differentiation, at the worst possible place. Unrolling at trace time
  instead (a plain Julia `for` in `window_objective` in place of `@trace for`, so the forward code is
  straight-line and Enzyme's reverse pass is too) is the way to test the unrolled rung. The twin 3530024
  is left in the queue to see whether segment 6 ever finishes in 5 h and how large its output is.

### 2026-10-26

- Collected the twin 3530024 (ran 10-25 11:18 to 16:18, c305-002, TIMEOUT): segments 1–5 reproduce the
  dev run to the op (enzyme 274 s), then segment 6 `post_enzyme_main_patterns` ran **4 h 47 min** without
  finishing. No module after segment 6, so its size is unknown. Nothing of ours left in the queue.

### 2026-10-27

- `unroll_steps` (`1b8969ff`): `unrolled_window_objective` is the window with a plain Julia `for`
  (unrolled while tracing); `window_function(unroll_steps)` picks it or the `@trace` one in
  `build_primal`/`build_gradient`, and `gradient_core!` takes the window as its first argument.
  `test_omip_adjoint.jl` reads `unroll_steps` from the config. Loads locally; the selector and
  signatures checked. `twodegree_nz20_2step_unrolled.json` now uses `unroll_steps = true` with the
  threshold at 0 (same output path as before).
- Submitted as job 3536598 (`gpu-a100`, 8 h rather than 5 so the gradient compile cannot be cut),
  stages primal + gradient. Pending (Resources).

### 2026-10-30

- Job 3536598 collected (ran 10-30 11:11 to 13:13 CDT on c310-003, exit 1 from the Taylor `@test`): model
  build 1246 s, primal compile 925 s, primal −5.3233 Sv (first call 457 s, repeat 0.1 s, drift 0),
  gradient compile **53.2 min**, first call 965 s, second 0.45 s, repeat |ΔJ| = |Δg| = 0, max |g|
  4.973e-3 Sv per m/s, all finite; peak device memory 31.6 GiB (the reservation). Census as at 1 step
  (40 `u`, 116 `S` NaN; columns listed in the log), now with finite non-zero shadows in the atmosphere
  fields and radiation too. Taylor: f0 −5.3233, gᵀd +1.9114e-2, FD slope +2.8721e-2, rel_err 0.503,
  MISMATCH. Logs `logs/OMIPUnroll2T.{o,e}3536598`, results
  `results/omip_adjoint_twodegree_nz20_2step_unrolled.jld2` (on LS6).
- Diagnosis (finding 4): the residual is first order and Δf/h is constant, so the primal is smooth and the
  adjoint is short by a fixed part of the sensitivity, the one through the step-1 fluxes that `reset!`
  computes from the perturbed winds outside the window. The fix is to differentiate the flux computation:
  `refresh_diagnostics!` moves into the window. Not applied yet.
- Local environment check (Kaimon session, Julia 1.13.3): `Pkg.resolve()` on a scratch copy of
  `../Project.toml` succeeds with no package change beyond stdlib JLL bumps; the "project has changed"
  warning is only the 1.12 → 1.13 project-hash scheme. One ignored compat entry in the root package:
  `LibCURL = "0.6.4"` (needs `"0.6.4, 1"` on 1.13).
- Reactant 0.2.290 → 0.2.303 (`017f6230`): `Reactant = "=0.2.303"`, `Enzyme = "0.13.216"` in
  `Project.toml`. Locally the targeted update moves Reactant, Reactant_jll (0.0.413 → 0.0.436), EnzymeCore
  (0.8.23 → 0.8.26) and Enzyme_jll (0.0.303+1) plus stdlib JLLs; OMIPAdjoint loads, every Reactant
  internal the scripts use still exists, the default `WHILE_UNROLL_THRESHOLD` is now 4 (ours sets 0).
  `Pkg.resolve()` alone refuses ("empty intersection between Reactant@0.2.290 and project compatibility"),
  so the LS6 manifest is moved by job 3543329, and the three timing jobs wait on it with `afterok`.
- Update job 3543329 failed: LS6 resolved against Vista's General registry from 10-18 (Reactant ≤ 0.2.295),
  because `Pkg.update` only refreshes registries in the first depot and LS6's has none. The one-off script now
  refreshes the depot that holds General first (Vista's shared registry becomes newer too; harmless, manifests
  pin versions). Resubmitted as 3543579; the three timing jobs retargeted to it with `scontrol update`.
- Update 3543579 completed in 9 min; the LS6 manifest is on Reactant 0.2.303 / Reactant_jll 0.0.436 /
  Enzyme_jll 0.0.303+1 with Oceananigans unchanged at 0.113.5. The three timing jobs are released.
- 0.2.303 regression (jobs 3543330/1): the y-boundary flux kernel of a field with a `Zipper` north and no-flux
  south boundary writes nothing; raised, it becomes an operand-free side-effect-free `enzymexla.jit_call` that
  the forward pipeline deletes but the Enzyme pass cannot differentiate. Reported upstream the same day by
  glwagner: EnzymeAD/Reactant.jl#3636 (MWE) and CliMA/Oceananigans.jl#6396 (adds `ZBC` to `NotFluxBC`). Reactant's
  own raise pipeline string is identical between 0.2.290 and 0.2.303; the change is in Reactant_jll 0.0.413 → 0.0.436.
  Fix `cd417288`: OMIPAdjoint adds `compute_y_bcs!(…, ::NotFluxBC, ::ZBC, …) = nothing` (same dispatch as #6396,
  checked locally: u, v and c on a CPU TripolarGrid all dispatch to it, no ambiguities), with a TODO to drop it
  once the pinned Oceananigans includes #6396. Primal on 0.2.303 already shows: model build 809.5 s, primal
  compile 476.8 s, first primal call 428.8 s.
- Reactant 0.2.303 compile times (1 step, Nz = 20, with `cd417288`): gradient compile 33.8 → 29.9 min (−12 %),
  coupled MLIR 909 → 807 s (`all` 732 → 616 s, `post_op_transpose_reshape` 97 → 119 s), coupled XLA 1124 → 960 s,
  first gradient call 903 → 778 s, primal compile ≈ 8–9 → 7.8 min. Numbers (primal, census, zero gradient) are
  unchanged. 2-step unrolled rerun 3543332 still queued on `gpu-a100`.
- 11-03: 3543332 still queued after 3.5 days (400 pending on `gpu-a100`). Job 3536598 ran 2 h 02 min of which the
  primal stage was 23 min, so a gradient-only 2-step run fits the dev queue on 0.2.303: 3548754. 3543332 stays
  queued as a fallback; cancel it if 3548754 completes.
- 11-03: the container mount failures (3548754 on c301-004, 3548900 on c301-001) are the image on `/work`:
  from `/scratch`, c301-001 mounted it (3548971). `$WORK/containers/julia_1.12_ls6.sif` is now a symlink to the
  `/scratch` copy; the original is `julia_1.12_ls6.work.sif` beside it. Undo with `mv`. `/scratch` purges files
  unread for 10 days.
- 2-step unrolled gradient compile on 0.2.303: 81.7 min gradient-only (3548971) against 53.2 min on 0.2.290
  after a primal compile (3536598). Not yet a like-for-like comparison: in 3536598 the primal compile (925 s) came
  first and may have done Julia/tracing work that the gradient compile then reused. The environment step took
  the same time in both (7.3 vs 7.75 min) and the model build was faster (913 vs 1246 s), so slow `/work` does
  not explain it. 3543332 (same config as 3536598, `gpu-a100`) gives the like-for-like number; it stays queued
  and now picks up the `/scratch` container through the symlink.
- 11-04, 2-step unrolled like for like (3543332 vs 3536598): Reactant 0.2.303 nearly doubles the gradient compile,
  53.2 → 99.6 min (81.7 min in the gradient-only run 3548971, so ±10 min between runs), while every other stage
  is faster (build −25 %, primal compile −11 %, first gradient call −15 %) and all numbers are bit-identical. At
  1 step the gradient compile fell 12 %. So the regression scales with the unrolled module, not a fixed cost.
  Which stage (tracing, the `all` rewrite pipeline, `post_op_transpose_reshape`, XLA) is not known yet; a 2-step
  `unroll_steps` attribution run would say, but exceeds the dev queue's 2 h.
- 11-04, attributing the 2-step regression (user chose option 1): `compile_attribution.jl` takes `unroll_steps`
  (`c408639b`). The stage split runs on both versions from the same commit; 0.2.290 from a detached worktree on
  `/scratch` with the pre-update manifest (never committed), so the two differ only in packages. Remove it with
  `git worktree remove /scratch/09603/ajseth/NumericalEarth-0290` when done.
- 11-05, the 2-step regression attributed (3555525 on 0.2.290 vs 3555512 on 0.2.303, same commit; totals match the
  test runs, 54.0 / 81.7 min). All of it is post-Enzyme pattern application (MLIR `InterpreterPass`, the
  Enzyme-JAX rewrite lists):

  | | 0.2.290 | 0.2.303 |
  |---|---|---|
  | `all`: pattern applications before Enzyme | 133 s | 110 s |
  | `all`: Enzyme (`DifferentiatePass`) | 666 s | 266 s |
  | `all`: the four pattern applications after Enzyme | 83 + 17 + 27 + 17 = 145 s | 600 + 238 + 169 + 238 = 1244 s |
  | `post_op_transpose_reshape`: six pattern applications | 17–39 s each, 152 s | 167–246 s each, 1305 s |
  | tracing | 212 s | 179 s |
  | XLA | 1692 s | 1538 s |

  Pattern work on the reverse-pass module is ~8.5× slower (297 → 2549 s); Enzyme and XLA got faster. At 1 step
  the same pipelines did not regress (`all` 732 → 616 s, `post_op` 97 → 119 s) with a module of similar size
  (439k ops), so it is specific to the unrolled 2-step reverse module, not to op count. Next: dump the
  post-Enzyme module on 0.2.303 and bisect the pattern list on it (`pass_bisect.jl`) to name the pattern(s),
  then report upstream with the module.

### 2026-11-07 to 11-10 (moved from STATUS.md on 11-18)

Queued on LS6 (11-07; results 11-08):

- **Grad1Section 3566763 VERIFIED** (11-08, dev, `1da8855f`, 1:25:52; resubmitted from `gpu-a100` 3561032,
  `twodegree_nz20_1step.json`): CPU twin J −14.3509 Sv, traced primal vs CPU twin 7.5e-13, rolled 1-step
  gradient compile 31.9 min, first call 847 s, repeat 0.47 s exact; gradient vs primal J 3.7e-16; Taylor
  rel_err 6.1e-5, second-order remainder. File `results/omip_adjoint_twodegree_nz20_1step.jld2`.
- **Grad1Frozen 3564718 done** (11-08, 57.7 min, 1 step unrolled, `frozen_mixing`, `b0418df6`, staircase
  section): build 916 s, compile 22.7 min (22.2 unfrozen, 3560476), first call 768 s, second 0.37 s, J −14.3509 Sv,
  max|g| 1.09e-2 Sv per m/s, repeat drift 0. Against the full model's finite difference: gᵀd 4.49911511e-2,
  FD slope 4.49959212e-2, rel_err 1.06e-4, **GRADIENT VERIFIED**, remainder second order (rate 4.0 → 3.7 until
  roundoff below h = 1/16). Freezing CATKE's κ costs 1e-4 at 1 step and saves no compile time here. Against
  the full-mixing gradient 3566763 (Float64 forcing; J differs 2.9e-7 from the forcing precision alone):
  cosine 0.99999968, norm ratio 0.99984, max|Δg| / max|g| 1.2e-3; the forcing precision accounts for ≲ 3e-5
  (from the 2-step pair), so this is the frozen-mixing error.
- **Grad2Ckpt 3565170 failed its J check** (11-08, 1:36:45, Revolve, 1 checkpoint): build 916 s, primal
  compile 484 s, primal J −28.563087893063496 (repeat exact), **gradient compile 27.1 min** (47.8 for the
  unrolled 2-step window), first call 2230 s, max|g| 1.11e-2, finite. Its J differs from the primal's by
  7.5e-8 (relative), the fused unrolled gradient (3561033) by 3.6e-12; my `@test rel < 1e-8` aborted the job
  before the census, repeat and Taylor check, so no gradient was saved. The check now warns and records
  instead (`211728c9`). The old file is `..._2step_checkpointed_3565170.jld2`. Rerun 3565514 failed at model
  build on `afcb086f` (below).
- **Grad2Ckpt 3565554 VERIFIED** (11-08, `1da8855f`, 1:39:02): primal J −28.563087573790 (repeat exact),
  gradient compile 27.1 min, first call 2368 s (the five Revolve thunks each pay a first-call cost), repeat
  0.82 s with max|Δg| 6e-36; gradient vs primal J 1.6e-15; Taylor rel_err 2.0e-7, second-order remainder down
  to h = 0.125. Against the unrolled 2-step gradient 3561033 (Float32 forcing): J 1.1e-8, cosine 0.9999999996,
  norm ratio 0.999996, max|Δg| / max|g| 2.9e-5, i.e. the forcing precision. NaN shadows on the same seam
  columns as before (82 u, 160 v, 8 S). File `results/omip_adjoint_twodegree_nz20_2step_checkpointed.jld2`.
- **Host clocks baked into compiled functions** (StepConsist 3565513, `step_consistency.jl`, log kept as
  `StepConsist.o3565513.before_clock_fix`): under ReactantState the `EarthSystemModel`, `PrescribedAtmosphere`
  and `PrescribedRadiation` clocks were host `Clock{Float64}` (NumericalEarthReactantExt's `same_time_type`
  accepts them beside the ocean's `ConcreteRNumber` clock). The atmospheric and radiative interpolation reads
  `coupled_model.clock.time`, so each compiled function used the forcing time it was traced at, and tracing
  ticked the host clocks (0 → 14400 s after compiling the 1- and 2-step windows). Separately compiled step vs
  window: 5.2e-3 at 1 step, 6.5e-4 at 2; atmosphere state, CATKE and fluxes differ O(1). A rolled window gives
  every iteration the forcing of its trace time. Earlier verified results stand: 1-step windows and the
  unrolled 2-step window were traced from a fresh clock (unrolling advances the host clock step by step), and
  the rolled 2-step primal's stale value only enters the fluxes after the last step, which J does not see.
  Fixed in OMIPAdjoint (`afcb086f`, `Clock(grid)` for all three). With the time traced, Oceananigans'
  `ifelse(n₁ == n₂, ψ₁, ψ̃)` returned `Union{Float32, Float64}` for the Float32 JRA55 slices and Reactant could
  not raise the atmospheric interpolation kernel (3565514, `reconcile_state!`); the in-memory forcing is now
  Float64 (`1da8855f`; CPU 2-step J −28.5630876 vs −28.5630879 with Float32). **Verified** by StepConsist
  3565553 (`1da8855f`; 3565543 cancelled, it had started on `afcb086f`): no host number changes during any
  compile; separately compiled refresh + step vs window, J relative difference 2.2e-15 at 1 step and 1.1e-15
  at 2 (window J −28.563087573790813, matching the CPU twin); every device array agrees to ≤ 6e-11 relative
  (CATKE κ, the implicit solver's scratch). Upstream TODO: convert ψ₁ in Oceananigans'
  `interpolate`/`time_interpolated_getindex`.
  Upstream: NumericalEarth's `default_earth_system_clock` and the prescribed components' default
  `Clock{Float64}` should be device clocks on ReactantState.
- Longer rollouts on `gpu-a100-dev` (11-09, `3c70bde4`; 3565171 cancelled after a day in `gpu-a100` Priority):
  Grad8Ckpt 3570013 (8 steps, 3 checkpoints), Grad84Ckpt 3570014 (1 week, 12 checkpoints, 60 slices) and
  Grad360Ckpt 3570015 (30 days, 30 checkpoints, 248 slices, gradient stage only to fit 2 h). All three ran
  end to end and saved their gradients (8: 52 MB local; 84: 197 MB and 360: 813 MB on LS6 only); all three
  failed the old Taylor verdict.

  | steps | build | gradient compile | first call | repeat | J (Sv) | grad vs primal J | small-h Taylor |
  |---|---|---|---|---|---|---|---|
  | 8 | 931 s | 28.4 min | 2350 s | 3.5 s | −11.28 | 3.6e-14 | second order; Richardson 2.6e-6 |
  | 84 | 1022 s | 27.3 min | 2241 s | 28 s | −15.97 | 2.1e-11 | noise ±2e-4 in Δf; agrees to ~3e-3 |
  | 360 | 1423 s | 29.1 min | 2367 s | 104 s | +16.63 | (no primal) | Δf ≈ 8e-4 + h gᵀd; 1e-2 |

  Compile and first call are flat in the step count; a full 30-day gradient costs 104 s once compiled.
  The first call's ~39 min is host-side: XLA logs nothing between "COMPILED" and the end of the first call
  (it does log every compile), so it is most likely Julia compiling the five thunks' call wrappers for the model
  type (ECCO4's smaller model: 753 s). The old verdict's six-point fit was dominated by h = 1 (8 steps: rel_err
  1.08e-3 though the remainder is O(h²) down to 6.5e-7); it now fits the three smallest h (`c1dcb8b1`;
  earlier runs: 2-step 1.9e-6, 1-step 2.7e-6, ECCO4 8.1e-6). For 84 and 360 steps the finite difference is
  not smooth: the remainder stops falling with h (84) or Δf keeps a ~8e-4 Sv jump as h → 0 (360), as if
  discrete switches (CATKE's convective/stable branches, `ifelse` limiters) flip under any perturbation.
  The adjoint differentiates the branch taken, so FD with h ≥ 1/32 m/s cannot check it there.
  FD scans (11-10): the first submission (3571246–8) failed to precompile OMIPSimulations, because the 11-09
  merge of upstream `ss/omip-prototype` (`ba7f0eeb`) brought `a44003cf`, which includes
  `src/extended_halo_checkpoint_patch.jl` that upstream committed only in `c6eede8f` (with a fold-halo patch
  and a `restore_prognostic_state!` override). At the user's choice the merge is reverted (`9f9c1f90`; the tree
  outside `adjoint/` and STATUS equals `6c0d6357`, the code of the saved gradients); merge upstream again after
  the scans and re-verify. Resubmitted as FDScan8 3571322, FDScan84 3571323, FDScan360 3571324 on dev, stages
  `primal,fd_scan`: forward and central differences of the compiled primal along each saved gradient for
  h = 1 … 6e-8 m/s (25 octaves, ~1–6 s per evaluation), 8 steps as the smooth control. The user expects the
  adjoint will in practice have to freeze the turbulence (`frozen_mixing`).
  **Results (11-10, all three completed; f0 equals the saved J to 4e-14, 2e-11, 4e-12):** the adjoint is the
  exact local derivative at every length; the objective is piecewise smooth with small jumps.

  | steps | gᵀd (Sv per m/s) | smooth neighborhood along ±d | FD vs gᵀd there | jumps in f | central diff. at h = 0.25–1 |
  |---|---|---|---|---|---|
  | 8 | 0.1842 | all h ≤ 1 | central 4e-9 – 2e-8 (h = 2e-3 – 2e-2), forward O(h) | none | 4e-4 |
  | 84 | 0.6766 | h ≤ 2.4e-4 | central 4e-9 (h = 1.2e-4), forward 2e-6 | 1e-6 – 3e-4 Sv for h ≥ 4.9e-4 | 5e-3 – 7e-3 |
  | 360 | 0.7346 | +d: h ≤ 1.2e-4; −d: h ≤ 4.8e-7 | forward 1e-6 – 2e-5 (h = 2e-6 – 3e-5) | 2.6e-7 Sv at h ∈ (4.8e-7, 9.5e-7) along −d; up to ~1e-3 Sv for h ≥ 6e-5 | 2e-3 (h = 0.5), 5e-4 (h = 0.25) |

  The jumps are discontinuities of f itself (constant offset over a range of h, e.g. −2.6e-7 Sv along −d at
  360 steps from h = 9.5e-7 to 3e-5), not kinks: discrete switches in the forward model (CATKE's convective
  and stable branches are the likely source). Their size grows with the window (none at 8 steps, ≤ 3e-4 Sv at
  84, ~1e-3 Sv at 360), so the old Taylor checks (same direction, h ≤ 1e-2) failed on the jumps, not on the
  gradient. At finite amplitude the jumps are negligible: over h = 0.25–1 m/s the secant slope matches gᵀd to
  0.05–2 % at 30 days. Along d = g/|g| the signal is largest; along other directions the same jumps weigh more.
  Freezing the mixing in the adjoint does not change f or its jumps; it changes what the gradient
  approximates, so its check is the large-h secant, not small-h Taylor.
  Files: `results/omip_adjoint_twodegree_nz20_{8,84,360}step_fd_scan.jld2`, logs `FDScan*.o357132{2,3,4}`.
- **Frozen mixing at 84 and 360 steps** (11-10, Frozen84 3572831, Frozen360 3572832, `8604de03`): both ran
  end to end; "FAILED" is the small-h Taylor verdict on the jumps (the Taylor rows were then not saved; fixed
  by saving before the `@test`). Reduced on a CPU node (ReduceGrad 3573710, `reduce_gradients.jl` via
  `omip_cpu.slurm`; 3573177 failed because `omip_adjoint.slurm`'s full precompile loads Reactant's CUDA
  extension, which fails without a GPU). Cosine(full, frozen) 0.99964 (84) and 0.99418 (360), norm ratio
  0.9963 and 0.9905. Against secants over h = 1/32 … 1: along d_full the full gᵀd is −0.6 % / −0.2 % and the
  frozen −1.0 % / −1.7 %; along d_frozen full −0.1 % / −1.0 %, frozen −0.4 % / −1.3 %. So the full adjoint
  predicts the finite response slightly better, and freezing saves no time (compile 29.0 / 30.1 min, first
  call 2675 / 2475 s, repeat 27 / 114 s). Uniform-wind sums differ more than the cosine suggests: at 30 days
  Σ∂J/∂v₁₀ is +0.32 (full) vs +0.76 (frozen) Sv per m/s, and the full map's Caribbean peak is absent from
  the frozen one. Next check: FD along uniform u₁₀ and v₁₀ at 30 days. Writeup with figures:
  `experiments/OMIPSimulations/adjoint/papers/omip_amoc_adjoint.tex`.
- **ECCO2Ckpt 3566764 VERIFIED** (11-08, dev, `1da8855f`, 1:04:54; resubmitted from `gpu-a100` 3565218):
  build 292 s, CPU twin J −34.9752 Sv, primal vs CPU twin 2.9e-12, 2-step checkpointed gradient wrt the stress
  compile 27.4 min, first call 753 s, repeat 0.54 s exact, gradient vs primal J 9.8e-15, max|g| 1.56 Sv per
  N m⁻² (the log's "Sv per m/s" label is JRA55's). Taylor (h0 = 0.1) rel_err 7.1e-4 from the averaged slope,
  which the h = 0.1 point dominates (remainder 6.5e-4, then 8e-6 at h = 0.05); at h = 3.1e-3 the remainder is
  2.3e-6 of h gᵀd. Same seam NaN shadows. File `results/ecco4_adjoint_nz20_2step_checkpointed.jld2`.
  Setup: `PrescribedFluxOcean`,
  ECCO4 1993-01 initial state and monthly stress, net heat and net freshwater fluxes, CPU twin, primal,
  2-step checkpointed gradient wrt the stress. Local CPU build checked (2 steps: J 0 → −35.0 Sv from rest,
  stress ≤ 0.4 N m⁻², heat flux −530…+230 W m⁻², freshwater −37…+200 mm/day). The Earthdata credentials
  (`ECCO_USERNAME`, `ECCO_WEBDAV_PASSWORD`) are now exported in LS6's `~/.bashrc` (copied from Vista);
  oceFWflx for all of 1993 is cached (job 3565274).

Checkpointing v0.13.0 was added to LS6's adjoint Manifest by a `development` job (3565146, `PRESERVE_ALL`)
before pulling, so pending jobs kept a consistent environment.

**Grad2Section 3561033** (11-07, 1:22:49, 2 unrolled steps on the staircase section, quadratic-fit verdict):
build 920 s, compile 47.8 min, first call 761 s, J −28.5631 Sv, max|g| 1.18e-2 Sv per m/s, **GRADIENT
VERIFIED** (rel_err 9.18e-7). Sensitivity sits on 26.5°N with peaks at the staircase steps (63°W, 28°W);
uniform 1 m/s: −0.257 Sv (u), +0.658 Sv (v). J of −28.6 Sv 4 h from rest is likely the spin-up transient
(row 41 gave −5.3); the CPU twins of 3566763 (1 step) and StepConsist 3565553 (2 steps) match the traced
objective, and ECCO4's initial state gives −35.0 Sv after 2 steps, so it is the spin-up from rest.

**Grad2Window 3560703** (11-07, 81 min, 2 unrolled steps, gradient only, `4cc69c3e`; 3559769's
result kept as `..._2step_unrolled_gradient_3559769.jld2`): build 923 s, compile 47.3 min, first call 734 s,
second 0.43 s, J −5.3233 Sv, max|g| 8.19e-3, same seam NaN census as at 1 step. Taylor reports MISMATCH
(rel_err 3.0e-3) but the gradient is right: |Δf − h gᵀd| falls 4.0× per halving (second order) and
(Δf − h gᵀd)/h² is constant (2.07–2.14e-4) over h = 1 … 1/32, so the check's averaged successive-difference
slope carries the curvature c(hᵢ + hᵢ₊₁), which predicts the whole 3.0e-3; a quadratic fit Δf = a + g h + q h²
gives rel 9.3e-5 (2.3e-4 at 1 step). The verdict needs that fit (or a remainder-order test).

**The objective is not at 26.5°N in the Atlantic.** On the 2° `TripolarGrid` (180 × 60) the rows already curve
at 26°N: `nearest_row` probes i = Nx ÷ 2 (111°W, Pacific) and picks row 41 (26.4°N there), which across the
RAPID span (280–346°E) runs from 28.4°N at Florida to 33.8°N. The wind sensitivity map (2-step, local plot)
follows that row: Ekman-signed ∂J/∂u < 0, ∂J/∂v > 0 along it; a uniform 1 m/s gives −0.35 Sv (u), +0.42 Sv (v);
> 99.999 % of Σ|g| in the North Atlantic. Fixed in `b0660e21`: a staircase of v- and u-faces along 26.5°N
(rows 38–40, within ±1.4° of the line); every AMOC value before it is row 41's.

**First verified gradient: Grad1Window 3560476** (11-07, 56 min, 1 unrolled step, gradient only,
`twodegree_nz20_1step_unrolled_gradient.json`, on `4cc69c3e`, which moves `refresh_diagnostics!` into the
differentiated window; `reset!` only restores the snapshot, `build_reset` removed): build 925 s, gradient
compile 22.2 min, first call 680 s, second 0.31 s, J −1.3433 Sv, max|g| 7.22e-3 Sv per m/s, finite, repeat
drift 0. Taylor: gᵀd 2.66807157e-2, FD slope 2.66993605e-2, rel_err 7.0e-4, **GRADIENT VERIFIED**; the
remainder |Δf − h gᵀd| falls 4.5× per halving of h (second order). Census: NaN in 82 `u`, 160 `v`, 8 `S`
state shadows, all on the fold seam (j = 60–61, i ∈ {0, 1, 2, 90, 91, 92, 180}), not reaching the winds.

Grad2NoCSE 3559769 (done 11-06, `fb295782`, `cse_reduce_transposed` excluded): gradient compile **47.3 min**
(99.6 with the pattern, 3543332; 53.2 on 0.2.290), build 939 s, first call 1073 s, second 0.43 s; J, gᵀd
1.91137470e-2 and FD slope 2.87207311e-2 identical to 3543332, Taylor MISMATCH as before (finding 4).
**The 0.2.303 2-step regression is `cse_reduce_transposed`** (new Enzyme-JAX pattern): LS6
bisect 3558732/3 (pattern code, not module: 0.2.303 patterns 1189–1503 s on either module, 0.2.290 151–154 s),
then local CPU bisects on the dumped modules: excluding that one pattern restores 0.2.290's times with identical
output (it never fires; quadratic candidate search over reduces sharing one init). Excluded by default
(`fb295782`), confirmed by 3559769; upstream report pending.
2-step regression attributed (3555512 vs 3555525): post-Enzyme pattern application 297 → 2549 s
(the `InterpreterPass`es after `DifferentiatePass` in `all` and in `post_op_transpose_reshape`); Enzyme 666 → 266 s
and XLA 1692 → 1538 s got faster. 0.2.290 worktree kept at
`/scratch/09603/ajseth/NumericalEarth-0290` for the comparison. Reactant 0.2.303 / Reactant_jll 0.0.436 on LS6 since 10-30, with the OMIPAdjoint `Zipper`
override (`cd417288`; EnzymeAD/Reactant.jl#3636, CliMA/Oceananigans.jl#6396). Compile times against 0.2.290:

| | 1 step (3544007/8 vs 3516163/3516091) | 2 steps unrolled (3543332 vs 3536598) |
|---|---|---|
| model build | 842 s (≈ 19 min) | 929 s (1246 s) |
| primal compile | 466 s (≈ 8–9 min) | 824 s (925 s) |
| gradient compile | 29.9 min (33.8) | **99.6 min (53.2)**; 81.7 min gradient-only (3548971) |
| first gradient call | 778 s (903) | 818 s (965) |

All numbers (primal, gradient, census, Taylor values) are identical. The 2-step gradient-compile regression is
not attributed yet. Container: `$WORK/containers/julia_1.12_ls6.sif` links to a `/scratch` copy (mounting from
`/work` timed out on 11-03).

### 2026-11-11 to 11-13

- Time-averaged objective and flux gradients (`b413a808`), Pillar-style lead maps (`1b807e70`). 90 days frozen
  bounded (3574422), full CATKE NaN (3574421); 1 year and 180 days frozen NaN (3576176, 3576763). Variants
  without GM, with upwind3, at Δt = 1 h all blow up (3576463, 3576772, 3576780).
- 11-12: merged upstream `ss/omip-prototype` (`f9d52dcb`), Oceananigans 0.117.2; advection helpers called with
  the new signature (`e00134e3`). Re-verified: JRA55 2-step Taylor 1.6e-4, ECCO4 8-step (3577970).
- Writeup `papers/omip_amoc_adjoint.tex`, three-page and seven-page reports for the advisor.

### 2026-11-14 to 11-16

- Forward health checks (`forward_health.jl`): CFL small (internal-wave 0.44 in the smallest wet cell), SST
  drifts 3 °C over a year, grid-scale noise grows at fronts and convective regions. Tracer diffusion
  (Laplacian, biharmonic) and the departures from Simone's `omip_simulation(:halfdegree)` recorded in the
  advisor report (`2359d646`).
- Vista gradients work (1144920). `REACTANT_ENZYME_ISSUES.md` lists eight issues; 11-16 Enzyme-JAX fixed #3969
  (`uitofp`), #3970 (`cse_reduce_transposed`) and #3971 (zero shadow carries), reported from ReactOcean.
- Convection check: 1-year adjoint hot spots all in unstable columns; convective adjustment and forward
  viscosity did not remove the growth (dead ends).

### 2026-11-16 to 11-18

- Adjoint-only damping implemented (`939d9986`): the forward damping step on scratch fields between halo fills,
  transposed by Enzyme so the adjoint's pending halo contributions and the fold signs come out right. Dot
  product 2.6e-15; 8-step zero damping 2e-12 from the undamped gradient; 10⁴ m²/s changes it 1–2 %. It does not
  bound the 90-day or 1-year adjoints.
- `start_date` (`7e70e544`): 60 days from 1993-11 explode, so the forward drift is not the cause. Twin forward
  runs (`c5b51c48`): forward perturbations grow at 12–15 days per e-fold in both seasons (finding 7).
- The 90-day January window explodes on 0.117.2 (finding 8); the earlier healthy result was 0.113.5's.
- Reactant 0.2.309 under Julia 1.12 removes the first-call cost (finding 9); under Julia 1.13 the first compile
  stalls.
- 1°: the first H100 attempts hit a bad node (c318-002); on c318-001 the forward model goes NaN at Δt = 2 h.

### 2026-11-19

- `oc117` on Reactant 0.2.309 (`8cfba671`): 2-step test verified (1153869); the 8-step gradient matches 3577970 to
  round-off with a 27 s first call (1153870). The `cse_reduce_transposed` exclusion stays.
- `AdjointTrace` (`4d86b63a`). The 90-day January window traced with WENO and with upwind3 (1153999, 1154000):
  both explode in bursts at the Kuroshio separation, then the Grand Banks (finding 10), so the near-boundary
  WENO change is not the cause.
- Job 3577970's own Taylor verdict is MISMATCH (relative error 4.3e-3): R1 is non-monotonic above h = 0.0125
  and flat below it, the jumps in J; the smallest-h secant matches gᵀd to 1e-5.
- GM/Redi off, same traced window (1155069): bounded (adjoint ≤ 1.25e5, max|∂J/∂τx| 2.7). `step_jacobian`
  stage (`7fbf624e`; 1155076): one step's adjoint grows 16.2 per step at x₉₇₈ and 3.99 at x₁₀₄₄, in single
  cells near the surface (Barents Sea, Grand Banks) where Redi's `ϵκR₃₃` shadow also peaks (finding 11).

### 2026-11-20

- GM/Redi off, `step_jacobian` (1156053): 1.21 and 1.30 per step, so GM/Redi carried the 16.2.
- `frozen_buoyancy_gradients` (`7f69e3bd`): one-step growth 1.00 and 0.99 (1156065); the traced 90-day window is
  bounded, prognostic adjoint ≤ 4.9e3, max|g| 3.9 (1156066). J moved 1.1e-4 from 1153999 (finding 12).
- The J shift: stored gradients made CATKE's TKE step read the stage's starting N² (CPU,
  `buoyancy_gradient_check.jl`). Fixed in `6df20f28`; rerun 1157589 gives J 2.1e-6 from 1153999, still bounded.
- 1-year window with frozen gradients (1157526): finite for the first time, but S bursts to 2.7e11 at 297°E
  61°S on day 204 and max|g| is 7.6e5 (finding 13).

### 2026-11-21

- 1° forward health (1158106–8): Δt = 2 h with 50 substeps is NaN by day 1; 100 substeps and Δt = 1 h both
  finite for 90 days and agree to 0.04 Sv in J (finding 14). Next: the 1° gradient at Δt = 2 h, 100 substeps.
- 1° gradient (1158947): forward fine (J 16.36 Sv), adjoint NaN with frozen mixing and gradients; bursts from
  day 85 in the southwest Indian Ocean (finding 15). Next: 1° `step_jacobian`, with and without GM/Redi.
- First draft of the JAMES manuscript (`8678e808`). Forget et al. (2015, Sect. 4.2): the MITgcm adjoint already
  omits the dependence of the isopycnal slopes on density, so the paper claims the diagnosis, not the remedy.

### 2026-11-22

- Secant check of the 2° 90-day frozen-gradient adjoint: 0.2–0.6 % along its own direction (1159299, finding 16).
- 1° `step_jacobian`: 19–24 per step with frozen gradients, 6.5–10 with GM/Redi off, all in momentum
  (finding 17). The stage ran out of GPU memory at 1° until the stepping loop collected garbage (`be2f14a4`).
- 1° `step_jacobian` with upwind3: 0.99 per step; at Δt = 1 h with WENO: 2.9 and 4.7 per step (finding 18).
  WENO's weights carry the 1° one-step growth.
- 1° 90-day traced gradient with upwind3 (1161433): bounded, ≤ 7.2e2, max|g| 1.2, J 14.51 Sv (finding 19).
- 1° lead-time sensitivity maps from 1161433 (`configs/plot_lead_ecco4_onedegree_nz20_90day_frozen_gradients_upwind3.json`)
  and `uniform_response.jl`: the response to a uniform unit flux over the Atlantic agrees with 2° (WENO) to
  1–7 % at a one-month lead for all four fluxes; zonal stress 20–55 % at 59 and 90 days; meridional stress, a
  small residual, does not agree beyond one month. 1° per-area maxima are 1.7–5.5× the 2° ones.
- Pillar et al. (2016), read from the CC BY 4.0 copy on Oxford ORA: MITgcm 1°, 33 levels, 1300-year
  equilibrium under climatological NCEP forcing; objective the monthly-mean *maximum* overturning at 25°N;
  their adjoint neglects KPP ("standard practice", citing Hoteit et al. 2005) and the GM eddy advection ("for
  technical reasons"). So the advisor report's "as Pillar et al. freeze KPP" stands. Their only number for
  Fig. 1: +0.01 N m⁻² eastward stress over 3° × basin width at 25°N in the averaging month → −0.84 Sv
  (per-area ≈ −0.4e-10 Sv N⁻¹). Ours (`uniform_response.jl`, last two slices together, 25–28°N, 80.5–13.5°W):
  −0.53 Sv at 2° (WENO), −0.78 Sv at 1° (upwind3); earlier slices +0.02 to +0.07 Sv, as their positive 3-month
  band.
- Calibration prototype (GM/Redi κ, twin experiment, one MPI rank per window; `calibration.jl`, `calibrate.jl`,
  `calibrate_mpi.slurm`, `sharding_probe.jl`). Phase 0: Kap8 (1161897) gave a NaN ∂J/∂κ; windows from
  April, July and October burst with WENO (finding 20), so the windows are repeated with upwind3. Sharding
  probe on LS6 (3605904, two A100s, partition 2 × 1).

### 2026-11-23

- Fold metrics regularized (finding 21): Kap8 census clean, ∂J/∂κ finite (1164017, 1164313).
- `while_deadresult` and `cse_reduce_transposed` are no longer excluded: same compile time and results on the
  pin (1164260–1164263, `REACTANT_ENZYME_ISSUES.md`).
- Calibration phase 1 (1164314): BFGS recovers κ to 0.05 % in 9 iterations, but the frozen adjoint is 0.31 and
  0.76 of the true ∂J/∂log κ (finding 22). It then ran out of GPU memory. Not held buffers (1166395): the
  forward window's 1080 steps each leave device garbage that only a host-triggered GC frees; stepping loops now
  collect when XLA's pool is half full. Gradient checks to attribute the
  shortfall: 90 days with CATKE differentiated, and 14 days frozen, with slopes differentiated, and with
  nothing frozen.

### 2026-11-24

- Calibration phase 2 (1166675): 4 windows over MPI recover κ = 1000.0, 1000.0 by iteration 8; device memory
  peaks at 35.9 of 71.3 GiB with the half-pool collection.
- Grid-scale noise attribution (1167067–1167070, finding 23): the 14-day exact adjoint's flux sensitivities are
  as noisy as the frozen ones; freezing CATKE only moves the noise into the convecting columns.

### 2026-11-25 to 11-26

- Both handoff agents finished; their branches are merged into `oc117` (`6a775aa6`, `b38c2d84`) without the
  `frozen_tke` and `frozen_mixing_above` flags (`e64484e6`). Findings 24–27.
- Calibration keeps the frozen-CATKE adjoint. Reactant.jl #3844 and #3845 filed.
- Flux smoothing merged (`1bc70878`, finding 28). Convecting-column bias accepted; sharding paused after both
  IFRT probes failed in the build (finding 27). κ scan stage (`50fd79d6`); KapScan14/90 submitted.

### 2026-11-27

- KapScan14/90 (finding 29): J(κ) is smooth at h ≥ 0.0125; the frozen adjoint is 0.25–0.9 of its slope.
- Handoffs closed: their results are findings 24–29 and the open items above. `adjoint/handoffs/` removed
  from `oc117`; the full logs are in git at `74d7eb5c` (checkerboard) and `14c43725` (parallelization, on
  `ajs/omip-adjoint-parallel`). `frozen_tke` and `frozen_mixing_above` stay on `ajs/omip-adjoint-checkerboard`.
  The agents' worktrees are removed; their job logs and results are in `adjoint/logs/{checkerboard,parallel}/`
  and `adjoint/results/{checkerboard,parallel}/` of the shared worktree, and the IFRT manifest in `adjoint/ifrt/`.
- One checkout per machine (user, 11-27): `ajs/omip-adjoint-oc117` is checked out in `NumericalEarth.jl` on the Mac
  and on `/work` (Vista and LS6); the worktrees `NumericalEarth-oc117`, `-adjoint`, `-r309`, `-prs` are removed
  (branches kept on the fork). Their untracked outputs moved in: 0.113.5 logs and results under
  `adjoint/{logs,results}/omip-adjoint-0113/` (with its Manifest, preferences and an uncommitted Slurm mail patch),
  r309's under `r309/`. The main checkouts' previous local state is in `git stash` there.
- Checkerboard regions mapped (finding 30). The band-averaged AMOC objective (`92136b15`, 1174907) stays a
  prototype: it does not remove the row stripe, which is in convecting columns at 2° and 1°.
- Error bars for the smoothed flux controls (finding 31, ChkFDSm2 1175918): FD / adjoint 0.9–1.05 along
  regional directions in convecting and stable columns, inside the live model's switch noise. To discuss with the
  user: a smooth convective-mixing surrogate in the adjoint only.

### 2026-11-28

- 0.5° (720 × 360) sizing (`789c085b`): one reverse step needs ~11 kB of device memory per cell, so Nz = 20 fits a
  GH200 (peak 62.3 of 71.3 GiB) and Nz = 40 does not (asks for 102.9 GiB) (finding 32); forward, Δt = 2 h runs 90
  days at both level counts and 3 h is NaN within 10 days on the explicit vertical advection (finding 33).
  `forward_health.jl` now stops at a non-finite objective.

### 2026-11-28 (sea ice)

- Differentiable ocean–sea-ice model started, in stages: S1 thermodynamics only, S2 advection in free drift, S3
  EVP. The ice follows Simone's forward OMIP setup. S1 set up (`1bbaf6de`), frazil Δt fixed (`af7fbc20`), 2-step
  wind gradient of northern ice volume verified with the checkpointed path (`e9238108`, 1178719, finding 35). The
  fused window does not compile with ice.

### 2026-11-29

- The checkpointed gradient now collects before a reverse step unless the bytes in use plus the most a reverse
  step was seen to need (XLA's peak minus the bytes in use after a collection) fit the pool
  (`reverse_step_collecting!`); the half-pool rule stays for forward steps. `test_omip_adjoint.jl` takes
  `gpu_memory_fraction` (sets Reactant's pool fraction before the GPU client exists). `memory_probe.jl` times
  each step to its outputs' completion.
- 0.5° 8-step frozen gradient (finding 34): fits with the pool at 0.9 of the GPU; 19.5 s per 8-step evaluation;
  Taylor 0.3 % at large h, as at 2°.
- Sea ice: findings 35 and 36 recorded; the adjoint trace takes the ice shadows (`323eee95`); 14-day frozen
  window bounded (1179928).
- 1178767 (0.5° 90-day trace) ran out of device memory on a fragmented pool; each RK3 stage is now compiled and
  reversed on its own (`split_stages`, `time_step_stage!`), exact against `time_step!` on the CPU and to
  round-off against the unsplit 2° gradient; 0.5° reverse working set 26 GiB at Nz = 20, 43 GiB at Nz = 40
  (finding 37). Trace resubmitted with it (1180253): bounded over 90 days, 38.5 min per gradient (finding 40).
- Sea ice, the 14-day wind gradient read as wind speed: 95 % of |g|² north of the equator lies along the local
  wind, so without ice dynamics the winds act through the bulk fluxes' speed. Binned on 250 km equal-area cells:
  more wind over the central Arctic, Barents and Kara, Chukchi and Labrador gives more ice, along the Fram Strait
  and Greenland Sea edge less; north of 45°N +6.8 km³ per m s⁻¹ over open water and +1.3 over ice, mostly from
  days 0–4, with the over-ice part negative after day 9. Not checked against finite differences yet.
- Regional finite differences and the Labrador Sea objective (`68b1a21f`): `SeaIceArea`, ice objectives over
  longitude–latitude boxes, air temperature in the ice model's forcing gradient, `initial_state_adjoint`, and
  `fd_regions` scans along wind-speed perturbations (`wind_speed_direction`); checked on the CPU. Submitted
  1180381 (`IceFDreg`, six regions against the 14-day gradient) and 1180382 (`Lab30d`, Labrador Sea and Baffin
  Bay ice area on day 30 from 1993-01, frozen, traced, initial-state adjoint).
- Fenty and Heimbach (2013, JPO 43, 884–904; DOI 10.1175/JPO-D-12-065.1) read: a ⅓° regional MITgcm state
  estimate of 1996/97 (also 1992/93, 2003/04) whose adjoint approximates KPP, GM and the ice dynamics, as ours
  freezes CATKE and the buoyancy gradients. No sensitivity maps. Reference values: thermohaline front at the 15-m
  33.25 isohaline, 0.75 °C isotherm, 1026.6 kg m⁻³ outcrop (December climatology); Irminger Water θ ≈ 4.3 °C,
  S ≈ 34.9 at 200–500 m; quasi-equilibrium 21 Feb – 20 Mar 1997 with MIZ melt up to 6 cm/day balanced by
  advective convergence, ocean sensible heat up to 500 W m⁻², air–ice fluxes < 10 W m⁻², maximum ice area
  1.31 × 10⁶ km²; atmospheric prior uncertainties wind speed 0.5/0.9 m s⁻¹, air temperature 2.5/2.0 °C
  (Table D1). The salinity-preconditioning (SIPW) results are in the companion paper (pp. 863–883), not read.

### 2026-11-30

- Gradient benchmark (finding 42, 1181135–45): the gradient costs 8–10 forward windows at 2° and 16–19 at 0.5°,
  nearly flat from 1 to 90 days; Revolve's counts times the piece times account for it to 10 %. At 0.5° half of
  it is host checkpoint copies. The device need (31 GiB at 0.5°) does not grow with the window; host memory is the
  checkpoints.

### 2026-12-01

- S2, free-drift ice (finding 43): `FreeDriftSolver` and `NonsingularSemiImplicitStress` in
  `adjoint/src/sea_ice_free_drift.jl` and a NaN-safe friction velocity in `src/` (`e6d99fe0`); first-order upwind
  ice advection after incremental remapping failed to compile (1185672, `c4351438`). The 2-step gradient with
  nothing frozen is verified (1185791, rel_err 5.9e-7). The shadow census now covers the ice state (`f7f05b63`).
  Submitted 1186036 (14-day frozen traced window).
- Gate 3 (1186036) finite and bounded; gate 4 (1186285) fails: the frozen free-drift gradient misses the regional
  central differences by factors of −4 to 5 (finding 44). Submitted the 7-day frozen/unfrozen/central-difference
  triple 1186391–3 to separate the freezing from a wrong derivative in the drift path.

### 2026-12-02

- Finding 45: with free drift the unfrozen 7-day adjoint matches regional central differences to 0.89–1.10, the
  frozen one does not (0.16–1.75 of the unfrozen gᵀd); finding 44's 14-day misfit is the freezing.
- Finding 46: unfrozen, the 14-day free-drift adjoint is bounded (TKE shadow aside) and matches central differences
  in five of six regions; the central Arctic over days 9–14 has the wrong sign down to 1/64 m s⁻¹ (1188322).
- Gate 5 started (user: move on, the pack residual stays open): Labrador Sea ice area with free drift, unfrozen,
  30 and 75 days (1188774, 1188775). Baffin Bay left out of the objective (it fills with ice, finding 41).
- Gate 5 gradients finite, no field grows through the trace; but both are one mode at Flemish Cap (316°E, 45–48°N,
  30–180 m) that appears in a 2-day jump at days 16–18 of the reverse sweep; regional central differences
  submitted (1189687) to tell a forward sensitivity from an adjoint artifact.
- Finding 47: central differences say the Flemish Cap mode is an artifact (before day 16 the forward barely
  responds), the late-window adjoint is a derivative. Every-step trace submitted (1189826).
- Every-step trace: the mode is born at day 17 in one cell at 130 m (316°E 48.2°N), ×10 per step for 4 steps, with
  the CATKE and GM/Redi diffusivity shadows in lockstep. Submitted the frozen-slope pair 1189889, 1189891 to
  separate the Redi taper from CATKE.
- Frozen slopes: worse (max|g| 3.2e3), modes move to the Kuroshio and the Norwegian Sea, led by CATKE's Jᵇ shadow.
  Added `freeze_convective_flux!` (stop-gradient on CATKE's averaged surface buoyancy flux); submitted 1190022–26.

### 2026-12-03

- Frozen Jᵇ: no effect alone; with frozen buoyancy gradients max|g| 1.7e4. The convective-flux hypothesis is out;
  partial freezes that cut the N² feedback make the tangent unstable. Small-amplitude central differences submitted
  (1190435) to tell a valid but saturating tangent from a wrong adjoint.
- Small-amplitude scans: the forward jumps by 1e-6–4e-4 at any amplitude; the early adjoint is ≥ 10× the smooth
  response where it is visible. Regularization needed for days 0–15; choice put to the user.
- User chose to freeze CATKE's κc and κe only (κu stays live). `freeze_mixing!` now also takes a tuple of field
  names (`frozen_mixing` may list them); submitted 1190574 (gradient) and 1190575 (central differences).
- κc/κe frozen: worse (max|g| 0.48, mode moves to the East China Sea and the equatorial Pacific) and the late
  window loses its match (3.6–7.9). Whole-field freezes are out; next step put to the user.
- User chose to locate the loop: step-Jacobian power iteration at the birth states submitted (1191565).
- Step Jacobian: leading mode is TKE in single cells just above `minimum_tke`, 650–3500 per step at every state;
  the 1 / e and 1 / √e derivatives there. Added `freeze_small_tke!`; with 1e-6 submitted 1191892–94.
- 1e-6: the Flemish Cap mode 3.4× weaker, late window kept, early window still ~30× the forward. 1e-5 and 1e-4
  submitted (1192451–54).

### 2026-12-04

- Survey of the checkpointing and runtime issues, then a re-evaluation against the code: finding 48 (checkpoint-count
  sweep; what device checkpoints need in Reactant). Benchmark results copied from Vista to `adjoint/results/`.
- Figures from the results files (`papers/figures/gradient_benchmark.png`,
  `checkpoint_sweep_halfdegree_nz20_90day.png`) and the performance report updated as
  `papers/omip_amoc_adjoint_performance_report_20261204.tex` (the 11-30 one kept). Its sharding section still says
  the two IFRT reproducers are not posted; the Open list says posted 11-26 (not checked).
- 1e-5 and 1e-4: late window kept at both. 1e-5 removes the backward growth (e shadow 2.4, every shadow decays
  toward step 0), leaving a bounded T/S sensitivity in the Flemish Cap columns from days 12–16; 1e-4 grows a new
  mode of the opposite sign. Reduced on LS6 3642710.
- S2 paused here, with TKE below 1e-5 constant in derivatives as the working setting. On resuming: the 75-day
  Labrador gradient and the F&H by-level ∂A/∂T₀ comparison with it, or a step Jacobian with 1e-5 at steps 144–192
  for the remaining Flemish Cap T/S sensitivity, or S3 (EVP).
- 0.5° 90 days: central differences along the stress gradient (1192773) and the 12-checkpoint benchmark (1192774),
  configs copied to Vista uncommitted (checkout at `f076bc07`). Adjoint ~2 % low; 12 checkpoints as fast as 24 on
  28 GiB less host memory (finding 49).
- 0.5° 90-day lead maps, unsmoothed and with the flux gradients through Sᵀ twice: the 1° patterns and magnitudes
  (finding 50).
- Configuration comparison of the adjoint's ocean against Simone's `omip_simulation(:halfdegree)`, from reading the
  code (nothing run): `adjoint/papers/omip_adjoint_forward_configuration_report.tex`, a living report with a
  revision log. Largest differences: ECCO4 prescribed fluxes against JRA55 bulk fluxes with restoring; GM/Redi 800
  against 250 at 0.5°; upwind3 on 20 levels at Δt = 2 h, static z, against WENO on 70–100 levels at 30 min, z-star.
  Open: `close_central_american_isthmus!` uses its 2° box at 0.5° too (mask not checked); which forward
  configuration (code or `launch.sh` defaults) is the reference.
- New target (user): 1° on Simone's eORCA1 grid (`:orca`) with 40 levels, ECCO4 prescribed fluxes kept, as close to
  Simone's ocean as the adjoint allows, staged with a gate per stage (0 grid, 1 Reactant 0.2.311 on the 2° reference,
  2 forward health, 3 short gradient and memory, 4 WENO step Jacobian, 5 90-day adjoint, 6 z-star, 7 sharding only if
  one device is not enough). Latest Reactant tag is v0.2.311.
- Stage 0, local CPU (Kaimon `adjoint` session): `ORCAGrid(ORCAOne())`, 40 levels on the 1300 m exponential scale,
  halo 8, one basin, minimum depth 0, static z. 360 × 296 × 40 = 4.26 M cells, 2.12 M wet (49.8 %), 65 087 wet
  columns, F-pivot fold (`FaceFolded`). Top cell 9.1 m, 7 levels above 100 m, 24 above 1000 m, 450–560 m at the
  bottom. Smallest wet spacing 21.3 km. Barotropic Courant number (Simone's formula, largest at 154.5°W 75.8°S,
  4940 m): 0.40 at 5400 s / 300 substeps, 0.59 at 5400 / 200, 0.53 at 7200 / 300, 0.40 at 7200 / 400.
  No zero metric in the interior (the fold has none of `TripolarGrid`'s singular u-points), but every metric is zero,
  and its inverse Inf, in the seven outermost south halo rows (2632 points each); interior rows 1–2 are all land.
  Candidate for NaN shadows in reverse mode, as at the tripolar fold; to be checked in stage 3.
- Stage 1 (user go-ahead): `adjoint/Project.toml` to registered Reactant `=0.2.311`, git pin `2bb32e28` removed.
  Local dry run (Julia 1.12.7, scratch copy): only Reactant and Reactant_jll (→ 0.0.450) move; Enzyme 0.13.216,
  Enzyme_jll 0.0.303+1, EnzymeCore 0.8.26, Oceananigans 0.117.2 unchanged. Vista: `Project.toml` and the two
  `*_r311.json` configs copied uncommitted (old `Project.toml` in `logs/Project.before_reactant_0.2.311.toml`);
  update job 1193247 (`/scratch/09603/ajseth/omip_adjoint_update/update_reactant.slurm`, keeps
  `Manifest.toml.reactant-0.2.309` and restores it on failure), then `afterok`: 1193248 (2-step CPU twin, primal,
  Taylor) and 1193249 (8-step gradient with trace, against 1153870). `sbatch --parsable` on Vista prints a banner
  first, so job ids cannot be captured from it.
- User: use other nodes too, whichever starts first. 1193247–9 cancelled before starting. One update script for both
  clusters in `/work/09603/ajseth/vista/omip_adjoint_update/` (lock directory `adjoint/.reactant_update.lock`, skips
  if the manifest is already on 0.2.311, refreshes the registry in the depot that holds General). Same chain on
  Vista `gh-dev,gh` (1193293 update, 1193294 2-step, 1193295 8-step) and LS6 `gpu-a100-dev,gpu-a100,gpu-h100`
  without c318-002 (3643151, 3643152, 3643153). A local watcher cancels the other cluster's chain when one update
  job starts, since both write the same result files.
- Vista started first (1193293 on `gh-dev`, LS6 chain cancelled) and the update FAILED in 34 s: "empty intersection
  between Reactant@0.2.309 and project compatibility 0.2.311". Cause: the Vista manifest tracks Reactant from git
  (`repo-rev 2bb32e28`), and `Pkg.update` does not move a git-tracked package to a registered version; the local
  dry run had passed only because the Mac's manifest held registered 0.2.303. (The node also could not reach
  pkg.julialang.org; not the cause.) Manifest restored, dependents cancelled. `Pkg.add(Reactant@0.2.311)` moves ~35
  unrelated packages, so not used. Done instead, locally with Julia 1.12.7 on a copy of Vista's manifest: the two
  `repo-*` lines removed from the Reactant entry, then `Pkg.update` of the Reactant and Enzyme packages; only
  Reactant (0.2.311), ReactantCore (0.1.26 → 0.1.28) and Reactant_jll (0.0.445 → 0.0.450) change. Copied to Vista as
  `adjoint/Manifest.toml` (0.2.309 one kept as `Manifest.toml.reactant-0.2.309`). Tests resubmitted without an
  update job: Vista 1193591 (2-step), 1193592 (8-step); LS6 3643672, 3643673; the watcher cancels the other pair.
- Sharding probes on Reactant 0.2.311 (user: a new parallel test set). Upstream since the 11-26 pause: #3844 closed
  by #3889 and #3890, both in 0.2.311; #3847 closed 12-04 by Enzyme-JAX #4056, merged the same day (whether
  Reactant_jll 0.0.450 has it is not checked); #2234 open. `adjoint/ifrt/Project.toml` to `=0.2.311` without the git
  pin; on the cluster `ifrt/Manifest.toml` rebuilt from the 0.2.311 `adjoint/Manifest.toml` (three path entries one
  level deeper; old one kept as `ifrt/Manifest.toml.reactant-0.2.309`). Three configs
  `sharding_probe_ecco4_nz20_8step{,_ifrt,_2processes}_r311.json`, copied uncommitted, 8-step 2° gradient on
  `Partition(2, 1)` against one device: LS6 3643988 `ShardP311` (PJRT, one process, two A100s), LS6 3643989
  `ShardI311` (IFRT, one process), Vista 1193699 `ShardV311` (IFRT, two nodes). Submitted while the 0.2.311
  reference checks (1193591, 1193592) were still running.
- 0.2.311 2-step reference check passed (1193591: primal against the CPU twin 8.1e-13, Taylor 2.2e-4); 8-step
  (1193592) still running. Advisor report on what the sharding test set is:
  `adjoint/papers/omip_adjoint_sharding_advisor_report_20261204.tex` (the three probes still pending).
- **Stage 1 gate passed: Reactant 0.2.311 reproduces 0.2.309 on the 2° reference.** Vista started first again
  (LS6 pair cancelled). Environment: 0.2.311 instantiates and precompiles from the hand-resolved manifest in ~8 min.
  1193591 (2-step, `gh-dev`): primal 8.12e-13 from the CPU twin (0.2.309: 8.09e-13), gradient compile 19.2 min
  (20.5), first call 18.3 s (19.5), repeat 0.63 s (4.3), max|g| 1.560, gᵀd 9.36723085, Taylor verified at 2.193e-4,
  0 of 11 shadows non-finite. 1193592 (8-step with trace, `gh`): compile 20.6 min (21.6), first call 22.7 s (27.1),
  J 24.1308164 Sv, max|g| 4.494; exit FAILED only for the known 8-step Taylor MISMATCH (4.255e-3, the same rows as
  1153870). Field by field against the 0.2.309 result files (compared locally): J 8.7e-14, stress gradients
  1.1e-12 and 1.5e-12, heat and freshwater flux gradients 4.6e-10 and 4.9e-10 relative (2-step: 4.8e-13, 5.1e-13,
  1.2e-10, 1.4e-10). `Project.toml` and the manifest change are uncommitted on the Mac and on Vista.
- Stage 2 (user go-ahead), code, uncommitted: `orca_adjoint_grid` (CPU `ORCAGrid(ORCAOne())`, moved with
  `on_architecture`, bathymetry copied; no active-cells map, no fold regularization, no Panama box) selected by
  `mesh = :orca` / config `"mesh": "orca"`; shortwave penetration (`shortwave_penetration`): ECCO4 `oceQsw` as a
  fourth series, taken out of the surface heat flux and written to `TwoColorRadiation`'s `surface_flux`, absorption
  from the SeaWiFS chlorophyll averaged over the forcing months and held fixed; salinity restoring
  (`salinity_piston_velocity`, m/day): flux −vₚ (S* − S) into the S surface flux, S* the WOA monthly surface
  salinity (TEOS-10) placed at month starts like the ECCO4 series, wet-area mean removed each update. Local checks
  (Kaimon, CPU): the AMOC section exists on eORCA1 (row 195, 2509 wet v-faces, 30 976 km²); `on_architecture` to
  `ReactantState` works; the mean removal runs on concrete Reactant arrays. `set!` of the 3-D WOA monthly field
  refuses a grid deeper than its 1525 m, so only the top level is interpolated, in 2-D. (The two Kaimon session
  deaths and one hang during these tests were DataDeps prompting on the TTY for the WOA download: the session
  needs `ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"`, as the scripts set; `interpolate_physical!` was not shown to be at
  fault.) Vista's cache already holds oceQsw, SeaWiFS and WOA for
  1993-01..05; the eORCA1 mesh and bathymetry were copied there from the Mac. Four health configs
  `health_ecco4_orca_nz40_90day_{weno,upwind3}_dt{5400,7200}.json` (300 substeps).
- Stage 2 local CPU checks (2°, upwind3, 2 steps, Kaimon). First version had the penetrating flux with the wrong
  sign: `TwoColorRadiation.surface_flux` is positive into the ocean, the boundary fluxes positive upward; the sunniest
  column lost 2.37 K m where 1.18 K m was moved. Fixed. ECCO4 `oceQsw` ("net Short-Wave radiation") is negative at
  8 % of points in 1993-01, to −70 W m⁻² (Nordic Seas, polar night): only its positive part penetrates, the rest
  stays in the surface flux. After the fix: penetrating flux 0–336.6 W m⁻²; in the sunniest column the top cell
  cools 7.3e-3 K and the cells below warm, column heat change −5.9e-5 K m of 1.18 K m moved; global heat change
  3.7e-4 of the shortwave input; salt content change from restoring 3.8e-11 relative, flux zero on land, area mean
  1e-23; J −34.91754 (baseline), −34.91761 (shortwave), −34.91754 (shortwave + restoring) Sv. Largest restoring
  flux at 2° corresponds to a 14 g/kg mismatch in one coastal cell.
- Another session has sharding probes on Reactant 0.2.311 queued from the shared Vista checkout (ShardP311 3643988
  running and ShardI311 3643989 on LS6, ShardV311 1193699 on Vista). My stage 2 sources, copied there before I saw
  them, were restored with `git checkout` (they were clean) and the stage 2 configs removed. Stage 2 runs from a
  source-only copy instead: `/work/09603/ajseth/vista/omip_stage2/NumericalEarth.jl` (rsync without .git, results,
  logs, papers, plots; 5.3 MB), its own logs and results.
- Stage 2 jobs (2 h limit, ADCIRC; the dev queues refused more than two or one more submissions,
  QOSMaxSubmitJobPerUserLimit): Vista 1193783 Orca2Twin (2-step compiled step against the CPU model, WENO, 5400 s)
  and 1193784 OrcaW54 on `gh-dev,gh`; 1193785 OrcaW72, 1193786 OrcaU54, 1193787 OrcaU72 on `gh`; LS6 3644071
  Orca2Twin racing Vista's (the watcher cancels the later one).
- The stage 2 copy had no `adjoint/logs` (excluded from the rsync; Slurm needs it before the job starts); created
  while 1193784 was in its prolog.
- **1193784 OrcaW54 COMPLETED (Vista `gh-dev`, 19 min): eORCA1 × 40 with WENO, Δt = 5400 s, 300 substeps runs 90
  days under Reactant 0.2.311**, the first run of the F-pivot fold, the ORCA grid on the device, the shortwave
  penetration and the restoring in a compiled step. Environment 2.3 min in the new copy; refresh and step compiled
  in 6.5 min; 1440 steps in 5.1 min (0.21 s per step); GPU memory 73.6–74.9 GiB in `nvidia-smi` (the pool, not
  the need). J: 6.9 Sv day 5, 47.1 day 10 (spin-up from rest), 21.9 day 20, 18.1–19.4 from day 35 to 80, 17.35 on
  day 90. Vertical CFL ≤ 0.152 (172°E 72°S), horizontal ≤ 0.247 (130°E 1°S). Surface T noise rms 0.08 → 0.198
  (day 55) → 0.178; largest 9–10 K at 18–19°E 74–75°N (Barents Sea opening, where there is no ice model) and
  75°W 37°N. Statically unstable interfaces 57 541 (day 5) → 74 442 (day 90) of ~2.1 M wet cells; CATKE κc at its
  cap of 3 m² s⁻¹ on the Antarctic shelf (78°S). SST rms from ECCO4's monthly mean 0.26 (day 5) → 0.89–1.02
  (days 55–90).
- **1193783 Orca2Twin COMPLETED (Vista `gh-dev`, 51 min; LS6 twin 3644071 cancelled): the compiled step on eORCA1
  × 40 equals the CPU model, relative difference 4.11e-12 in J after 2 steps** (−23.9634 Sv; WENO, 5400 s, 300
  substeps, shortwave penetration and restoring on). CPU model built in 130 s, 2 CPU steps 2233.9 s; Reactant
  model built in 175 s, primal window compiled in 360.8 s, 4.4 s then 0.4 s per evaluation, repeat identical.
  The pending health runs 1193785–7 were given `gh-dev` as well (`scontrol update Partition=gh-dev,gh`).
- **1193785 OrcaW72 COMPLETED (17 min): WENO at Δt = 7200 s, 300 substeps, runs 90 days and agrees with 5400 s.**
  J 17.351 Sv on day 90 (5400 s: 17.352), 19.40 on day 60 (19.42), 19.77 on day 30 (20.20); vertical CFL ≤ 0.21,
  horizontal ≤ 0.33; surface T noise rms 0.179 and SST rms 0.89 on day 90, as at 5400 s; unstable interfaces
  74 043. Compile 6.6 min; 1080 steps in 4.0 min (0.22 s per step, so the longer step saves a quarter of the run).
- 1193787 OrcaU72 and 1193786 OrcaU54 COMPLETED (upwind3, 7200 s and 5400 s, 300 substeps): 90 days finite and
  the two time steps agree, J 16.024 and 16.021 Sv on day 90 (WENO 17.35), 18.11 and 18.14 on day 60, 19.07 and
  19.47 on day 30. Vertical CFL ≤ 0.20 / 0.15, horizontal ≤ 0.27 / 0.20. Surface T noise rms peaks at 0.186 /
  0.185 (WENO 0.200 / 0.198) and is 0.149 on day 90 (WENO 0.179); largest 10.6–11.1 K at 19°E 74°N; SST rms
  0.76 on day 90 (WENO 0.89); unstable interfaces 75 568 / 75 910. Compile 6.0–6.1 min; 1080 steps in 3.1 min,
  1440 in 3.7 min (0.17 and 0.15 s per step; WENO 0.22).
- **Stage 2 gate passed**: all four 90-day runs finite, AMOC 16.0–17.4 Sv on day 90, the compiled step equal to
  the CPU model to 4.1e-12, Δt = 7200 s with 300 substeps usable with both schemes. Result files copied to the
  Mac's scratchpad; on Vista in `/work/09603/ajseth/vista/omip_stage2/.../adjoint/results/`.
- **Stage 3 submitted** (user's go-ahead; first gradient on eORCA1 × 40, Δt = 7200 s, 300 substeps, shortwave
  penetration and salinity restoring on), from the stage 2 copy on Vista, all `-t 02:00:00`. `memory_probe.jl`
  now takes `mesh`, `shortwave_penetration`, `salinity_piston_velocity`. Memory probes (3 forward and reverse
  steps, frozen mixing and buoyancy gradients): 1194312 MemU (upwind3), 1194315 MemW (WENO), 1194317 MemUS and
  1194318 MemWS (the same with `split_stages`). Gradients: 1194313 G2U and 1194314 G2W (2 steps, upwind3 and
  WENO, nothing frozen, primal + gradient + shadow census + Taylor), 1194316 G8U (8 steps, upwind3, frozen,
  3 checkpoints, trace). Expected reverse step from the 0.5° scaling (~11 kB per cell): ~47 GiB for 4.26 M cells.
- 1194312 MemU COMPLETED (eORCA1 × 40, upwind3, frozen, unsplit): **one reverse step fits one GH200**. Peak
  44.97 GiB of the 71.34 GiB pool; reverse working set 41.73 GiB above 3.25 GiB of model, shadow and forcing
  (9.8 kB per cell). Checkpoint 1.53 GiB on the host. Forward step 0.09 s, reverse step 0.35 s; thunks compile
  25.3 min.
- 1194313 G2U COMPLETED (eORCA1 × 40, 2 steps, upwind3, nothing frozen): **first gradient on the F-pivot fold
  mesh, verified**. Taylor check: FD slope 6.017502, adjoint gᵀd 6.017471, relative error 5.3e-6 (remainder
  rates 3.2, 2.6, 10.8, 2.1, 2.0). Shadow census: 0 of 11 fields hold NaN/Inf, so the zero metrics of the outer
  south halo rows give no NaN shadows. J −30.2858 Sv after 2 steps (spin-up transient), gradient objective equal
  to the primal to 1.3e-13, repeat max|Δg| 2.9e-24, max|g| 0.495 Sv per N m⁻². Gradient compile 23.2 min,
  first evaluation 27.3 s, repeat 3.9 s.
- 1194314 G2W FAILED (eORCA1 × 40, 2 steps, WENO, nothing frozen, unsplit): **the WENO reverse step does not fit
  one GH200 in one call**. Primal fine (J −30.2849 Sv, window compile 353 s), gradient compiled in 27.0 min,
  then `RESOURCE_EXHAUSTED: Out of memory while trying to allocate 116.27GiB` in the reverse step (pool at 0.9).
  Resubmitted with `split_stages` as `ecco4_orca_nz40_2step_weno_split_checkpointed` (G2WS).
- 2026-12-05. 1194315 MemW FAILED (eORCA1 × 40, WENO, frozen mixing and buoyancy gradients, unsplit, default
  pool 71.34 GiB): the reverse step asks for one 84.11 GiB allocation (116.27 GiB unfrozen, 1194314), about twice
  upwind3's 41.7 GiB working set. WENO forward step peaks at 9.74 GiB (upwind3 6.55). Thunks compile 30.1 min.
  WENO on one GH200 depends on split stages (1194318 MemWS, 1194458 G2WS pending).
- 1194316 G8U (eORCA1 × 40, 8 steps, upwind3, frozen mixing and buoyancy gradients, 3 checkpoints, unsplit):
  **gradient runs on one GH200**; job FAILED only on the Taylor test, which frozen derivatives are not expected
  to pass (FD slope 12.6342, adjoint 12.6590, relative error 1.96e-3; the 2° reference 8-step has 4.3e-3).
  J 19.4810 Sv, gradient objective equal to the primal to 2.1e-12, max|g| 1.171 Sv per N m⁻², census 0 of 11
  fields NaN/Inf, repeat max|Δg| 8.9e-16. Compile 24.6 min, first evaluation 39.2 s, repeat 14.4 s (1.8 s per
  step with 3 checkpoints).
- 1194318 MemWS COMPLETED (eORCA1 × 40, WENO, frozen, `split_stages`): **WENO fits one GH200 with split
  stages**. Peak 34.40 GiB of 71.34 GiB; reverse working set 31.15 GiB (unsplit: one 84.11 GiB allocation).
  Forward step 0.15 s, reverse step 0.80 s (upwind3 unsplit: 0.09 and 0.35 s).
- 1194458 G2WS COMPLETED (eORCA1 × 40, 2 steps, WENO, nothing frozen, `split_stages`): **WENO gradient verified
  on one GH200**. Taylor: FD slope 6.018588, adjoint 6.018762, relative error 2.9e-5 (upwind3 5.3e-6); the
  remainders stop falling near 3e-7 (rates 2.5, 0.7, 13.5, 1.1, 1.5), so the agreement is limited by noise in
  the differences, not shown to second order. Census 0 of 11 fields NaN/Inf; objective equal to the primal to
  1.2e-13; repeat max|Δg| 2.0e-24. Compile 34.2 min (upwind3 unsplit 23.2), first evaluation 47.3 s, repeat 6.8 s
  (upwind3 3.9 s).
- 1194317 MemUS COMPLETED (eORCA1 × 40, upwind3, frozen, `split_stages`): peak 17.40 GiB, reverse working set
  14.15 GiB (unsplit 41.73), reverse step 0.43 s (unsplit 0.35 s), compile 24.7 min.
- **Stage 3 gate passed**: one GH200 suffices at eORCA1 × 40 for both schemes (WENO needs `split_stages`); exact
  2-step gradients verified for upwind3 and WENO; no NaN shadows from the south-halo zero metrics; frozen 8-step
  upwind3 gradient finite and 0.2 % from finite differences. Sharding (stage 7) is not needed at this size.
  Result files copied to the Mac's scratchpad `stage3/`.

### 2026-12-05

- Sharding probes on Reactant 0.2.311, all three ran; every sharded build still fails, each further along than on
  0.2.309, and every single-device half reproduces J 24.1308164238 Sv, max|∂J/∂τx| 4.494038.
  - LS6 3643988 `ShardP311` (PJRT, one process): past #3844 (grid, bathymetry, model all built), fails in
    `Simulation` with `InexactError: Int64(Inf)` (`whole_steps` in OceananigansReactantExt). Cause in NumericalEarth:
    `default_stop_time(::ReactantState, clock) = nothing` (`src/EarthSystemModels/EarthSystemModels.jl:78`) does not
    match `Distributed{ReactantState}`, which falls to the `Inf` default. Not a Reactant gap.
  - Vista 1193699 `ShardV311` (IFRT, two nodes): past #3847 (the `copyto!`), now fails where the one-process IFRT
    run does, `TODO(#2234)` in `codegen_unflatten_aliased_args!` at `compute_numerical_heights!`.
  - LS6 3643989 `ShardI311` (IFRT, one process): `TODO(#2234)`, as on 0.2.309.
  - IFRT single-device gradient call 79.1 s (A100) and 83.6–85.4 s (GH200) against 7.7 s under PJRT on the A100:
    the IFRT slowdown is still there. Gradient compile 25 min (A100), 19–20 min (GH200).
- 0.2.311 8-step reference (1193592) exits FAILED on its Taylor test, with the same numbers as the 0.2.309 run
  1153870 (FD slope 27.3801633, gᵀd 27.4971756, 4.255e-3, also MISMATCH there): 0.2.311 reproduces 0.2.309.
- The #2234 reproducer posted 11-26 (two virtual CPU devices, IFRT) still fails on registered Reactant 0.2.311,
  Reactant_jll 0.0.450, Julia 1.12.7, macOS arm64: same three outcomes (ok, `TODO(#2234)`, ok), error now at
  `Codegen.jl:1402`. Run in a scratch environment; nothing posted upstream.
- Stages 1–3 committed and pushed (user's yes): `4e47cdd7` (Reactant 0.2.311), `55ba80d5` (eORCA1 × 40, configs,
  forward-configuration report, logs). The shared Vista checkout fast-forwarded to `55ba80d5`; stage 2–3 results
  and logs copied into it from `/work/09603/ajseth/vista/omip_stage2/` (the copy is left in place, unused).
  Other sessions' uncommitted work (`gradient_benchmark.jl`, `revolve_counts`, `ifrt/Project.toml`, sharding and
  checkpoint-sweep files) was not committed.
- **Stage 4 submitted** (user's yes; WENO or upwind3 for the long adjoint on eORCA1 × 40, frozen mixing and
  buoyancy gradients, Δt = 7200 s, 300 substeps). `step_adjoint_growth` takes `split_stages` (stage compile
  shared with the checkpointed gradient as `compile_step_pieces`), since the unsplit WENO reverse step does not
  fit. Step Jacobian at days 45 and 87 (60 power iterations): 1195968 JacU (upwind3), 1195969 JacW (WENO,
  split). 14-day adjoint with trace, 7-day average: 1195970 T14U, 1195971 T14W (split). From the shared
  checkout, code uncommitted there until the jobs pass.
- 1195968 JacU COMPLETED (eORCA1 × 40, upwind3, frozen, step Jacobian): **growth per step 0.9876 at day 45 and
  0.9877 at day 87** after 60 power iterations (converged to four digits), so one upwind3 step's adjoint is
  contracting. First run of the refactored step thunks (unsplit path). Stage 37 min including compile.
- 1195969 JacW COMPLETED (eORCA1 × 40, WENO, frozen, step Jacobian with `split_stages`; first run of the split
  path): **growth per step 62.34 at day 45 and 40.98 at day 87**, converged after ~20 iterations (2° frozen WENO
  had 16.2 and 3.99, 1155076). The mode is local: at day 45 the shadow v exceeds 1 % of its maximum in 39 cells
  around (49, 180, k = 32), 119.5°E 2.7°N (Indonesian seas); at day 87 in 177 cells, largest at (47, 160, k = 38)
  and (339, 125, k = 28; 51.5°E 12.2°S). Most of the norm sits in the tendency shadows Gⁿ.u, Gⁿ.v (Δt times the
  velocity shadows), as for upwind3. Not yet confirmed by a path independent of the new split step-Jacobian
  code; the 14-day WENO trace (1195971, checkpointed path) will show it. Stage 48 min including compile.
- 1195970 T14U COMPLETED (eORCA1 × 40, 14 days from 1993-01, upwind3, frozen, 14 checkpoints, unsplit):
  **adjoint bounded**. J 21.3788 Sv (last 7 days' mean), max|g| 1.115 Sv per N m⁻², census clean, no non-finite
  trace entry. Shadow root sum of squares over the backward sweep (steps 167 → 0): u 73 → 637 at step 120 (end of
  the 7-day seeding) → 225; T 53 → 542 → 357; S 249 → 2470 → 1570. Compile 25.4 min; one evaluation 186 s
  (1.1 s per step).
- 1195971 T14W COMPLETED (eORCA1 × 40, 14 days from 1993-01, WENO, frozen, 14 checkpoints, `split_stages`):
  **adjoint grows by six to seven orders of magnitude**, confirming the WENO step Jacobian through the
  checkpointed path. Finite (census clean), J 22.0697 Sv, but max|g| 1.41e6 Sv per N m⁻² (upwind3 1.115). The
  trace equals upwind3's for the first 24 reverse steps (u rss 73 → 489 at step 144), then jumps in bursts:
  2.1e4 at step 132, 4.9e7 at 108, 1.35e9 at 24, 4.7e8 at 0; T rss 8.7e7 at step 0 (upwind3 357). The maximum
  sits at (207–209, 191–196, k = 23–32), 79.5°W 23–26°N (Florida Straits / Bahamas), every record from step 132
  on. Compile 30.1 min; one evaluation 405 s (upwind3 186 s).
- **Stage 4 gate: upwind3 for the long adjoint.** Frozen WENO is locally unstable on eORCA1 × 40 (one-step
  growth 41–62; 14-day shadows ×1e6), frozen upwind3 is not (one-step 0.988; 14-day shadows bounded). The split
  path of `step_adjoint_growth` ran; its stage 4 code is uncommitted (Mac and shared Vista checkout).
- Stage 4 committed and pushed (user's yes): `95f12a53` (split stages in the step Jacobian, four configs, logs);
  only the split-stage hunks of `checkpointed_gradient.jl` were staged, another session's `revolve_counts` stays
  uncommitted. Shared Vista checkout fast-forwarded to it.
- **Stage 5 submitted** (user's go-ahead): 1196266 A90U, the 90-day adjoint on eORCA1 × 40 (1080 steps from
  1993-01, upwind3, frozen, 24 checkpoints, 30-day mean AMOC, trace every 12 steps, unsplit), and 1196267 FD90U
  (`afterok`), central differences along its stress gradient (h0 0.4, 7 halvings).
- 1196266 A90U COMPLETED (50 min; eORCA1 × 40, 90 days from 1993-01, upwind3, frozen, 24 checkpoints, unsplit,
  one GH200): **the 90-day adjoint is bounded**. J 17.3319 Sv (last 30 days' mean), max|g| 1.011 Sv per N m⁻²,
  census clean, no non-finite trace entry. Shadow root sum of squares going back (step 1079 → 0): u 73 → peak
  641 → 93; T 53 → peak 966 → 624; S 249 → ~4200 near step 756 → 2770. Largest T and S shadows end at
  71.5°W 33–34°N (Gulf Stream off Cape Hatteras), levels 1–5. Compile 25.2 min; one evaluation 1086.5 s (1.0 s
  per step).
- 1196267 FD90U COMPLETED (55 min; 14 perturbed 90-day runs in 1400 s): **the 90-day frozen adjoint is ~2 %
  below central differences** along its own stress gradient (gᵀd 8.98294; central difference over gᵀd − 1:
  −0.111, −0.065, −0.025, +0.006, +0.021, +0.019, +0.020 for h = 0.4 … 0.00625), as at 0.5° (finding 40s). f0
  equals the gradient run's J to 8.2e-16. The response is nonlinear above h ≈ 0.05 (ΔJ of ±3 Sv at h = 0.4).
- **Stage 5 gate passed**: on eORCA1 × 40 the 90-day upwind3 frozen adjoint is bounded, runs on one GH200
  (25 min compile, 18 min per evaluation) and is accurate to ~2 % along the stress gradient.

### 2026-12-06

- Stage 5 committed and pushed (`b6f8cef1`). Figures of stages 2, 4 and 5 drawn from the existing scripts (new plot
  configs `plot_*orca_nz40*`; `plot_fd_scans.jl` takes an optional `title`, `plot_adjoint_trace.jl` an optional
  `legend_position`). The 90-day lead maps of heat and freshwater flux show grid-scale noise north of 26.5°N; only
  the stress gradient has a finite-difference check.
- **Field output for all future runs** (user's request, 12-06): `src/forward_state.jl` (`forward_state`: surface T,
  S, u, v, free surface, global overturning across grid rows; `row_overturning_geometry`) and `overturning_profile`
  (ψ(z) across the objective's section; `overturning` now sums `streamfunction` at the reference level, same
  operation order). `forward_health.jl` stores them in every snapshot; `test_omip_adjoint.jl` stores
  `final_state` at the end of the window of a checkpointed gradient (`at_window_end` callback of
  `checkpointed_gradient`). Checked on the 2° CPU model (profile at the reference level equals `objective_host`
  exactly). New `plot_forward_state.jl`. 1198081 FS90U submitted: the stage 2 upwind3 forward run again with fields.

### 2026-12-06

- #2234, user: mixed sharded and unsharded arrays look like a setup error. Checked on 0.2.311, IFRT, two virtual CPU
  devices (scratch environment): an array with `Sharding.Replicated` read by two paths passes (1D and 2D); only an
  array with no sharding fails. The sharded 2°-size tripolar grid, after `regularize_fold_metrics!` and the bottom
  copy, has no unsharded array among the arguments of `compute_numerical_heights!` (metrics `DimsSharding`, z
  replicated; every grid array reaches the kernel by three paths: `grid`, `bottom.grid`, `ib.bottom_height.grid`),
  and the kernel and the whole `ImmersedBoundaryGrid` build pass locally. So the unsharded array exists only in the
  cluster's GPU run, not yet identified. LS6 3648213 `ShardWalk` (two A100s, IFRT) lists the kernel arguments'
  shardings there with the real bathymetry, then runs the kernel
  (`/scratch/09603/ajseth/shard_diag/alias_walk.jl`, one-off, not in the repository).
- 1198081 FS90U FAILED at the first snapshot: on eORCA1 `v` has 297 rows (folded northern boundary) against the
  grid's 296; `row_overturning_geometry` now sizes from the v-faces and `forward_state` trims the surface `v` to
  the tracer rows. 1198216 FS90U COMPLETED (1080 steps in 3.5 min, compile 5.9 min): J matches the stage 2 run
  (16.024 Sv at day 90). Figure `papers/figures/forward_state_ecco4_orca_nz40_90day_upwind3.png`: at day 90 the
  26.5°N profile peaks at ~16 Sv near 800–1000 m and closes at the bottom; the global row overturning still has
  ±50 Sv equatorial cells, so the deep circulation is not adjusted after 90 days from rest.
- Field output committed and pushed (`ac7dec07`, user's go-ahead). Maps redrawn on projections from cell meshes
  (`plots/cell_mesh.jl`, moved out of `plot_lead_sensitivity.jl`): `plot_forward_state.jl` is now four Robinson
  maps (SST, SSS, free surface, speed) over the overturning panels; `forward_health.jl` saves `geometry` (cell
  corners) for them. The local copy of 1198216's file got `geometry` appended from the 90-day trace file (same
  grid, land masks equal). `plot_lead_sensitivity.jl` takes `sum_slices` (one row, gradients summed over the
  slices).
- Advisor report `adjoint/papers/omip_eorca1_adjoint_advisor_report_20261206.tex` (5 pages): stages 1–5 on eORCA1
  × 40, forward state, scheme choice, 90-day adjoint and its finite-difference scan, next steps.
- **#2234 in our runs is a setup error, as the user suspected (finding 51).** `ShardWalk` on LS6 (3648225, 3648231,
  3648258; two A100s, IFRT, 0.2.311) and on two Vista nodes (1198224): `omip_adjoint_grid(arch)` builds, every array
  among the kernel's arguments sharded (39 arrays). The failure is a second grid build, full backtrace now recorded
  (`adjoint/logs/backtraces/20261206_170046_process0_alias_walk_ecco_adjoint_setup_as_the_probe_calls_it.txt`):
  `ecco_adjoint_setup` → `omip_adjoint_ocean` (`ocean_only_model.jl:140`) → `hydrostatic_ocean_simulation`
  (`ocean_simulation.jl:516`) → `maybe_extend_halos` (`split_explicit_free_surface.jl:455`) → `with_halo` →
  `ImmersedBoundaryGrid` → `compute_numerical_heights!`. For a distributed architecture the split-explicit free
  surface widens the halos for its 50 substeps (Hy 8 → 38), and Oceananigans' `with_halo` for the tripolar grid
  returns every grid array with `NoSharding` (checked locally, two virtual CPU devices: all 38 arrays, z included),
  next to the still-sharded bottom height. IFRT then needs the unimplemented reshard; PJRT goes on with an unsharded
  grid, so `ShardP311`'s progress past the build was not on a sharded grid. Fix belongs in Oceananigans' Reactant
  extension (a sharded `with_halo` for the tripolar grid, or no halo extension on a sharded architecture); not made.
- Backtraces: `sharding_probe.jl`'s `attempt` now writes each failure's whole backtrace to
  `adjoint/logs/backtraces/<time>_process<n>_<stage>.txt` (user); copied to the cluster checkout uncommitted. The
  earlier `ShardWalk` 3648213 failed on a name clash in the diagnostic script itself (`CPU`).
- **Finding 51 corrected: the cause is one step earlier, in the sharded grid's topology** (user: do the revisions,
  start the fix). Oceananigans' `TripolarGrid(::Distributed{<:ReactantState})` (OceananigansReactantExt
  `Grids/sharded_grids.jl`) builds the grid as `(Periodic, TwoSided{Closed, Connected}, Bounded)`; the serial grid is
  `TwoSided{Closed, CenterFolded}`. `maybe_extend_halos` widens halos for any `Connected` side, hence the `with_halo`
  and the unsharded grid. Array sizes and the fields' north boundary condition (`UPivotZipper`) are the same for
  both topologies.
  - Fix 1 (`adjoint/src/ocean_only_model.jl`): `with_topology_of(cpu_underlying, TripolarGrid(arch; …))` rebuilds the
    grid type with the serial topology around the same arrays; TODO note for Oceananigans. `orca_adjoint_grid` goes
    through `on_architecture` and is untouched (not checked on a sharded architecture).
  - Fix 2 (`src/EarthSystemModels/EarthSystemModels.jl`): `default_stop_time(grid, clock)` dispatches on
    `child_architecture(architecture(grid))`, so `Distributed{ReactantState}` gets `nothing` (the PJRT probe's
    `Int64(Inf)`).
  - Local check (scratch environment, IFRT, two virtual CPU devices, Oceananigans alone, 180 × 60 × 6, 50 substeps):
    as built, `HydrostaticFreeSurfaceModel` fails with `TODO(#2234)`; with the fold topology it builds, η halo
    (8, 8, 8), field data sharded. **New failure further along:** `@jit first_time_step!` aborts the process in
    XLA, `spmd_partitioner.cc:5571 Check failed: final_operand.first != nullptr`, under
    `HandleDynamicUpdateSlice` → `SliceUpdatePieceSource`. Not reduced, not reported upstream.
  - Both fixes copied to the shared cluster checkout uncommitted; probes resubmitted: LS6 3648691 `ShardPFold`
    (PJRT), 3648692 `ShardIFold` (IFRT), Vista 1198619 `ShardVFold` (IFRT, two nodes).
  - Vista 1198276 `ShardWalkV` completed: same `TODO(#2234)` on both processes, traces in `logs/backtraces/`.
- Reports revised: `omip_adjoint_sharding_advisor_report_20261204` (results of the 0.2.311 probes, the setup error,
  fixes, the XLA abort, next steps) and `omip_amoc_adjoint_performance_report_20261204` (6 December revision note in
  the sharding subsection; the reproducers were posted 11-26, not "not posted").
- **eORCA1 × 40 spin-up (user: go ahead).** Estimate: the 26.5°N AMOC settles from the initial shock in ~35 days but
  still drifts (18.1 Sv day 60, 16.0 Sv day 90) and the equatorial cells are ±50 Sv at day 90; a first-mode Rossby
  wave crosses the Atlantic at 26°N in ~5 years, so 5 years, ~14 min of GH200 time per model year. The heat flux is
  prescribed with no SST feedback, so longer runs risk drift.
  - Choice: ECCO4's 1993 repeated each year, not 1993–1997, so the gradient window stays at 1993-01 and only 12
    months of fluxes are needed. `ecco_adjoint_setup(…; forcing_period = 12)` repeats the ECCO4 months (WOA salinity
    and SeaWiFS chlorophyll are already by calendar month).
  - `forward_health.jl`: `forcing_period` returns the clock to the start after each period and saves the prognostic
    fields to `restart_output` (one file per year); `initial_state` starts from such a file. `test_omip_adjoint.jl`:
    `initial_state` likewise (`window_state`).
  - Local check (2° × 20, CPU, period 2 months): third slice equals the first; clock back to 0 after 708 steps; 12
    steps from the restart give J 18.713908 Sv against 18.713872 Sv for the uninterrupted run (2e-6 relative, not
    bit-identical; cause not looked for, `restore_state!` plus `refresh_diagnostics!` is the same path every
    gradient window starts through).
  - Submitted Vista 1198650 `spinup5y` (`gh`, 3 h, `configs/spinup_ecco4_orca_nz40_5year_upwind3.json`): 21900 steps,
    diagnostics every 36.5 days, restarts `results/restart_ecco4_orca_nz40_upwind3_year<N>.jld2`. Files copied to the
    shared checkout uncommitted, beside the other session's uncommitted sharding fixes (which leave the `:orca` path
    alone).
  - 1198650 failed ~400 steps in: `RESOURCE_EXHAUSTED` (4.68 GiB) in the compiled step. Diagnostics every 438 steps
    leave the host loop allocating too little to trigger Julia's collector, so device buffers of earlier steps are
    not finalized (earlier runs snapshot every 60 steps). Added `GC.gc()` every 100 steps in
    `forward_health.jl`. Cause not established: that job also loaded the sharding session's `ecco_surface_series`
    change from the shared checkout, which was reverted before the rerun.
  - **1198791 completed: 21900 steps in 46.3 min (0.127 s per step, 9.3 min per model year), compile 5.9 min.**
    Restarts for years 1–5 on Vista (640 MB each). 26.5°N AMOC has an annual cycle of 13–19.5 Sv with no trend
    (year ends 19.69, 19.02, 18.72, 19.05, 19.46 Sv). SST rms difference from ECCO4's January 1993 at year ends 1.45,
    1.76, 1.98, 2.15, 2.28 °C: drifting, slowing. Grid-scale SST noise and unstable-interface counts are periodic.
    The deep equatorial cells in the row overturning are still there at year 5 (±50 Sv, ~100 Sv near the surface at
    5°N), so they are not a spin-up transient as the 12-06 report says; a snapshot, not a time mean, and across grid
    rows. Figures `papers/figures/forward_{health,state}_spinup_ecco4_orca_nz40_5year_upwind3.png`.
  - **90-day gradient from the year-5 restart (user: do both, year 5): Vista 1199281 completed.** Stage 5 settings
    plus `initial_state` (`configs/ecco4_orca_nz40_90day_upwind3_frozen_spunup5.json`). Initial AMOC 19.4620 Sv (the
    spin-up's year-5 value, so the restart read works); J (last 30 days' mean) 15.135 Sv against 17.332 Sv from rest;
    max|g| 1.069 Sv per N m⁻², no NaN shadows, trace flat as from rest; compile 25.5 min, gradient 18.5 min.
    `final_state` saved (first checkpointed gradient with `at_window_end`). Window-summed gradients against the
    from-rest ones: pattern correlation 0.95 (τ east), 0.97 (τ north), 0.87 (heat), 0.86 (freshwater); norm ratio
    0.92, 1.00, 0.90, 0.85. The grid-scale noise in the heat and freshwater gradients north of 26.5°N and the stripes
    at the section are still there, so they do not come from the unadjusted initial state. No finite-difference
    check from this state. Figure `papers/figures/summed_sensitivity_ecco4_orca_nz40_90day_upwind3_frozen_spunup5.png`.
    Spin-up changes committed as `7d4eec1d` (this session's hunks only).
  - **Finite-difference check of the flux gradients from the year-5 state (user's go-ahead): Vista 1199995 (heat)
    and 1199996 (freshwater), both completed (69 and 68 min; thunks compile 25 min, 10 perturbed runs 1030 s).**
    Each gradient of 1199281 split by `grid_scale_directions.jl` into its alternating part (deviation from 2×2
    block means; 37 % of |g|² for heat, 39 % for freshwater) and its smooth part; central differences along each,
    h0 200 W m⁻² (heat) and 4e-4 kg m⁻² s⁻¹ (freshwater) in the control norm, 5 halvings. Central difference over
    gᵀd − 1, largest h first: heat alternating −0.146, −0.055, −0.097, −0.083, −0.137; heat smooth −0.127, −0.132,
    −0.106, −0.107, −0.166; freshwater alternating −0.099, −0.090, −0.098, −0.239, −0.289; freshwater smooth
    −0.168, −0.156, −0.145, −0.201, −0.235. f0 equals the gradient run's J to 2.4e-16. **The grid-scale part is
    real sensitivity**: the forward model follows it as closely as the smooth part. The adjoint is ~10–15 % above
    central differences for both fluxes (stress from rest: ~2 %), with no convergence in h; +h gives a larger
    change than −h by 10–25 % at every h (not shrinking as h²), and the scans degrade below ΔJ ≈ 2e-3 Sv, so the
    forward response is not smooth at this amplitude (cause not checked; convective switches are a guess). Stress
    not rescanned from this state. Configs `ecco4_orca_nz40_90day_upwind3_spunup5_fd_{heat,freshwater}_flux.json`,
    `grid_scale_directions_orca_nz40_90day_upwind3_spunup5.json`.
  - Advisor report `adjoint/papers/omip_adjoint_three_configurations_advisor_report_20261207.tex` (6 pages, user's
    request): the current run against the forward OMIP setup (`omip_simulation(:orca)`, launcher defaults) and
    against Pillar et al. (2016, read from the Oxford ORA copy; supplement and thesis not read), plus the spin-up,
    the year-5 gradient and the flux scans. Pillar's Ekman number (0.01 N m⁻² eastward over 3° at 25°N lowers the
    AMOC by 0.84 Sv, −0.40e-10 Sv N⁻¹): the current gradient gives −0.89 Sv over 25–28°N, 80.5–13.5°W (2.6e12 m²,
    slices 3 and 4), −0.34e-10 Sv N⁻¹, the same from rest and from the year-5 state.
  - **Daily adjoint snapshots, adjoint-only damping, Hovmöller diagrams (user's three requests).**
    `AdjointTrace` takes `snapshot_every` and `snapshot_levels`; every checkpointed gradient of
    `test_omip_adjoint.jl` now saves, once a model day, the adjoints of η and of u, v, T, S at the levels nearest
    `adjoint_snapshot_depths` (default 0 and 1000 m), single precision, scaled like the gradient, in
    `<output>_adjoint_snapshots.jld2` (345 MB for 90 days). `adjoint_trace_every` is now optional for the summaries.
    Explicit limit of `AdjointDamping` on eORCA1 at Δt = 2 h: 4380 m² s⁻¹.
    - 1201291 T13 COMPLETED (13 steps, ν = κ = 4000): damping compiles and runs on eORCA1 × 40 (first time on this
      mesh), gradient finite, max|g| 0.988; snapshots at days 0 and 1 written, no non-finite value. Compile 26.1 min.
    - 1201292 S5snap COMPLETED (undamped 90 days with snapshots): J 15.1354 Sv, max|g| 1.069, as 1199281.
    - 1201293 (ν 4000), 1201295 (ν = κ = 1000), 1201294 (ν = κ = 4000) COMPLETED (53 min each; compile 25–26 min,
      gradient 1095 s, the same as undamped). All finite, J 15.1354 Sv (forward unchanged), max|g| 1.037, 1.021,
      0.894. Window-summed gradients against the undamped 1201292, as grid-scale share |g − 2×2 block mean|²/|g|²
      (τ east, τ north, heat, freshwater), then norm ratio and cosine of the block-mean part for heat:
      undamped 0.115, 0.292, 0.355, 0.371; ν 4000: 0.090, 0.257, 0.341, 0.354 (0.99, 0.99); ν = κ = 1000: 0.132,
      0.267, 0.200, 0.206 (0.92, 0.98); ν = κ = 4000: 0.193, 0.222, 0.081, 0.083 (0.84, 0.92). **Viscosity alone
      leaves the flux checkerboard; tracer diffusivity removes it**, at the cost of 8 % (κ 1000) or 16 % (κ 4000)
      of the smooth part's norm. With ν 4000 alone the zonal-stress gradient loses 16 % of its norm (cosine 0.95).
      The damped adjoint is not the gradient (the grid-scale part is real, 1199995/6); no finite-difference check
      of the damped gradients. Maps `summed_sensitivity_..._spunup5_{nu4000,nu1000_kappa1000,nu4000_kappa4000}.png`.
    - `plot_adjoint_hovmoller.jl` (equator, 25–28°N, Atlantic sector; η, surface u, surface T; four decades):
      the η adjoint is global and basin-uniform within a day (barotropic), 1e-2 to 1e-4 of the Atlantic values per
      area; the surface u and T adjoints stay in the Atlantic and spread in latitude at about the first-mode Kelvin
      speed (2.8 m s⁻¹ guides; read off the figure, not fitted). A monthly version from the five flux slices of
      1199281 was made from a scratch script first. `plot_adjoint_animation.jl`: maps per day, mp4.
- Sharded reruns with the two fixes (evening 12-06). On two A100s the sharded grid, ocean model and simulation now
  build under both runtimes.
  - PJRT 3648691: next failure `AssertionError: length(partitions) == length(shape)` in Reactant's `copyto!` when
    `ecco_surface_series` writes `parent(series[n]) .= …` (a 3-D view of the sharded 4-D series). Workaround tried:
    assemble the series on the host and copy once (`parent(series) .= host`).
  - With that, PJRT 3648776, IFRT 3648692 and the two-node Vista 1198619 all stop at the same place: compiling
    `_prescribe_surface_fluxes!` in the model's first `update_state!`, `cannot raise op to stablehlo: llvm.inttoptr`.
    Cause not known; `flux_kernel.jl` (one-off, `/scratch/09603/ajseth/shard_diag/`) compiles the kernel in parts.
  - **Single device broke with my changes in place:** the single-device half of 3648776 and a single-device 2-step
    check (LS6 3648833 `Fold2step`, PJRT) both die with `CUDA_ERROR_ILLEGAL_ADDRESS` at the first read-back after the
    build (`snapshot_state`). Which of the three changes does it is not known yet. **All three reverted in the shared
    cluster checkout** (it is back to the other session's state, `prescribed_flux_ocean.jl` md5 `1fb56bc2…`); they
    stay in the Mac working copy and in a private source copy `/work/09603/ajseth/vista/shard_fix/NumericalEarth.jl`
    (`shard_fix/noseries/` without the series hunk). Bisecting on LS6: 3648878 `F2noseries`, 3648879 `F2base`
    (reverted shared checkout).
  - Another session's Vista job 1198650 `spinup5y` loaded the shared checkout at 20:49, while my changes were still
    in it.
- Bisect: the LS6 single-device `CUDA_ERROR_ILLEGAL_ADDRESS` is **not** from my changes. `F2base` (3648879, the
  reverted shared checkout) and `F2noseries` (3648878) fail the same way as `Fold2step`. So the single-device 2-step
  check is broken on the LS6 A100s as the shared checkout stands (it passed there as the probe's single-device half
  on 12-05; Vista IFRT single device still snapshots today, 1198619). Not investigated.
- `spinup5y` 1198650 (other session, loaded my changes) FAILED after day 0, `RESOURCE_EXHAUSTED` 4.68 GiB in
  `reactant_time_step_`; its resubmission 1198791 on the reverted checkout is past day 949. Whether my
  `ecco_surface_series` change caused the first is not established; the change stays out of the shared checkout.
- Kernel diagnostic (LS6 3648881, 3648945, IFRT, sharded model): of `_prescribe_surface_fluxes!`'s outputs only the
  salt flux fails to compile (`llvm.inttoptr`): `ifelse(inactive, zero(grid), restoring_salinity_flux(nothing, …))`
  with the method returning the integer `0`. Fix 4 (`prescribed_flux_ocean.jl`): it returns `zero(eltype(S))`. Why
  the mixed types compile on one device and not sharded is not understood.
- **The sharded model builds on GPUs under both runtimes** (private tree, four fixes): LS6 3648957 `ShardP3` (PJRT)
  build 325 s, snapshot 1.3 s; 3648958 `ShardI3` (IFRT) build 324 s, snapshot 4.5 s. **Both then abort the process
  compiling the forward window**, in XLA: `spmd_partitioner.cc:6104 Check failed: newOperand->shape() ==
  current_input->shape() (f64[36,76,98]{2,1,0} vs. f64[36,76,98]{0,1,2})`, under `HandleDynamicUpdateSlice` →
  `ProcessUpdatePieceExtractOperand` (locally, CPU devices, the same function fails an earlier check, line 5571).
  An abort, so no Julia backtrace and no single-device half. Not reduced, not reported. Vista 1198929 `ShardV3`
  (two nodes) pending.

### 2026-12-07

- Vista 1198929 `ShardV3` (two nodes, IFRT, private tree): build 220 s, snapshot 2.7 s, then the same XLA abort
  (`spmd_partitioner.cc:6104`) on both processes.
- **XLA abort reduced** (local, two host CPU devices, Reactant 0.2.311 / Reactant_jll 0.0.450, IFRT and PJRT alike).
  Bisect in Oceananigans alone (flat sharded tripolar grid with the fold topology, no tracers, 5 substeps): every
  stage of the time step compiles alone, and so do halo fills, repeated halo fills and `step_free_surface!`; a
  halo fill of η followed by `step_free_surface!` in one compiled function aborts (so do two time steps, or
  `initialize!` then `time_step!`). An explicit free surface compiles. From the module Reactant hands to XLA
  (`DUMP_MLIR_ALWAYS`, 789 lines, 34 `dynamic_update_slice`), compiled directly with `XLA.compile`, the first
  failing operation's cone is 20 lines (the fold's pivot-row fill), and by hand it comes down to five operations
  on an 8 × 16 array sharded along the second dimension: a column, `broadcast_in_dim`, sliced to 4 × 1, written by
  `dynamic_update_slice` at offset 0 into a row slice of the same array → `spmd_partitioner.cc:5571 Check failed:
  final_operand.first != nullptr` (`SliceUpdatePieceSource`). It compiles when the update is sliced from the array
  directly, or when the operand is the parameter itself. Pure-Julia versions do not reproduce: Reactant's
  optimizer removes the pattern, and plain `setindex!` halo fills on a sharded array compile and give host results.
- The GPU check (6104, a 3-D field's layout) is a different check in the same routine; whether the reduced module
  trips it on two A100s is being tested (LS6 3649249 IFRT, 3649250 PJRT: reduced module, the 20-line cone, the
  full module).
- Reproducer and issue draft: scratch only (`ifrt311/issue/`), not posted.
- LS6 3649249 (IFRT) and 3649250 (PJRT), two A100s: the reduced module, the 20-line cone and the full halo-fill +
  substep module **all compile**. So the 5571 abort is specific to the CPU compile, and the GPU blocker (6104) is a
  different failure that the local reduction does not reach. Issue draft held. `ShardDump` 3649331 (LS6, PJRT,
  private tree) reruns the probe with `DUMP_MLIR_ALWAYS` to capture the module XLA aborts on, to reduce on the GPUs.
- **GPU abort (6104) reduced.** `ShardDump` 3649331 captured the window module XLA aborts on (108,846 lines, a
  `stablehlo.while` over time steps). The loop body extracted as a function, then a binary search over its 298
  updates of 36 × 76 × 196 fields (3649365), gave a 1,968-operation cone that aborts on two A100s; cutting by
  distance from the update (3649368) gave 8 operations; one-change variants (3649380, 3649398) and local runs gave
  3: `transpose` of a sharded 16 × 8 input, a slice of a second sharded input 20 wide, `dynamic_update_slice` of
  the slice into the transposed array → `spmd_partitioner.cc:6104 ... (f64[8,8]{1,0} vs. f64[8,8]{0,1})`. Aborts on
  two A100s and on two host CPU devices, PJRT and IFRT. Compiles without the transpose, or with the second input
  16 wide. In the model: a 3-D loop variable in untransposed order, updated from an array padded to 200 along x.
- Issue draft and self-contained reproducer rewritten around this (scratch `ifrt311/issue/`; the earlier CPU-only
  5571 one is in `issue/cpu_only/`). Not posted. Tooling on LS6 `/scratch/09603/ajseth/shard_diag/xla_dus/`
  (`reduce_dus.jl`, `body.py`, `depth.py`, `compile_modules.jl`).

### 2026-12-08

**Where the grid-scale part of the eORCA1 × 40 flux gradients sits** (undamped 90-day run 1201292, local analysis of
saved results; figure `papers/figures/checkerboard_diagnosis_spunup5.png`).
- Grid-scale part = deviation from a wet-weighted 3×3 smooth of the window-summed gradient per unit area. Its energy:
  heat flux 56 % within 4 rows of the section row (j = 195, 0.8 % of wet cells), 17 % within 2 cells of a coast,
  27 % interior; freshwater 46 / 20 / 34 %. With ν = κ = 4000 the heat split is 53 / 30 / 17 % of a total 5× smaller.
- Forward end state (only the final surface state is saved): SST and η are smooth in the subtropical gyre box
  (i 215–285, j 185–225); surface u has a row-alternating part of 0.019 m s⁻¹ rms against 0.061 m s⁻¹ (v: 0.012
  against 0.037), strongest along coasts (58 % and 70 % of its energy globally).
- Reading (not yet tested): section stripes from the one-row objective under linear upwind3; coastal part from
  boundary waves the 1° C-grid does not resolve; interior part where the forward velocity is noisy. No run made.

**Latitude-band objective** (1203706, `ecco4_orca_nz40_90day_upwind3_frozen_spunup5_band4`, `section_width` 4; 57 min 50 s,
compile 25.5 min, gradient 1086 s; J 15.2128 Sv against 15.1354 for one row; max|g| 1.027; finite).
Figure `papers/figures/checkerboard_band4_vs_row_spunup5.png`.
- Does not remove the grid-scale part: its share of the window-summed heat-flux gradient energy rises 0.188 → 0.265
  (freshwater 0.208 → 0.277), gradient norm up 37 %.
- Norm of the grid-scale part, heat flux, one row → band: mid-basin rows beside the section 5.3e-15 → 3.9e-15 (−27 %);
  eastern end of the section (i 262–278, j 187–204) 1.2e-14 → 2.5e-14; all wet cells 1.67e-14 → 2.72e-14.
- So the 12-08 reading above is wrong in emphasis: the eastern end of the section holds 52 % of the grid-scale energy
  in the one-row run and 84 % with the band; the row stripes along the section are the minor part.

**Forward state at the eastern end of the section** (year-5 restart copied to local `results/`; patch i 252–282,
j 180–210; figure `papers/figures/eastern_boundary_forward_state_year5.png`).
- Grid-scale fraction = rms(field − 3×3 wet smooth) / rms(field), cells within 2 of the coast at that level against
  cells offshore. v: 0.55–0.77 against 0.11–0.18 at the surface, 193, 436 and 895 m. u: 0.32–0.55 against 0.09–0.14.
  w: 0.6–0.8 at the coast, and coastal w is 10–50× the offshore w (6.7e-5 against 1.2e-6 m s⁻¹ at 436 m).
  T: ≤ 0.01 everywhere. κc is nonzero only in the surface cells here and is not alternating.
- The alternation follows the staircase coast, sign changing cell to cell, from the surface to at least 1760 m. The
  T adjoint at 1000 m on day 0 alternates along the same cells. So the forward velocity is grid-scale at this
  boundary and the tracer field is not; no run has yet shown the gradient pattern follows from it.
- Aside: the year-5 state has 13308 wet cells (0.6 %) with T < −2.5 or > 33 °C (min −9.3 at 144°E 46°N, max 41.7 at
  146°E 8.5°S, both surface); none in this patch. Prescribed fluxes, no ice or SST feedback.

**What MITgcm / ECCO do about grid-scale noise** (web check of namelists, source and papers; quotes in the session).
- ECCO v4 r3/r4 `data`: `no_slip_sides=.TRUE.`, `viscAhGrid=2.E-2` at `deltaTmom=3600` → A_h = 0.25·0.02·L²/Δt ≈
  1.4e4 m² s⁻¹ at 100 km (Forget et al. 2015: 1e3 to 1.6e4), plus a 3-D biharmonic field raised near topography,
  DST-3 tracers, quadratic bottom drag 1e-3. Forget et al. report grid-scale noise in w without the C-D scheme and
  say targeted viscosity near topography "remains needed to stabilize adjoint solutions"; `viscFacInAd = 2` in the
  gaelforget/ECCOv4 and verification adjoint setups (not in the ECCO-GROUP release namelists).
- Pillar 2013 thesis (the 2016 paper gives no values and defers to it): ν_h 1e4 m² s⁻¹, κ_h 1e2, Δt 3600 s, C-D
  scheme on "to avoid intolerable levels of grid-scale noise", KPP and GM omitted in the adjoint. Side condition and
  advection scheme not stated.
- Kostov et al. 2021 (ECCO v4r3 adjoint, AMOC) smooth the SST and SSS sensitivity maps over two grid cells "to
  remove numerical noise".
- Ours: no Laplacian viscosity; biharmonic Az²/50 days ≈ 2.3e13 m⁴ s⁻¹ at 1° (Munk width (ν₄/β)^(1/5) ≈ 65 km,
  under one cell); no C-D scheme; side condition of the immersed boundary not yet checked.

**Grid-scaled Laplacian viscosity in the forward model** (user: go ahead).
- Side walls here are free-slip: `ocean_simulation` sets only a `bottom` immersed drag on u and v.
- `viscous_velocity` (existing in `omip_closure`: ν = U √Az / 2) threaded through `omip_adjoint_ocean`,
  `omip_adjoint_setup`, `ecco_adjoint_setup`, `test_omip_adjoint.jl` and `forward_health.jl` as a config key. Applied on
  Vista by the same perl script, not by copying files (the sharding session's hunks stay local).
- U = 0.28 m s⁻¹: ν 1.39e4 m² s⁻¹ at the section, max 1.48e4; explicit stability number ν Δt (1/Δx² + 1/Δy²) ≤ 0.09 over
  wet cells at Δt 7200 s (limit 0.5).
- Vista 1204555 `spinup_ecco4_orca_nz40_upwind3_uv028_from_year5`: two years from the year-5 restart, restarts
  `restart_ecco4_orca_nz40_upwind3_uv028_year5plus{1,2}.jld2`. Adjoint config ready:
  `ecco4_orca_nz40_90day_upwind3_frozen_uv028` (not submitted until the spin-up is checked).
- 1204555 COMPLETED in 35 min 5 s; stable (CFL h ≤ 0.27, w ≤ 0.21). AMOC at day 730: 20.0 Sv (day 365: 19.8).
  Grid-scale fraction in the patch off Africa, year 5 → two years later with the viscosity (year 1 the same to 0.03):
  v near the coast 0.55/0.77/0.63/0.64 → 0.43/0.72/0.42/0.56 (surface, 193, 436, 895 m), offshore 0.11–0.18 → 0.05–0.11;
  w near the coast 0.60–0.83 → 0.61–0.81, offshore 0.24–0.80 → 0.14–0.59. Offshore roughly halved, the coast hardly
  moved: with free-slip walls the viscosity does not act on the staircase.
- Adjoint from the year-5+2 state with the viscosity submitted: Vista 1204828.
- Posted the 6104 reproducer as Reactant.jl #3921 (opening line tightened: the model aborts on A100s and GH200s;
  the three-operation reproducer was run on A100s and host CPU devices only). The CPU-only 5571 draft is held
  (`ifrt311/issue/cpu_only/`). No workaround work started.
- Duplicate check (Reactant.jl, Enzyme-JAX, openxla/xla, jax-ml/jax): no earlier report of the 6104 check. Nearest:
  openxla/xla PR #54800 (open, 12-05) reshards the DUS input to the DUS sharding in the same handler; in #3921 the
  shardings already agree and only the layout differs (`{1,0}` vs `{0,1}`), so probably not a fix (untested).
- 1204828 COMPLETED (50 min 34 s; compile 25.8 min, gradient 1103 s): J 15.7028 Sv (15.1354 without), max|g| 0.8545,
  finite. Figure `papers/figures/checkerboard_uv028_vs_none_spunup5.png`. Window-summed gradients, none → viscosity:
  grid-scale share of energy heat 0.188 → 0.136, freshwater 0.208 → 0.156, τ east 0.032 → 0.015, τ north 0.129 → 0.076.
  Heat grid-scale norm: eastern end of the section 1.2e-14 → 6.75e-15, mid-basin section rows 5.3e-15 → 4.1e-15, all
  1.67e-14 → 1.16e-14; smooth part 3.1e-14 → 2.59e-14, pattern cosine with the old smooth part 0.87 (τ east 0.78).
  The two runs also differ by two years of state, so the change is not the viscosity's alone.
  Reduced, not removed: the coast and the rows beside the section still alternate.
- No-slip side walls (user: "DO 1."). Oceananigans applies a `ValueBoundaryCondition` on immersed side facets through
  scalar Laplacian closures only (zero for biharmonic), as a half-cell stress 2ν u / Δ; needs `GridFittedBottom`
  (ours). `ocean_simulation` replaced the default immersed condition (bottom drag) by a user one wholesale: added a
  facet-wise `keep_user_boundary_condition` method for two `ImmersedBoundaryCondition`s in
  `src/Oceans/ocean_simulation.jl` (5 lines; unset facets inherit the default).
- Local check (Kaimon, CPU grid, uniform 0.1 m s⁻¹): the value condition's wall term is Δt × rate 0.04–0.09 in typical
  coastal cells but 0.9–3.1 in ~10 strait cells where eORCA1's spacing is edited (Dardanelles Δy 10 km, Gibraltar
  20 km, Lombok/Ombai Δx 13 km): explicit, above the RK3 limit. Replaced by the same stress as a discrete flux with
  the exchange velocity capped at Δ / 4Δt (`u_side_wall_flux`, `v_side_wall_flux` in `adjoint/src/ocean_only_model.jl`):
  max Δt × rate 0.5 (two walls), equal to the value condition elsewhere (median difference 0.5 % for u, 44 of 2309
  surface wall cells differ by > 2 %). Config key `no_slip_sides` (requires `viscous_velocity`), threaded through
  `omip_adjoint_ocean`, both setups and both drivers; applied identically on Vista by
  `thread_noslip.sh`, `thread_noslip2.sh`, `thread_noslip3.py` (scratchpad).
- 1205271 submitted: two years from the year-5 state with `viscous_velocity` 0.28 and `no_slip_sides`
  (`configs/spinup_ecco4_orca_nz40_upwind3_uv028_noslip_from_year5.json`), so the state differs from 1204555's by the
  wall condition only. Adjoint config ready: `configs/ecco4_orca_nz40_90day_upwind3_frozen_uv028_noslip.json`.

### 2026-12-09

- 1205271 COMPLETED (33 min 35 s): two years with viscosity and no-slip walls, stable; AMOC day 730 21.6 Sv
  instantaneous (20.0 with viscosity alone). Forward state off NW Africa, viscosity → + no-slip (year 5+2): coastal v
  rms 0.043/0.018/0.010/0.010 → 0.038/0.0094/0.0076/0.0061 m s⁻¹ at k = 40/30/25/20, coastal w rms at k = 30/25/20
  1.4e-5/6.0e-5/5.3e-5 → 6.0e-6/3.3e-5/2.5e-5; grid-scale fraction near the coast v 0.43/0.61/0.55/0.49 →
  0.36/0.53/0.60/0.58, w 0.62/0.53/0.67/0.69 → 0.60/0.65/0.69/0.70; offshore unchanged. The walls about halve the
  coastal flow and leave its cell-to-cell structure.
- 1205445 FAILED (41 min 29 s): adjoint from that state, `RESOURCE_EXHAUSTED` allocating 42.79 GiB at the first
  reverse step (compiled in 25.9 min; the same config without `no_slip_sides`, 1204828, fit). Cause of the larger
  reverse working set not examined. Resubmitted with `split_stages` as 1205555.
- 1205555 COMPLETED (1 h 0 min 40 s; compile 24.9 min, gradient 1765 s with `split_stages`, 1103 s unsplit in
  1204828): J 17.1289 Sv (15.7028 viscosity only, 15.1354 neither), max|g| 0.5715, finite. Figure
  `papers/figures/checkerboard_noslip_vs_uv028_vs_none_spunup5.png`. Window-summed gradients, none → viscosity →
  + no-slip: grid-scale share of energy heat 0.188 → 0.136 → 0.088, freshwater 0.208 → 0.156 → 0.106, τ east
  0.032 → 0.015 → 0.010, τ north 0.129 → 0.076 → 0.047. Heat grid-scale norm: eastern end 1.2e-14 → 6.75e-15 →
  4.3e-15, mid-basin section rows 5.3e-15 → 4.1e-15 → 3.8e-15, all 1.67e-14 → 1.16e-14 → 7.9e-15; smooth part
  3.1e-14 → 2.59e-14 → 2.30e-14. Cosine of the no-slip gradient with the viscosity-only one: heat 0.91, freshwater
  0.92, τ east 0.95, τ north 0.93. Location of the remaining heat grid-scale energy: section rows 44 %, coast 23 %,
  interior 33 %. Coastal alternation off NW Africa is much weaker; the stripes in the rows beside the section are
  nearly unchanged (they come from the one-row objective, not the walls). Uncommitted.
- Advisor report `adjoint/papers/omip_adjoint_checkerboard_advisor_report_20261209.tex` (6 pages): source of the
  checkerboard (eastern-boundary velocity), MITgcm/ECCO practice, viscosity and no-slip results, band objective,
  adjoint-only diffusion, next steps.
- **MPI decomposition under Reactant, forward model (CPU, two ranks).** Instead of XLA sharding (#3921 blocks it),
  Oceananigans' own MPI `Distributed` with a `ReactantState` child, halos exchanged by Reactant's traced MPI calls.
  Scratch only (`mpi311/`: Reactant 0.2.311 env, a patched copy of Oceananigans 0.117.2, `model_mpi.jl`,
  `model_loop.jl`, `halo_check2.jl`). Needed in Oceananigans: the Reactant extension's `ShardedDistributed` (and
  clock sharding, `cpu_architecture`, LLG `on_architecture`) narrowed to mesh connectivity; `DistributedGrid` to
  include `Distributed{<:ReactantState}` with `NeighboringRanks`. In the probe script: traced `isend!`/`irecv!` keep
  Reactant's returned requests (it refuses preallocated ones); untraced halo fills (during construction) staged
  through host arrays; `sync_device!(::ReactantState) = nothing`; the first step compiled as `first_time_step!`.
- Result: 16 × 8 × 4 hydrostatic model (ExplicitFreeSurface, one tracer), 5 steps, two ranks: MPI Reactant equals
  serial Reactant equals serial CPU bit for bit (u, v, c, η), also with steps 2–5 compiled as one traced loop.
- Found on the way: a traced `Irecv!` into a multi-dimensional buffer can be read before `Waitall` completes (lowered
  Waitall drops the buffers; XLA schedules the transpose of the received data ahead of it) → received halos are
  zeros. Reduced to plain Reactant (two receives, two sends, one Waitall, 3-D buffers); 1-D buffers work. Workaround:
  blocking `Recv!` after the `Isend`s. Issue drafted (`mpi311/issue_waitall/`), not posted. Not tried: GPU (Reactant
  0.2.311's MPI tests run on CUDA through NCCL), tripolar grid / fold, split-explicit free surface, the OMIP model.
- Plots for the two adjusted 90-day runs (user: "Create the plots."): adjoint snapshots of 1204828 and 1205555 copied
  to local `results/` (345 MB each); configs `plot_summed_…_spunup5_{uv028,uv028_noslip}.json` and
  `plot_hovmoller_…_spunup5_{uv028,uv028_noslip}.json`; figures `papers/figures/summed_sensitivity_…` and
  `hovmoller_…` with the same suffixes, made in Kaimon with the existing scripts unchanged. Color decades of the
  summed maps match the undamped run's, so the three can be compared directly.
- Report revised (user: "Update the report. Create the daily animations"): new subsection 4.1 with the three
  summed-sensitivity maps stacked (none, viscosity, + no-slip) and a paragraph on the Hovmöller diagrams and
  animations; summary item 3 notes the large-scale pattern is unchanged. 7 pages, no overfull boxes.
- Animation configs `plot_animation_…_spunup5_{uv028,uv028_noslip}.json`; rendering in Kaimon (`plot_adjoint_animation.jl`).
- **MPI decomposition under Reactant on GPU: works.** Same small model, two ranks on one LS6 A100 node, one GPU each
  through Reactant's NCCL setup (`Reactant.initialize_nccl_comm!` before any GPU client): MPI Reactant equals serial
  CPU to the round-off of a single-GPU Reactant run (u ≤ 4e-19, η 1.1e-16, c ≤ 7e-24), steps compiled singly and as
  one traced loop; on Reactant 0.2.311 (3659284) and 0.2.312 (3659283). Private dirs `shard_fix/mpi_gpu{,312}`.
  On the way: (1) MPI would not start in the container on LS6 because the host sets `FI_PROVIDER=mlx`, which the
  container's libfabric lacks; the job sets `FI_PROVIDER="tcp;ofi_rxm"` (3659118–3659227). (2) Reactant's
  MPI-to-NCCL lowering takes only one `Isend` with one `Irecv!` per `Waitall` ("mpi.waitall is not in a form
  supported", 3659228/9); NCCL matches by order, not tag, so each send is posted with the receive of the same tag
  (west send ↔ east receive) and waited as a pair, in the same order on every rank ("paired" mode in
  `model_mpi_gpu.jl`; exact on CPU too).
- **Reactant 0.2.312** (latest; Reactant_jll 0.0.451): the CPU `Irecv!`/`Waitall` bug of 0.2.311 is fixed (its
  reproducer and the MPI probe with non-blocking receives are exact); #3921 still aborts. 0.2.312 refuses a `Waitall`
  on untraced requests inside a compile (probe guards with `within_compile`).
- Upgrade of the shared adjoint environments (`adjoint`, `adjoint/ifrt`) to 0.2.312 by the manifest scheme: only
  Reactant and Reactant_jll move. Reference checks on Vista from the shared checkout failed (1206246, 1206247): the
  primal window does not compile, "cannot raise op to stablehlo llvm.inttoptr" in `_prescribe_surface_fluxes!`. Cause:
  the committed `restoring_salinity_flux(::Nothing, …) = 0` beside `zero(grid)` in an `ifelse` boxes a Float64/Int
  union, which 0.2.311 tolerated. **Shared environments rolled back to 0.2.311** (manifests and pins, cluster and Mac);
  the 0.2.312 manifests kept as `*.reactant-0.2.312`. With the type-stable `zero(eltype(S))` (in the Mac working copy
  and the private tree), 0.2.312 from the private tree: 2-step reference identical to 0.2.311 in every printed digit
  (Vista 1206322: primal vs CPU twin 8.12e-13, gᵀd 9.36723085, FD 9.36928490, verified); 8-step identical too
  (1206323: J 24.1308164, gᵀd 27.4971756, FD 27.3801633, the known 4.255e-3 "MISMATCH" of 0.2.309 and 0.2.311).
- **Adjoint-only tracer diffusivity on the viscosity + no-slip model.** Configs
  `ecco4_orca_nz40_90day_upwind3_frozen_uv028_noslip_kappa{1000,4000}.json`: the 1205555 run (from
  `restart_…_uv028_noslip_year5plus2`, `split_stages`) with `adjoint_diffusivity` 1000 and 4000 m² s⁻¹ on the T and S
  adjoints, no extra adjoint viscosity (alone it left the pattern, report §6). Vista 1206546 (κ 1000) and
  1206547 (κ 4000), `-t 02:00:00`.
- **Forward movies of the 90-day window.** `forward_health.jl` with daily snapshots from each adjoint's initial state
  (frozen mixing changes only derivatives, so this is the trajectory each adjoint is taken about): configs
  `health_ecco4_orca_nz40_90day_upwind3_spunup5{,_uv028,_uv028_noslip}_daily.json`, Vista 1206552–1206554 (gh-dev
  allows three queued jobs per user; the last two went to gh only). New `plot_forward_animation.jl`: the four surface
  maps of `plot_forward_state.jl`, ψ(26.5°N, 1000 m) in time with the averaging period shaded, and the section
  profile; configs `plot_forward_animation_…_spunup5{,_uv028,_uv028_noslip}.json`. Tested on the five-year spin-up
  file (50 frames, 32 s). Makie's bundled `FFMPEG_jll` extracts frames for checking; a frame of the no-slip adjoint
  animation checked.
- **Shared environments moved to Reactant 0.2.312** (user's go-ahead, 12:18). The type-stable salt flux
  `restoring_salinity_flux(::Nothing, …) = zero(eltype(S))` put into the shared checkout (the only edit there; with
  0.2.311 it stores the same 0.0); the prepared `*.reactant-0.2.312` manifests installed in `adjoint` and
  `adjoint/ifrt`, pins `=0.2.312` on the cluster and the Mac (`*.reactant-0.2.311` kept for rollback). gh-dev was
  full (three queued jobs), so the reference checks run on LS6 gpu-a100-dev from the shared checkout: 3659531
  (2-step), 3659532 (8-step; A100 baseline 3577970). The queued Vista jobs 1206546, 1206547, 1206552–1206554 will
  start on 0.2.312.
- **Advisor report** `adjoint/papers/omip_adjoint_mpi_route_advisor_report_20261209.tex` (3 pages; follows the 12-04
  sharding report): #3921 and its reduction, the MPI route on CPU and two A100s, what it took, Reactant 0.2.312 and
  the salt-flux cause, next step the gradient through the MPI exchanges. The LS6 shared-checkout checks
  (3659531/3659532) are described as running.
- **Forward movies from existing data** (`plot_forward_animation.jl`, 1 min 10 s for all four):
  `forward_animation_spinup_ecco4_orca_nz40_5year_upwind3.mp4` (51 frames, 36.5 days apart),
  `…_spinup_ecco4_orca_nz40_upwind3_{uv028,uv028_noslip}_from_year5.mp4` (21 frames each; spin-up files copied from
  Vista) and `forward_animation_ecco4_orca_nz40_90day_upwind3.mp4` (19 frames, 5 days apart, from the ECCO4 1993-01
  state, not the spun-up state). Last frame of the no-slip spin-up checked.
- **JAMES manuscript revised for eORCA1** (`adjoint/papers/differentiable_ocean_manuscript.tex`, draft of 12-09, 23
  pages, no warnings). eORCA1 × 40 is the production configuration; the 2°/1° stability diagnosis is kept. New or
  changed: key points, abstract (≈250 words), plain-language summary, a fourth contribution; Table 1 in two columns
  (tripolar 2°/1°, eORCA1); spin-up paragraph in §2.2; Revolve recomputation and split stages in §3.2; §4.3 eORCA1
  verification (Taylor, 90-day stress FD table 1196267, flux FD from the spun-up state); §4.4 cost against forward
  windows (Table 4, cost model, checkpoint copies, 12 checkpoints) and memory per grid (Table 5); §5.7 eORCA1
  stability (WENO 62/41 per step, upwind 0.988; Figure 4) and the bounded 90-day adjoints; §6.3 spun-up maps and the
  Pillar Ekman number (−0.89 Sv, 15 % below); §6.4 grid-scale structure (source at the NW African coast, ECCO/MITgcm
  practice, viscosity + no-slip Table 7, band objective, adjoint-only damping); limitations rewritten. `\pending`:
  eORCA1 checkpoint size and piece times, wind-stress FD from the spun-up state, FD of the no-slip gradient, the
  adjoint-only κ runs on the no-slip model (1206546/7).
- LS6 checks of 0.2.312 from the shared checkout: 3659531 COMPLETED (primal vs CPU twin 8.02e-13; gradient vs primal
  4.07e-16; gᵀd 9.36723085, FD 9.36928488, 2.193e-4, verified; the 12-06 `CUDA_ERROR_ILLEGAL_ADDRESS` of 3648879
  does not recur); 3659532 ends FAILED only on the known Taylor "MISMATCH" (J 24.1308164, gᵀd 27.4971756, FD
  27.3801633, 4.255e-3: equal to the A100 run 3577970). Upgrade complete; report updated.
- 1206552 fwd_none COMPLETED (daily forward of the original model's 90-day window from year 5): 91 snapshots,
  455 MB; ψ day 0 19.4620 Sv (the restart's), daily mean over days 61–90 15.12 Sv against the adjoint's 15.1354
  (step mean). ψ falls 19.5 → 14.4 Sv by day 33, recovers to 15.6 by day 62, ends 14.4. Movie
  `forward_animation_ecco4_orca_nz40_90day_upwind3_spunup5.mp4` (53 s to render).
- **Adjoint movie at 100 m (user: viscosity + no-slip only).** Snapshots were saved at 0 and 1000 m only. Rerun
  of 1205555 with `adjoint_snapshot_depths` [0, 100, 1000]: config
  `ecco4_orca_nz40_90day_upwind3_frozen_spunup5_uv028_noslip_depth100.json`, Vista 1206987 (gh, 2 h). The original
  and viscosity-only reruns (1206985, 1206986) were cancelled before starting and their configs deleted.
  `plot_adjoint_animation.jl` gains an optional `depth` key (nearest saved level; default the surface, as before);
  tested at 1000 m on 1205555's snapshots (level at 1004 m). Plot config
  `plot_animation_…_spunup5_uv028_noslip_100m.json`.
- **Six snapshot levels instead (user).** 1206987 cancelled before starting; config renamed
  `ecco4_orca_nz40_90day_upwind3_frozen_spunup5_uv028_noslip_levels.json` with `adjoint_snapshot_depths`
  [0, 50, 100, 200, 500, 1000] → levels 40, 36, 33, 29, 22, 16 (4.5, 49.7, 98.5, 193.1, 493.9, 1003.6 m); snapshot
  file ≈ 0.95 GB. Vista 1206992 (gh, 2 h). The 100 m plot config points at its output.
- 1206546 nsk1000 COMPLETED (adjoint-only κ 1000 m² s⁻¹ on T and S adjoints, viscosity + no-slip model): J 17.1289
  Sv (= 1205555, forward unchanged), max|g| 0.549 (0.5715), census clean, 1746 s. Against 1205555 (3×3-smooth
  share, `budget2`): heat 0.088 → 0.047 (section 0.044 → 0.026, coast 0.018 → 0.012, interior 0.025 → 0.0086),
  freshwater 0.106 → 0.052; stress unchanged (u 0.0096 → 0.0101, v 0.047 → 0.047). Smooth-part norm ×0.934 (heat),
  ×0.917 (freshwater); cosine with the undamped gradient 0.976 / 0.970 (stress ≥ 0.997). The watcher's one
  "error/nan" line was the census line.
- 1206553 fwd_uv028 COMPLETED: daily forward of the viscosity model's window from year 5 + 2; ψ day 0 20.01 Sv,
  daily mean over days 61–90 15.69 (adjoint J 15.7028); 20.0 → 15.0 (day 30) → 16.1 (day 60) → 15.1. Movie
  `forward_animation_ecco4_orca_nz40_90day_upwind3_spunup5_uv028.mp4`.
- 1206554 fwd_uv028_noslip COMPLETED: daily forward of the viscosity + no-slip window from year 5 + 2; ψ day 0
  21.58 Sv, daily mean over days 61–90 17.12 (adjoint J 17.1289); 21.6 → 16.4 (day 30) → 17.3 (day 60) → 16.7.
  Movie `forward_animation_ecco4_orca_nz40_90day_upwind3_spunup5_uv028_noslip.mp4`. All three window movies done.
- 1206547 nsk4000 COMPLETED (κ 4000): J 17.1289, max|g| 0.494, census clean, 1758 s. Against undamped 1205555:
  heat share 0.088 → 0.026 (section 0.017, coast 0.0058, interior 0.0028), freshwater 0.106 → 0.027; smooth norm
  ×0.849 / ×0.815, cosine 0.878 / 0.857. Stress: u share 0.0096 → 0.0142 (section), norm ×0.979, cosine 0.973; v
  0.047 → 0.045, ×0.936, 0.990. Maps `summed_sensitivity_…_uv028_noslip_kappa{1000,4000}.png`: the subpolar
  cell-to-cell texture is gone at 4000 and the section's stripes merge into a two-lobed band. Manuscript §6.4
  pending filled.
- **Simone's forward model on eORCA1 with daily depth snapshots (user).** `omip_simulation(:orca)` itself (coupled
  ocean, sea ice with dynamics and snow, JRA55-do), not the adjoint's ocean. New: `snapshot_depths` and
  `snapshot_interval` (default 1 day) in `add_omip_diagnostics!` / `omip_simulation` write instantaneous T, S, u, v
  at the level nearest each depth, and η, to `<prefix>_snapshots` (single precision, named `to_50m` …).
  Driver `scripts/run_forward.jl` (JSON config; keywords are `launch.sh orca` with no options: Nz 70, Δz_top 1.5 m,
  Cᵇ 0.01, corrected fluxes, snow, 4 ice categories, piston velocity 0.254, background ν 3e-5, freshwater
  normalization per step; Δt 5400 s), Slurm script `scripts/omip_forward.slurm` (Vista, ADCIRC, julia 1.12
  container, **adjoint environment**, which holds OMIPSimulations and is already instantiated; the experiment's own
  Manifest is for Julia 1.13 and was not instantiated on Vista). Departure from the launcher: start 1993-01-01
  instead of 1958, because JRA55-do 1993–94 is the multi-year forcing cached on Vista
  (`scratchspaces/0376089a…/JRA55`) and the sea-ice initial state is ECCO4 January 1993. Runs from a private source
  copy `/work/09603/ajseth/vista/omip_forward/NumericalEarth.jl` (rsync of the shared checkout at `3c130628` with
  its working changes, plus these files), because 1206992 is queued on the shared checkout. `restoring_dir` is
  `/work/09603/ajseth/vista/omip_forward/climatology`, links to the depot's WOA annual and monthly, SeaWiFS and
  ECCO4 `SI*` files; output in `/scratch/09603/ajseth/omip_forward/<run_name>_run` (scratch purges after 10 days
  unread). Configs `scripts/configs/orca_daily_snapshots_{10day,1year}.json`, depths [0, 50, 100, 200, 500, 1000].
  - 1207245 orca_fwd_10day FAILED after the model was built (setup 668 s, of which land 210 s with the JRA55-do
    runoff and calving downloads): `omip_simulation` makes the run directory with `mkdir` and its parent on scratch
    did not exist. The driver now `mkpath`s `output_dir`.
  - 1207498 orca_fwd_10day COMPLETED (29 min; 10 days, 160 steps, in 11.0 min including the first-step compiles;
    0.15 s per step at the end, GPU pool 6.6 GiB). Day 10: T −2.46 to 30.5 °C, S 5.1 to 41.5, max|u|, |v| 2.1, 2.8
    m s⁻¹, max ice thickness 5.08 m. Snapshot levels 70, 54, 47, 40, 29, 21, centered at 0.7, 50.5, 103.4, 197.4,
    513.3, 1006.8 m. `…_snapshots.jld2`: 11 records (days 0–10), 25 fields, Float32, 376 × 312 with halos, no
    NaN, 70 MB (read on the Mac). Not compared with a run of Simone's.
  - 1207746 orca_fwd_1year FAILED at day 45.44 (33 min): `update_field_time_series!` "span time indices 1 to 3, more
    than the 2 held in memory". The free surface's substeps run past tⁿ⁺¹, so a step that crosses a mid-month
    sample needs three; the SeaWiFS chlorophyll series kept the default 2. Fixed in `omip_radiative_forcing`
    (whole climatology in memory, as the salinity restoring already does). No NaN in its 46 daily records.
  - **Open: bottom-cell salinity runaway.** Max S grows ~1.5 a day from day 10 to 78.1 at day 45.4. It is one bottom
    cell at the Dardanelles–Marmara passage, (323, 222, 59) with halos: S 72.0, T 25.9 °C (15-day mean to day 45)
    under a surface of 17.0 and 8.1 °C, above every neighbor in both. 9 cells exceed S = 42, two 45. Cause not
    tested; physics left as launcher default. Mesh position 27.9°E 40.9°N (Marmara), next to the 10 km-wide
    Dardanelles face; the other cells above 42 are the southern Red Sea (42.5°E 14.0°N) and the Persian Gulf (54.5°E
    25.1°N). Candidates: the tracer WENO bottoms out at third order next to topography, which `launch.sh` itself
    documents as non-monotone (`BUFFER_ORDER`, default 3; 1 is first-order upwind there), or GM/Redi fluxes.
  - Compared with Simone's current branch (`greg/ss/omip-prototype`, our base `c5ad24b9` plus `43bb03346`, chlorophyll
    period 365 instead of 366 days): `launch.sh orca` run with a stubbed `sbatch` passes the same physics as
    `run_forward.jl`. Differences: start 1993 not 1958, ClimaSeaIce 0.7.3 not 0.7.2, CUDA 6.2.2 not 6.4.2,
    ConservativeRegridding 0.2.21 not 0.2.20, `43bb03346` absent, our chlorophyll fix. That branch still
    holds 2 chlorophyll months, on the same Oceananigans tree. `STRAIT_TAU` (NEMO's strait friction) is off by default.
  - Re-check of that comparison (user), by parsing both calls and diffing whole trees and manifests. Keywords: every
    physics keyword of the launcher's call equals ours or the default it resolves to; the differences are
    `start_date` (1958 → 1993), `end_date` (2018 → 1994), directories, `staging_dir` (theirs only) and the
    snapshots. Source loaded by the run, against `greg/ss/omip-prototype`: `43bb03346` absent; our chlorophyll and
    snapshot edits; from the adjoint commits `henyey_diffusivity` as `sin(deg2rad(y))` (round-off), the friction
    velocity and fractional-index clamp rewritten to the same values, `solver_stop_criteria` (unused); Vista's
    working change to `keep_user_boundary_condition` (inert, the forward model passes no immersed conditions). The
    private copy's `src` equals the shared checkout's. Manifests: **64 of 426 shared packages differ**, not the
    three listed above; besides those, Julia 1.12.7 against a 1.13.3 manifest (their launcher's default binary is
    1.12.5), GPUCompiler 1.23.0 / LLVM 9.13.2 against 2.22.0 / 10.4.3, KernelAbstractions 0.9.46 against 0.9.45;
    Oceananigans, SeawaterPolynomials and Thermodynamics equal. `pbs_launch.sh` is twelfth-degree only. No other
    upstream branch of Simone's carries the forward model (Jago's `jsw/*` BGC branches do, on an older base).
  - **Julia 1.13 and Simone's own environment; his Dec 8 commit (user).** `43bb03346` (chlorophyll cycled every 365
    days, `Cyclical(chlorophyll_period)`) applied by hand to the working tree and merged with the
    `time_indices_in_memory` fix; `OMIPSimulations.jl` and the chlorophyll block now equal his branch but for that
    keyword. `omip_forward.slurm` now defaults to the 1.13 container and `--project=.` (the experiment's Manifest,
    resolved for 1.13.3, identical to his), instantiated and precompiled by the job (`logs/env.<jobid>.log`); this
    removes the 64 package differences. JSON is only an indirect dependency there, so `run_forward.jl` loads it by
    UUID instead of adding it to `Project.toml`. 1208089 cancelled while pending (never ran).
  - 1208340 orca_fwd_1year submitted (gh-dev, 2 h): 1993, Julia 1.13, his Manifest, with `43bb03346`.
  - **1208340 COMPLETED (12-10, 45 min 50 s)**: the full year on Julia 1.13 with his Manifest. Environment step 4 min
    (278 packages precompiled in 184 s), run 41 min: 5840 steps, 0.134 s per step, 26.4 min of stepping, GPU pool
    6.9 GiB, no NaN. Snapshot files hold 366 daily records (days 0–365, parts of 360 and 6), 25 fields, no NaN;
    2.0 GB in all. Output directory 14 GB (fields 5.7 GB, two 3.6 GB checkpoints).
    The bottom-cell salinity runaway persists and saturates: max S 65.7 (day 30), 88.5 (60), 99.9 (90), 102.8 (120),
    then 103–105 to the end (104.0 at day 365); max T 35.4 °C at day 300. The requested snapshot levels are not
    affected: last-record S maxima 41.1 (0 m), 43.5 (50 m), 42.9 (100 m), 43.5 (200 m), 40.8 (500 m), 40.9 (1000 m).
    Max ice thickness 10.7 m at day 120, 7.3 m at day 365. Cause still untested (`BUFFER_ORDER=1`, `STRAIT_TAU`).
  - **Plots and movies of 1208340 (12-10)**: snapshot files copied to `scripts/results/orca_daily_snapshots_1year/`
    (2.0 GB, git-ignored). `scripts/snapshot_geometry.jl` (experiment env) reads the serialized grid and saves corners,
    areas, per-level land masks and a 0.5° nearest-cell raster map; `scripts/plot_snapshots.jl` (`adjoint/plots` env,
    reuses `cell_mesh.jl`) writes per depth a 366-frame movie (T, S, speed; free surface at 0 m; raster) and a figure
    of the last day beside the annual mean (Robinson, cell by cell). Config `scripts/configs/plot_snapshots_orca_1year.json`,
    output `scripts/plots/orca_daily_snapshots_1year/snapshots_{0,50,100,200,500,1000}m.{mp4,png}`; 4.5 min to render.
  - **First adjoint on the forward run's grid (12-10; user: run an adjoint on it)**. The differentiable model is not
    Simone's coupled run: it is the ocean-only JRA55 bulk-flux model of the heat-content work (upwind3, static z, no
    sea ice, rivers or calving), now on his 70 levels: `orca_adjoint_grid` and `omip_adjoint_setup` gain `Δz_top`
    (config key `dz_top`; 1.5 m reproduces his exponential spacing). Config
    `jra55_orca_nz70_2step_heat_content_taylor.json` (the verified Nz = 40 one with Nz = 70, `dz_top` 1.5, Δt 5400 s).
    Private copy `/work/09603/ajseth/vista/omip_nz70/` (from `omip_ohc` plus the Mac's sources, Julia 1.13,
    `Manifest-v1.13.toml` identical to the shared checkout's). Vista 1210469 (`orca70_adj_2step`, gh-dev, 2 h) submitted:
    memory of the reverse step at 70 levels and the 2-step Taylor check.
  - **1210469 COMPLETED (1 h 1 min): 2-step gradient at 70 levels runs and passes the Taylor check.** Model build
    249 s, compile 50.6 min, first gradient 67 s, repeat 16 s (|ΔJ| 0, max|Δg| 4e-22); 0 of 14 shadows non-finite;
    J 634.896 ZJ, max|g| 5.1e-6 ZJ per m/s. FD slope 6.11638e-5 against gᵀd 6.11641e-5, rel_err 4.8e-6 (Nz = 40:
    2.6e-7); the remainder falls to a floor of 6e-10 from h = 1.25e-2, so second order shows only over the first halving.
  - **Free surface and AMOC in every depth movie (12-10, user)**. The run's 15-day mean fields and averages (5.7 GB)
    copied to `scripts/results/orca_daily_snapshots_1year/`. `scripts/snapshot_overturning.jl` (experiment env) sums
    `vvol + vvolgm` over `atlantic_ocean_basin` along rows and from the bottom up, per window; the movies gain the free
    surface at every depth and a bottom row: the strength at 26.5°N (maximum below 500 m) through the year and the
    latitude-depth streamfunction of the frame's window. Strength 14.4–23.2 Sv over the 24 windows, 16–20 Sv for most.
  - **Thermodynamic sea ice on eORCA1 × 70 (12-11, user: go ahead)**: `sea_ice_thermodynamic_orca_nz70_2step_checkpointed.json`,
    the verified 2° config (1178719) with `mesh` orca, 70 levels, `dz_top` 1.5, Δt 5400 s, 300 substeps,
    `viscous_velocity` 0.28, no-slip sides, `split_stages` and the pool at 0.9; ECCO4 January 1993 initial ocean and
    ice, repeat-year JRA55, objective northern ice volume. Untested before: ice on this mesh, ice with `split_stages`.
    Vista 1211463 (`orca70_ice_2step`, gh-dev, 2 h) from `omip_nz70`.
  - **1211463 FAILED on the Taylor check only (1 h 2 min)**: the ice model compiles with `split_stages` (49.9 min) and
    runs: J 16.925 × 10³ km³, max|g| 4.1e-6, 0 of 18 shadows non-finite, repeat max|Δg| 1e-20, gradient 84 s then 16 s.
    Taylor from h = 1: FD slope 3.2216e-5 against gᵀd 3.1481e-5, rel_err 2.3e-2 (MISMATCH); the remainder's ratios per
    halving are 2.8, 4.3, 2.2, 27.7, 2.0, and at h = 1/16 and 1/32 Δf/h is 3.1505e-5, 7.5e-4 above gᵀd, with the
    remainder first order there. The 2° run had 3.3e-7 (1178719). Not known: whether the 7.5e-4 is a kink in the ice
    thermodynamics within the step, the stage splitting, or the mesh. Follow-ups, Taylor from h = 1/32: 1211542
    (`_small_h`, split, gh-dev) and 1211543 (`_small_h_unsplit`, gh, 3 h; may not fit the GPU).
  - **Follow-ups gave nothing on the mismatch**: 1211543 (unsplit) OUT OF MEMORY at the first gradient, the reverse step
    asks for 118.75 GiB, so ice at 70 levels needs `split_stages`; 1211542 (split, small h) TIMEOUT at 2 h, still
    compiling 1 h 53 min after the model build (49.9 min in 1211463; cause unknown). Next, all gh-dev 2 h: eORCA1 × 40
    with ice, Taylor over eleven halvings from h = 1, unsplit 1213424 and split 1213425
    (`sea_ice_thermodynamic_orca_nz40_2step_checkpointed_{unsplit,split}.json`), to tell the splitting from the mesh;
    and the 70-level small-h check again, 1213426.
  - **Thermodynamic ice on eORCA1 × 70: 2-step gradient verified (1213426, 59 min)**. Taylor from h = 1/32: FD slope
    3.14814533e-5 against gᵀd 3.14813544e-5, rel_err 3.1e-6; remainder ratios 4.14, 4.04, 3.97, 3.92, 3.96 down to
    7e-13. J and gᵀd as 1211463, compile 49.6 min, gradient 82 s then 15 s, result
    `adjoint/results/sea_ice_thermodynamic_orca_nz70_2step_checkpointed_small_h.jld2`. So 1211463's mismatch was the
    step range: its fitted slope leans on h ≥ 1/16, where the response is not yet quadratic; the 7.5e-4 at h = 1/32 is
    the second-order term (7.3e-10 / 9.8e-7), not an adjoint error. Stage splitting with ice is exonerated at 70 levels.
  - **40-level ice checks inconclusive**: split 1213425 (compile 28.6 min, J 16.925, max|g| 8.4e-5, repeat 4e-22)
    MISMATCH over h = 1 … 1e-3, but Δf/h climbs 8.4e-6 → 8.5e-5 over the eleven halvings toward gᵀd 1.228e-4 and the
    remainder ratio rises 2.0 → 3.0, so the finite differences are not converged: needs h0 near 1e-3, not run. Unsplit
    1213424 segfaulted after 7 min in Julia's LLVM instruction selection while Reactant traced
    `extract_field_time_series` (compiler crash, no memory or physics error; not retried).
  - **14-day ice window on eORCA1 × 70 submitted (12-12, user: forward and adjoint movies at depths, with the ice
    fields and adjoints)**, `44ed1be1`, from the main checkout: `sea_ice_snapshot` adds the ice thickness and
    concentration to the daily adjoint snapshots (`h`, `ℵ`) and to `forward_health.jl` records (`sea_ice`), which now
    takes `sea_ice`, `initial_date`, `dz_top`. Forward 1214078 (`health_sea_ice_thermodynamic_orca_nz70_14day.json`,
    gh-dev 1 h) and gradient 1214079 (`sea_ice_thermodynamic_orca_nz70_14day_frozen.json`: 224 steps, frozen mixing
    and buoyancy gradients, 14 checkpoints, split stages, northern ice volume, snapshots at 0, 50, 100, 200, 500,
    1000 m; gh-dev 2 h, estimated 90 min). Untested before submission: the new snapshot code, ice in `forward_health.jl`.
    Compile time is set by the levels, not the ice: 70 levels 50.6 min ocean-only (1210469), 49.6 min with ice; 40
    levels 25–30 min either way.
  - **14-day ice window ran; movies per depth made (12-12)**. Gradient 1214079 COMPLETED (65 min): compile 47.1 min,
    gradient 588 s for 224 steps; ice volume 16.89 → 20.08 × 10³ km³, max|g| 2.05e-4, 0 of 18 shadows non-finite; no
    finite-difference check at this length. Forward 1214078 failed at setup (the driver's 1993 default start against
    the repeat-year forcing's 1990; config `start_date` 1990-01-01, `136a330d`), rerun 1214285 COMPLETED (18 min;
    224 steps in 2.2 min). The window starts from rest: overturning at 26.5°N swings +48 to −17 Sv in the first week.
    `plot_sea_ice_window.jl` (`configs/plot_sea_ice_window_orca_nz70_14day.json`) →
    `papers/figures/sea_ice_window_orca_nz70_14day_{1,51,103,197,513,1007}m.{mp4,png}`: ice thickness, concentration,
    T and S at the depth above their adjoints, Arctic map. Seen in the day-0 stills (1 m, 513 m): thickness adjoint
    positive over the pack, surface T adjoint negative under it; the concentration adjoint's scale is set by a few
    cells near 1e-7 m⁻² at the ice edge with the rest below 1e-11; at 513 m the T and S adjoints are ten times
    smaller than at the surface and alternate in sign from cell to cell.
  - **Manuscript updated (12-12, user)**: new Section "Seventy levels and thermodynamic sea ice" (`sec:ice`, with the
    1 m day-0 still as `fig:ice`) under Verification; a sentence on the 70-level compile and the 14-day ice gradient
    in Cost; "no sea ice" qualified in the model description and in Limitations. Abstract and Key Points unchanged.
    PDF rebuilt, 24 pages, no undefined references.
  - **Compile time against levels (12-12, user)**. From existing Vista logs: the forward step and refresh compile in
    5.0–6.6 min at 20 and 40 levels on every mesh and 8.0 min at 70 levels with ice, so the forward step is nearly
    flat in Nz; the checkpointed gradient compiles in 19–20 min (2° × 20), 25–32 min (eORCA1 × 40), 47–51 min
    (eORCA1 × 70), the same whole or split, frozen or exact, with or without ice. The growth is therefore in the
    reverse pieces. `timed_compile` now logs each piece's compile time (`503936ef`); 2-step jobs on eORCA1 with 20, 40
    and 70 levels, otherwise identical (`compile_pieces_jra55_orca_nz{20,40,70}.json`): 1215319, 1215318, 1215317
    (gh-dev). Not yet split into the MLIR and XLA stages.
  - **Per-piece compile times, eORCA1, 20 against 70 levels** (1215319, 1215317; seconds): step 257 / 469; stages
    1–3 73, 69, 81 / 160, 151, 166; reverse of stages 1–3 221, 205, 239 / 648, 662, 715; refresh 23 / 28; reverse of
    the refresh 64 / 68; reverse of the objective 5.5 / 9.0; objective 1.3 / 1.4; total 21.1 / 51.7 min. The three
    reverse stages grow 3.0× and carry 1360 s of the 1840 s increase (74%); the forward step and stages grow 1.8–2.2×
    and carry the rest; refresh and objective pieces are flat. 1215318 (40 levels) segfaulted 36 s into the compile
    in Julia's LLVM instruction selection (`MachineIRBuilder::setMF`, under `extract_field_time_series`), the same
    crash as 1213424; resubmitted unchanged as 1215572. `compile_pieces.jl` (`16f7cb7f`) reruns the same configs with
    each piece split into MLIR pass pipelines, tracing and XLA code generation, plus the op histogram of the module
    handed to XLA: 1215576 (20 levels), 1215577 (70 levels).
  - 1215572 (40 levels, rerun): step 315 s, stages 105, 102, 110 s, then 30 min inside the reverse of stage 1 at
    115% CPU with no output. A SIGUSR1 stack shows the main thread in Julia's own JIT (`InstructionSelect` →
    `MachineIRBuilder::setMF` → `MetadataTracking::untrack`) compiling `Reactant.overload_autodiff`: the frames of the
    1215318 and 1213424 segfaults, here as a hang. Cancelled. Three of three failures at 40 levels, none at 20 or 70;
    the jobs run Julia at `-O0`.
  - **Stage split, 20 against 70 levels** (`compile_pieces.jl`; 1215759, 1215760; the first pair 1215576–7 failed on
    a missing `using Printf`, fixed in `31ea93a8`). Summed over the pieces, seconds: XLA code generation 678 / 1427;
    MLIR `all` pipeline 291 / 850; MLIR `post_op_transpose_reshape` pipeline 86 / 592; tracing 171 / 186. Of the
    1830 s increase XLA is 41%, `all` 30%, `post_op_transpose_reshape` 28%, tracing 1%. One reverse stage (mean of
    three): 222 → 669 s, of which XLA 139 → 258, `all` 49 → 211, `post_op_transpose_reshape` 22.5 → 186, tracing
    11 → 13. The module handed to XLA grows with levels: step 56,086 → 100,699 ops, a stage 21k → 39k, a reverse
    stage 62k → 105k (about 860 ops per level; `select`, `multiply`, `compare`, `add`, `reshape`, `slice` grow most;
    2 `while` loops at both). XLA scales about with the op count (1.9× for 1.7×); the two MLIR pipelines faster
    (4.3× and 8.3×). MLIR's pass report for the reverse of stage 1 at 70 levels: `all` is 198 s with Enzyme's
    `DifferentiatePass` 12 s and transform-interpreter passes 80 + 3 × 22.7 s; `post_op_transpose_reshape` is 179 s
    in six interpreter passes (45, 38, 4 × 22.7 s). So the levels enter as per-level ops in the traced module, and
    the pattern-rewrite pipelines are superlinear in them. Which part of the step emits per-level ops is not yet
    known: `a0200227` keeps each piece's module as text (`logs/modules_nz<Nz>/`); 1216056 (20), 1216057 (70).
  - Both stopped in the first piece on the same Julia JIT fault: 1216057 segfaulted (`MachineIRBuilder::setMF`, under
    `extract_field_time_series`), 1216056 hung there until its 1 h limit. So the fault is not tied to 40 levels: 5 of
    the 9 compile jobs of 12-12 hit it (3 segfaults, 2 hangs). Resubmitted unchanged: 1216332 (20), 1216333 (70).
  - **The per-level ops are unrolled vertical sweeps** (modules of 1216333, 70 levels, and of 1216332, 20 levels, which
    saved its stage modules before hanging in the reverse of the objective; compared on the Mac). In stage 1 every
    op count on a three-dimensional shape is identical at 20 and 70 levels (259 `Nz×297×360` f64 results, 181
    `Nz×19×16×360`, 136 `Nz×304×360`, …); only single-slab ops grow: `297×360` i1 results 1023 → 3573, `297×360` f64
    805 → 2305, `1×297×360` 580 → 1880, scalars 45 → 145, about 360 lines per level. They sit in runs where level k is
    sliced out of a 3D array, combined with level k ∓ 1 and written back with `dynamic_update_slice` (85 → 135 such
    writes in stage 1, 167 → 267 in its reverse), or collected by an Nz-operand `concatenate`: the sequential
    k-loops of the column kernels (the run inspected reads the surface flux and carries a square root of two summed
    levels, so the implicit vertical solve with CATKE; the others not identified), emitted once per level instead
    of as a loop. `stablehlo.pad` in the reverse stage goes 1035 → 1735 (14 per level). The `while` count is 1
    (stage) and 2 (reverse) at both level counts, and `while_unroll_threshold` is already 0, so this unrolling is
    not Reactant's traced-loop unrolling. Not tested: whether the kernel raising can keep these loops rolled.
  - **Follow-ups submitted (12-12, user "Ok")**. Reactant's default raise pipeline hard-codes
    `raise-affine-to-stablehlo{prefer_while_raising=false}` (`compiler/Compiler.jl:423`), the likely source of the
    per-level copies. `compile_pieces.jl` (`99818813`) takes `prefer_while_raising` in the config and substitutes
    `true` in every pipeline string (a copy of `Compiler.run_pass_pipeline!`); 1216783 `while_nz20`
    (`compile_pieces_jra55_orca_nz20_while.json`; reference without it: J 633.1907 ZJ, max|g| 5.119e-06). The JIT
    fault against Julia's optimization level: 1216776, 1216777 (`JULIA_FLAGS=-O2`, 20 levels, plain driver); a third
    was cancelled for the queue's submit limit.
  - **Rolled kernel loops, 20 levels (12-13; 1216783)**: compile 21.0 → 12.9 min (1258 → 775 s). Step 248 → 195 s,
    stages 74, 70, 81 → 44, 40, 49 s, reverse stages 220, 210, 236 → 117, 107, 118 s, reverse of the refresh
    64 → 49 s. One reverse stage: 59k → 45k ops with 2 → 31 `while` loops; XLA 135 → 65 s, `all` 46 → 27 s,
    `post_op_transpose_reshape` 21 → 7 s. Same gradient: J 633.190663369356 ZJ in both, `gradient_u` and
    `gradient_v` differ by 3.7e-19 and 5.0e-19 (relative 7e-14 and 1e-13; result files compared on the Mac). First
    gradient evaluation 50.3 s against 62.3 s (1215759) and 52.6 s (1215319); no steady-state timing. So
    `prefer_while_raising=false` is the source of the per-level copies. 70 levels: 1217115.
  - **Julia `-O2` (1216776, 1216777)**: both ran into the 40 min limit with no fault, in the reverse of stage 1: model
    build 859 s against 240 s at `-O0`, step compile 863 s against 257 s. Slower throughout; says nothing on the fault.
  - **Rolled kernel loops, 70 levels (1217115)**: compile 51.7 → 13.0 min (3092 → 779 s), the 20-level time. Step
    194 s, stages 45, 41, 50 s, reverse stages 120, 105, 123 s; modules the size of the 20-level ones (step 40,039
    ops, a reverse stage 44,640, against 100,699 and 102,059 by default), so the compile no longer depends on the
    number of levels. J 634.8959129435572 against …573 ZJ; `gradient_u` and `gradient_v` differ from the default
    run's by 1.1e-13 and 9.1e-14 (relative 2.2e-8 and 2.0e-8; at 20 levels 1e-13, not explained; the default's
    run-to-run spread at 70 levels is not known). First gradient evaluation 58.7 s against 67.4–68.0 s. Taylor
    check with rolled loops (`jra55_orca_nz70_2step_heat_content_taylor_while.json`, `fafe6ad4`; default 1210469:
    gᵀd 6.11640500e-05, rel_err 4.820e-06): 1217233.
  - **1217233 ran out of GPU memory in the second gradient evaluation**: compile 12.5 min, gradient 1 in 57.3 s (J
    634.8959 ZJ, max|g| 5.128e-06), then `RESOURCE_EXHAUSTED … allocate 78.68GiB` in a `reactant_reverse…`
    executable (surfacing at `checkpointed_gradient.jl:93`); the Taylor check never ran. The default run 1210469
    evaluated the gradient twice on the same card (97.9 GiB, pool fraction 0.9). So with rolled loops a reverse
    piece asks one 78.68 GiB buffer at 70 levels, which fits a fresh pool and not one holding the first evaluation's
    leftovers. 78.68 GiB is about 1050 padded 3D fields (86 × 312 × 376 f64); a guess, not checked: the reverse of
    a `while` whose body updates one slab of a 3D array caches the whole array every iteration, 70 × ~15 fields.
    The compile fix is real but not usable in production at 70 levels as it stands.
  - **Small reproducer of the per-level copies (12-13, user; Mac CPU, adjoint environment, Reactant 0.2.313)**: one
    KernelAbstractions kernel with `for k in 2:Nz; c[i,j,k] = a[i,j,k] * c[i,j,k-1] + a[i,j,k]; end`, `@code_hlo
    raise=true raise_first=true` of it and of its Enzyme reverse. Default: 23, 47, 95 ops forward and 62, 118, 230
    reverse at Nz = 8, 16, 32 (3 and 7 per level), no `while`. With `prefer_while_raising=true`: 16 ops and 1
    `while` forward, 57 ops and 2 `while` reverse at Nz = 16 and 32 (Nz = 8 stays unrolled). It does **not**
    reproduce the memory cost: the reversed loop caches one slab per iteration (`15×5×6`). And the guess above is
    not supported by the real modules either: the rolled 70-level reverse stage holds no tensor type above
    0.18 GiB (as the default one), so the 78.68 GiB is XLA's single buffer for the executable's temporaries, whose
    size in the default form was never measured. Script kept outside the repository (scratchpad `mwe/mwe.jl`).
  - 1208089 orca_fwd_1year resubmitted (gh-dev, 2 h) with the chlorophyll fix.
- **0.5° × 40 levels adjoint submitted** (user: half-degree ocean-only test case; one GH200, not sharded; Nz = 20 has
  its 90-day gradient, findings 40 and 49, Nz = 40 only a memory probe and forward runs). 720 × 360 × 40, ECCO4,
  upwind3, frozen mixing, Δt = 2 h, `split_stages`, Reactant 0.2.312: Vista 1207337 (`G05z40`, gh-dev, 8 steps, primal
  and Taylor check; the Nz = 20 twin 1178569 also ends in the frozen adjoint's "MISMATCH"), 1207338 (`T05z40`, gh,
  90 days on 12 checkpoints; predicted ~55 min of gradient). Configs `ecco4_halfdegree_nz40_{8step_upwind3_frozen_split,
  90day_upwind3_frozen_trace}.json`. The eORCA1 jobs 1206546–47 and 1206552–54 completed on 0.2.312.
- **Correction: the half-degree test is meant for MPI over several GPUs** (user). The single-GPU jobs 1207337 and 1207338
  were cancelled while queued; their two Nz = 40 configs stay, unused. The Nz = 20 single-GPU gradients are the reference.
- **The gradient through MPI messages works on CPU ranks** (scratch `mpi312/adjoint/`, Reactant 0.2.312). Directly it does
  not: Enzyme-JAX has no derivative of its MPI operations, and the reverse compile segfaults on the request type
  (`AutoDiffTypeInterface::isMutable` in `forceAugmentedReturns`; Enzyme-JAX main has none either). Workaround,
  `ring_shift.jl`: each message is traced as a rotation of its flattened buffer (a cyclic shift of elements for one of
  ranks), which Enzyme differentiates into the opposite rotation, and the compiler's pipeline is stopped right after
  Enzyme to replace every rotation with a paired `Isend`/`Irecv!`/`Waitall`. Before that point every rotation pattern is
  taken out of the pipeline (they lower, fold and merge rotations, and would make them out of local shifts).
  - `ring_gradient.jl`, plain Reactant, 2 and 3 ranks: gradient exact (0.0); 50–90 % wrong were the reverse message missing
    or misdirected.
  - `model_gradient.jl`, the 16 × 8 × 4 hydrostatic model (explicit free surface, 5 steps; gradient with respect to the
    initial u, v, c, η): serial adjoint against CPU finite differences 1.7e-9; on 2 and 4 ranks J equals the serial one to
    ≤ 1.5e-16 and every gradient to ≤ 4e-15 of its maximum, the columns at the cuts included. (Its `traced` loop was
    unrolled by the compiler: same message counts; not a test of a loop.)
  - Two A100s through NCCL: LS6 3660504 queued (`/work/09603/ajseth/vista/shard_fix/mpi_gpu312`).
- For half a degree: Oceananigans' distributed tripolar grid takes y or x-y partitions with x even, not x only, so two GPUs
  are `Partition(1, 2)`. The ranks then compile different programs, and the order of messages has to agree between them
  after Enzyme (to be checked at compile). Also needed: `MPITripolarGrid` to admit a Reactant child, the split-explicit
  free surface, local slices of the host-built grid, bathymetry, initial state and forcing.
- 1206992 levels_noslip COMPLETED: J 17.1289 Sv, max|g| 0.5715 (= 1205555), 1772.6 s. Snapshots (0.96 GB) at 4.5,
  49.7, 98.5, 193.1, 493.9 and 1003.6 m; surface and 1003.6 m equal 1205555's to 8e-12. Movie
  `adjoint_animation_…_spunup5_uv028_noslip_100m.mp4` (45 s), a frame checked.
- **Forward movie at 100 m (user; viscosity + no-slip).** The daily forward runs kept surface fields only.
  `forward_health.jl` gains `field_depths` (optional; default none): T, S, u and v on the nearest levels in every
  snapshot (`level_fields`), with `field_depths` and the levels' wet mask in the file; patched on Vista (the copies
  were identical before and after). `plot_forward_animation.jl` gains `depth`. Config
  `health_…_spunup5_uv028_noslip_levels.json` (0, 50, 100, 200, 500, 1000 m), Vista 1207474; plot config
  `plot_forward_animation_…_uv028_noslip_100m.json`. Neither edit has run yet beyond a syntax check.
- **MPI adjoint on the eORCA grid** (user). No half-degree eORCA mesh exists in NumericalEarth (ORCA2, eORCA1, eORCA025,
  eORCA12); eORCA1, split south/north over two ranks. `ORCAGrid` already divides over MPI ranks. On the Mac with 8
  levels (Reactant 0.2.312): the model builds on one process (95 s); on two ranks the grid and bathymetry build, and
  the full model stopped at an ambiguous `with_halo` (the free surface's widened halos), fixed but not yet rerun.
- **Test environment moved to Reactant 0.2.313 / JLL 0.0.452** (user: newest JLL; 0.2.312 requires 0.0.451; registered
  17:52). Only those two move. The shared environments stay on 0.2.312.
- The Mac rebooted at 18:09 and cleared `/private/tmp`, and with it every scratch directory named in earlier entries
  (`mpi311`, `mpi312`, `ifrt311`, `upgrade312`). The MPI adjoint test setup is rebuilt from LS6's copy and the session
  transcript in `/Users/ajseth/.julia/dev/orca_mpi` (`rebuild.sh`); no results lost but an unfinished run.
- 1207474 fwd_levels COMPLETED (21 min; 1.39 GB): 91 daily snapshots with T, S, u, v at 4.5, 49.7, 98.5, 193.1, 493.9
  and 1003.6 m. ψ equals 1206554's on every day (difference 0); the top saved level equals the surface field.
  Movie `forward_animation_…_spunup5_uv028_noslip_100m.mp4`, a frame checked; first run of `field_depths` and
  `depth`. At 98.5 m on day 90: T −4.2 to 31.1 °C (122 of 61495 wet cells above 30), S 27.0 to 40.6 g/kg; the
  sub-freezing water is the known effect of no sea ice. The Kaimon plots session is now `13d242a3`.
- **MPI adjoint on Reactant 0.2.313** (Mac, CPU ranks): ring test exact on 3 ranks; small hydrostatic model on 4 ranks
  equal to serial (J 1.5e-16, gradients ≤ 4e-15 of their maxima), as on 0.2.312.
- **eORCA1 × 8, two test faults found.** (1) Steps were NaN from the first on one process: 120 s barotropic substeps
  (η 1e18 m, starting in the Antarctic rows 6–41); now 720 s / 30 = 24 s, as in the runs at 7200 s / 300. (2) The
  two-rank step compile ran past 15 minutes on ~40 GB of swap for two ranks: `roll_barotropic_substeps!` matches only
  `ReactantState` grids, so on `Distributed{ReactantState}` the 21 substeps were unrolled in all three stages; widened
  in the test copy only. Initial states on two ranks equal one process's exactly. Gradient stage added to
  `orca_mpi.jl`; stress gradients in the halo rows at the cut are returned to the rank that owns them.
- **Temperature floor of −1.8 °C (user).** `ecco_adjoint_setup` gains `temperature_floor` (config key, default none):
  after every step, before the surface fluxes, T (halos included) is set to max(T, floor), as NumericalEarth's
  `FreezingLimitedOceanTemperature` does in the coupled model. The heat this adds is not removed elsewhere, and the
  derivative of J with respect to T is zero in a floored cell. Without it, viscosity + no-slip has 5869 (day 0) and
  6994 (day 90) of 65087 surface cells below −1.8 °C, down to −14.0 °C; at 98.5 m 781 and 947, at 193 m ~40, none
  at 494 m. Patched on Vista. Configs `*_floor*.json`; Vista 1208079 (two-year spin-up from year 5, floor on),
  1208080 (2-step Taylor check from the cold state), then 1208081 (90-day forward, six levels) and 1208083 (90-day
  frozen adjoint, six levels).
- **eORCA1 × 8 on one process and two ranks (Mac, Reactant 0.2.313, 2 steps of 720 s).** Two ranks build (629 s),
  compile the step (627–755 s, 34 messages each way) and the gradient (738–792 s, 102 each way in the reverse step)
  and run, but J is off: −2.595043 Sv on one process, −2.595060 on two (6.6e-6; 8.5e-6 inside the gradient). The
  southern rank agrees to round-off away from the cut; the northern one differs by ~1e-4 of max|u| wherever there is sea floor.
  The gradients (max difference 7e-4 of their maxima) do not test the reverse messages: the section (row 195) is 47
  rows from the cut, where the 2-step gradient is 1e-58.
- **Cause: Oceananigans (0.117.2 and `main`) drops immersed boundary conditions on the northern ranks** of a
  distributed tripolar grid: `with_north_bc` (`distributed_tripolar_grid.jl`) rebuilds `FieldBoundaryConditions`
  without `immersed`, so those ranks have no bottom drag. Plain Oceananigans on two CPU ranks gives the same wrong
  numbers (max|η| 0.540283 against 0.540265), so not Reactant; the velocities first differ in the implicit vertical
  solve of the first stage. Fixed by one line in the test copy; not reported upstream. Open: J of the two-rank
  forward and gradient runs also differ from each other (−2.595060, −2.595065), which one process does not show.
- **Reactant 0.2.313 (user: update the Reactant version).** Still the newest (JLL 0.0.452); only those two move. Done:
  the Mac MPI test (earlier today) and the queued two-A100 test's private LS6 environment (3660504). Not yet: the
  shared `adjoint` and `adjoint/ifrt`, because queued Vista jobs 1208081 and 1208083 load them; the edited manifests
  are in `/work/09603/ajseth/vista/shard_fix/reactant313`.
- **Heat-content objective under JRA55 bulk fluxes** (user: 0–700 m ocean heat content averaged over June and over
  December, two runs, North Atlantic first; JRA55 bulk fluxes and Simone's initial condition instead of ECCO4; gradients
  at 0, 100, 200, 500 and 1000 m, daily snapshots). Uncommitted; runs from the private copy
  `/work/09603/ajseth/vista/omip_ohc/NumericalEarth.jl` (rsync of the Mac's sources, the shared checkout's manifest).
  - `src/heat_content.jl`: `OceanHeatContent(cpu_grid, ocean; depth, boxes)` in ZJ; a cell the depth cuts (here 667–750 m)
    counts by its part above it. `ocean_regions` has `global_ocean` and `north_atlantic` (26.5–65°N, 80°W–0° less the
    Alboran Sea and Hudson Bay). Config keys `objective: "heat_content"`, `region` or `objective_boxes`,
    `heat_content_depth`. `test_heat_content.jl` passes (4 of 4).
  - `omip_adjoint_setup` (JRA55) gains the eORCA1 mesh, the multi-year JRA55-do (`multi_year`, `forcing_dir`), COARE
    fluxes as in Simone's run with 10 fixed iterations (`bulk_fluxes = :corrected`), shortwave penetration and salinity
    restoring to the WOA climatology averaged over `climatology_months`, without removing its mean. Forcing slices are
    now assembled on the host and copied once per variable; `load_jra55_forcing!` replaces them between segments.
  - Initial state: Simone's, WOA annual T and S (TEOS-10) at rest with a flat free surface; checked on the CPU (u = v =
    η = 0; 634.5 ZJ in the North Atlantic, 9882 ZJ globally). Being at rest it needs a spin-up (user):
    `forward_health.jl` gains `segments` and `cycles`, here 1993 in quarters, five times, a restart after each. The June
    window starts from year 5's 1 April, the December one from its 1 October.
  - Not in this model, unlike Simone's: sea ice (the water is held at freezing), rivers and calving, 70 levels, z-star,
    WENO; Laplacian viscosity and no-slip walls are ours.
  - Vista (ADCIRC): 1208313 10-day forward, 1208331 2-step Taylor check on the full 92-day forcing (for the memory),
    1208332 spin-up (after 1208313), 1208333 and 1208335 forward windows (after the spin-up), 1208334 and 1208336
    gradients (after the spin-up and 1208331).
  - CPU check of the built model (eORCA1 × 40, RYF JRA55): at the initial state the 10-iteration COARE fluxes differ from
    the converged ones by 0.012 W m⁻² rms (203 W m⁻² rms flux; largest 0.97 W m⁻²) and 6.5e-5 N m⁻². Two steps from
    rest are finite: T −2.09 to 29.9 °C, |u| ≤ 1.13 m s⁻¹, |η| ≤ 1.49 m; heat content 634.5 ZJ in the North Atlantic.
- **Temperature floor results.** 1208080 (2-step Taylor, from the cold state): verified, relative error 8.2e-5 (stress
  direction only; the heat-flux gradient is not tested). 1208079 (two-year spin-up) COMPLETED: no surface cell below
  −1.8 °C in the snapshots checked (about 6000 without the floor), ψ 21.55 Sv at the end against 21.58. 1208081 (90-day forward, six levels)
  COMPLETED: ψ mean of days 61–90 17.095 Sv against 17.120 without the floor; coldest water −1.8 °C at every saved
  level on every day (without: −17.6 at the surface, −6.5 at 50 m, −4.2 at 99 m, −3.2 at 193 m). On day 90 the floor
  holds 2193 surface cells, 23 at 50 m and 1 at 99 m. 1208083 (adjoint) queued.
  Movie `forward_animation_…_spunup5_uv028_noslip_floor_100m.mp4` (a frame checked). 1208083 started.

### 2026-12-10

- **Two CPU ranks now equal one process on eORCA1 × 8** (plain Oceananigans, 2 steps: velocities, tracers, η and CATKE
  diffusivities to 1e-13 of their maxima) with two fixes in the test copy's Oceananigans: the immersed conditions
  kept in `with_north_bc`, and the velocity halos filled before the implicit momentum solves, whose drag reads the
  other component's halos (1e-6 of max|u| beside the cut without it). Next, running: the gradient on one process and two ranks,
  now of the kinetic energy of the eight rows on each side of the cut (`cpu_nz8_cut`).
- **MPI gradient on two A100s: passes** (LS6 3660504, COMPLETED in 10.5 min, NCCL, Reactant 0.2.313 / JLL 0.0.452; small
  hydrostatic model, 5 steps): J equal to one GPU's and the serial CPU's to every bit, gradients to ≤ 4e-15 of their
  maxima, at the cut too; one-GPU adjoint against finite differences 1.7e-9. First GPU run of any of this on 0.2.313. The
  `Failed to initialize client: julia-cpu` error in the log is harmless (an optional CPU backend; 3659283 had it).
- **Adjoint with the temperature floor.** 1208083 COMPLETED: J 17.1040 Sv (17.1289 without the floor), max|g| 0.5715
  (unchanged), census clean, 1752.1 s. Window-summed gradients against 1206992's (no floor): cosine 0.999997 for both
  stresses, 0.99985 heat, 0.99984 freshwater; norms within 0.2 %. In the 2281 cells at the floor for more than half
  the window the heat gradient's norm is 0.24 of what it was, but those cells held 2.5e-5 of its energy. Results and
  snapshots (six levels) copied to the Mac; no plots made.
- **Shared environments on Reactant 0.2.313** (01:20, after 1208081 and 1208083 finished): `adjoint` and `adjoint/ifrt`,
  four manifest lines and the pin each (`Manifest.toml.reactant-0.2.312` kept), and the Mac's two pins. 2° reference checks
  Ref2r313 (LS6 3661978) and Ref8r313 (3661979, after it) queued, against 3659531 and 3659532. The other queued Vista jobs
  run from copies with their own manifests.
- **eORCA1 × 8, near-cut objective, first try:** one process done (J 0.0655211472633981). The two ranks' programs did not match
  (37 and 40 messages per step) and the check stopped the run: a rank that does not use what a message brings has the
  compiler delete the rotation standing for it, and its own send with it. Seen only with the added velocity fills, but
  a weakness of the method. Now everything received enters the clock's time under a condition that is never true
  (`keep_messages!`, test copy); two-rank rerun started 01:20.
- **The two-rank Reactant model's clock was on the host** (found when `keep_messages!` failed on it): Oceananigans'
  `Clock(grid)` gives a device clock on undivided and sharded Reactant grids only, so over MPI ranks the time was a constant of the
  compiled step and the forcing stayed at the compile's time. It explains why J of the two-rank forward and gradient
  runs differed. Third method found to miss `Distributed{ReactantState}`, after the rolled barotropic loop and the tripolar grid
  types. Device clock added in the test copy; two-rank rerun started.
- **eORCA1 × 8 on two ranks: the forward model equals one process to round-off** (Reactant 0.2.313, two steps: J
  0.0655211472633981 on both; T and S ≤ 1.5e-14, u and v ≤ 6.1e-15, η 1.1e-13) with the drag, halo and clock fixes; 45
  messages each way per step. The gradient run stopped again at the message check (119 and 125 in the reverse step): kept
  alive through the clock, the messages that only the kept sum uses are still dropped from the reverse step. Now through
  a corner halo value of T, squared; both ways pass a two-message test (`ring_unused.jl`). Rerun started.
- **The MPI gradient on eORCA1 × 8 equals one process's to round-off** (03:06; Mac, two CPU ranks, Reactant 0.2.313; two
  steps of 720 s, upwind3, frozen mixing and buoyancy gradients, kinetic energy of the eight rows on each side of the cut): J
  0.06552114726339808 on both; gradients in stress, heat and freshwater fluxes and in the initial T and S differ by ≤ 4.4e-15 of
  their maxima, the rows at the cut included; 135 messages each way in the reverse step, in the same order on both ranks.
  Needs, all in the test copy `/Users/ajseth/.julia/dev/orca_mpi`: messages traced as rotations until after Enzyme and kept
  alive on both ranks; rolled barotropic loop and device clock extended to MPI grids; Oceananigans' dropped immersed
  conditions and stale drag halos fixed; halo-widened grid cut from the global one. Not covered: no GPU yet on eORCA1;
  no shortwave penetration or salinity restoring (needs a differentiable global sum); two ranks only.
- **eORCA1 on two A100s queued** (LS6 gpu-a100, ADCIRC, from the private copy `/work/09603/ajseth/vista/shard_fix/orca_mpi`,
  Reactant 0.2.313; near-cut objective, two steps of 3600 s, 150 substeps): 3662772, 20 levels on one GPU and on two,
  compared; 3662773 after it, 40 levels on two (one 40 GB A100 cannot hold it: 45 GiB on a GH200). 150 substeps because the
  two ranks' 148 rows cap the halo, and so the substeps the rolled loop takes without exchanges, at 146; 300 would need 213.
- **Heat content, JRA55 on the GPU: two compile failures so far** (private Vista copy `omip_ohc`): 1208313, the chlorophyll
  absorption update reads the clock inside a kernel (now a no-op for the fixed chlorophyll field); 1208392, Reactant cannot raise
  a 5-element stack array in the COARE flux solver (`iterate_interface_fluxes` for similarity theory was not `@inline`; now is,
  unconfirmed). Model setup 20 min with 738 forcing slices on one thread, under 5 with 82 slices and 32 threads. Rerun of the
  10-day forward 1208665 and the two-step gradient check 1208331 queued; spin-up and June/December runs wait for them.
- **JRA55 eORCA1 × 40 runs on the GPU** (Vista 1208665, completed 12-10 05:06): 10 days from WOA at rest finite, |u| ≤ 1.35 m/s,
  T −2.16 to 30.62 °C, vertical CFL ≤ 0.67; North Atlantic 0–700 m heat content 634.53 → 630.60 ZJ; 120 steps in 1.0 min,
  step compiled in 5.8 min. The `@inline` cleared the raising error. Submitted: 2-step Taylor and memory check 1208778
  (gh-dev, replaces 1208331, canceled), five-year spin-up 1208779, then forward 1208780 (June), 1208782 (December) and
  gradients 1208781, 1208783 after the spin-up (gradients also after 1208778).
- **JRA55 gradient, 2-step check 1208778 FAILED**: compiled in 25.9 min, then `RESOURCE_EXHAUSTED` in the reverse step (one
  74.5 GiB allocation, nothing frozen, with 22 GB of forcing and forcing shadows resident). `split_stages` added for the coupled
  model (`time_step_stage!(::EarthSystemModel, ...)`, the ocean's stage now shared with `PrescribedFluxOcean`) and turned on in the
  JRA55 gradient configs (ECCO4 on this mesh: 41.7 → 14.2 GiB). The check also runs the unsplit forward window now, to compare J.
  Gradients 1208781, 1208783 canceled and resubmitted behind the new check. Setup with 738 slices takes 6.5 min on 32 threads.
  New `plot_heat_content.jl`: maps and movies at the saved depths.
- **JRA55 2-step gradient fits with `split_stages`** (1208820): J 634.4891 ZJ, equal to the unsplit forward window's; gradient in 74 s
  the first time and 17.5 s the second, repeat |Δg| 2e-22, 0 of 14 shadows with NaN or Inf; first Taylor point |Δf − h gᵀd|/Δf 4e-5
  at h = 0.1. The job then FAILED, out of memory (21.35 GiB) at the second Taylor point: repeated evaluations hold 11 GB of forcing
  shadow each. Production runs evaluate once. At the window's start the temperature adjoint over the cell's heat capacity
  is 1 in the region above 700 m and 0 outside, as it must be. Taylor check rerun with 8 forcing slices: 1208870. Gradients
  resubmitted: 1208871 (June), 1208872 (December), behind the spin-up 1208779.

**Reactant 0.2.313: 2° reference checks done (LS6, A100).** Both reproduce 0.2.312.
- 3661978 (2 steps): primal vs CPU twin 8.02e-13, repeat exact, Taylor verified; FD mismatch 2.193e-4, as in 3659531.
- 3661979 (8 steps): marked FAILED only by the known Taylor mismatch (4.255e-3, as in 3659532); J, max|g| and gᵀd equal 3659532 in every printed digit, and remainders differ only below 5e-5 relative.
- **JRA55 2-step gradient verified** (1208870, COMPLETED): Taylor remainder second order over six halvings, rel_err 2.6e-7 (nothing
  frozen, `split_stages`, 8 forcing slices). A 738-slice forcing load costs ~1.5 min (setup 6.5 min against 5.0 with 8 slices), so
  time limits cut: spin-up 4 h, forward windows 1.5 h, gradients 4 h.
- **JRA55 five-year spin-up done** (1208779, COMPLETED, 21,900 steps in 77.7 min): finite throughout, T −2.33 to 33.5 °C,
  |u| ≤ 1.6 m s⁻¹, one restart per quarter. North Atlantic 0–700 m heat content: seasonal range ~35 ZJ; at the same day of the
  year it changes by +1.8, +3.3, +4.3, +2.9 ZJ per year (day 360 → 1800), so not yet in equilibrium. The June and December
  runs (1208780, 1208782 forward; 1208871, 1208872 gradient) start from the year-5 restarts; June's forward moved to gh-dev.
- **June and December heat-content gradients done** (forwards 1208780, 1208782; gradients 1208871, 1208872; all COMPLETED). J, the
  North Atlantic 0–700 m heat content: June mean 638.1966 ZJ, December mean 645.7033 ZJ. Every shadow finite (0 of 14 with NaN or
  Inf) and bounded over the window; 30–31 min per gradient after a 26 min compile. The temperature adjoint at the window's
  start, as the fraction of added heat kept: near 1 at 100–500 m in the interior; at the surface (60–15°W, 30–60°N) 0.65 for June,
  0.36 for December; at 1000 m near 0 except along the western boundary (down to −2). Grid-scale speckle north of ~55°N, strongest
  in June's salinity adjoint. The 3-month gradients are **not** checked by finite differences (only the 2-step one is).
  Figures and movies: `adjoint/papers/figures/heat_content_jra55_orca_nz40_{june,december}_{adjoint.png,adjoint.mp4,forward.mp4}`.
- **Finite-difference check of both gradients submitted** (user, 12-11): Vista 1211511 (June), 1211512 (December), gh, 3.5 h. Central
  differences along wind-speed changes of 1, 1/2, 1/4, 1/8 m s⁻¹ held over the whole window in four regions (the whole North
  Atlantic box, 26.5–45°N, 50–65°N, trade winds 10–26.5°N). Configs `jra55_orca_nz40_heat_content_{june,december}_fd.json`.
- **June 90-day finite differences (1211511, COMPLETED): the frozen adjoint overstates the wind sensitivity.** Central/gᵀd along
  wind-speed changes over the whole window: North Atlantic box 0.37, 26.5–45°N 0.47, 50–65°N 0.35, trade winds ~0.85–1.04 (small,
  asymmetric response). The response is linear (ratios steady within ~2 % over h0 = 1 to 1/8 m s⁻¹) and f0 equals the saved J to
  1.5e-7, so the gap is the frozen adjoint's, not the differences'. December (1211512, COMPLETED): 0.87 (box), 0.84 (26.5–45°N), 0.94 (50–65°N), 1.002 (trade winds, steady
  to 0.3 % from h0 = 1/4 m s⁻¹ down).
  Candidate: frozen CATKE and buoyancy gradients miss the mixing response to the wind, which matters more under bulk fluxes
  (the wind now also sets the latent and sensible heat loss) than under prescribed ECCO4 fluxes (~2 %).
- **Frozen vs unfrozen test submitted** (user, 12-11; commit `7f29633a`, from the main Vista checkout, Julia 1.13, Reactant 0.2.313):
  June windows of 7 days (average over the last 3) and 14 days (last 7) from the year-5 state; gradients frozen 1213529 / 1213531,
  unfrozen 1213530 / 1213532; finite differences over the same four regions 1213535 (7 days), 1213536 (14 days), scoring both
  gradients (`fd_compare`, new in `test_omip_adjoint.jl`).

**Julia 1.13 with Reactant 0.2.313 (user: upgrade the model runs).** 0.2.313 is the newest registered Reactant, and the
1.12 environment already has it. `Manifest-v1.13.toml` re-resolved on the Mac with Julia 1.13.3 from Vista's 1.12
`Manifest.toml`: only standard libraries and their JLLs move. Installed on Vista (old one kept as
`Manifest-v1.13.toml.reactant-0.2.303`); `Manifest.toml` untouched, so 1.12 jobs, the queued JRA55 ones included, are
unaffected. Checks with the 1.13 container, the job script's default still 1.12: Vista 1209593 (2°, 2 steps), 1209594
(2°, 8 steps), 1209595 (eORCA1 × 40, 2 steps, against 1208080). Known risk: 0.2.309 stalled in its first compile on 1.13
(1147598).
- **All three reproduce Julia 1.12; `omip_adjoint.slurm` now defaults to the 1.13 container** (Vista and Mac copies; `SIF=`
  overrides). No compile stall. 1209593 (2°, 2 steps): Taylor verified, gᵀd 9.36723085 as on 1.12. 1209594 (2°, 8 steps):
  J 24.1308164, gᵀd 27.4971756, and the known 4.255e-3 mismatch, so marked FAILED. 1209595 (eORCA1 × 40, floor): Taylor verified,
  f0 21.5820679, gᵀd 5.95668457, rel_err 8.2e-5 as in 1208080; gradient compiled in 31.6 min (28.9 on 1.12).
- Not tested on 1.13: LS6, and a 90-day run. `adjoint/ifrt` has only a 1.12 manifest; `calibrate_mpi.slurm`, `omip_cpu.slurm`
  and `mpi_probe.slurm` still default to 1.12.

**Oceananigans 0.119 trial (test copy only), after comparing with Oceananigans PR #6541 (Reactant+MPI).** The PR runs the model
forward over MPI; it has no derivatives. It replaces our MPI type patches, untraced halo messages and device clock.
- `/Users/ajseth/.julia/dev/orca_mpi119`: 0.119.0 + the PR (head `6a53eb22d`) + the two drag fixes, both still needed. The repo, the
  shared checkout and the LS6 copies stay on 0.117.2.
- Environment: ClimaSeaIce 0.7.3 → 0.7.7 and ConservativeRegridding 0.2.21 → 0.2.24; nothing else moved. NumericalEarth needs only
  its compat bound. `ConservativeRegriddingOceananigansExt` fails to precompile (method overwriting); not yet looked at.
- OMIPAdjoint: `rolled_substeps.jl` follows 0.119's kernels and its `start_time` argument (without which our method would be skipped
  silently and the loop unrolled); our `κᶜᶜᶜ` for arrays goes, 0.119 has it. The halo swap now overrides `waitall_requests!`.
- Running on the Mac: the small model's gradient on 4 ranks; eORCA1 × 8 on one process, then two ranks.
- **eORCA1 × 8 on 0.119: two ranks equal one process to round-off**, forward and gradient: J 0.0655211488442361 on both; step-2
  T, S ≤ 1.4e-14, u, v ≤ 7.5e-15, η 5.8e-14; gradients ≤ 9.4e-19 (flux, max 3.7e-4) and ≤ 1.3e-17 (initial T, S, max 5.5e-3);
  135 messages each way in the reverse program on both ranks. Small model on 4 ranks: gradients ≤ 1.4e-12 of max 2.1e3, FD 1.7e-9.
- Against 0.117.2 (one process, after 2 steps): J 2.4e-8 relative; largest change over the field's maximum 3.2e-5 (v), 1.1e-5 (u),
  2.3e-6 (η), 2.3e-9 (T); gradients ≤ 8.3e-6. Cause not traced.
- Plain Oceananigans 0.119 (CPU, unrolled barotropic loop, no Reactant) equals the Reactant model after 2 steps: u, v ≤ 4.2e-13,
  η 2.1e-12, T 3.2e-13; and is the same on one and two ranks (≤ 1e-13 relative, every field and stage). So the change from 0.117.2
  is Oceananigans' own, not the port's.
- LS6 copy `/work/09603/ajseth/vista/shard_fix/orca_mpi119`; submitted 3664406 (gpu-a100-dev): eORCA1 × 20 on 0.119, one GPU and
  two, compared. The same test on 0.117.2 is 3662772 (gpu-a100), so the pair also gives the version difference on GPUs.
- **Both two-GPU runs crashed at the first 24 KB halo message of the model build** (`MPIError(17)`), on either version: on LS6 each
  rank runs in its own container, and MPICH's direct copy between processes fails there for messages of 8 KB and more (probe
  `mpi_size_probe.jl`: 8 KB to 8 MB fine with `MPIR_CVAR_CH4_CMA_ENABLE=0`). The job script now sets that. 3662773 cancelled, as
  it would have failed the same way. Resubmitted: 3664657 (0.119) and 3664658 (0.117.2), 20 levels on two GPUs, to compare with
  the one-GPU runs; 3664659, 40 levels on two (0.117.2).
- One A100, 0.117.2, 20 levels (3662772): J 3.11495014459204, repeated exactly; gradient 4.9 s once compiled (compile 15 min),
  peak 22.4 GiB.
- **0.119 differs more from 0.117.2 here than in the 8-level test** (3600 s steps): after two steps u by up to 2.2e-2 of its
  maximum (rms 8.5e-4), v 6e-3, η 3.6e-3, T 7.8e-6, largest in the lowest wet cell at isolated points beside topography; J by
  7e-6. **Cause: Oceananigans #6484** (the speed in the bottom drag no longer averages in velocities at wall nodes, a bug fix).
  Plain CPU Oceananigans, two steps: 0.119 with that change undone differs from 0.117.2 by at most 6e-4 (u, rms 1.8e-5), 8e-5 (v),
  1.5e-4 (η), so 3 % of u's difference has other causes, not traced. Bottom heights equal; CPU and GPU agree to ≤ 9e-11 on each
  version. Script: `/Users/ajseth/.julia/dev/orca_mpi119/drag_speed_check.jl`.
- One A100, 0.119, 20 levels (3664406): J 3.11497151505903, repeated exactly; gradient 4.4 s, peak 24.3 GiB.
- **Two A100s, 0.119, 20 levels (3664657): the forward steps work** (J 3.11497151505903 as on one GPU; step-2 u
  within 6.1e-11 of its maximum, v 1.3e-11, η, T, S ≤ 2.6e-13; step 2 took 1.7 s against 1.0),
  **the gradient ran out of memory** building its CUDA graphs: they live outside XLA's pool, which had 90 % of the GPU, and the
  two-rank program is split into many (72) by its MPI calls. Pool cut to 70 % in the configs; 3664658 (0.117.2) cancelled as it had
  the old one. Resubmitted as 3664862 (0.119) and 3664863 (0.117.2); 3664659 (40 levels) still queued and takes the new setting.
- **The eORCA1 × 20 gradient over MPI on two A100s equals the one-GPU gradient** (3664862, 0.119): J 3.11497151505903 on both;
  gradients in stress, heat and freshwater fluxes and in the initial T and S differ by ≤ 3.5e-12 of their maxima (rows at the cut
  ≤ 1.8e-12). 2.4 s against 4.4 s (second evaluation), 13.3 GiB a GPU against 24.3; compile 15 min on either. Two steps, frozen
  mixing, no shortwave penetration or salinity restoring; one node.
- Same on 0.117.2 (3664863): two A100s against one ≤ 2.0e-11 (initial T, S), ≤ 4.4e-12 (fluxes); 3.2 s against 4.9 s, 13.5 GiB
  against 22.4. Between the versions the two-step gradients differ by ≤ 9.5e-4 (fluxes) and ≤ 2.4e-4 (initial T, S) of their maxima.

### 2026-12-11

**eORCA1 × 40 gradient over MPI on two A100s runs** (LS6 3664659, Oceananigans 0.117.2, two steps): J 7.97918873452804 in both
evaluations; 4.7 s each, compile 38–43 min, peak 22.2 GiB a GPU. One 40 GB A100 cannot hold it, so there is no one-GPU result to
compare with; that needs a GH200 on Vista.

**Consolidation onto one checkout, Julia 1.13 and Reactant 0.2.313 (user: remove the copies other agents made).** Every
copy was diffed file by file against the Mac working tree: none held source or configs the Mac lacked (they were older
rsync snapshots of it); only their own manifests, `LocalPreferences.toml`, logs and results were unique.
- Mac: working tree committed (`fb11c91c` src, `ccb25043` OMIPSimulations forward scripts, `f3d3efc9` adjoint, `f393b197`
  the parallelization handoff notes from `ajs/omip-adjoint-parallel`), pushed. Local branches deleted: `-r309` (archived
  on the fork first; it was never pushed), `-checkerboard`, `-flux-smoothing`, `-parallel`, `omip-reactant-fixes`.
  `adjoint/.gitignore` now ignores `Manifest-v*.toml`, manifest backups and the manuscript's `.bbl`/`.blg`.
- Vista main checkout: its older uncommitted edits stashed (`stash@{0}`), 38 untracked configs identical to the pushed ones
  removed, fast-forwarded. Removed: stray `julia_1.12.4.sif` in the checkout root, manifest backups for 0.2.303/309/311
  (0.2.312 kept as the rollback), `$SCRATCH/omip_adjoint_update`.
- Vista copies `omip_forward/NumericalEarth.jl`, `omip_stage2`, `shard_fix/NumericalEarth.jl`, `shard_fix/noseries`:
  logs and results moved into the main checkout (identical files dropped; the two clashing shard_fix results kept as
  `ecco4_adjoint_nz20_{2,8}step_checkpointed_r312.shard_fix.jld2`), then deleted. `omip_forward/climatology` stays (the
  forward configs read it). `omip_ohc` likewise after 1211512 ended (99 files moved, 1 identical), deleted with
  `$WORK/omip_adjoint_update`; `omip_nz70` after 1213424–6 (43 files moved; its source, configs and manifest all equal to committed versions), deleted. Both sessions now submit from the
  main checkout.
- LS6 `/scratch`: removed `NumericalEarth-0290`, `omip_adjoint_update`, `shard_diag` and the November `*.b64` / `*.mlir.gz`
  debug dumps.
- Julia 1.13 everywhere (`7421494f`): `omip_cpu.slurm`, `calibrate_mpi.slurm`, `mpi_probe.slurm` default to the 1.13
  container; `adjoint/ifrt/Manifest-v1.13.toml` is the adjoint 1.13 manifest with path entries one level deeper (resolved
  with Julia 1.13.3: nothing added or removed; against IFRT's 1.12 manifest only stdlibs and their JLLs move);
  `mpi_probe/Manifest-v1.13.toml` resolved likewise (MPI 0.20.29). Both installed on Vista. Only the local plots
  environment stays on 1.12 (Makie precompile). **Julia 1.13 on LS6 A100s reproduces Vista** (configs
  `ecco4_nz20_{2,8}step_checkpointed_jl113_ls6.json`): 3670831, 2 steps, Taylor verified (rel_err 2.19e-4, gᵀd
  9.36723085 as 1209593; primal 8.01e-13 from the CPU twin; compile 23.9 min); 3670832, 8 steps, J 24.1308164 and gᵀd
  27.4971756 as 1209594, with the same known 4.255e-3 Taylor mismatch (the job's FAILED is that check).
- Left alone: the parallelization session's rigs (`~/dev/orca_mpi*`, Vista `shard_fix/{mpi_gpu*,orca_mpi*,reactant313}`),
  ReactOcean and its `ReactOcean-r309` worktree, LS6 `julia_depot`/`mitgcm_*` (MITgcm), the 1.12 containers.

### 2026-12-14

- **Target set (user): a 0.5° OMIP adjoint** (ocean with JRA55 bulk fluxes and sea ice, no prognostic atmosphere)
  over several GPUs. Estimate from eORCA1 × 70 with ice (unsplit reverse step 118.75 GiB, 2.43× fewer cells) and the
  measured split/unsplit ratios (2.4–2.9×): ~100–115 GiB per split reverse step at 0.5° × 70, plus ~22 GB of JRA55
  forcing and its shadows, so domain decomposition is required (~4 GH200 or ~8 A100). Gates: G0 Julia JIT fault A/B
  and a sharding retest; G1 the MPI gradient in the repo (Oceananigans 0.119 + PR #6541), eORCA1 × 40 two ranks = one
  GH200; G2 global sums, per-rank JRA55 and thermodynamic ice over MPI, eORCA1 × 70 two ranks = 1213426; G3 0.5° × 70
  forward health and a 2-step Taylor check on 4 nodes; G4 14/90-day windows and the frozen-CATKE bias under bulk fluxes;
  G5 free-drift ice over MPI, windows × ranks.
- **Sharding blocker fixed upstream**: Reactant.jl #3921 closed 12-09 by Enzyme-JAX #4094 (`01e0cd6e`), which the
  Enzyme-JAX commits of Reactant 0.2.313 (`0aaf4846`, Reactant_jll 0.0.452, the shared environments) and 0.2.314
  (`32032687`, 12-12) both contain. The sharding probe has not run since. The fixes it needs (`with_topology_of`,
  `default_stop_time` on the child architecture) are committed.
- **G0 submitted** (user: go ahead; `83ffbfb3`, main checkout, Reactant 0.2.313): sharding probe PJRT, one process on
  two A100s, LS6 3677961 (`ShardR313`, gpu-a100-dev); IFRT across two Vista nodes 1222281 (`Shard2pR313`, gh). JIT fault
  against the Julia version, `compile_pieces_jra55_orca_nz40` under the plain driver, each pair in series (gh, 1.5 h):
  Julia 1.12 1222282 → 1222284, Julia 1.13 1222283 → 1222285. TACC's sbatch banner goes to stdout, so
  `sbatch --parsable` captures it: give dependencies by hand. Seen in passing: 1214030 (`ohc14_fd`) is stuck in the gh
  queue on `DependencyNeverSatisfied`.
- **G0 results so far (14:50).** Sharding, PJRT, one process on two A100s (LS6 3677961): **the sharded 2° 8-step model now
  compiles and runs, forward and gradient**: primal J 24.1308164239, gradient J 24.1308164238 Sv, max|∂J/∂τx| 4.494038, the
  single-device values of every earlier probe (12-05). Cost: forward window compile 622.8 s, gradient compile 4921.9 s
  (reverse of the step alone 4115.7 s), first gradient call 153.1 s; the single-device half started at 14:42 and the 2 h limit
  ends the job before it, so no field-by-field comparison and no saved result (the probe saves only at the end). IFRT across
  two Vista nodes (1222281): build and snapshot pass on both processes, then process 1 segfaults in Julia's JIT
  (`MachineIRBuilder::setMF` under `InstructionSelect`, from Oceananigans `Fields.instantiate`) while compiling the primal:
  the same JIT fault, under Julia 1.13. JIT A/B (`compile_fault_jra55_orca_nz40`): Julia 1.12 2 of 2 clean (1222282,
  1222284: compile 30.2 min each, gradient 69–71 s, J 634.4887 ZJ, max|g| 5.153e-6 in both); Julia 1.13 1222283 hung after
  the model build (no step compile in 84 min against 5.6–5.7 min on 1.12; killed at the limit), 1222285 still running. The
  frames are GlobalISel's, which LLVM uses at -O0 on AArch64 only, and every fault since 12-10 is on Vista under 1.13.
- **Follow-ups (user: yes).** Vista job scripts default to the Julia 1.12 container, LS6 stays on 1.13 (`afc8da22`:
  `omip_adjoint.slurm`, `calibrate_mpi.slurm`, `mpi_probe.slurm`; the 1.12 manifests on Vista are on Reactant 0.2.313).
  PJRT probe resubmitted with 4 h (LS6 3678301, gpu-a100); `sharding_probe.jl` now times a second gradient evaluation
  (`7966ce01`). Report of the JIT fault drafted for Reactant.jl (it happens under Reactant's tracing and its
  `overload_autodiff`; no JuliaLang issue matches `setMF`/GlobalISel), not yet posted.
- **G1 inventory** (`~/.julia/dev/orca_mpi119`): its NumericalEarth `src/` and `ext/` equal the repo's; the MPI work is
  Oceananigans branch `omip-0.119` (0.119.0 + #6541 at `6a53eb22d` + the two drag/immersed fixes, local only, no fork
  remote) and, in `adjoint/`, `halo_messages.jl` + `ring_shift.jl` (traced messages as rotations, one message each way
  between two y-ranks only), `local_part`/`grid_on`/`global_cpu_grid` and the per-rank initial T, S
  (`ocean_only_model.jl`), the rolled substeps on `Distributed{ReactantState}` with a halo check, and the
  `keep_messages!` hook (`gradient.jl`). The root `Project.toml` bounds Oceananigans to 0.117.x, so 0.119 needs a compat change.
- JIT A/B complete: Julia 1.13 1222285 compiled cleanly (37 min; gradient 58.6 s, J 634.4887 ZJ, as 1.12). So 1.13: 1 hang,
  1 clean; with IFRT's segfault and 12-12, 7 of 12 finished 1.13 compile jobs on Vista faulted; 1.12: 2 of 2 clean.
  3677961 TIMEOUT as expected, in the single-device half.
- **G1 port (user: compat on the fork)**: root and experiment `Project.toml` admit Oceananigans `0.117.2, 0.119`; `adjoint`
  and `adjoint/ifrt` require 0.119 from `GodotMisogi/Oceananigans.jl#omip-0.119` (the test copy's branch, to be pushed).
  Into OMIPAdjoint: `local_part`, `grid_on` (eORCA1 grid, bathymetry and initial T, S per rank), the ECCO4 series per rank,
  `keep_messages!` at the end of the step, of each split stage and of the refresh, the rolled loop on `Distributed{ReactantState}`
  (0.119's kernels), 0.119's `κᶜᶜᶜ` instead of ours. Driver-only (never loaded by the package): `adjoint/mpi_messages.jl`
  (stand-in rotations swapped for MPI after Enzyme, traced requests, `with_halo` from the global grid),
  `adjoint/mpi_gradient.jl`, `adjoint/compare_mpi_gradient.jl`, configs `mpi_gradient_orca_nz{8_cpu,40_gpu}.json`. Vista runs
  need no new job script: two ranks through `calibrate_mpi.slurm -N 2`, one through `omip_adjoint.slurm`. Mac environment
  resolved from Vista's 1.12 manifest with Oceananigans from the local copy: only Oceananigans (0.117.2 → 0.119.0),
  ClimaSeaIce (0.7.3 → 0.7.7) and ConservativeRegridding (0.2.21 → 0.2.24) move; `ConservativeRegriddingOceananigansExt` fails
  to precompile (method overwritten from Oceananigans' own extension), not fatal: `Pkg.precompile()` exits 0, OMIPAdjoint loads.
- JIT fault posted (user's go-ahead): EnzymeAD/Reactant.jl#3958. Oceananigans `omip-0.119` pushed to
  `GodotMisogi/Oceananigans.jl`. 3678301 (sharded, two A100s): gradient compile 4925.3 s, first call 66.1 s, second 52.9 s,
  J and max|∂J/∂τx| as 3677961; single-device half still compiling.
- Mac check of the port, one process (`mpi_gradient_orca_nz8_cpu`): J 0.0655211488442361 and max|gradient| (freshwater
  1.62288e-4, heat 4.87432e-10, u 1.38293e-4, v 3.68355e-4) equal the copy's 12-10 run. It took 14–22× longer (build
  2294 s, step compile 2690 s, gradient compile 2246 s against 162, 120, 124 s): the Mac was swapping, the test at 32 GB
  next to 22 GB of idle REPLs on 48 GB. Not a compile regression: same manifest, same config.
- **Correction of the line above**: the Mac run was slow because I launched it without `-O0`, not (mainly) because of
  swapping. A SIGINFO stack of a rank 23 min into the model build shows Julia's own JIT (LLVM dead-store elimination,
  then instruction selection) on Reactant's `make_tracer` for the arguments of the CATKE kernel launched from
  `update_state!` in the model constructor; the copy's `orca_run.sh` passes `-O0` for exactly this, as do the job
  scripts. Two-rank run stopped and restarted at `-O0`.
- **3678301 COMPLETED (2 h 20 min): the sharded gradient is correct and 35× slower per call than one device.** 2° × 20,
  8 steps, two A100s on one node against one: compile primal 614.5 / 439.7 s, primal call 2.8 / 0.4 s, compile gradient
  4925.3 / 1503.8 s, gradient call 66.1 then 52.9 s / 4.2 then 1.5 s. Sharded against single: J 3.2e-13 (primal),
  1.5e-13 (gradient), `gradient_u`, `gradient_v` 2.0e-12, 2.9e-12, heat and freshwater flux 7.8e-10, 8.3e-10 (relative).
  Result `results/sharding_probe_ecco4_nz20_8step_r313.jld2`. Where the 50 s go is not known.
- 1214030 `ohc14_fd` (user's, stuck on its dependency) is CANCELLED as of 17:24; not by me.
- **G1 port verified on the Mac: one process against two ranks, eORCA1 × 8, 2 steps** (`mpi_gradient_orca_nz8_cpu`, `-O0`,
  `compare_mpi_gradient.jl`): J 0.0655211488442361 on both; gradients differ by 9.4e-19 (freshwater flux, max 1.6e-4),
  4.2e-25 (heat flux, max 4.9e-10), 5.4e-20 (u), 1.1e-19 (v), state gradients 1.3e-17 (S) and 1.3e-18 (T); states after
  two steps within 6e-14. Messages per compile [45, 135, 3, 9] in the gradient, equal on both ranks. Two ranks at `-O0`:
  build 668–674 s, step compile 540–658 s, gradient compile 652–838 s, gradient call 41 s; the copy on 12-10 took 117,
  89–110, 141–175 and 10.8 s. The remaining 4–6× is not explained (not memory: 90 % free).
- Manifests for the cluster, resolved on the Mac from Vista's (scheme of 12-04) with Oceananigans from the fork branch
  (tree `60124627`): in both `Manifest.toml` (1.12) and `Manifest-v1.13.toml` only Oceananigans 0.117.2 → 0.119.0,
  ClimaSeaIce 0.7.3 → 0.7.7 and ConservativeRegridding 0.2.21 → 0.2.24 move. On 1.13 `Pkg.update` alone took the
  registered 0.119.0; a `Pkg.resolve()` after it re-points to the fork, and Pkg 1.13 reorders `[sources]` in
  `Project.toml` (restored). Not yet copied to the cluster; the `ifrt` manifests are not redone.
- **Reproducer for the per-level copies, rerun on Reactant 0.2.314** (Enzyme 0.13.220, Julia 1.13.3, Mac CPU; a
  KernelAbstractions kernel with `c[i,j,k] = a[i,j,k]*c[i,j,k-1] + a[i,j,k]` over k, loss `sum(c)`, reverse by Enzyme).
  Default: forward/reverse ops 47/118, 95/230, 191/454, 383/902, 767/1798 at 16, 32, 64, 128, 256 levels, no `while`,
  gradient compile 0.7, 1.9, 2.0, 6.3, 21.8 s. `prefer_while_raising=true` and `unroll_budget=64` both: 16 ops + 1
  `while` forward, 57 ops + 2 `while` reverse and 0.45–0.54 s at every size from 16 levels (8 levels stay unrolled).
  Gradient against a hand-written reverse: ≤ 4.7e-16 relative in every mode and size.
  Those seconds were taken on a loaded Mac: the reproducer as trimmed for the issue, rerun alone, gives 0.4, 0.3, 0.35,
  1.0, 3.6 s by default and 0.08 s rolled (same at `-O0` and the default level); op counts unchanged.
- Upstream: 0.2.314 and Reactant main (`29c2e35b`) still hard-code `prefer_while_raising=false` in the raise pipeline
  and pass no `unroll_budget` (Enzyme-JAX PR 3004, default 65536); `CompileOptions` has neither. No issue in Reactant.jl
  or Enzyme-JAX asks for them.
- **Device memory of the two forms, one gradient evaluation, eORCA1 2-step** (`Reactant.XLA.allocatorstats()` at the end
  of `compile_pieces.jl`; peak in use / largest single allocation, GiB): default 70 levels 46.29 / 40.63 (1223751,
  compile 52.2 min, gradient 82.2 s); rolled 70 levels 83.68 / 78.02 (1223750, 13.6 min, 69.3 s); rolled 20 levels
  15.17 / 12.60 (1223752, 13.6 min, 58.8 s). So the rolled form costs 1.8× the memory at 70 levels, and its largest
  buffer grows 6.2× for 3.5× the levels. The default at 20 levels is not measured, so whether the default also grows
  faster than the level count is not known. J and max|g| equal in both forms to the digits printed.
- Posted the feature request as EnzymeAD/Reactant.jl issue 3960 (expose `prefer_while_raising` / `unroll_budget` in
  `CompileOptions`), with the reproducer, the real-model compile times and the 84 against 46 GiB memory cost.
- **Shared TACC environment moved to Oceananigans 0.119 (user: "Continue with 0.119")**, both queues empty: checkout at
  `fda7c4a7`, `adjoint/Manifest.toml` and `Manifest-v1.13.toml` replaced by the Mac-resolved ones (old ones kept as
  `*.oceananigans-0.117.2`; to go back, restore them and check out `cde39d62`). Every reference on 0.117.2 (2°, eORCA1,
  today's 70-level memory runs 1223750–2) now needs a rerun before comparing. The `ifrt` manifests are still 0.117.2
  against a `Project.toml` that requires 0.119: stale until redone.
- **G1 gate submitted** (Vista gh-dev, 2 h, `mpi_gradient_orca_nz40_gpu`, eORCA1 × 40, 2 steps): 1224290 `G1_1rank`
  (one GH200, `omip_adjoint.slurm`), 1224291 `G1_2ranks` (two nodes, `calibrate_mpi.slurm`); then
  `compare_mpi_gradient.jl mpi_gradient_orca_nz40_gpu`. Untested before submission: the 0.119 environment's first
  instantiate on Vista, `mpi_gradient.jl` on GPUs from the repo, NCCL across two nodes.
- **G1 gate passed: eORCA1 × 40, 2 steps, one GH200 against two ranks on two Vista nodes** (1224290, 37 min; 1224291,
  38 min; Julia 1.12, Oceananigans 0.119 from the fork; compared on the Mac with `compare_mpi_gradient.jl`).
  J 7.979213439641218 against …225 (8.9e-16). Gradients, max difference / max value: freshwater flux 1.1e-14 / 1.5e-2,
  heat flux 3.7e-20 / 5.3e-8, u 2.8e-14 / 0.11, v 2.4e-14 / 0.078, state T 1.0e-13 / 0.022, S 5.8e-13 / 0.12. States
  after two steps within 1.3e-11 (T, u; ≤ 6e-14 in the rows at the cut). Messages per compile [45, 135, 3, 9] on both
  ranks. One GPU / two ranks: model build 204 / 263–265 s, refresh and step compile 377 / 304–333 s, gradient compile
  1378 / 1324–1432 s, step 1.4 / 1.3 s, gradient call (second) 3.2 / 3.0 s, device memory peak 40.7 / 21.4–22.6 GiB a
  GPU. The 0.119 environment's first instantiate on Vista took 2.5 min. So per GPU the memory halves and the time per
  call holds; at 2 steps of this size there is no speedup to see. Frozen mixing, 150 substeps asked (108 taken),
  `energy_at_cut` objective; not the overturning objective, not more than two ranks, not a long window.

### 2026-12-15
- Manuscript: the cost section now explains the growth of the compile time with levels (unrolled column loops, 21 and
  52 min at 20 and 70 levels, 13 min with the loops kept, 83.7 against 46.3 GiB), and the compiler-issues list has
  an item for it citing Reactant issue 3960. PDF rebuilt, no undefined references.
- Branch `ajs/omip-adjoint-mpi-ranks` cut at `ff60507a9` (12-14 evening) for the work on the gradient over ranks; the
  Mac checkout is on it, the TACC checkout still on `ajs/omip-adjoint-oc117` at `fda7c4a7`. Order of work set by the
  user: JRA55 bulk fluxes and thermodynamic ice over two ranks first, more than two ranks after.
- **JRA55 bulk fluxes and thermodynamic ice over two ranks, eORCA1 × 8 on the Mac** (`mpi_gradient.jl` with
  `"forcing": "jra55"`, `mpi_gradient_orca_nz8_jra55_ice_cpu.json`: 2 steps of 720 s, 2 atmosphere slices, ice from
  ECCO4 1993-01, `energy_at_cut` objective, one process against two ranks, `compare_mpi_gradient.jl`). What it took:
  the ice initial state, the chlorophyll and absorption fields and the salinity-restoring series cut to each rank's
  rows (`local_part`); the atmosphere and radiation on `child_architecture(arch)`, so every rank holds the whole JRA55
  grid and the gradient with respect to it is the sum over ranks; `keep_messages!` at the end of every compiled entry
  (`window_step!`, new, which the gradient compiles and reverses instead of `time_step!`; the coupled stage; the
  refresh). ClimaSeaIce and the coupler build and step on the divided grid unchanged.
  Result: J 0.07001754007070624 on both; gradients, max difference / max value: air temperature 1.3e-21 / 7.6e-7,
  u wind 1.7e-21 / 4.6e-6, v wind 1.3e-21 / 4.8e-6, initial T 9.8e-19 / 1.1e-3, S 1.1e-17 / 5.9e-3, ice concentration
  2.5e-21 / 6.8e-6 (ice thickness: 1e-163, no signal, the ice is far from the cut energy). States after two steps
  within 7.8e-14 (η), ice thickness and concentration identical. Messages per compile [47, 141, 7, 21] on both ranks.
  Not tested: the `sea_ice_volume` objective summed over ranks (`local_objective(::SeaIceVolume)` is written, not
  run), JRA55 without ice, `split_stages`, GPUs.
- **Finding: the coupler read unfilled T and S halos at the start of a window.** Its flux kernels run one cell into the
  halos (`interface_kernel_parameters`, 0:N+1) and `refresh_diagnostics!` called it before anything had filled them.
  Seen first as a two-rank error: initial-state gradients off by 8.7e-8 (T) and 3.2e-9 (S), 1e-4 relative, at the
  surface on the last row south of the cut, everything else at round-off. `refresh_diagnostics!` now fills the T and S
  halos first (inside the window, so the halo gradients return to the cells they copy). That also changes the
  one-process run, at the periodic seam and the fold: J by 5.5e-9 relative, after two steps u by 4.5e-7 of 4.3e-2 at
  columns 1 and 360, T by 3.4e-8, initial-state gradients by 6.3e-9 (T) and 4.4e-9 (S), wind gradients by ≤ 3.2e-11
  of 4.6e-6. So every earlier coupled (JRA55) result carries this at the seam and fold at the size above; prescribed
  fluxes do not read the halos there.
- **Stack overflow at `-O0` on the Mac**: the first call of the compiled reverse of the objective on two ranks threw
  `StackOverflowError` with one Julia frame (`Thunk.jl:72`); with `ulimit -s 65520` (64 MB, the Mac's hard limit) it
  runs. One process, and the forward step on two ranks, fit in 8 MB. Vista's login node reports an unlimited stack.
- Mac timings for this config, one process / two ranks (run together): model build 644 / 770–778 s, refresh and step
  compile 338 / 563–706 s, gradient compile 949 / 678–857 s, gradient call (second) 56 / 45–46 s. Alone, one process
  built in 145 s and two ranks in 1123–1143 s: the two-rank build is ~8× slower alone, not explained.
- Regression of the prescribed-flux case after these changes (`mpi_gradient_orca_nz8_cpu`, Mac, one process and two
  ranks): J 0.0655211488442361 and max|gradient| as on 12-14 to the digits printed; two ranks against one within
  9.4e-19 (freshwater), 4.2e-25 (heat), 5.4e-20 (u), 1.1e-19 (v), state gradients 1.3e-17. Messages per compile now
  [45, 135, 5, 15] (the refresh's halo fill adds two).
- **Northern ice volume as the objective, summed over ranks** (`mpi_gradient_orca_nz8_jra55_ice_volume_cpu`, Mac, the
  config above with `"objective": "sea_ice_volume"`): J 15.73716283839403 (10³ km³) on one process and on two ranks.
  Gradients, max difference / max value: air temperature 9.5e-22 / 5.7e-7, u wind 1.5e-21 / 5.2e-7, v wind
  9.2e-22 / 3.2e-7, initial ice thickness 1.3e-18 / 4.5e-3, ice concentration 1.7e-18 / 1.2e-2, T 4.3e-19 / 3.4e-3,
  S 4.2e-20 / 1.9e-4. All of this objective lies on the northern rank, so it tests the ice adjoint on a rank and the
  sum, not a gradient crossing the cut (the energy objective above does that).
- GPU gate written, not run: `mpi_gradient_orca_nz40_jra55_ice_gpu.json` (energy at the cut) and
  `mpi_gradient_orca_nz40_jra55_ice_volume_gpu.json` (ice volume), eORCA1 × 40, 2 steps of 3600 s, 150 substeps,
  16 atmosphere slices, `split_stages`; each on one GH200 and on two nodes.
- **GPU gate for JRA55 and ice over two ranks submitted** (Vista gh-dev, 2 h, Julia 1.12; user: "Yes"). The shared
  TACC checkout is now on `ajs/omip-adjoint-mpi-ranks` at `81bf9a10` (queue was empty). 1227557 `ICE_cut_2ranks`,
  1227558 `ICE_cut_1rank` (`mpi_gradient_orca_nz40_jra55_ice_gpu`), 1227559 `ICE_vol_2ranks`
  (`mpi_gradient_orca_nz40_jra55_ice_volume_gpu`); `ICE_vol_1rank` was refused by the three-job submit limit and goes
  in when a slot frees. Untested before submission: this model on GPUs over ranks, `split_stages` over ranks, the
  stack limit on the compute nodes.
- **Vista, Julia 1.12: the coupled model on two ranks runs out of memory mappings while compiling** (1227557,
  cancelled after 1 h 17 min). Forward steps fine (J 8.08585777192789 on both ranks, step 5.4 s, model build 444–451 s,
  refresh and step compile 329–379 s). During the gradient's compiles both ranks printed `JIT session error: Cannot
  allocate memory` (one after the reverse of stage 2, the other after the reverse of the refresh) and then spun at
  190 % CPU with the GPU idle for 30 min. On the nodes each Julia process held exactly 65530 mappings, the kernel's
  `vm.max_map_count`: 30 300 `r-xp` and 30 200 `r--p`, so about two per function Julia's JIT compiled, with 84 GB of
  117 free and no stack or address-space limit. Not a GPU or MPI failure. The two-rank ECCO gate (1224291) stayed
  under the limit; the coupled model compiles more Julia methods. Raising the limit needs root. 1227559 (two ranks,
  ice volume) cancelled before it started; 1227558 (one rank) left in the queue to see whether one process fits.
- **Gate moved to LS6** (user: "Use LS6 too?"; x86, Julia 1.13, `gpu-a100-dev`, two nodes idle): 20 levels so that one
  rank fits a 40 GB A100, `mpi_gradient_orca_nz20_jra55_ice_a100.json` and `…_ice_volume_a100.json`. LS6's
  `vm.max_map_count` is also 65530; whether Julia 1.13 on x86 maps as many regions is not known.
- **Vista, one GH200, the same coupled config completes on Julia 1.12** (1227558, 40 min): eORCA1 × 40 under JRA55
  with ice, `split_stages`, J 8.08585777192787 (the two-rank forward gave …789), max|gradient| air temperature
  3.4e-4, u wind 2.5e-3, v wind 1.8e-3; model build 344 s, refresh and step compile 322 s, gradient compile 1522 s,
  step 1.6 s, gradient call (second) 4.3 s, device peak 19.1 GiB. So one process stays under the mapping limit and
  two ranks do not; and 40 levels of this model with split stages would fit a 40 GB A100.
- LS6, first try (3683188 two nodes, 3683202 one; `calibrate_mpi.slurm` and `omip_adjoint.slurm`): both failed in
  `MPI_Init` (`OFI call getinfo failed`), the host's `FI_PROVIDER=mlx` again (12-09), which those two scripts do not
  override. The Julia 1.13 environment on 0.119 instantiated there. `sbatch` on the LS6 login node hung for up to two
  hours on these submissions and returned at once an hour later; not explained. New `adjoint/mpi_gradient_ls6.slurm`
  (from the private copy's `orca_gpu.slurm`, the script of 3664862): one A100 node, two ranks on GPUs 0 and 1, one
  process on GPU 2 at the same time, then the comparison. Submitted 3683274 `ICE_cut` and 3683275 `ICE_vol`.
- LS6 3683274 `ICE_cut`, 3683275 `ICE_vol` (eORCA1 × 20, one A100 node, 43 min each): one process passed, two ranks
  failed at the first gradient call, `RESOURCE_EXHAUSTED ... Failed to instantiate CUDA graph: CUDA_ERROR_OUT_OF_MEMORY`
  with 37 to 42 graphs alive. CUDA graphs live outside XLA's pool, and `gpu_memory_fraction` 0.9 left the driver 4.5 GB.
  One process: J 3.22275959386319 (energy at the cut) and 16.9121756265201 (ice volume); build 340 s, step compile
  310 to 315 s, gradient compile 1056 to 1066 s, step 1.3 s, gradient call 62 s then 5.5 s, pool peak 13.6 GiB. Two
  ranks before failing: the same J to 14 digits, build 450 to 460 s, step compile 366 to 402 s, gradient compile
  1221 to 1279 s, step 1.7 s, messages [7, 47] (step) and [47, 15, 15, 17, 45, 45, 51, 7, 21] (gradient with split
  stages) on both ranks.
- Memory mappings on LS6 (x86, Julia 1.13): at most 6654 per Julia process in the same two-rank coupled compile that
  reaches 65530 on Vista (aarch64, Julia 1.12). The limit is a Vista problem only.
- Both A100 configs now set `gpu_memory_fraction` 0.5 (one process peaked at 13.6 GiB, so a 19.7 GiB pool holds it).
  Resubmitted as 3683549 `ICE_cut` and 3683550 `ICE_vol`.
- **GPU gate passed on LS6: JRA55 bulk fluxes and thermodynamic ice over two ranks equal one process** (3683549
  `ICE_cut`, 3683550 `ICE_vol`, 43 min each; eORCA1 × 20, 2 steps of 3600 s with `split_stages`, three A100s of one
  node, Julia 1.13). Two ranks against one process, max difference / max value:
  energy at the cut, J 3.222759593863187 against …186; gradients: air temperature 8.8e-18 / 1.05e-4, u wind
  4.4e-17 / 6.96e-4, v wind 9.2e-17 / 4.16e-4, initial T 3.4e-13 / 2.22e-2, S 1.5e-12 / 1.09e-1, ℵ 1.8e-16 / 1.07e-3
  (h has no signal, 3.6e-58);
  ice volume, J 16.9121756265201 against …011; gradients: air temperature 6.7e-20 / 2.69e-6, u wind 5.0e-20 / 2.74e-6,
  v wind 2.0e-20 / 1.83e-6, initial T 1.2e-15 / 1.36e-3, S 6.6e-17 / 7.35e-5, h 1.7e-18 / 4.46e-3, ℵ 3.0e-17 / 1.22e-2.
  Fields after two steps within 4.2e-12 (u) and 3.1e-12 (T), the ice fields within 1.9e-14: the forward runs differ
  at round-off on GPUs, and the T and S gradients of the energy differ by about 1e-11 relative, at the cut. Messages
  the same on both ranks as in the failed try.
- Cost of the gate on A100s, two ranks / one process: build 440 to 459 / 335 to 338 s, step compile 351 to 404 /
  305 to 309 s, gradient compile 1187 to 1244 / 1055 to 1111 s, step 1.4 to 1.7 / 1.8 s, first gradient call
  182 / 62 to 68 s, second 3.5 to 5.4 / 5.6 to 5.8 s, pool peak 8.2 GiB per rank / 13.7 GiB. `nvidia-smi` at
  five-minute samples showed at most 21.9 GB per device (pool 19.7 GiB), and at most 6634 mappings per process.
- Open: two ranks of this model on Vista (the mapping limit on aarch64 with Julia 1.12). `calibrate_mpi.slurm` and
  `omip_adjoint.slurm` still lack the LS6 `FI_PROVIDER` override. `/work/09603/ajseth/ls6` is over 90 % of quota.
- Manuscript cleaned for submission style: no mention of superseded software versions or results (the two failed
  designs, the first-call host cost, the 0.113.5 comparisons, fixed compiler issues); research notes in `\pending`
  turned into plain statements of what is not yet tested; the cost table has one gradient column. Remaining
  `\pending`: authors, checkpoint count of the one-year run, repository and data statements, acknowledgments.
- **Next target (user, 12-15 evening): eORCA1 with ice dynamics, 40 levels if it fits one GPU; then (user) the latest
  Reactant and 70 levels on one GPU.** Differences from Simone's `omip_simulation(:orca)` as the adjoint model stands:
  ice dynamics (his EVP with 150 substeps, Coriolis, surface tilt and landfast basal stress; ours none on eORCA1,
  free drift at 2° only), ice advection (incremental remapping; first-order upwind), z-star (static z), WENO with
  implicit vertical advection (upwind3, explicit), `:default` bulk fluxes iterated to convergence (`:ncar`, fixed
  count), multi-year JRA55 read as the run goes (repeat-year window in memory), JRA55 runoff and river mixing
  (none), salinity restoring and shortwave penetration (not passed on by `ocean_sea_ice_setup`), WOA initial state
  (ECCO4 month), biharmonic friction (grid-scaled Laplacian with no-slip walls). Same: slab thermodynamics, one
  category, no snow, CATKE, GM/Redi 800, Δt 5400 s with 300 substeps.
- EVP under reverse mode, read from ClimaSeaIce 0.7.7, not tried: the 150 substeps are a Julia loop (unrolled when
  traced, so they need rolling as the barotropic substeps do); `sqrt` of the strain invariants is singular at rest,
  where a window starts; divisions by the ice mass in discarded branches; `isnan` repair of γ².
- Free drift on the eORCA1 mesh, CPU twin (Mac, Kaimon session, `sea_ice_free_drift_orca_cpu_twin.json`, 8 levels,
  2 steps of 5400 s): ice volume 15.7337 → 15.7481, nothing non-finite; ice speed where ℵ > 0.15 (10553 cells) 0.030,
  0.13, 0.30, 0.79 m s⁻¹ at the 10th, 50th, 90th percentiles and maximum, as at 2° (finding 43).
- **Reactant 0.2.315** (registered 12-15 21:15 UTC; Reactant_jll 0.0.454). It does not hold `RaiseOptions`
  (`prefer_while_raising`, `unroll_budget`; PR 3961, which closed issue 3960): that merged half an hour after the
  release and is on main only. Manifests moved by the 12-04 scheme from the cluster's copies: only Reactant and
  Reactant_jll change, in both `Manifest.toml` (1.12) and `Manifest-v1.13.toml`. One change needed in our code:
  0.2.315 makes the unroll threshold a `CompileOptions` field read when the options are built (PR 3962), so setting
  `Reactant.Compiler.WHILE_UNROLL_THRESHOLD` around a compile no longer reaches options built before it and loops of
  up to four iterations would have been unrolled. `adjoint_compile_options` now takes `unroll_threshold` (0 by
  default) and `with_while_unroll_threshold` and the `while_unroll_threshold` keywords are gone; the config key keeps
  its name. `pass_bisect.jl` sets the global before it builds its options and is unchanged. `adjoint/ifrt` still
  pins 0.2.313 and will not resolve against this project.
- Local check on 0.2.315 (Mac, Kaimon session): with `adjoint_compile_options()` a three-iteration `@trace for` stays
  one `stablehlo.while`; with `unroll_threshold = 4` it is unrolled. The Mac's `Manifest-v1.13.toml` is on 0.2.315
  too. Pushed as `7573cfdc3`.
- Shared TACC checkout at `7573cfdc`, both manifests on 0.2.315 (the 0.2.313 ones kept as `*.reactant-0.2.313`;
  both queues were empty). Submitted on Vista gh-dev (Julia 1.12): 1231511 `R315_2step` (2° reference, CPU twin,
  primal, Taylor), 1231512 `FD_nz70` (`sea_ice_free_drift_orca_nz70_2step_checkpointed`: eORCA1 × 70, free drift,
  nothing frozen, `split_stages`, Taylor from h = 1/32), 1231513 `FD_nz40` (the same at 40 levels); on LS6
  gpu-a100-dev (Julia 1.13): 3683937 `R315_8step_ls6` (2° 8-step reference). The 2-step reference was also submitted
  on LS6 by mistake (3683936, same result file as the Vista job) and cancelled before it started.
- 1231511 `R315_2step` COMPLETED in 40 min (GH200, Julia 1.12, Reactant 0.2.315): primal vs CPU twin 5.21e-12,
  gradient vs primal objective 1.34e-14, repeat exact, shadow census clean, Taylor verified (FD mismatch 2.082e-4;
  the 0.2.313 runs on LS6 gave 2.193e-4, another platform, so not a digit comparison). Compile: step 228 s, its
  reverse 824 s, gradient 19.9 min in all; gradient call 27.2 s then 1.99 s.
- 3683937 `R315_8step_ls6` (A100, Julia 1.13, Reactant 0.2.315), 36 min, FAILED only on the known 8-step Taylor
  "MISMATCH": J 24.1396692, gᵀd 27.4972435, FD slope 27.3794102, 4.285e-3; max|g| 4.494, repeat exact, shadow census
  clean. Compile 26.2 min (step 406 s, its reverse 1015 s), gradient call 24.2 s then 3.30 s, 31.4 GB on the device.
  The earlier references (J 24.1308164, gᵀd 27.4971756, 4.255e-3) were all on Oceananigans 0.117.2; this is the
  first 8-step reference on 0.119, so the shift in J (3.7e-4 relative) cannot be assigned to Reactant or to
  Oceananigans from this run. These are the 0.119 reference numbers from here on.
- **1231512 `FD_nz70` COMPLETED in 63 min: eORCA1 × 70 with free-drift ice, nothing frozen, differentiates on one
  GH200** (Julia 1.12, Reactant 0.2.315, 2 steps of 5400 s, split stages, ice volume). J 16.9137625 (initial
  16.8887), repeat exact (max|Δg| 1.3e-20), shadow census 0 of 18 fields non-finite, Taylor verified from h = 1/32
  down to 6.1e-5: FD slope 3.73936782e-5, gᵀd 3.73934826e-5, 5.2e-6, remainder rate 4 (second order) over eight
  halvings. Build 355 s; compile 49.7 min (step 538 s; stages 151, 139, 164 s; their reverses 615, 590, 647 s);
  gradient call 109.7 s then 16.4 s. The pool was 0.9 of the device (88 GiB reserved at start), so the device
  samples do not give the peak in use; this driver does not print it.
- 1231513 `FD_nz40` (eORCA1 × 40, free drift, 2 steps; GH200, pool 0.7), 44 min, FAILED on the Taylor verdict only:
  J 16.9143440, repeat exact (max|Δg| 2.1e-21), shadow census clean, max|g| 1.044e-4 (70 levels: 4.077e-6), gᵀd
  1.51321700e-4, FD slope 1.49422733e-4, 1.26 %. The remainder's rate climbs 2.1 → 3.87 over the ten halvings from
  h = 1/32 (Δf at h = 1/32 is 5.1e-7 against h gᵀd 4.7e-6), so these steps are not yet in the linear range and the
  check is undecided, not failed; the config now starts at h = 1/4096. Compile 31.7 min (step 458 s; stages 99, 93,
  113 s; reverses 330, 308, 359 s), gradient call 93.6 s then 10.7 s.
- User (12-15): the 50 min compile at 70 levels is too long, 40 levels is fine, move on. Not pursued: rolled kernel
  loops (13 min, 84 against 46 GiB; PR 3961 only forwards `prefer_while_raising`, `unroll_budget` and
  `enable_lockstep_for` into the pass string, which `compile_pieces.jl` already edits).
- Submitted 1232681 `FD_nz40_7d` (`sea_ice_free_drift_orca_nz40_7day_unfrozen`, `272216eb`): 112 steps, nothing
  frozen, 10 checkpoints, Taylor from h = 1.
- **EVP ice dynamics, first stage (12-15, after "move on").** `adjoint/src/sea_ice_evp.jl`: a `SeaIceMomentumEquation`
  with ClimaSeaIce's `ElastoViscoPlasticRheology` and our `NonsingularSplitExplicitSolver`, which repeats
  ClimaSeaIce's split-explicit substep (viscosities, stresses, alternating u and v with halo fills) with the singular
  spots rewritten: Δ = √max(δ² + s²/e², Δ_min²) with the shear never rooted; the relaxation parameter, tendency and
  implicit coefficients divided by a positive stand-in for the mass and masked by `ifelse`; the landfast drag on
  `nonsingular_norm(u, v)`; marginal ice on our `drift_velocity`; the ocean drag as `NonsingularSemiImplicitStress`
  (now with its explicit part). `evp_dynamics` builds it as OMIPSimulations' `sea_ice_dynamics`: ocean Coriolis,
  surface tilt, drag 5.5e-3, `LandfastBasalStress`, 150 substeps. On `ReactantState` grids the substeps are one
  `@trace` loop of 75 pairs (v, u then u, v). Ice advection stays first-order upwind. The config key is now
  `sea_ice_dynamics` (`"free_drift"`, `"evp"`), replacing `sea_ice_free_drift` in 36 configs and the setup functions.
- CPU check (Mac, Kaimon; scratch script, 2° × 8, after one coupled step of 7200 s, 653 cells above the dynamic mass
  threshold, ice speeds to 0.59 m s⁻¹): one momentum step of ours against ClimaSeaIce's `SplitExplicitSolver` built
  by `sea_ice_dynamics(grid, ocean)`, from the same ice state, stresses, auxiliaries and ocean: max difference over
  max value u 1.9e-16, v 1.2e-16, σ₁₁ 1.0e-16, σ₂₂ 2.3e-16, σ₁₂ 3.9e-16, α 1.2e-15, ζ 4.0e-15. (A first comparison
  without copying the auxiliaries differed by 0.65 % in u: the stresses and α carry over between steps.)
- EVP on the Mac through the driver (2° × 8, scratch config): CPU twin built in 97 s, 2 steps in 124 s, ice volume
  17.0848 → 17.1010. The compiled primal cannot run there (this Julia's LLVM has no NVPTX), so the Reactant checks go
  to the clusters. At rest `plastic_Δ` returns Δm with a zero Enzyme gradient, and `relaxation_parameter` returns
  α⁺ where there is no ice.
- Pushed `71c274cc9`; shared TACC checkout pulled to it. Submitted: LS6 3684228 `EVP_2deg`
  (`sea_ice_evp_nz20_2step_checkpointed`: CPU twin, primal against it, 2-step gradient, Taylor from h = 1 over ten
  halvings; first on Vista as 1232764, cancelled to use the other queue) and Vista 1232765 `FD_nz40_h` (the 40-level
  free-drift 2-step with Taylor from h = 1/4096). 1232681 `FD_nz40_7d` is still pending.
- User (12-15): "Don't run so many finite-difference checks. Do it economically." Cancelled 1232765 `FD_nz40_h`
  before it started (a job only to repeat the 40-level Taylor check); its config keeps h = 1/4096 with three step
  sizes for the next job that compiles that model anyway. The two running jobs keep the checks they started with
  (3684228 ten halvings at 2° × 20, 2 steps; 1232681 eight forward runs of 112 steps). From here on: three step
  sizes, one check per new capability at the smallest mesh. The 40-level 2-step mismatch looks like one cell at a
  switch, not checked further: the direction is g/‖g‖₂, so ‖g‖₂ = gᵀd = 1.51e-4 against max|g| 1.04e-4, and one wind
  cell carries about half of ‖g‖².
- **3684228 `EVP_2deg` (LS6 A100, 25 min): the EVP model traces and runs under Reactant.** CPU twin 2 steps in 365 s,
  J 18.1949 → 18.2236; Reactant model built in 287 s, primal window compiled in 440 s, primal J 18.2236 (as the twin
  to the four digits printed; the job stopped before the comparison line), 9.4 s then 0.1 s. FAILED on the repeat:
  |ΔJ| 7.7e-6 between two evaluations from the restored window state. Cause: the rheology's stresses and relaxation
  parameter carry over between steps and were not in the saved state. `sea_ice_state_fields` now includes
  `sea_ice.dynamics` (ClimaSeaIce's `prognostic_state` of the momentum equation: all its auxiliary fields).
- A CPU restore test cannot check this: on the CPU `snapshot_state` aliases the live arrays (ocean T is not restored
  either), so the repeat in the next cluster job is the check. Forward sanity on the CPU (2° × 8, 12 steps of
  7200 s): finite, max h 4.69 m steady, ice speeds below 0.85 m s⁻¹; the largest per-step changes of h (1.5 m) are
  in cells with ℵ ~ 1e-11, where h carries no volume.
- Resubmitted with `stages` "cpu,gradient" and Taylor at h = 1/16, 1/32, 1/64 only.
- **1232681 `FD_nz40_7d` (eORCA1 × 40, free drift, 112 steps, nothing frozen; GH200, 73 min): the gradient is finite
  but finite differences along it do not follow it.** J 17.9720923 (initial 16.8887), shadow census clean, max|g|
  6.986e-4, gᵀd = ‖g‖₂ = 2.5528e-3. Δf / (h gᵀd) is 0.03 at h = 1, 0.03–0.07 down to 1/16, 0.13 at 1/32, negative
  at 1/64 and 0.10 at 1/128; Δf sits near 1e-5 from h = 1/8 to 1/32 whatever h is. Verdict MISMATCH (the fitted FD
  slope has the wrong sign), exit FAILED. Compile 29.7 min, gradient 279 s (2.5 s per step with 10 checkpoints),
  eight forward runs about 3.7 min each.
- Where the gradient is (result file copied to the Mac's scratchpad, read in Kaimon): of 13.1 M wind entries
  (640 × 320 × 64 slices, u and v) the participation number Σg²)²/Σg⁴ is 66; 10 entries carry 32 % of ‖g‖², 100
  carry 61 %, and 10 JRA55 columns carry 60 %. The patch is off Labrador, 56–57°N, 298–300°E, slices 33–39 (hours
  96–117 of 168); at the peak column the magnitude climbs 1.2e-4 → 7.0e-4 over slices 33–38 and drops to 3.4e-6 at
  slice 40. The wind there is 5–6 m s⁻¹ (median of the band 4.6), so this is not the free-drift balance's
  1/√|τ| at calm wind. Not determined: whether this is the true derivative next to a switch that happens there near
  hour 117 (finite changes then saturate, as in findings 38–39) or an adjoint error. At 2° the same check was within
  1 % (finding 45). No further finite differences run (user's instruction); the cheap next look is the forward
  state at that place and time.
- **3684267 `EVP_2deg` COMPLETED (LS6 A100, 44 min): the EVP gradient passes its Taylor check at 2°.** 2° × 20, 2 steps
  of 7200 s, 150 EVP substeps as one loop of 75 pairs, nothing frozen, unsplit reverse step. J 18.2236384 (CPU twin
  18.2236 to the digits printed), repeat exact (|ΔJ| 0, max|Δg| 1.7e-21: the stresses in the window state fix the
  7.7e-6 of 3684228), max|g| 4.687e-5, gᵀd 1.56006467e-4, FD slope 1.56006761e-4, 1.9e-6, remainder rates 3.95 and
  3.99 at h = 1/16, 1/32, 1/64. Compile 24.6 min (step 408 s, its reverse 856 s; the free-drift 2° reference on a
  GH200 took 228 and 824 s), gradient call 64.9 s then 2.6 s, 30.8 GB on the device.
- Its shadow census is not clean: `sea_ice.h`, `ℵ`, `u` hold 1260 NaN and `v` 1620, all at dry points, none at wet
  ones. Cause (Mac CPU model): the metrics (Az, Δx, Δy) are zero in the six southernmost halo rows of the tripolar
  grid, and ClimaSeaIce's halo-inclusive range `evp_kernel_parameters` computes the strain rates there as 0/0, so ζ
  and Δ are NaN in 7 halo rows × 194 (1358 values each) in the forward too, in ClimaSeaIce's solver as in ours;
  nothing in the interior reads them, but their derivatives are NaN. Our stress kernels now run over
  `evp_stress_parameters`: the same range in x and to the folded north, from row 1 in y.
- CPU comparison rerun with `evp_stress_parameters` (Mac, Kaimon, 2° × 8): one momentum step still equals
  ClimaSeaIce's in the interior (u 1.1e-16 of 0.59, v 5.6e-17, σ₁₁ 7.3e-12 of 7.1e4, σ₂₂ 2.0e-11, σ₁₂ 1.8e-12, α
  2.1e-13 of 300), and no auxiliary field holds a non-finite value, halos included (1358 NaN each in ζ and Δ before).
- Pushed `27009f9b8`; shared TACC checkout on it. Submitted Vista 1233538 `EVP_nz40`
  (`sea_ice_evp_orca_nz40_2step_checkpointed`: eORCA1 × 40, EVP, split stages, 2-step gradient, three Taylor steps
  from h = 1/8192); its shadow census tests the stress range on the eORCA1 fold.
- **1233538 `EVP_nz40` (eORCA1 × 40, EVP, 2 steps, split stages; GH200, 42 min): runs, repeats exactly, shadow census
  clean (0 of 18: the stress range fixes the NaN on the eORCA1 fold too); Taylor short of the tolerance.** J
  16.9144293 (free drift 16.9143440), max|g| 1.044e-4, gᵀd 1.51269193e-4, FD slope 1.50743173e-4, 3.5e-3 against the
  1e-3 tolerance, so marked MISMATCH and FAILED; remainder rates 3.87 and 3.93 at h = 1/8192, 1/16384, 1/32768.
  The fitted slope's error falls as the steps do (1.26 % with the three smallest of 1231513 down to 6.1e-5, 0.35 %
  here down to 3.1e-5), about fourfold per halving, which is what a third-order term leaves in the quadratic fit; not
  run further. Compile 30.7 min (step 383 s; stages 97, 92, 114 s; reverses 321, 302, 402 s: the free-drift ones
  were 330, 308, 359 s), gradient call 110 s then 12.4 s (free drift 10.7 s).
- The 2-step gradient at 40 levels is the same with EVP and free drift (max|g|, gᵀd to three digits, the remainders
  at equal h to four), so its sharp curvature is not from the ice dynamics. Where it is (EVP result read on the Mac):
  two forcing columns at 57.0°N, 270.0–270.6°E, the southwest coast of Hudson Bay, in the first slice, carry 91 % of
  ‖g‖² (one of them 70 %); the Labrador patch of the 7-day run is sixth. Not examined: what the ocean cell under
  those columns is (depth, ice, distance from freezing).

### 2026-12-16

- **The 2-step eORCA1 × 40 EVP gradient of 1233538 agrees with its finite differences to 3.2e-5; the 3.5e-3 was the
  fit.** `taylor_remainder` fits Δf = c₀ + a h + b h² with a free intercept c₀; through the same three points the
  cubic pinned at the origin (Δf = a h + b h² + c h³, exact since Δf(0) = 0) gives a = 1.51264307e-4 against gᵀd
  1.51269193e-4, with b/a = −527 and c/a = 2.6e5 (per unit h; the largest column moves by 0.81 h m/s). The check's
  code is unchanged and its recorded verdict stays MISMATCH. No run.
- **What the sharp curvature is (Mac CPU, eORCA1 × 40 EVP forward runs of 2 steps, 8 s each; scripts in the session
  scratchpad, not kept): a narrow smooth transition of CATKE's turbulent kinetic energy in one shallow convecting
  column on the cold-start step.** The two forcing columns (481–482, 262; winds 6.1, 5.9 m/s, air −22 °C) sit over
  ocean cell (201, 246), 270.64°E 57.01°N: a coastal cell with land west and south, 56.6 m deep (5 levels), T
  −1.766 to −1.794 °C top to bottom at S 32.5, ice h 0.54 m at ℵ 0.49, so half open water losing 337 + 119 W m⁻²
  (sensible + latent) while 413 W m⁻² of frazil forms in the first step (the initial state is below freezing at
  depth). Moving the first-slice wind of column (482, 262) along the gradient by h: the cell's ice volume ℵh after
  two steps changes by 0.0433 h at h = 1e-4 and 0.0089 h at h = 1e-2; every other cell answers equally at both
  (largest 9.1e-5 h), and nothing has answered after one step (4.6e-9 h in the northern volume). Inside the column
  after the first step the surface fluxes answer linearly (sensible 7.9 and 8.0 W m⁻² per unit h, u★ the same to
  three digits) but the frazil heat by −2424 and −511, κc at 25 m by 34 and 7.0 m² s⁻¹ (of 1.53), e there by 0.033
  and 0.0068 m² s⁻² (of 7.3e-4, from e = 0 at the start). Scan of Δe/h at 25 m for h = −1e-2, −1e-3, −1e-4, 1e-5,
  1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1: 0.0064, 0.068, 0.035, 0.034, 0.033, 0.030, 0.024, 0.015, 0.0068, 0.00077, so
  Δe levels off at +7.7e-5 above and −6.6e-5 below: e crosses a smooth step about 1.4e-4 high (a fifth of e) and
  about 1e-3 m/s wide, and the unperturbed winds sit on its flank. The adjoint returns that flank's slope
  correctly; it holds for wind changes below ~1e-4 m/s and overstates the response to a 1e-2 m/s change fivefold.
  Not determined: which part of CATKE makes the step (candidates: the stability functions' ramp in Ri with S² ≈ 0
  after a start from rest, the mixing length w★/N at N² ≈ 0).
- The 7-day free-drift rows of 1232681 read the same way: Δf/(h gᵀd) is 0.0286, 0.0321, 0.0300, 0.0326 at h = 1,
  ½, ¼, ⅛ (below that J's jumps of ~1e-5 take over), so J is linear in h there with a slope 33 times smaller than
  the adjoint's gᵀd. A gradient dominated by flanks of such narrow steps would do this; whether the Labrador patch
  is one is not shown (below).
- Submitted LS6 3684519 `EVP_2deg_7d` (`sea_ice_evp_nz20_7day_unfrozen`, commit `cda6f402b`): the 7-day EVP gradient
  on the 2° mesh, Taylor at h = 1, ½, ¼, the twin of the free-drift 1186391.
- **3684519 `EVP_2deg_7d` (2° × 20, EVP, 84 steps, nothing frozen; A100, 39 min): gradient finite, 0 of 18 shadows
  non-finite, adjoint bounded; finite differences give 1.6 % of its slope.** J 18.9349116, max|g| 3.048e-3 (free
  drift 1186391: 2.53e-4), gᵀd 9.027e-3 (2.73e-3); Δf/h ÷ gᵀd 0.0163, 0.0150, 0.0162 at h = 1, ½, ¼ (remainder rates
  2.00), so MISMATCH and FAILED. Compile 24.3 min, gradient 94.5 s, 30.8 GB. Participation number 17: five forcing
  columns at 257–258°E, ~71°N (Canadian Archipelago) in slices 1–3 carry 93 % of ‖g‖². The daily adjoint trace does
  not grow (sea_ice.u ≤ 0.085, sea_ice.h 0.08–0.09, T ≤ 0.04 until step 0, where T reaches 0.17 and e 5.8e5).
- Its window on the Mac's CPU (2° × 20, 84 steps; J 18.9348561 against the GPU's 18.9349116),
  winds moved along the GPU gradient by h: ΔJ/h ÷ gᵀd at the end is 0.026, 0.28, 0.019, −0.033, −0.46, 0.74 for h =
  ¼, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6. After step 3 it is 0.00094 for h ≤ 1e-3 but 0.042 and 1.04 for h = ¼ and 1e-2:
  the same jump in J (9.4e-5) at both.
- **The jumps in J (the ~1e-5 of finding 45 and of every long finite-difference check with ice) are new ice at the
  consolidation thickness.** ClimaSeaIce's `ProportionalEvolution` gives ice born in open water ℵ = 𝓋/hᶜ, then h =
  𝓋/ℵ, which is hᶜ to one unit of round-off either way; on the next step NumericalEarth's `hᵢ ≥ hc` (surface
  temperature in `interface_states.jl`, conductive coupling in `sea_ice_ocean_heat_flux_formulations.jl`) treats
  it as consolidated or not by that last bit. Seen on the Mac (eORCA1 × 40 free drift, first day, winds moved along
  the gradient of 1232681): two unperturbed runs are identical, but with h = 1e-7 as with 1e-5 twenty cells that
  were ice-free at the start change their volume by up to 0.004 m (of 0.033) at step 3; at (310, 289), 64°E 70°N, h
  is 0.049999999999999996 after step 2 and 0.05 in the perturbed run, and after step 3 0.0601 against 0.0592 with ℵ
  0.575 against 0.528. Over 7 days ΔJ/h ÷ gᵀd at the end is 0.065, 1.7, −430 for h = ⅛, 1e-3, 1e-5 (Kara Sea,
  Labrador coast, Okhotsk and Baffin cells changing by amounts that do not scale with h); the GPU rows of 1232681
  below h = ⅛ are this. Session-only test, not in the package: with new ice formed at hᶜ(1 + 1e-8) the first-day
  response scales with h (largest cell change 3.2e-8 m at h = 1e-5, 3.2e-10 at 1e-7; ΔJ/h equal to three digits)
  and the 2° EVP jump after step 3 is gone (0.00094 at every h).
- What that test leaves at 2° EVP: ΔJ/h ÷ gᵀd at the end 0.015, 0.013, 0.019 for h = ¼, 1e-2, 1e-3, and below that
  a second, smaller scatter (ΔJ of ~1e-8, from step 4 on, the same with and without the test; not located). So on
  the CPU the response along the GPU gradient is 1.3–1.9 % of the adjoint's gᵀd over h from 1e-3 to ¼. Not
  determined: whether the adjoint's slope is that of a feature narrower than h ~ 1e-4 (as CATKE's step in the
  2-step gradient is, and the start from e = 0 at rest makes such features) or wrong; the CPU and GPU runs are on
  different sides of some of the new-ice tests, so the CPU cannot settle it for the GPU's gradient.
- New ice above the consolidation thickness, in the package (`29fce2e39`, `81b4d2924`): `sea_ice_simulation` takes
  `concentration_evolution` and forwards it to the slab thermodynamics (default unchanged), and OMIPAdjoint's sea
  ice uses `ConsolidatedNewIce(1e-8)`, ClimaSeaIce's proportional evolution with new ice at hᶜ(1 + 1e-8). On the
  Mac CPU the 2° EVP model built by the package equals the session-only test bit for bit over three steps.
- Taylor fit pinned at the origin (`81b4d2924`): the slope is that of the cubic through Δf(0) = 0 and the three
  smallest h, in place of the quadratic with a free intercept. Exact on a synthetic cubic. Earlier verdicts in this
  logbook are from the old fit.
- LS6 3685509 `EVP_2deg_7d_newice` (the 2° × 20 seven-day EVP gradient again with both changes, Taylor steps from
  1e-2; 39 min, compile 24.0 min, 30.8 GB): gradient finite, shadow census 0 of 18, J 18.9348933, max|g| 4.231e-3,
  gᵀd 1.24843e-2; Δf 9.196e-7, 5.339e-7, 1.280e-7 at h = 1e-2, 5e-3, 2.5e-3, which is 0.0074, 0.0086, 0.0041 of
  h gᵀd. MISMATCH, as before. The gradient is the same one: cosine 0.9995 with 3684519's, the same five forcing
  columns, slices 1–3 with 93 % of ‖g‖².
- Why the adjoint's slope is far above the finite response (Mac CPU, 2° EVP with the new-ice change, winds along
  3684519's gradient): two cells of a one-cell-wide strait in the Canadian Archipelago, (120, 59) at 257.5°E 71.3°N
  (153 m deep, ice 1.9 m at ℵ 0.97) and (121, 59) (19 m deep, ice 0.12 m at ℵ 0.56), exchange ice. The ice velocity
  on the face between them is 1.5e-4 m/s after step 3 and 7.6e-4 after step 4, and it changes by −0.55 and −1.39
  m/s per unit h (the wind changes by at most ~0.5 m/s per unit h; the usual ice response is ~2 % of the wind).
  From step 4 the two cells' ℵh change by +0.06 and −0.06 m per unit h, then ±0.22, ±0.16, the same at h = 1e-5
  and 1e-7 to 1.5 % (step 4), 0.2 % (step 5), 20 % (step 6). The ice–ocean drag is quadratic, coefficient
  ρₑ Cᴰ |uₑ − u| with no floor, so the velocity's response to a stress change is ~1/(ρₑ Cᴰ |uₑ − u|): at 1.5e-4
  m/s that is ~600 m/s per N m⁻², the size seen. The linearization holds while the velocity change is small
  against 1.5e-4 m/s, i.e. for h below ~1e-4; the ocean starts from rest, so |uₑ − u| is small wherever the ice
  is slow. This is the "second scatter" of the previous entry: a real response of order gᵀd with a sign that
  depends on h, not noise.
- Session-only test, not in the package: the drag coefficient as ρₑ Cᴰ √(|uₑ − u|² + (1e-2 m/s)²). The two cells'
  response drops to ±0.005–0.014 m per unit h and is the same at h = 1e-5 and 1e-7 to three digits at each of the
  first eight steps; over 7 days ΔJ/h (in units of 3684519's gᵀd) at the end is 0.0122, 0.0124, 0.0132 for h =
  1e-2, 1e-3, 1e-5, against 0.0135, 0.0191, −0.465 without the floor. J at the end changes by 1.3e-5 (7e-7 of J).
  The session's methods were put back (J over six steps equal to before, bit for bit). So the seven-day adjoint
  slope is the exact derivative of a response that holds only for h below ~1e-4, and with a floor on the relative
  speed the model responds linearly over three decades of h. The free-drift solver's closed form,
  u = uₑ − τ/√(ρₑ Cᴰ |τ|), has the same unbounded derivative at zero stress (the 1° free-drift rows of 1232681).
  Not done: a gradient of the floored model; the floor is a change to the forward model and is the user's call.
- Minimum relative speed in the ice–ocean drag, in the package (user, 12-16; `96b4ff130`): the drag coefficient is
  ρₑ Cᴰ √(|uₑ − u|² + u₀²) with u₀ = 1e-2 m/s (`minimum_relative_speed` on `evp_dynamics` and `free_drift_dynamics`),
  in the EVP substep and in the free-drift balance, whose closed form becomes s² (s² − u₀²) = |τ|²/(ρₑ Cᴰ)² for
  s = √(|uₑ − u|² + u₀²) (balance satisfied to round-off, the old formula at u₀ = 0). Mac CPU, 2° EVP: the strait
  cells respond the same at h = 1e-5 and 1e-7 to three digits; J over three steps differs from the session-only
  test by 3.6e-7, because marginal ice's free drift carries the floor too. 2° free drift: three steps, finite.
- **LS6 3686346 `EVP_2deg_7d_floor` (2° × 20, EVP, 84 steps, nothing frozen, with the floor; 40.5 min, compile 24.9
  min, 31.7 GB): the adjoint and finite differences agree within 2–7 % at h = 0.1–0.025, and to 1e-4 on the CPU at
  h = 1e-3 and 1e-4.** Gradient finite, shadow census 0 of 18, J 18.9348871, max|g| 9.134e-5 (4.231e-3 without the
  floor), gᵀd 9.82147e-4; Δf 1.015676e-4, 4.811639e-5, 2.294012e-5 at h = 0.1, 0.05, 0.025, which is 1.034, 0.980,
  0.934 of h gᵀd; fitted slope 8.608e-4, rel_err 0.12, verdict MISMATCH, exit FAILED. Participation number 1410
  (13 without the floor), 78 % of ‖g‖² in forcing slices 7 and later. Mac CPU, the same model (J 18.9348456), winds
  along this gradient: ΔJ/h ÷ gᵀd at the end is 0.9988, 0.9344, 1.001, 1.0000, 0.9999 for h = 0.1, 0.025, 1e-2,
  1e-3, 1e-4. So the gradient is right; the 0.934 at h = 0.025, the same on GPU and CPU, is a jump of ~1.6e-6 in J
  on the last day at that step size (not located), and the job's three step sizes were too large for the check's
  1e-3. No GPU rerun for the verdict; the config's Taylor steps now start from 1e-2.
- New config `sea_ice_evp_orca_nz40_7day_unfrozen` (eORCA1 × 40, EVP, 112 steps, Taylor at h = 1e-2, 5e-3, 2.5e-3).
- Figures of today's results, in `adjoint/papers/figures/` (not tracked), drawn in the Kaimon session with the
  `adjoint/plots` environment stacked on it:
  - `taylor_evp_nz20_7day.png`: Δf/(h gᵀd) against h for the 2° 7-day EVP gradient without and with the drag floor,
    GPU checks and CPU forward runs (new `plot_taylor_check.jl`, config `plot_taylor_evp_nz20_7day`).
  - `forcing_sensitivity_evp_nz20_7day.png`: polar maps of ∂J/∂u₁₀, ∂J/∂v₁₀, ∂J/∂T_air held over the window, summed
    over 2.25° boxes, for 3685509 and 3686346, above each gradient's share of ‖g‖² per forcing slice (new
    `plot_forcing_sensitivity.jl`, config `plot_forcing_evp_nz20_7day`).
  - `adjoint_trace_sea_ice_7day.png`: largest adjoint of the ice thickness, concentration and velocity and of the
    ocean temperature, salinity and velocity through the reverse sweep, for 3685509, 3686346 and 1232681.
    `plot_adjoint_trace.jl` takes `panels` for this (its one panel of ocean fields is empty for an ice objective,
    whose ocean adjoints are zero at the window's end).
  - `sea_ice_window_evp_nz20_7day_{10m,1067m}.{png,mp4}`: the forward ice and ocean state above the adjoints, daily
    (existing `plot_sea_ice_window.jl`). The forward trajectory is a CPU run of `forward_health.jl`, which now reads
    `sea_ice_dynamics` (config `health_sea_ice_evp_nz20_7day`); the adjoints are 3686346's daily snapshots.
  - `strait_response_evp_nz20.png`, `new_ice_flips_orca_nz40.png`, `catke_energy_step_hudson_bay.png`: the strait
    cells' response with and without the floor, the cells that flip under a 1e-7 wind change before and after the
    new-ice change (19 above 1e-6 m, then none), and the CATKE energy step. Their script and data are session
    diagnostics kept in `adjoint/results/` (`plot_diagnosis_2026-12-16.jl`, `sea_ice_diagnosis_2026-12-16.jld2`).
  The result files the configs read are local copies under job-numbered names in `adjoint/results/`.
- Vista 1238722 `EVP_nz40_7d` (eORCA1 × 40, EVP, 7 days, `83954efe`) is pending.
- **Vista 1238722 `EVP_nz40_7d` (eORCA1 × 40, EVP, 112 steps, nothing frozen, new-ice change and drag floor; GH200,
  63 min, compile 31.6 min, gradient 316.5 s, 70.2 GB): the reverse sweep overflows.** J 17.9007 (initial 16.8887),
  shadow census clean, max|g| 2.645e284; the Taylor table is all zeros (the direction g/‖g‖ underflows), exit FAILED.
  Largest ice-velocity adjoint at the traced steps 111, 96, 80, 64, 48, 32, 16, 0: 1e-5, 1e76, 1e168, 1e245, 1e275,
  1e282, 1e286, 1e286, so about five decades per step over days 4–7 and less than one before; at step 96 more than
  5000 Arctic ice cells hold adjoints above Float32's range (the daily snapshots are Float32, so they do not locate
  it further). Free drift on the same mesh (1232681) stays near 1 through the sweep
  (`adjoint_trace_orca_nz40_7day.png`, config `plot_adjoint_trace_orca_nz40_7day`). Results copied to the Mac as
  `sea_ice_evp_orca_nz40_7day_unfrozen_1238722{,_adjoint_snapshots}.jld2`.
- **The forward EVP is itself unstable at 1°; the adjoint reports it faithfully** (CPU, Kaimon, eORCA1 × 40 EVP from
  the same config; numbers kept in `adjoint/results/evp_perturbation_growth_2026-12-16.jld2`):
  - The substep's relaxation parameter is α = clamp(√(ζ π² Δt / (m Az)), 50, 300) (ClimaSeaIce's defaults, repeated
    in `relaxation_parameter`), and the subcycle is stable only for α at or above the unclamped root. At 2° the root
    never exceeds 99 over the first four steps; at 1° it reaches 400–650 and exceeds the cap of 300 in 30, 64, 43, 25
    cells at steps 1–4 and in 88, 179, 270, 358, 486, 460 cells at steps 16, 32, …, 96 (of ~11 000 ice cells), which
    is also when the sweep grows fastest.
  - Twin runs from the state at step 96, one with its ice velocity changed by 4e-12 m/s (random, where there is
    ice): the largest difference in ice velocity after one step is 2.4e-4 m/s (a factor 6e7, then it saturates at
    2.6e-4 and 2.9e-4). At 2° the same change decays (3e-12 to 3e-13 m/s in one step).
  - With the cap lifted (session-only method, α up to 2000) the same change reads 6.9e-12, 1.0e-11, 1.9e-11 after
    steps 1–3 and 9.2e-9 after ten: the violent growth is the cap, and a slow growth of about 2.2 per step remains.
    With the root's constant four times larger as well (α doubled above the minimum) it is 4.4e-10 after ten steps,
    about 1.6 per step. That remainder is local: the eight largest differences after ten steps sit at 99–103°W,
    68–70.5°N (the channels south of Victoria Island and M'Clintock Channel), compact ice (ℵ 0.99, h 0.6–1.8 m)
    moving at 1–3 mm/s; the median difference over the ice is 5e-14 m/s. The landfast basal stress is zero there
    (it acts in 18 cells of the mesh), so the remainder is the rheology itself in slow compact ice between coasts.
  - The session's method was put back as the package has it (α(ζ = 1e13) = 300, α(ζ = 1e9) = 50 checked).
  Not tried: more substeps, and a 7-day sweep with the cap lifted. Next step is the user's choice between lifting
  the cap (and a larger constant) in the forward model, an approximate reverse sweep for the ice momentum, and free
  drift at 1°.
- User approved lifting the cap in the forward EVP and one 7-day job. `evp_dynamics` takes
  `maximum_relaxation_parameter` (300) and `relaxation_strength` (π²) and hands them to the rheology; the config key
  `sea_ice_dynamics_keywords` (object) reaches it through `omip_adjoint_setup` (`140867985`; defaults unchanged). CPU:
  the eORCA1 × 40 model built from `sea_ice_evp_orca_nz40_7day_uncapped` (maximum 2000, constant 4π²) carries those
  two values in its rheology, the default model still 300 and π², and two steps are finite (largest ice speed
  0.91 m/s). Submitted Vista 1240819 `EVP_nz40_7d_uncapped` on `140867985`: does the reverse sweep stay bounded?
- **Heat content, frozen vs unfrozen June windows (jobs of 12-11/12, recorded late): no comparison yet.** Oceananigans 0.117.2, Reactant 0.2.313.
  - Unfrozen, finite with clean shadow census: 7 days (1213530) J 624.2694 ZJ, max|g| 8.919e-3 ZJ per m/s; 14 days (1213532)
    J 624.6590 ZJ, max|g| **4.671e3**. The 90-day frozen June gradient (1208871) has 1.502e-5. So the unfrozen adjoint has blown up by
    14 days and is not a reference there; the 7-day one is unchecked.
  - Frozen: 7 days (1213529 on Julia 1.13, 1213912 on 1.12) and 14 days (1213983 on 1.12) all died in the first gradient
    evaluation with `CUDA_ERROR_MISALIGNED_ADDRESS` (surfacing in `restore_memory!`); cause not known. 1213531 (14 days, 1.13) timed out
    compiling, consistent with the 1.13 JIT fault. The 90-day frozen runs were on Reactant 0.2.312. Not retried on 0.2.315 / 0.119.
  - The finite-difference jobs never ran (1213535-6, 1214029-30 cancelled).
- **Where the 7-day unfrozen heat-content gradient sits (1213530, read on the Mac; no job)**: 93.3 % of the wind gradient's ‖g‖² is
  one JRA55 column at about 291.1°E 74.0°N (Baffin Bay), mostly at hours 6–15; participation number 5.3 of 2.6e7. The North Atlantic box
  (26.5–65°N) holds 0.075 %, the trade-wind box 0.035 %. Inside the boxes it is spread out (participation 1487, 8851, 170, 2437 for the
  box, 26.5–45°N, 50–65°N, trade winds; the largest column holds 3, 3, 10, 4 % of its box). The trace's maxima move to ocean column
  (238, 272), levels 11–12, from step 24 back to 0: T 72 → 6.3e3, e 4.5e6 → 4.8e7, Jᵇ 4.5e5 → 9.7e7. Same signature as the CATKE
  TKE mode that `freeze_small_tke!` at 1e-5 removed in the 30-day case; not tested here. Figure
  `adjoint/papers/figures/heat_content_june_7day_unfrozen_concentration.png`.
- **Submitted Vista 1241698 `ohc90_smalltke`** (user, 12-16; gh, 3 h; `af0d5be38`): the 90-day June heat-content gradient with CATKE and the
  buoyancy gradients live and e held constant in derivatives below 1e-5 (`jra55_orca_nz40_heat_content_june_small_tke.json`), on 0.119 / 0.2.315.
  To be scored against the existing central differences of 1211511 (frozen: 0.37 in the box); no new finite differences.
- **Vista 1240819 `EVP_nz40_7d_uncapped` (eORCA1 × 40, EVP, 112 steps, relaxation maximum 2000 and constant 4π²;
  GH200, 64 min, compile 32.2 min, gradient 315.9 s): the sweep no longer overflows but the gradient is still
  wrong.** J 17.9007076, shadow census clean, max|g| 1.488e5 (was 2.6e284; the 2° gradient is 9e-5), gᵀd 9.29e5.
  Finite differences at h = 1e-2, 5e-3, 2.5e-3 give Δf = -1.14e-7, +1.72e-7, -1.98e-8: no slope, thirteen decades
  below h gᵀd. Verdict MISMATCH, exit FAILED. So lifting the cap removes the violent growth and the remaining slow
  one (the Archipelago channels on the CPU) still swamps the week. Results copied to the Mac as
  `sea_ice_evp_orca_nz40_7day_uncapped_1240819{,_adjoint_snapshots}.jld2`. Not yet read: the sweep's trace.
- User approved one 7-day free-drift gradient on eORCA1 × 40 with the drag floor and new-ice change (neither was in
  1232681). `sea_ice_free_drift_orca_nz40_7day_unfrozen` now checks three Taylor steps from h = 1e-2.

### 2026-12-17

- **Vista 1241774 `FD_nz40_7d_floor` (eORCA1 × 40, free drift with the drag floor and new-ice change, 112 steps,
  nothing frozen, `b81f10675`; GH200, 57 min, compile 29.4 min, gradient 285.9 s): bounded sweep, gradient still
  fails finite differences.** J 17.9720508, shadow census clean, max|g| 5.728e-2 (1232681, before the two changes:
  7.0e-4), gᵀd 0.407. Δf at h = 1e-2, 5e-3, 2.5e-3 is 6.2e-6, 3.9e-6, 5.0e-6: it does not scale with h and is
  0.15–0.5 % of h gᵀd. Verdict MISMATCH, exit FAILED.
  - Where the gradient is (result file read on the Mac): participation number 87–90 of 13.1 M wind entries, largest
    entries in forcing columns 540–542, rows 265–266 (about 56°W, 59°N, the Labrador Sea), slices 3–12 (hours 9–36);
    the same patch as 1232681's.
  - Sweep trace, log10 of the largest adjoint at steps 96, 64, 32, 16, 0: ice thickness -2.3, -1.7, -1.1, 0.6, 0.9;
    ocean temperature -1.3, -1.3, 0.3, 1.2, 1.2; CATKE's energy 2.0, 2.9, 3.0, 5.6, 9.6. The growth is in the ocean's
    mixing over the first two days, not in the ice momentum.
  Results copied to the Mac as `sea_ice_free_drift_orca_nz40_7day_unfrozen_1241774{,_adjoint_snapshots}.jld2`.
- **Vista 1244984 `FD_nz40_7d_frozenmix` submitted** (user approved; config
  `sea_ice_free_drift_orca_nz40_7day_frozen_mixing`, `2223faebc`): as 1241774 with `frozen_mixing` true, to test
  whether CATKE's sensitivity off Labrador is what breaks the unfrozen gradient. Its Taylor check measures the
  frozen-mixing approximation against the full forward model.
- **Vista 1244984 `FD_nz40_7d_frozenmix` (as 1241774 with `frozen_mixing` true, `2223faebc`; 58 min, compile
  30.4 min, gradient 282.6 s): the growth is gone, the Taylor check is undecided.** J 17.9720508, census clean,
  max|g| 1.399e-3 (unfrozen 5.7e-2), gᵀd 1.596e-3 (unfrozen 0.407). Δf at h = 1e-2, 5e-3, 2.5e-3 is 2.46e-6,
  3.02e-6, 4.05e-6 against h gᵀd of 1.6e-5, 8.0e-6, 4.0e-6: within a factor 1–6 but rising as h falls, so J is
  not linear along this direction at these steps. Verdict MISMATCH, exit FAILED.
  - Sweep trace, log10 of the largest adjoint at steps 96, 64, 32, 16, 0: ice thickness -2.3, -1.9, -2.0, -2.1,
    -2.2; ice concentration -1.7, -0.9, -0.2, -1.1, -1.9; ocean temperature -3.1 throughout; CATKE's energy zero.
    Nothing grows backward in time.
  - The gradient is nearly a point: participation number 1.3, 90 % of ‖g‖² in ten wind entries; the largest are
    forcing columns 342–343, rows 296–297, slice 34 (about 168°W, 76°N, hour 102) and column 530, rows 295–296,
    slice 19 (about 62°W, 76°N, hour 57). Not located on the model mesh or explained yet.
  - Reading: CATKE's sensitivity is what made the unfrozen gradient a thousand times too large off Labrador.
    Whether the frozen-mixing gradient is right is open; both runs' Δf are 2–6e-6 whatever the step.
  Results copied to the Mac as `sea_ice_free_drift_orca_nz40_7day_frozen_mixing_1244984{,_adjoint_snapshots}.jld2`.
- **CPU localization of 1244984's dominant wind entry (Mac, eORCA1 × 40 free drift, same config; no cluster job):
  the frozen-mixing gradient is wrong there by about 2000 and in sign.**
  - The entry (forcing column 342, row 296, slice 34 = hour 99) maps to model cell (109, 270), 169.1°W, 76.1°N.
    The sweep trace's largest ice-thickness and temperature adjoints sit in that same cell from step 64 back to 0.
    The second entry (column 530, row 296, slice 19) maps nearest to a land cell at 61.9°W, 76.3°N; not examined.
  - The cell is ordinary pack ice over the window: h 1.40 m, ℵ 0.97, ice speed 0.05–0.16 m/s (above the drag
    floor), ocean surface −1.70 °C; no change of regime in h, ℵ or drift near hour 99.
  - Finite differences on that one entry of v from the hour-97.5 state: after three steps northern ice volume
    changes by 1.2–1.5e4 m³ per m/s, linear over δ = 0.01, 0.1, 1 m/s. Run on to day 7 with δ = ±1 m/s: ΔJ =
    −7.8e5 and +4.8e5 m³, so about −6e5 m³ per m/s. The adjoint's entry is +1.4e-3 × 10³ km³ = +1.4e9 m³ per m/s.
    (CPU J at day 7 is 17.97201, the GPU's 17.97205.)
  - What coincides with it: the air–ice sensible heat flux in the cell passes through zero at hour 99 (−0.36 W m⁻²,
    temperature scale 1.2e-3 K; −1.9, −3.3, −10.5 W m⁻² over the next three steps) and the skin temperature turns
    from warming to cooling there. So the reverse sweep takes a very steep derivative of the flux solve at the
    neutral crossing (stability functions switch there, and the convective gustiness is `cbrt(max(0, Jᵇ) h)`).
    Which term is not identified: no pointwise derivative of the flux solve has been taken.
  Session-only work; nothing in the package changed.
- **Single-cell check of the air–ice flux solve (Mac, cell (109, 270) at hour 99, inputs read from the CPU model):
  the solve is smooth and Enzyme differentiates the Julia code correctly, so the neutral crossing does not explain
  the wrong entry.**
  - Inputs: wind (−3.28, 3.92) m/s, air 256.88 K, carried skin temperature −16.41 °C, five fixed iterations from
    u★ = 1e-4. The pointwise loop reproduces the model's skin temperature (−16.20196 °C), u★ 0.2072, θ★ 1.22e-3.
    Five iterations are not converged (−14.3, −14.5, −16.8, −16.25, −16.20; limit −16.251) and θ★ changes sign
    on the way, but the fifth iterate is smooth in its inputs.
  - ∂(skin temperature)/∂v = −0.0944 K per m/s by central differences for δ from 1e-7 to 0.1 (−0.0937 at δ = 1);
    ∂u★/∂v = 0.0300; ∂θ★/∂v = 3.80e-3. Enzyme forward and reverse on the same loop give −0.09445, 0.03001, 3.803e-3.
    ∂(skin temperature)/∂(carried skin temperature) = −5.1e-5 (Enzyme the same): no memory between steps.
  - The adjoint snapshots show the thickness adjoint in that cell at 0.0027 (its neighbours' value) at days 5 and 6
    and 0.014 at day 4, so the reverse sweep adds a one-cell contribution between steps 80 and 64; the wind entry at
    hour 99 is four decades above its neighbours in time.
  - Not reproduced locally: the derivative Reactant takes of the raised kernel (a scalar trace of the loop fails on a
    `Float64` conversion). The wrong sensitivity is therefore in the compiled reverse of some term in that cell
    over steps 64–80, or in another wind path; not located.
- **Vista 1246045 `FD_nz40_7d_frozenmix_trace1` submitted** (user approved; config
  `sea_ice_free_drift_orca_nz40_7day_frozen_mixing_trace1`, `b20610d75`): 1244984 again with the adjoint summary
  every step and no Taylor check, to find the step between 80 and 64 at which the one-cell spike appears.
  Figures of the day (git-ignored): `adjoint/papers/figures/frozen_mixing_orca_nz40_7day_localization.png` (drawn
  in the plotting session) and `adjoint_trace_orca_nz40_7day_frozen_mixing.png` (config `66d211252`).
- **Vista 1246045 (trace every step; 51 min, gradient 526.8 s, COMPLETED) and the CPU follow-up: the spike is
  the exact derivative of the air–ice flux solve with respect to the skin temperature it carries over as its
  first guess, at a step where that guess makes the first iterate neutral.**
  - Trace: the adjoint of `sea_ice.top_surface_temperature` is 2e-7–8e-7 at every step except step 66, where it is
    1.47e-2 in cell (109, 270); the thickness adjoint's maximum moves into that cell at step 65 (4.7e-3 → 1.42e-2).
    1.47e-2 × ∂(skin temperature)/∂v at step 66 (−0.0944) = 1.39e-3, the wind entry. Smaller spikes of the same
    kind at step 68 (cell (86, 275), 4.7e-5) and step 79 (cell (101, 262), 2.4e-6).
  - CPU, the step-67 solve in that cell (it starts from step 66's skin temperature, −16.20196 °C): the air's surface
    temperature minus the carried skin temperature is 5.9e-6 K. The first iterate (from u★ = 1e-4) has a pole there:
    it moves from −15.1 °C to −11.8 °C for a 1e-5 K change of the guess. After five iterations the output is
    −16.35584 °C for any guess more than 1e-3 K away and −16.35697 °C at the actual one.
  - ∂(output)/∂(carried guess) by Enzyme, by iteration count: 1: −5.6e4, 2: 1.0e3, 3: 3.7e3, 5: −155, 8: −5.1,
    12: −2.8e-3, 20: 5e-7, 30: 1e-12. At step 66 the same derivative is −5.1e-5. Central differences agree at
    δ = 1e-7 (−155) and see nothing at δ ≥ 1e-2.
  - So the gradient entry is exact for the model as written, about 1e-5 K wide in the guess, and invisible to the
    7-day finite difference on the wind (−6e5 against +1.4e9 m³ per m/s). The guess only matters because five
    fixed iterations from a cold start are not converged. With ~11 000 ice cells × 112 steps a hit this close is
    expected about once per window.
  Result copied to the Mac as `sea_ice_free_drift_orca_nz40_7day_frozen_mixing_trace1_1246045.jld2`.
- **Option to hold the flux solver's carried skin temperature constant in derivatives** (user chose this over more
  iterations; `f77d64381`): `freeze_skin_temperature_guess!`, config key `frozen_skin_temperature_guess` (default
  false), a stop-gradient on the interface temperature just before `compute_atmosphere_sea_ice_fluxes!`. CPU check:
  the package's method is the one dispatched and a step from the hour-97.5 state is identical with the flag on and
  off. Restraint check: clean. **Vista 1246480 `FD_nz40_7d_skin_guess` submitted** (config
  `sea_ice_free_drift_orca_nz40_7day_frozen_mixing_skin_guess`): 1244984 with the option on, Taylor at three steps.
- **Vista 1246480 result** (FAILED on the Taylor check, 58 min, gradient 280.8 s): J 17.9720508, census clean,
  max|g| 1.405e-4 (was 1.399e-3). The spike at forcing (342–343, 296–297, slice 34) is gone (1.4e-3 → 9e-8); elsewhere
  the gradient changed by at most 1e-5. Participation number 114 (was 1.3), ten largest entries hold 20 % of ‖g‖²
  (was 90 %). Largest entries now: u at (530–531, 295–296, slice 19), 1.4e-4, unchanged from 1244984 (the second
  point, 62°W, 76°N, not yet examined); v at (83, 279–280, slices 37–38), 6.8e-5.
  Taylor along the new gradient, gᵀd 5.46e-4: Δf at h = 1e-2, 5e-3, 2.5e-3 = 8.56e-6, 7.96e-6, 4.50e-6
  (Δf/h 8.6e-4, 1.6e-3, 1.8e-3) → MISMATCH, undecided: Δf is not linear in h at these steps, as in 1244984, so the
  three points do not fix a slope. Adjoint and finite differences now agree in sign and within a factor 1.6–3.3.
  Not swept further (economy rule).

### 2026-12-18

- **CPU central differences along the 1246480 gradient** (Mac, eORCA1 × 40 free drift, 112 steps from t = 0, five
  evaluations of ~7 min, d = g/‖g‖ over u and v; J = northern ice volume, CPU 17.9720089 against GPU 17.9720508).
  ΔJ at +h, −h: h = 0.01: +3.15e-6, −4.59e-6 (central slope 3.87e-4); h = 0.1: +4.157e-5, −3.984e-5 (central slope
  4.07e-4). Adjoint gᵀd = 5.46e-4, so finite differences are 71–75 % of it: right sign, right size, 1.35 times too
  large. J is smooth along d on the CPU at h = 0.1 (one-sided slopes within 4 %); at h = 0.01 the one-sided slopes
  differ by 40 %, i.e. roughness of ~1e-6 in J. The GPU Taylor differences at h ≤ 1e-2 (8.6e-6 where the CPU gives
  3.2e-6) are therefore dominated by ~5e-6 of noise in J, not by slope: Taylor checks of 7-day 1° windows need
  h ≥ 0.1 along the normalized gradient. Not separated: how much of the 25–29 % is the two stop-gradients (CATKE
  coefficients, skin-temperature guess) and how much CPU–GPU difference.
- **Vista 1247924** (`FD_nz40_7d_skin_h04`, config `…_frozen_mixing_skin_guess_h04`: 1246480 with Taylor steps 0.4,
  0.2, 0.1; exit FAILED on the 1e-3 tolerance, 63 min, gradient 280.0 s, same gradient, gᵀd 5.46e-4): Δf = 1.609e-4,
  8.820e-5, 4.636e-5, i.e. Δf/h = 4.02e-4, 4.41e-4, 4.64e-4, monotone, fitted slope at the origin 4.88e-4. The check
  is now decided: the adjoint is 11 % above the fitted finite-difference slope (18 % above Δf/h at h = 0.1). The CPU
  one-sided value at h = 0.1 was 4.16e-4, so CPU and GPU differ by ~10 % in this slope. The residual is the size
  expected of the two stop-gradients; not separated further.
- **Reports consolidated** (user, 12-18): the 13 report sources of 11-23 to 12-09 moved to
  `adjoint/papers/archive/` with their PDFs (they read `figures/` relative to `papers/`, so build them from there);
  their other build files deleted. New short report on what the manuscript lacks (JRA55 + sea ice, the two
  stop-gradients, eORCA1 7-day results, MPI ranks): `adjoint/papers/omip_adjoint_sea_ice_mpi_report_20261218.tex`,
  3 pages, builds.
- **Equations and continuous adjoint** (user, 12-18): `adjoint/papers/omip_adjoint_equations_20261218.tex`, 7 pages:
  forward equations (ocean, GM/Redi, CATKE, bulk-flux iteration, ice thermodynamics, free drift, EVP), their
  continuous adjoint derived by hand as a naming device (the code's adjoint is the discrete one), and the terms behind
  artifacts tagged A1–A12 (shown in our runs, with job numbers) and C1–C9 (candidates, not tested), in four kinds:
  real grid-scale structure, growth, needles, switches.
- User approved the 1° seven-day EVP run with both stop-gradients. Config
  `sea_ice_evp_orca_nz40_7day_uncapped_frozen_mixing_skin_guess_h04` (`104ba1580`): the uncapped EVP settings
  of 1240819 (relaxation maximum 2000, constant 4π²; the capped default overflowed), `frozen_mixing` and
  `frozen_skin_temperature_guess` on, Taylor steps 0.4, 0.2, 0.1. Submitted Vista 1249450
  `EVP_nz40_7d_skin_h04`.
- **Vista 1249450 (63 min, compile 31.8 min, gradient 313.0 s): the two stop-gradients do not fix the 1° EVP
  gradient.** J 17.9007, census clean, max|g| 1.553e5 (1240819 without them: 1.488e5), gᵀd 9.69e5. Δf at
  h = 0.4, 0.2, 0.1: -2.2e-7, -6.8e-8, -3.3e-7, no slope; MISMATCH, exit FAILED. So the growth is in the EVP
  reverse sweep itself, not in CATKE or the flux solve. Not rechecked; next step is a fix, not another check.
  - Result read on the Mac (copies `…_h04_1249450{,_adjoint_snapshots}.jld2`). Sweep trace, largest ice-velocity
    adjoint at steps 111, 96, 80, 64, 48, 32, 16, 0: 8e-4, 1e-2, 7.6, 1.3e5, 3.7e7, 1.5e7, 1.6e6, 1.3e6: about
    1000× per day (1.5 per step) between steps 96 and 48, then no further growth. The ice thickness and
    concentration adjoints and the ocean's follow it. All maxima sit at model (211–222, 285–294): 99–106°W,
    68–73°N, channels 4–8 cells wide (M'Clintock Channel, Larsen Sound), the patch of the 12-16 CPU twin. The
    adjoint there alternates in sign cell to cell. Wind gradient: largest at forcing (463, 283–284), slices
    20–22 (hours 57–66), which hold 83 % of ‖g‖²; participation 151.
- User approved holding the EVP viscosities constant in derivatives and one 1° job. `freeze_ice_viscosities!`
  (`adjoint/src/sea_ice_evp.jl`, config key `frozen_ice_viscosities`, `96673ff52`): after each viscosity kernel
  of the subcycle ζ at centers and corners passes through `ignore_derivatives`; the forward model is unchanged.
  Only loading and the switch were checked on the Mac; whether the stop-gradient traces inside the substep loop
  is tested by the job. Submitted Vista 1249669 `EVP_nz40_7d_frozen_visc` (config
  `sea_ice_evp_orca_nz40_7day_uncapped_frozen_viscosities_h04`, as 1249450 plus the key).

### 2026-12-19

- **Vista 1249669 (63 min, gradient 305.4 s): with the viscosities frozen the 1° EVP adjoint no longer grows, but
  it is not verified.** The stop-gradient traces inside the substep loop. J 17.9007, census clean, max|g|
  2.151e-4 (1249450: 1.553e5), gᵀd 5.426e-4 (free drift, 1247924: 5.463e-4). Δf at h = 0.4, 0.2, 0.1: 2.979e-5,
  6.72e-6, 4.57e-6, so Δf/h = 7.4e-5, 3.4e-5, 4.6e-5: not linear in h, and 7 to 16 times below gᵀd. MISMATCH,
  exit FAILED. Undecided which is off: the forward EVP response is rough at these steps (free drift's was
  smooth), and the frozen-viscosity gradient is an approximation of unknown size. Not rechecked.
- User: local comparisons need no approval. On the Mac (results copied as `…frozen_viscosities_h04_1249669*`):
  - 1249669's gradient against free drift's (1246480): cosine 0.13, so the equal gᵀd is a coincidence.
    Participation 13 (free drift 114); the ten largest entries hold 71 % of ‖g‖²: v-wind at forcing (498–499,
    279), slices 13–14 (Foxe Basin, 80°W 67°N, hours 36–42) and (69–70, 308–309), slice 8 (38°E 83°N, hours
    21–24). Ice-velocity adjoint in the sweep stays at 1e-4 to 5e-4.
  - CPU EVP twin (uncapped settings, 112 steps, J0 north 17.900689140) along that gradient: ΔJ at h = +0.1,
    -0.1, +0.4, -0.4 is +4.000e-6, -6.239e-6, +2.930e-5, -1.906e-5 (GPU one-sided: 4.57e-6 and 2.98e-5).
    Central slopes 5.1e-5 and 6.0e-5 against gᵀd 5.43e-4: **the frozen-viscosity adjoint is about ten times too
    large along its own direction**; the forward response has a usable slope.
  - Along the ten largest entries only (h = ±0.0843, the same wind change): ΔJ +8.6e-9, -1.44e-7, central slope
    9e-7 against the adjoint's 4.6e-4: those entries are spurious. By subtraction the rest of the gradient is
    about 3 times above finite differences (9.4e-5 against 2.9e-4); not tested directly.
  - Ice under the entries after 26 steps: Foxe Basin compact and slow (ℵ 0.98, 2–4 mm/s) with Δ = 3–25 Δm, where
    the replacement pressure P Δ/(Δ + Δm), still differentiated through Δ, has a derivative of the size of the
    frozen viscosity term. At 38°E 83°N the ice moves at 6–10 cm/s with Δ = 45–180 Δm and the relaxation
    parameter at its minimum (50): no cause identified there.
- User approved holding Δ constant too and one 1° job. `freeze_ice_viscosities!` now also passes Δ through
  `ignore_derivatives` (`af3d6c962`), so the replacement pressure is frozen with the viscosities. Submitted Vista
  1251017 `EVP_nz40_7d_frozen_delta` (config `sea_ice_evp_orca_nz40_7day_uncapped_frozen_viscosities_delta_h04`).
- **Vista 1251017 (64 min, gradient 311.0 s): holding Δ constant changes nothing.** max|g| 2.151e-4, gᵀd
  5.42639e-4 (1249669: 5.42616e-4), Δf 2.979e-5, 6.57e-6, 4.21e-6; MISMATCH. The replacement pressure was not the
  cause. Results not copied (same gradient).
- CPU, one spurious entry perturbed directly: v-wind at forcing (499, 279), slices 13 and 14, by ±δ from the
  step-24 state of the EVP twin, four steps, 11 × 11 cells around model (220, 264).
  - Wind stress on the ice: 2.6e-5 to 6.4e-5 N/m² per m/s for δ = 1e-3, 0.1 and 1 alike. The flux path is linear.
  - Ice velocity after the subcycle (step 26): 1.3e-4 per m/s at δ = 1e-3 but 5.4e-7 at δ = 0.1 and 6.4e-7 at
    δ = 1: the change is about 1e-7 m/s whatever the size of δ. Thickness and concentration follow (step 27:
    1.3e-2 and 1e-2 per m/s at δ = 1e-3 against 1e-5 and 8e-6 at δ = 0.1), and northern volume at step 28 is
    -5.6e-5, -6.5e-8, -2.0e-8 per m/s for the three δ.
  So the subcycle in this compact slow ice answers any small change with a fixed-size one: its derivative is
  large at infinitesimal size and not a slope of the finite response. The spurious entries are that derivative,
  not a flux-solve needle. One location, four steps; the 38°E 83°N entries were not examined.
- User approved free drift's derivative for the ice momentum with EVP forward, and one 1° job.
  `free_drift_derivative!` (`adjoint/src/sea_ice_evp.jl`, config key `free_drift_derivative`, `197da06de`): after
  the subcycle the velocity is set to uᵉ + (uᶠ - constant(uᶠ)), the subcycle's value held constant plus the
  free-drift balance less its own value. CPU: one EVP step from the step-24 state is bit-identical with the
  switch on and off (u, v, h), and free drift still steps. Submitted Vista 1251301 `EVP_nz40_7d_fd_deriv`
  (config `sea_ice_evp_orca_nz40_7day_uncapped_free_drift_derivative_h04`; frozen mixing and skin guess on,
  frozen viscosities off).
- **Vista 1251301 (61 min, gradient 312.8 s): free drift's derivative does not fix it either.** max|g| 2.202e-4,
  gᵀd 6.001e-4, Δf at h = 0.4, 0.2, 0.1: 2.999e-5, 6.80e-6, 4.72e-6; MISMATCH. Its gradient has cosine 0.92 with
  1249669's and the same largest entries (Foxe Basin, 38°E 83°N), so those entries never came through the EVP
  subcycle's derivative; my reading of the single-entry test was wrong there. Result copied as
  `…free_drift_derivative_h04_1251301.jld2`.
- CPU, the Foxe Basin entry again, scan of δ from the step-24 state: for δ = 1e-10 to 1e-5 the response is linear
  (ice velocity at step 26 -1.18e-3 per m/s, thickness at (220, 264) at step 27 +0.102 m per m/s, skin
  temperature -0.75 K per m/s); at δ = 1e-4 and above the thickness change is -4e-5 m whatever δ. The run is
  deterministic (δ = 0 repeats to the bit). So the entries are exact derivatives of a feature about 3e-5 m/s
  wide: needles, downstream of the ice momentum. Which term is not identified; the thickness and concentration
  changes have the ratio of the thickness itself, which points at the concentration update (new ice, A9 of the
  equations document), untested.
- CPU central difference along 1251301's gradient with its 200 largest entries zeroed (76 % of ‖g‖² removed,
  remainder norm 2.943e-4), h = ±0.2: ΔJ +3.896e-5, -8.944e-6, central slope 1.20e-4, one-sided 1.95e-4 and
  4.5e-5. The remainder is 2.5 times above the central slope and the forward response is not linear at this
  step: not verified.
- The Mac ran out of memory (swap 21.7 of 22.5 GB; my Kaimon session held ~26 GB of model copies). User had me
  kill it; restarted as `52ad9e3a` with nothing loaded.
- Needle term tracked on the CPU (session `52ad9e3a`, EVP twin from its step-24 state, the Foxe Basin entry
  perturbed by δ = 1e-6 (linear regime) and 1e-3 (saturated), cell (220, 264), 80 m of water):
  - Step 27 budget over 21 × 21 cells: the whole volume change is in that one cell (4.0e8 of 4.2e8 m³ per m/s),
    with no compensating neighbors: a local source, not advection.
  - The source is the frazil heat flux: at step 26 it is -11.0 W/m² with derivative -1.09e4 W/m² per m/s of wind
    (+5.06 W/m² at δ = 1e-3). Every atmosphere–ice flux is ordinary (sensible 0.13, top heat 0.04 W/m² per m/s,
    stress -1.2e-4 N/m² per m/s, the same at both δ), and so is the ice velocity (1.2e-3 per m/s).
  - Behind the frazil flux is the ocean under the ice at step 26: top-cell velocity -0.18, -0.37 m/s per m/s
    with +0.01 to +0.02 in every level below (the barotropic correction), TKE and κu, κc in the top cell with a
    relative derivative of about 70 per m/s, temperature of the second cell -0.38 K per m/s. All saturate (and
    change sign) by δ = 1e-3. The top two cells are nearly neutral (T -1.728, -1.729; S 31.81, 31.82).
  So the needle is the ocean's surface mixing under freezing ice answering the wind, passed to the ice by the
  frazil flux; neither the rheology nor the flux solve. Which ocean term has the one-step gain is not
  identified (candidates: CATKE's convective switch at the neutral interface, A4; the semi-implicit ice–ocean
  drag). `frozen_mixing` does not remove it from the adjoint. The 38°E 83°N entries were not examined.

### 2026-12-20

- **The amplifier is the atmosphere–ocean flux solve over the cell's open water, one step earlier (step 25); the
  ocean mixing only passes it on.** CPU, same cell and wind entry:
  - Single-step gains from the step-25 state for direct changes of ocean top-cell v, T, S and TKE are ordinary
    (v to v 0.66; T to frazil 5.5e3 W/m² per K; nothing above its physical size).
  - After step 25 the only large derivatives at δ = 1e-6 are the atmosphere–ocean fluxes: sensible heat 378.6
    W/m² with 5.5e5 W/m² per m/s, latent 1.9e5, friction velocity 0.168 m/s with 193 per m/s, stress 90 N/m² per
    m/s. The atmosphere–ice fluxes are ordinary (sensible 0.11 W/m² per m/s).
  - Sensible heat against δ (wind speed 0.63 m/s, air 244.8 K over water at -1.74 °C): δ = 0: 378.6; 1e-6:
    379.1; 1e-5: 384.2; 1e-4: 139.8; 1e-3: 121.7; 1e-2: 126.0; 0.1: 157.5; 0.3: 174.9; -1e-3: 268.1; -0.1:
    170.3; -0.3: 195.7 W/m². Friction velocity 0.046 to 0.170 m/s over the same set.
  So the five fixed iterations of the Large–Yeager solve (`FixedIterations(5)`, the OMIPSimulations `:ncar`
  default for the ocean interface) have not converged at low wind and a 27 K air–sea difference: the flux moves
  by a factor of three for 0.1 mm/s of wind. This is a forward-model property; the adjoint differentiates it
  exactly. With 1.8 % open water the 250 W/m² jump is the 5 W/m² frazil change seen before. Not tested: whether
  more iterations converge, and how many cells are in this state.
- Forward fix tested on the CPU (user asked): the atmosphere–ocean solve rerun on the step-25 state with other
  settings, sensible heat at the Foxe Basin cell and over the 65 087 wet cells.
  - More iterations alone: δ = 0 converges to 208.166 W/m² by 20–30 iterations (5: 378.6, 6: 155.0, 7: 242.5,
    8: 192.7, 10: 204.0); δ = 1e-5, -1e-3, 0.1 converge too, but δ = 1e-4 and 1e-3 are still irregular at 100
    iterations (94 to 157 W/m²). Whole ocean: 1015 cells change by more than 1 W/m² between iterations 5 and 6
    (104 by more than 10, largest 266) and 502 still do between 50 and 51 (largest 93). Not a fix.
  - Wind-speed floor of 1 or 2 m/s in place of 0.5: this cell converges (it is below the floor, so it no longer
    depends on its wind) but about 480 cells are still unconverged at 50 iterations. Not a fix.
  - Under-relaxation (new scales = (1 - ω) old + ω iterated; session-only override, package untouched): with
    ω = 0.7 or 0.5 the cell converges for every δ, by 10–15 iterations, to a smooth function: 208.166, 208.158,
    208.083, 199.805 W/m² at δ = 0, 1e-4, 1e-3, 0.1, a slope of -83 W/m² per m/s. Whole ocean at ω = 0.7: 308
    cells above 1 W/m² per iteration at 10 iterations, 232 at 50, largest 5.5 to 7 W/m² (ω = 1: 545 and 502,
    largest 98 and 93). With only 5 iterations it is worse than now (3223 cells), so it needs about 10.
  - The 200-odd cells that never settle were not examined (suspect: the stable/unstable switch of the heat
    transfer coefficient at ζ = 0).
- User approved the under-relaxed iteration in the adjoint package and one 1° job. `UnderRelaxedTransferCoefficients`
  (`adjoint/src/ocean_sea_ice_model.jl`, `53a74c3f3`) wraps the Large–Yeager coefficients; its
  `iterate_interface_fluxes` method takes the fraction `relaxation` of each iterate. Config keys
  `atmosphere_ocean_flux_iterations` (5) and `atmosphere_ocean_flux_relaxation` (1) reach it through
  `sea_ice_interface_keywords`; the defaults build the same fluxes as before. CPU: on the step-25 state the
  default reproduces the stored sensible heat to the bit (378.583) and (10, 0.7) gives 208.143, as the session
  override did; a model built with the keys steps twice with finite ice. Submitted Vista 1252846
  `EVP_nz40_7d_relaxed_flux` (config `…frozen_viscosities_relaxed_fluxes_h04`: as 1249669 plus the two keys).
  The forward model differs from the earlier runs, so J will too.
- **Vista 1252846 (63 min, gradient 311.8 s): with the flux iteration converged the needles are gone and the
  finite differences are smooth; the adjoint is now below them.** J 17.9007856 (was 17.9007077), census clean,
  max|g| 1.184e-5 (1249669: 2.151e-4), gᵀd 1.578e-4. Δf at h = 0.4, 0.2, 0.1: 8.722e-5, 4.983e-5, 2.748e-5, so
  Δf/h = 2.18e-4, 2.49e-4, 2.75e-4, rising steadily as h falls; fitted slope 3.07e-4. The adjoint is 57 % of
  Δf/h at 0.1 and 51 % of the fit: MISMATCH, exit FAILED, but for the first time at 1° with EVP the two are the
  same order and the forward response is regular. The shortfall is of the size the stop-gradients could leave
  out (viscosities, CATKE diffusivities, skin guess); not separated. Results not yet copied.
- User approved one job with free drift's derivative in place of frozen viscosities, the rest as 1252846. Config
  `…free_drift_derivative_relaxed_fluxes_h04` (`03eefd747`). The Vista connection had expired; submitted after
  the user logged in again: Vista 1253700 `EVP_nz40_7d_fdd_relaxed`.
- Vista 1253700 (EVP forward, free drift's derivative, frozen mixing, skin guess, flux iterations 10 with relaxation
  0.7): FAILED on tolerance. J 17.9007857, max|g| 1.058e-5, gᵀd 2.978e-4; Δf 5.656e-5, 3.149e-5, 1.970e-5 at h 0.4,
  0.2, 0.1 (Δf/h 1.41e-4, 1.57e-4, 1.97e-4), remainder rates 2.2, 2.8, fitted slope 2.576e-4 (adjoint 13.5 % above).
  Against 1252846's gradient (frozen viscosities): cosine 0.60, norm 2.98e-4 vs 1.58e-4, participation 25,071 vs
  6,522 entries. Results copied to `adjoint/results/…_1253700.jld2` and `…_1252846.jld2`.
- CPU twin along 1253700's gradient (same forward settings), J − J(0) with J(0) = 17.9007670341: h −0.1: −7.79e-6,
  −0.05: −5.69e-6, +0.05: −1.34e-6, +0.1: +1.974e-5 (the GPU's Δf at 0.1 to three digits). Not monotonic: the
  forward response is rough at a few 1e-6 while the linear signal at h 0.1 is 3e-5, and CPU and GPU J(0) differ by
  1.9e-5. Central slopes 1.38e-4 (±0.1) and 4.4e-5 (±0.05). The wind Taylor check on this objective is at the forward
  model's noise floor: neither the 13.5 % nor 1252846's 45 % shortfall is established by it.
- Air temperature instead of wind, CPU twin against 1253700's saved `gradient_air_temperature` (user: test locally).
  Uniform change on all forcing points and slices: J − J(0) = −4.0189e-3 at +0.1 K, +4.1026e-3 at −0.1 K, central
  slope −0.04061 per K; adjoint sum −0.04804 (18 % too large). Smooth response (2 % asymmetry), far above the noise.
  Along the normalized gradient (norm 1.833e-4): +4.040e-5 at +1, −3.398e-5 at −1, central 3.72e-5; adjoint 4.9× too
  large. That gradient is needles: 59 % of ‖g‖² in 10 entries, largest at forcing (269–270, 294) slices 7–8
  (152°E 75°N), then (356–357, 292–293) slices 42–43 and (221, 296) slice 17. Their sum is 3.8e-4, so they do not
  touch the uniform result: an 18 % bulk bias plus spurious point entries, both real.
- 1252846's saved temperature gradient (frozen viscosities) sums to −0.0475 per K against the forward −0.0406
  (17 % too large, as 1253700's 18 %): the bulk bias is not in the ice-momentum treatment.

### 2026-12-21
- Oceananigans PR 6736 (CATKE: keep `Jᵇ`, `Jʳ` finite in land columns; closes our issue 6530), tried on the CPU twin
  (eORCA1 × 40, EVP, relaxed fluxes; our Oceananigans is the fork's `omip-0.119`, unpatched, grid without an active
  cells map). Three steps unpatched: `Jᵇ` and `Jʳ` NaN in 41,473 of 106,560 columns. With the PR's two lines evaluated
  into the session: no NaN, land columns exactly 0, and u, v, T, S, e, η, ice thickness and the wet-column `Jᵇ`, `Jʳ`
  bit-identical to the unpatched run. Not tried under Reactant/Enzyme (needs the fork branch patched and a GPU job).
  CPU result posted as a comment on the PR (user's request); fork left unpatched, since it does not bear on the bias.
- Separating the bulk bias (user: go ahead): Vista 1256375 `EVP_nz40_7d_no_skin_guess`, as 1253700 with
  `frozen_skin_temperature_guess` false and no wind Taylor check (config `…relaxed_fluxes_no_skin_guess`). To compare:
  the sum of its air-temperature gradient against the forward −0.0406 per K (1253700: −0.0480).
- Vista 1256375: COMPLETED (50 min; compile 32.7 min, gradient 313 s). J 17.9007857. Air-temperature gradient sums to
  −0.04816 per K (1253700: −0.04804; forward −0.0406): the skin-temperature stop-gradient is not the bulk bias.
  Same point entries at forcing (269–270, 294–295) and (357, 292–293), now in slices 8 and 43 only (the slice-7 twins
  are gone: top-10 share 45 %, was 59 %; cosine with 1253700's temperature gradient 0.76). Wind gradient: cosine 0.997
  with 1253700's, norm 2.990e-4, max|g| 1.815e-5 (was 1.058e-5). Result copied to `adjoint/results/…_1256375.jld2`.
  Left: frozen mixing, or a term outside the switches.
- User: go ahead. Vista 1256611 `EVP_nz40_7d_live_mixing`: as 1256375 with `frozen_mixing` false (config
  `…relaxed_fluxes_live_mixing`, `ab11b69c`).
- Vista 1256611: COMPLETED (47 min; compile 31.9 min, gradient 317 s), finite. Air-temperature gradient sums to
  −0.04497 per K (frozen mixing −0.04816; forward −0.0406): 10.7 % too large, was 18.6 %. The sum without the 100
  largest entries is the same (−0.04495); cosine with 1256375's temperature gradient 0.97, same point entries.
  Adjoint trace (max per field at steps 96, 80, 64, 48, 32, 16, 0): TKE 124, 65, 180, 181, 325, 1400, 1.46e6;
  temperature 4.0e-3, 7.4e-3, 3.1e-3, 2.1e-3, 1.6e-3, 1.6e-3, 1.7e-2 (frozen: 3.8e-3 … 6.8e-4). Bounded over the
  week but for the first 16 steps, where the TKE adjoint rises 1000× (largest at (88, 242, 32)). Wind gradient: norm
  3.616e-4, max|g| 4.582e-5, participation 1,315 (was 18,350), cosine 0.83 with 1256375's; largest entries are v-wind
  at forcing (582, 278) slices 41–43 (33°W 66°N). Result copied to `adjoint/results/…_1256611.jld2`.
- User: yes. Vista 1256826 `FD_nz40_7d_live_mixing`: free-drift forward (no ice-momentum approximation in the
  adjoint), converged fluxes, mixing differentiated, skin guess off (config
  `sea_ice_free_drift_orca_nz40_7day_relaxed_fluxes_live_mixing`, `0fe2a28d`). Its uniform ±0.1 K forward pair runs
  on the CPU twin.
- Vista 1256826: COMPLETED (44 min; compile 30.1 min, gradient 282 s), finite. J 17.9721572. Air-temperature gradient
  sums to −0.04741 per K (−0.04764 without the 100 largest entries). CPU twin, uniform change, J(0) = 17.9721283818:
  ±0.01 K: 17.9717054076 / 17.9725991405; ±0.1 K: 17.9676710014 / 17.9765922702; ±0.5 K: 17.9499504634 /
  17.9947447992; central slopes −0.04469, −0.04461, −0.04479. Adjoint 6 % too large at every step size, with no
  ice-momentum approximation: of the EVP run's 10.7 %, about 4–5 points are the rheology and about 6 are elsewhere.
- Per-slice sums of the temperature gradient are smooth over the week (−0.66e-3 in slice 1, −0.76e-3 to −1.07e-3
  after); differentiated mixing lowers them about 7 % early and not at all in the last slices. Forward pairs on part
  of the slices (±0.5 K): slices 53–57 central −4.341e-3 vs adjoint −4.477e-3 (3.1 % too large); slices 1–5
  −3.894e-3 vs −4.104e-3 (5.4 %). The excess is there within the last ~10 steps and grows with lead time.
- Free drift's point entries: v-wind at forcing (73–74, 277–278) slice 18 (41°E 66°N), −5.3e-4, 69 % of the wind
  gradient's ‖g‖² in six entries; temperature at (342, 296) slice 35 (168°W 76°N), 3.8e-4, 90 % in ten entries. TKE
  adjoint as in 1256611 (1.36e6 at step 0, 2350 at step 16). Result copied to `adjoint/results/…_1256826.jld2`.
- Where the free-drift excess sits (CPU twin, ±0.5 K on forcing rows ≥ 70°N only, rows 285–320): 17.9601816062 /
  17.9841859451, central −0.02400 per K; adjoint over the same rows −0.02437 (1.5 % too large). By difference the
  rows south of 70°N give forward −0.02079 against adjoint −0.02304 (10.8 % too large). Adjoint by 10° band from
  40°N: −2.5e-3, −8.5e-3, −1.21e-2, −1.77e-2, −6.7e-3. The excess is in the marginal zone and open ocean, where air
  temperature acts through the ocean (cooling, mixing, new ice), not over the pack.
- Bands south of 70°N (CPU twin, ±0.5 K on forcing rows of each band): 60–70°N 17.9665106154 / 17.9778106259,
  central −0.011300 vs adjoint −0.012097 (7.1 % too large); 50–60°N 17.9682856000 / 17.9760655260, −0.007780 vs
  −0.008461 (8.8 %); 40–50°N by difference −0.001710 vs −0.002485 (45 %). Absolute excess per band from 40°N:
  7.7e-4, 6.8e-4, 8.0e-4, then 3.6e-4 north of 70°N: about the same in each band south of 70°N, so the relative
  error is largest at the southern limit of the ice (thin, new ice). No stop-gradient or special rule in the
  adjoint package touches new-ice formation (`ConsolidatedNewIce` only shifts the consolidation thickness); cause
  not found.
- User: yes. Vista 1257435 `TD_nz40_7d_live_mixing`: as 1256826 with thermodynamic-only ice (`sea_ice_dynamics`
  none; config `sea_ice_thermodynamic_orca_nz40_7day_relaxed_fluxes_live_mixing`, `12e76524`). Its forward pairs
  (uniform, ≥ 70°N, 60–70°N, 50–60°N; ±0.5 K) run on the CPU twin.
- Vista 1257435: COMPLETED (44 min; compile 29.8 min, gradient 278 s), finite. J 18.5908383. Thermodynamic-only ice,
  air-temperature gradient against the CPU twin's ±0.5 K pairs (per K; forward values are J(+0.5) − J(−0.5)):
  all rows adjoint −0.12093 vs forward −0.07464; ≥ 70°N −0.06953 vs −0.02910; 60–70°N −0.01985 vs −0.01731 (14.6 %
  too large); 50–60°N −0.02396 vs −0.02163 (10.7 %); 40–50°N −0.00740 vs −0.00659 by difference (12 %). The excess
  south of 70°N stays without ice motion (and is larger): it is the thermodynamic route, not the advection.
  North of 70°N the sum is needles: the 100 largest entries sum to −0.0389, at forcing (516–517, 293–294) slices
  31–36 (70°W 75°N, northern Baffin Bay), largest −0.0179; ‖g‖ 0.0216 with participation 1.9. Wind gradient: v at
  (73–74, 277–278) slice 18 (41°E 66°N, the free-drift run's point) 0.0254, norm 0.0373, participation 3.4. Result
  copied to `adjoint/results/…_1257435.jld2`. Forward runs perturbing the single entry (516, 294, slice 31) started.
- Single entry (516, 294, slice 31), thermodynamic-only CPU twin, J(0) = 18.59082394813246: J − J(0) at δ = 1e-5,
  1e-3, 0.1, 1, −0.1, −1 K: −1.1e-12, −9.1e-11, −9.43e-9, −9.62e-8, +9.38e-9, +9.18e-8. Linear with slope −9.4e-8
  per K over five decades; the adjoint's −0.0179 is spurious at every size (190,000× too large).
- Its source in 1257435's adjoint trace is one ocean column, model (239, 274) = 69.8°W 75.0°N, bottom at 843 m (wet
  from level 18). Max adjoints at steps 96, 80, 64, 48, 32, 16, 0: temperature 1.8e-3, 8e-4, 26, 69, 41, 34, 30;
  salinity 0.05, 3e-3, 244, 650, 378, 314, 272; TKE 3.1, 4.7, 2680, 4690, 2890, 9.2e4, 5.0e7, all at (239, 274),
  levels 18–20; ice h 0.15–0.79 and ℵ 2.3–10.5 at the same cell follow. CPU record of that column, steps 56–80:
  under 1.18 m of ice at 99 % cover, a weakly convecting layer on the bottom, T 0.966, 0.965, 0.941, 0.981 at levels
  18–21, TKE at level 19 flickering 7e-10, 1e-8, 9e-9, 1.7e-7, 6e-9 and 2e-6 at level 20 with κc 0.007–0.026 m²/s,
  tiny negative TKE just above. This is the small-TKE mode of 12-17 (finding 47): diffusivity ∝ √e and wb⁻ / e
  have derivatives ∝ 1/√e and 1/e just above the minimum TKE. `small_tke_gradient_threshold` (`freeze_small_tke!`)
  already exists for it; 1e-5 would cover this column.
- User: yes. Vista 1257624 `TD_nz40_7d_small_tke`: as 1257435 with `small_tke_gradient_threshold` 1e-5 (config
  `sea_ice_thermodynamic_orca_nz40_7day_relaxed_fluxes_small_tke1e-5`, `9cdfa9a1`); forward pairs as for 1257435.
- Vista 1257624 COMPLETED, 74 min (compile 60 min, gradient 279 s), finite; J 18.5908 (forward unchanged).
  Air-temperature sums, adjoint vs forward pairs of the thermodynamic twin (per K): all -0.08393 vs -0.07464
  (12.5 % too large; was 62 %); >=70N -0.03106 vs -0.02910 (6.7 %; was 139 %); 60-70N -0.02033 vs -0.01731
  (17 %); 50-60N -0.02489 vs -0.02163 (15 %); 40-50N -0.00766 vs -0.00659 (16 %). Baffin Bay entry
  (516, 294) slice 31: -9.40e-8 vs forward -9.4e-8, now exact. Adjoint trace: T <= 0.25, S <= 1.2, TKE <= 1.7
  (were 69, 650, 5e7); largest at step 0, columns (201, 246) and (275, 236).
- So the threshold removes the Baffin Bay needles, but not the 15 % bulk excess south of 70N: that is a
  separate term.
- White Sea entry remains and grew: wind v (73-74, 277-278) slice 18 up to -0.0559 (was 0.0254); temperature
  there -7.09e-4, slice-18 sum of the four entries -1.9e-3. Local forward pair at temperature (73, 278) slice 18,
  +-1 K: J - J(0) = -1.42e-6 and -1.23e-6, both negative (central -9.6e-8 per K). The forward has a kink
  there and the adjoint entry is spurious (>= 500x); not the small-TKE mode at threshold 1e-5. Without those
  four entries the 60-70N excess is 6.5 %.
- User: go ahead (local). White Sea columns recorded in the thermodynamic CPU twin, 112 steps. Model cells
  under the forcing entry: (308-309, 267-269), 30-57 m deep, 3-5 wet levels, ice-free at start. Column
  (309, 268) (41.0E 65.9N, 43 m, 4 levels): surface T falls -0.96 -> -1.83 C; first ice at step 45 at the
  consolidation thickness (h 0.05 m, cover 0.04), 0.22 m by step 112; (308, 269) at step 46, (308, 268) at 76.
  During slice 18 (steps 33-38) TKE collapses about 100x: mid-column 2.9e-5 (step 33) -> 9.7e-6 -> 2.4e-6 ->
  6.5e-7 -> 1.6e-7 -> 6e-8 (step 38), kc 1.4e-3 -> 1.3e-6 m2/s; it straddles the 1e-5 threshold, so the
  threshold only partly covers it. In 1257624's trace the global maxima of the u, v, TKE and ku adjoints at
  step 32 sit in (308-309, 268) (u 0.043, TKE 0.20). Reading (mine): the wind entry acts through shear
  production while mixing shuts down days before freeze-up, the same 1/sqrt(e) family at larger TKE, with
  freeze-up timing behind the forward kink.

### 2026-12-22

- User: go ahead (local). 50-60N air temperature +-0.5 K by quarter of the week (16 forcing slices each),
  thermodynamic CPU twin, against 1257624's gradient sums (per K): slices 1-16 forward -0.006023 vs adjoint
  -0.008567 (42 % too large); 17-32 -0.005899 vs -0.006447 (9.3 %); 33-48 -0.006250 vs -0.006328 (1.2 %);
  49-64 -0.003528 vs -0.003544 (0.5 %). Forward quarters sum to -0.02170, band pair gave -0.02163.
- So the bulk excess is not a constant factor: the last two days are right to about 1 %, and the error grows
  with how far back the adjoint is carried (more than four days). That points at a growing mode in the ocean
  adjoint, in line with the trace maxima at step 0, rather than at the flux formulas or the ice thermodynamics.
- User: a spun-up initial state is on TACC, study it and update the records. File (owner ssilvestri, group
  readable): `/work2/09603/ajseth/vista/mysharedirectory/orca_ncar_triad_kskew500_nz100_maxdz100_bgk1e-5_checkpoint_iteration1728000.jld2`,
  4.67 GB, written 12-10. Vista login nodes refuse the Julia container and have no HDF5 tools, so it was copied
  to the Mac (`adjoint/results/spinup/`, git-ignored) and read with JLD2.
  - What it is: an Oceananigans checkpoint of the coupled `omip_simulation(:orca)` run. All clocks (coupled,
    ocean, sea ice, atmosphere, land, radiation) at 108,000 days (295.9 years of 365 days), iteration
    1,728,000, last step 1.5 h. Name tags: NCAR bulk formulae over the ocean, skew diffusivity 500, 100 levels
    with spacing capped at 100 m, background diffusivity 1e-5; `_triad` is not a tag of this branch's
    `scripts/launch.sh` (which writes `_triadcor`), so the launch script that made it is newer or different.
  - Layout: `simulation/model/{ocean,sea_ice}/model/...` with halos of 8: eORCA1 360 x 296, 100 levels
    (arrays 376 x 312 x 116). Ocean: u, v, w, T, S, e, split-explicit free surface (displacement, U, V on
    extended halos, 376 x 732), z-star scalings (`vertical_coordinate`), CATKE fields (kappa_u, kappa_c, kappa_e,
    J_b, previous velocities) and the isopycnal-mixing field; no time-stepper tendencies. Sea ice: h, cover,
    snow thickness, u, v, ice and snow surface temperatures, EVP stresses and work fields, mass fluxes. Also
    51 windowed time averages, 4 output writers, callbacks.
  - State: no NaN. T -2.36 to 34.37 C, S 4.89 to 47.04, mean surface T 14.18 C, max |u| 3.38 m/s. TKE -6.4e-6
    to 0.038; below 1e-5 in 81 % of wet cells, negative in 13,503. Ice: max thickness 8.2 m, cover > 15 % in
    2,309 northern and 10,355 southern cells, snow up to 2.25 m. The ice distribution (northern minimum,
    southern maximum) suggests September; if the run cycles JRA55 1958-2018 the clock lands in September 2009
    of the fifth cycle (my inference, the start date is not in the file).
  - Against the adjoint setup: same horizontal grid; 100 levels against our 40 (70), so it cannot be loaded
    as is: either a 100-level adjoint or a vertical remap of T, S, u, v, e. It carries snow, which the adjoint
    model does not have. NCAR ocean fluxes, skew diffusivity 500 and background 1e-5 differ from the adjoint
    configs (800/800). Nothing loaded into a model yet.
- User: let's do a remap. `adjoint/remap_checkpoint.jl` (config `remap_orca_spinup_nz40`) writes a partial
  snapshot on the adjoint's 40 levels: T, S, e, u, v as thickness-weighted averages over the wet source cells
  each target cell overlaps (below the source's bottom: its deepest wet value), eta and ice thickness, cover
  and surface temperature copied, barotropic U, V summed from the remapped u, v on the target bathymetry.
  Not carried: snow, ice velocities and stresses, CATKE diffusivities (the model recomputes them). The
  driver's new key `remapped_state` lays the file over the model's own initial state (`overlay_state`).
  - The two land masks agree at the surface (65,087 wet cells each); the source's eta equals its z-star
    `eta_n`, so the trimming of its extended halos is right. Source cells are placed at rest (error eta/depth).
  - Output `results/spinup/orca_spinup_iteration1728000_nz40.jld2`, 0.25 GB. After the remap: T -2.25 to
    34.11 C (source -2.36 to 34.37), mean surface T 14.17 C (14.18), max |u| 2.88 m/s (3.38).
  - CPU twin (thermodynamic ice, January 1990 forcing, so the wrong season): loads, northern ice volume
    5.77e3 km3 at the start, 32 steps without NaN; max |u| falls to 1.4 m/s within 4 steps and to 1.2 by
    step 32, eta stays within -1.7 to 1.2 m. Not yet run under Reactant.
  - Date: 108,000 days is 295 years and about 253 days on the real calendar, so the state is near 10 September
    whatever the start year (corrects the cycle-based guess above); the forcing's `start_date` should match.
- User: yes. Remapped file copied to the Vista checkout (`adjoint/results/spinup/`). Vista 1258178
  `TD_nz40_7d_spunup`: as 1257624 (thermodynamic ice, small-TKE threshold 1e-5) from the remapped state, forcing
  from 1990-09-10 (config `sea_ice_thermodynamic_orca_nz40_7day_spun_up_september`, `29b949f4`).
- User: record this and use it for future tests. From now on eORCA1 tests start from the remapped spun-up
  state (`remapped_state` + `start_date` 1990-09-10), on the cluster and in the CPU twin; the January ECCO4
  results above stay as the record of that state and are not rerun.
- Vista 1258178 COMPLETED, 78 min (compile 62.6 min, gradient 280 s), finite, no NaN in any shadow. Northern
  ice volume 7.2592e3 km3 after the week (5.77 at the start; CPU twin 7.25935). Wind max|g| 1.48 (was 0.056
  from the January state), participation 11.
  - The gradient is dominated by the Southern Ocean: air-temperature sum -1.797 per K, of which -1.739 south
    of 40N; >=70N -0.0507, 60-70N -0.0064, 50-60N -1.7e-4. Largest entries at forcing (536-537, 57-58) slices
    6-7 (59W 57.6S): temperature -0.245, wind v -1.48.
  - Adjoint trace: column (229, 65-67), surface levels 36-40: T adjoint 0.0195 at step 64, 15 at 48, 39 at 32,
    68 at 16, 978 at step 0; TKE 0.4 -> 7150; v 0.35 -> 45. North of the equator the maxima stay near 1e-3.
  - Local forward pair from the spun-up state (CPU twin, 1990-09-10 forcing) at temperature (536, 58) slice 6,
    +-1 K: J 7.2593473271528 and 7.2593473271824, slope -1.5e-11 per K against the adjoint's -0.245. Spurious
    by ten orders of magnitude.
  - That column in the twin: ice-free, mixed layer restratifying. Surface T 0.69 -> 2.15 C over the week
    while T below 30 m stays near 0.67; TKE in the top levels 7.5e-5 at step 1, 1e-5 at step 8, 2e-6 at 16,
    1e-7..1e-6 at 32, kc 0.13 -> 0.006 m2/s. Mixing shuts down through the 1e-5 threshold, as in the White Sea
    column, but faster and from higher TKE; the threshold does not cover the part above 1e-5.
  - So: the remapped state runs under Reactant and the adjoint stays finite, but with the objective in the
    north the result is swamped by one collapsing-mixing column in the south. The northern bands have not been
    checked against forward pairs yet.
- **Vista 1241698 `ohc90_smalltke` (90-day June heat content, live mixing, e constant in derivatives below 1e-5; GH200, 1 h 45 min, compile
  60.0 min, gradient 2127 s): the adjoint blows up, so it cannot be scored over the whole window.** J 638.1947 ZJ (frozen run 638.1966), all
  values finite, max|g| 7.2e47 ZJ per m/s. The 1e-5 threshold held for 30 days in the ice-area case, not here.
  - Growth (trace, T adjoint): first at ocean column (252, 245), level 19 (~670 m), 3.2 → 600 from day 84 to day 82; then at (255–257, 249), days 77–73,
    2e4 → 7e7. In the wind gradient these are 37.7°W 63.2°N and 32–33°W 65°N, off southeast Greenland.
  - The end of the window is still usable. Sum of the wind-speed gradient, live ÷ frozen, over the last 8 days (largest wind-gradient entries
    of the same size in both): box 0.81, 26.5–45°N 0.87, 50–65°N 0.55, trade winds 1.00. 26.5–45°N stays clean for the last 16 days: 0.80, the daily
    ratio falling from 0.96 to about 0.7; trade winds 1.01.
  - Same regions and sign as the finite-difference gap (0.37, 0.47, 0.35, ~1), so it points to the frozen mixing. Not shown: these days hold only
    2 % (box) and 7 % (26.5–45°N) of the frozen gradient's sum, and no finite difference covers them alone.
  Scripts and daily sums: `$SCRATCH/ohc_score/{growth,growth2}.py`, `daily.npz`.
- Adjoint movie of 1241698 (`adjoint/papers/figures/heat_content_jra55_orca_nz40_june_small_tke_adjoint.mp4`, made on the Mac with
  `plot_heat_content.jl`'s functions; adjoints clipped at ±1e30 so they fit Float32, free surface on the frozen run's ±20 K scale; no still,
  whose color scale the blow-up wrecks). Largest temperature adjoint (fraction of the added heat kept) on days 90, 83, 82, 75, 59: 0.067, 5.1,
  111, 1.5e5, 1.6e9; past 1e30 by day 29. On 21 June it is the frozen map's pattern with a few cells off Greenland; by 14 June noise covers
  the subpolar gyre and the free-surface adjoint fills the basin.

- **Which CATKE term grows in the Southern Ocean column (local CPU twin, spun-up state, no cluster job).**
  One-step finite-difference Jacobian of column (229, 66), levels 33–40, at step 4 (TKE 3e-5 … 5e-5 in the mixed
  layer, above the 1e-5 threshold): dT/dT up to 2.12 on the diagonal with −0.8 neighbors, dT/dS up to 23 per psu,
  spectral radius of the block 0.99. Face terms there: N² = 6.8e-9, 1.6e-9, −4.6e-12, −1.2e-8 s⁻² at faces 36–39,
  κc ≈ 0.1 m² s⁻¹, Jᵇ = 3.3e-9 m² s⁻³. Face 37 is on the entrainment branch (N² > 0, N² above < 0): ℓᵉ =
  Cᵉ Jᵉ / (w★ N² + Jᵇᵋ) = 20 m beats σ d = 18 m; +1e-6 K at level 37 gives dℓᵉ/dT = −2.6e5 m K⁻¹ and
  dκc/dT = −1420 m² s⁻¹ K⁻¹. Forward growth from a temperature perturbation at level 37, step 4 (max |ΔT|/δ in
  the column, steps 9–12 after): δ = 1e-9 K → 0.75, 0.36, 12.8, 273; δ = 1e-7 K → 0.75, 0.36, 12.9, 275;
  δ = 1e-3 K → 4.3, 5.4, 7.1, 4.4. So the adjoint is the exact derivative, but that derivative holds only for
  perturbations below ~1e-5 K: the N² derivative of the entrainment (and stratification) length diverges as
  N² → 0, through ∂zb, not through TKE, so the small-TKE threshold cannot reach it.
- **Code:** `freeze_weak_stratification!(threshold)` and config key `weak_stratification_gradient_threshold`
  (s⁻²): buoyancy gradients are stored (`materialize_gradients`) and ∂zb is held constant in derivatives where
  |∂zb| < threshold. Config `sea_ice_thermodynamic_orca_nz40_7day_spun_up_september_weak_n2_1e-7`. Not yet run
  under Reactant; stored gradients have not been compiled with sea ice before.
- **Vista 1260660 submitted** (`TD_nz40_7d_weakN2`, gh-dev): the spun-up September config with `weak_stratification_gradient_threshold` 1e-7.
- **Vista 1260660 result: the weak-stratification threshold makes it worse.** COMPLETED 71 min (compile 54.5 min,
  gradient 250 s), stored gradients compile with sea ice, finite, J 7.2592. Wind max|g| 3.0e4 (was 1.48), at
  forcing (537–538, 269–271) slices 9–16 (58°W 62°N); air-temperature sum −3327 per K. Trace: Jᵇ adjoint 175 at
  step 96 (was 6), 7.6e7 at step 64, 2.7e10 at step 32; T adjoint 451 at step 64 in column (217, 265), 4.7e5 at
  step 0 in (234, 246); ice-concentration adjoint 6.6e8 at (232, 270). My reading: holding N² constant where it is
  weak also removes the restoring part of the convective feedback, so other modes grow. Result copied to the Mac
  (`…weak_n2_1e-7_1260660.jld2`).
- **Entrainment length alone (local twin).** With the tracer entrainment coefficient set to zero in the forward
  twin, the same level-37 perturbation of 1e-8 K stays at 0.3–1.6 over 16 steps (273 at step 12 with it); 1e-3 K
  is unchanged (4–10). **Code:** `freeze_entrainment!` / config key `frozen_entrainment`: κc is computed a second
  time with Cᵉc = 0 and its derivative taken from that; κc itself changes by 2e-16 at most in the CPU twin (7,684
  cells on the entrainment branch). Config `…spun_up_september_frozen_entrainment`. Not yet run under Reactant.
- **Vista 1261927 submitted** (`TD_nz40_7d_noentr`, gh-dev): the spun-up September config with `frozen_entrainment`.

### 2026-12-23

- **Vista 1261927 result (`frozen_entrainment`, spun-up September state).** COMPLETED 79 min (compile 61.9 min,
  gradient 279 s), finite, J 7.2592. The Southern Ocean column still leads but is weaker: largest air-temperature
  entry 0.069 at forcing (536–537, 57–58) slice 6 (was −0.245), wind max|g| 0.417 (was 1.48); T adjoint in column
  (229, 65–66) 0.005 (step 64) → 4.3 (48) → 10.8 (32) → 276 (0) (was 0.02 → 15 → 39 → 978). Air-temperature sums
  per K: south of 40°N +0.490 (was −1.739), 40–50°N −7.2e-6, 50–60°N −1.87e-4, 60–70°N −0.006552, ≥70°N −0.05082.
  So the entrainment length is part of that column's growth, not all of it; the growth during steps 48–64 is
  unexplained (my local analysis was at step 4). Result copied to the Mac (`…frozen_entrainment_1261927.jld2`).
- **Northern bands against forward pairs (local twin from the spun-up state, ±0.5 K on all 64 slices).**
  ≥70°N: J 7.234103 / 7.284580, slope −0.05048 per K, adjoint −0.05082 (0.7 %). 60–70°N: J 7.256254 / 7.262484,
  slope −0.006230, adjoint −0.006552 (5.2 %). The northern air-temperature gradient is right; the entries south of
  40°N are spurious (forward slope there was −1.5e-11 per K at the largest entry).
- **The column's later growth (local twin, steps 48–64).** Forward growth from a temperature perturbation at
  step 48, max |ΔT|/δ in column (229, 66): level 36, δ = 1e-8 K → 15 after one step, 507 at step 57, 6.8e4 at
  step 60, 7.6e3 at step 64; level 39, 1e-8 K → 1 until step 56, 905 at step 60; level 36, 1e-3 K → 0.5–4.6
  throughout. Face terms: no entrainment (ℓh = 0 at every face); levels 36–38 are a remnant mixed layer
  (T ≈ 0.65 °C) under a new warm surface layer, with N² at faces 37–38 between −7e-9 and +4e-8 s⁻², changing sign
  from step to step, S² ~ 1e-8…1e-7, Ri crossing the stability function's ramp (0.05 → 0.94 → −0.16 → 0.07), and
  the stratification length w★ / N (1–23 m) below the wall distance. Both are singular in N² there:
  ∂κc/∂N² = −κc / 2N² and ∂σ/∂N² = −0.27 / S².
- **Code:** `weak_stratification_gradient_threshold` now holds weak ∂zb constant only in the derivatives of the
  CATKE diffusivities (inside `compute_closure_fields!`, restored afterwards), no longer in the TKE equation or
  the GM slopes as in Vista 1260660. CPU twin with stored gradients, both options on, 4 steps: κc differs by 4e-8
  at most (of 3), T by 2e-11, ∂zb by 3e-15; 94,806 of 2.23 million faces are below 1e-7 s⁻². Config
  `…spun_up_september_frozen_entrainment_weak_n2_mixing_1e-7`. Not yet run under Reactant.
- **Vista 1264246 submitted** (`TD_nz40_7d_noentr_weakN2`, gh-dev, checkout at `c8ec6088c`): 7-day thermodynamic
  gradient from the spun-up state with `frozen_entrainment` and the narrowed weak-stratification threshold 1e-7.
  Compare against 1261927: T adjoint in column (229, 66), northern bands (forward −0.05048, −0.006230 per K).
- **Vista 1264246: COMPLETED** (72 min; compile 54.9 min, gradient 248 s), finite, J 7.2592. **Worse than
  1261927**: wind max|g| 6.9e3 at forcing (536, 58) slice 6 (was 0.417); largest air-temperature entry 1141 at
  (537, 58) slice 6 (was 0.069); sum south of 40°N −8017 per K (was +0.490). Northern bands: ≥70°N −0.04778
  (forward −0.05048), 60–70°N +0.0345 (forward −0.006230), so the growth now reaches the north. T adjoint in
  column (229, 65–66) at steps 96, 80, 64, 48, 32, 16, 0: 6.7e-4, 8.1e-4, 1.9, 8.7e4, 5.0e4, 3.7e5, 5.2e6
  (1261927: 7.0e-4, 8.1e-4, 0.005, 4.3, 10.8, 19.1, 276). Holding weak N² constant in the diffusivities alone
  amplifies the column as holding it constant everywhere did (1260660): the N² dependence of the diffusivities
  damps the column's tangent rather than driving it. Result copied to `adjoint/results/…_1264246.jld2`.
- **Local tangent runs with replayed fields** (CPU twin, stored gradients; a window of 19 × 19 columns around the
  perturbed one reads chosen fields from an unperturbed run, which is the tangent of a stop-gradient). Growth is
  max|ΔT| / δ in the column, δ = 1e-8 K, 16 steps.
  - Southern Ocean (229, 66) level 36 from step 48: live 15 (1 step) → 6.9e4 (12) → 2.4e5 (16). All CATKE
    diffusivities replayed: 14 → 1.3e4 → 4.5e3, so CATKE is not the driver. All buoyancy gradients replayed: 0.5 →
    0.3. Horizontal gradients only: as live. ∂zb only: 0.67 → 0.31.
  - By consumer of ∂zb (same column): eddy closure and tracer tendencies only 0.48 → 0.31; TKE equation only 15 →
    1.5e5; CATKE diffusivities only 15 → 8.3e3. The growth is the isopycnal slope ∇ₕb / N² in a near-neutral layer.
  - Northern column (217, 265) level 39 from step 64 (where 1260660 grew): live 0.6 → 1.6; ∂zb replayed where
    |∂zb| < 1e-7 everywhere: 6e4 (reproduces 1260660); ∂zb replayed in the TKE equation only: 0.5 → 940; in the eddy
    closure only: 1.5 (as live); in the diffusivities only: 1.4.
  - Near the initial state, (229, 66) level 37 (forcing clock 3 days late by a restore mistake): live 1.2 → 140, eddy
    closure only 0.38 → 0.22.
- **Code:** new `freeze_eddy_stratification!` / config key `frozen_eddy_stratification`: stored ∂zb is constant in
  the derivatives of the tracer tendencies and of every closure but CATKE; CATKE's diffusivities and TKE equation
  keep the differentiated ∂zb. CPU twin from a step-4 snapshot, 4 steps: T and κc identical with the flag on; with
  `frozen_entrainment` too, T differs by 2e-11 and κc by 2e-8. Config
  `…spun_up_september_frozen_entrainment_eddy_stratification`. Not yet run under Reactant.
- Open, seen in passing: two 4-step CPU runs restored from the iteration-0 overlay state differ (T by 0.09–0.3 K
  somewhere, alternating between two outcomes); runs restored from a mid-run snapshot repeat exactly. Not examined;
  the local forward pairs start from that overlay.
- Advisor report `adjoint/papers/omip_adjoint_spurious_sensitivities_advisor_report_20261223.tex` (4 pages; follows
  the 12-18 report): the air-temperature band check, the four sources of spurious sensitivity (flux iteration, small
  TKE, entrainment length, isopycnal slope), bulk accuracy by lead time, the spun-up state, the replayed-field
  tangent tests, EVP status.

### 2026-12-24

- Vista checkout pulled to `3f923a65c`. Submitted Vista 1268849 (`TD_nz40_7d_eddyN2`, gh-dev, 2 h): config
  `sea_ice_thermodynamic_orca_nz40_7day_spun_up_september_frozen_entrainment_eddy_stratification`, the first
  Reactant run of `frozen_eddy_stratification`. Compare against 1261927: Southern Ocean column (229, 66) and the
  northern bands (forward −0.05048, −0.006230).
- Vista 1268849 COMPLETED in 72 min (compile 54.7 min, gradient 252 s), finite, J 7.2592. The Southern Ocean
  growth is gone: T adjoint maxima at steps 96, 80, 64, 48, 32, 16, 0 are 6.9e-4, 8.4e-4, 6.4e-3, 5.0e-4, 4.1e-4,
  3.6e-4, 3.2e-4, all in northern columns (1261927: 7.0e-4, 8.1e-4, 5.1e-3, 4.3, 10.8, 19.1, 276 in column
  (229, 65–66)). Wind max|g| 6.8e-5 at forcing (495, 279) (was 0.417 at (536, 58)); largest air-T entry 3.6e-4 at
  (464, 318) (was 0.069 at (536, 58)); largest air-T entry south of the equator 2.1e-9; sum south of 40°N 2.2e-6
  (was 0.490).
- Northern bands moved away from the forward pairs: ≥70°N −0.05423 (forward −0.05048, 7.4 % apart; 1261927 was
  0.7 %), 60–70°N −0.007123 (forward −0.006230, 14 %; was 5.2 %). Not explained. Candidates: real sensitivity
  through the isopycnal slopes that the option drops, or error in the forward pairs, which start from the overlay
  state whose runs do not repeat exactly.

### 2026-12-25

- Advisor report `adjoint/papers/omip_adjoint_animation_configuration_advisor_report_20261225.tex` (user's request): the
  configuration behind `adjoint_animation_…_spunup5_uv028_noslip_100m.mp4`. The run is Vista 1206992
  (`…_uv028_noslip_levels.json`; the plot config's comment names 1205555, the first run of the same settings, which
  saved no 100 m level). Config stored in the result file equals the repository's. New from the saved snapshots, no
  new runs: temperature-adjoint norm per meter of thickness is 5.9 (day 0) and 15 (day 60) times larger at 1004 m than
  at 98.5 m. Figure `papers/figures/adjoint_stills_…_uv028_noslip_100m.png` (one-off script, not kept).
- User: which stable 90-day adjoint can run from the spun-up state with as much physics as possible? Assessment:
  - No run so far combines sea ice, the spun-up state and more than 7 days. Bounded 90-day adjoints exist only for
    ocean-only models with frozen mixing and buoyancy gradients; the one 90-day run with live mixing (1241698, small-TKE
    threshold alone) blew up, but predates `frozen_entrainment` and `frozen_eddy_stratification`.
  - **Correction to the 1268849 entry (12-24): one adjoint still grows there.** The ice-concentration adjoint goes
    1.1e-2 (step 96), 0.16 (64), 12 (48), 147 (32), 538 (16), 4.0e4 (0), the same in 1261927 and 1258178, in single cells
    at the ice edge: (266, 260), 20°W 71.6°N, then (232, 270), 73°W 71.4°N. These cells hold a vanishing ice fraction in
    the remapped state (ℵ = 7.9e-10 and 1.4e-11; 816 cells have ℵ from 1e-12 to 1e-2), where the state (h, ℵ) is singular:
    h = V / ℵ. At step 0 ℵ ∂J/∂ℵ is 5e-7 (10³ km³). It does not show in the forcing gradients: within a cell of the two
    points air temperature is ≤ 2.1e-6 and wind ≤ 8.2e-6 (99th percentile north of 60°N 1.2e-6 and 3.3e-6; maxima 3.6e-4
    and 6.8e-5, elsewhere). No change made; read the ℵ trace weighted by ℵ.
  - New configs `sea_ice_evp_orca_nz40_90day_spun_up_september_{live,frozen}_mixing` and the forward run
    `health_sea_ice_evp_orca_nz40_90day_spun_up_september`: 1440 steps from 1990-09-10, EVP ice (cap 2000, constant 4π²),
    shortwave penetration and salinity restoring (1/6 m/day), neither used with ice before. `forward_health.jl` takes
    `remapped_state` and the ice keywords.
  - CPU dry run of that forward configuration (4 steps, 16 forcing slices): builds, finite, northern ice volume 5.766 →
    5.781 ×10³ km³, max |u| 2.88 → 1.33 m/s, vertical CFL 1.97 in the remapped state and 0.18 after 4 steps. Not yet run
    under Reactant or for 90 days; no jobs submitted.
- User: yes, commit; first run an ocean-only adjoint from the spun-up state. The three ice runs above wait.
  - Config `jra55_orca_nz40_90day_spun_up_september_live_mixing`: 90 days, last 30 days' mean AMOC, JRA55 with Large and
    Yeager fluxes (10 iterations, relaxation 0.7), shortwave penetration, salinity restoring; CATKE differentiated with the
    stop-gradients of 1268849.
  - Code: `overlay_state` accepts a state without sea ice; the ocean-only `:ncar` path takes the flux iteration keywords
    (`interface_keywords`, was `sea_ice_interface_keywords`), defaults unchanged. CPU twin, 2 steps: finite, AMOC 11.81 →
    11.67 Sv.
- Vista 1271449 submitted (`ocean_nz40_90d_live`, gh, 4 h, ADCIRC, `c4ab706e8`): the ocean-only 90-day gradient. Read the
  AMOC, max|g|, and the trace (T, S, e, u) by day: where and at what lead the adjoint grows, if it does.
- User: go ahead with two of the three ice runs beside it. Vista 1271735 (`EVP_nz40_90d_health`, gh-dev, 2 h: the 90-day
  forward trajectory with EVP ice) and 1271736 (`EVP_nz40_90d_frozen`, gh, 5 h: the frozen-mixing ice-volume gradient)
  submitted, ADCIRC, `c4ab706e8`. The live-mixing ice gradient waits for 1271449.

### 2026-12-25

- Forward-pair repeatability (CPU twin, spun-up state, 112 steps, stored buoyancy gradients): three unperturbed
  runs, each on a freshly built model, give J = 7.259388077797862 with every digit identical. The non-repeating
  runs seen on 12-23 were restores onto an already-stepped model, not fresh builds, so the band pairs are not
  affected. The pair midpoints (7.259342 for ≥70°N, 7.259369 for 60–70°N) sit within 5e-5 of the baseline, so
  ±0.5 K is in the linear range. The forward slopes −0.05048 and −0.006230 stand; the 7.4 % and 14 % shifts in
  1268849 are sensitivity through the isopycnal slopes that `frozen_eddy_stratification` drops everywhere.
- Replayed-field test of a thresholded eddy-closure freeze (CPU twin, session-only override of
  `with_constant_stratification`: in a 19×19-column window the eddy closure and tracer tendencies read the
  unperturbed ∂z_b where it is below a threshold, the live one elsewhere; δ = 1e-8 K; growth at steps 1, 4, 8, 12,
  16). South (229, 66) level 36 from step 48: live 15, 23, 5.4, 6.9e4, 2.4e5; no threshold 0.49, 1.1, 0.45, 0.45,
  0.31; thresholds 1e-5 and 1e-6 the same; 1e-7 gives 0.48, 1.1, 0.42, 0.42, 0.28. North (217, 265) level 39 from
  step 64: 0.63, 1.6, 1.6, 1.5, 1.5 in every case. So holding ∂z_b constant only where ∂z_b < 1e-7 s⁻² removes the
  southern growth locally. Whether it brings the northern bands back to the forward slopes is not tested; that
  needs a GPU run.
- `freeze_eddy_stratification!` takes a `threshold` keyword: ∂zb is held constant in the eddy closure and tracer
  tendencies only where it is below the threshold (default: everywhere). Config key
  `weak_stratification_gradient_threshold` now sets that threshold; its two CATKE uses (failed in 1260660 and
  1264246), `freeze_weak_stratification!` and their two configs are removed. CPU check, 4 steps from the spun-up
  state on fresh models: T differs from the plain run by 4.1e-11 K with the option on, with or without the
  threshold (the frozen-entrainment rounding seen before). 68 % of the stored ∂zb values, land and halos included,
  are below 1e-7 s⁻².
- New config `sea_ice_thermodynamic_orca_nz40_7day_spun_up_september_frozen_entrainment_eddy_stratification_below_1e-7`.
- Vista checkout pulled to `6af4fac99`. Submitted Vista 1271821 (`TD_nz40_7d_eddyN2_1e-7`, gh-dev, 2 h) with the
  new config. Compare against 1268849 and 1261927: Southern Ocean column (229, 66) and the northern bands (forward
  −0.05048, −0.006230).
- **Vista 1271735 (90-day forward, EVP ice, spun-up September state): finite to day 90, but under January forcing.**
  43.5 min, 1440 steps in 10.4 min. T −2.3 to 31.6 °C, vertical CFL ≤ 0.27 after day 0, ice thickness ≤ 8.2 m, AMOC
  (daily) 9.9 ± 5.0 Sv. Season wrong: southern ice 15.6 → 3.5 (day 70) → 4.2 × 10³ km³, i.e. a minimum in mid March;
  20–40°N cools 3 °C in 10 days.
- **Cause: `RepeatYearJRA55` series ignore their dates.** `set!` (`JRA55_field_time_series.jl`) used the series' time
  indices as record numbers of the file, so every window read from 1 January. Asked for 1990-09-10, T and u equal the
  1 January record exactly and differ from the 10 September one by up to 58 K and 29 m/s. Upstream `main` has it too.
  Affected: every run with the repeat year and `start_date` 1990-09-10 (1258178, 1260660, 1261927, 1264246, 1268849,
  1271735, 1271821 and their CPU twins). Adjoint–forward comparisons there are consistent (both sides January); their
  season, maps and values are not September's. The advisor report of 12-23 says "forcing from 10 September".
  January starts and `multi_year` runs are not affected.
- Fix: record numbers looked up from `metadata.dates`; the wrap point is where they decrease. Test added. CPU: the
  10 September request returns that record exactly; repeat-year part of `test_jra55.jl` 36/36 (multi-year and land parts
  not run). Vista 1271449 and 1271736 held (`scontrol hold`) until the fix is on the checkout.

### 2026-12-26

- Vista 1271821 COMPLETED in 69 min (compile 54.7 min, gradient 254 s), finite, J 7.2592. Threshold 1e-7 s⁻² on
  the eddy-closure freeze keeps the Southern Ocean clean and restores the northern bands:
  - T adjoint maxima at steps 96, 80, 64, 48, 32, 16, 0: 6.7e-4, 8.1e-4, 6.6e-3, 5.0e-4, 3.8e-4, 3.4e-4, 3.1e-4, all
    in northern columns (as 1268849).
  - Wind max|g| 7.0e-5 at forcing (495, 279); largest air-T entry 3.4e-4 at (464, 318); largest south of the
    equator 1.9e-9; sum south of 40°N 1.0e-6.
  - ≥70°N −0.05069 (forward −0.05048, 0.4 %; 1268849 7.4 %, 1261927 0.7 %); 60–70°N −0.006590 (forward −0.006230,
    5.8 %; 1268849 14 %, 1261927 5.2 %).
  So the sensitivity dropped in 1268849 sat in cells with ∂zb above 1e-7 s⁻². The remaining 5.8 % in 60–70°N is the
  same size as before the eddy-closure option and is not explained.
- User: go ahead. JRA55 date fix committed and pushed (`00dce34f2`), Vista checkout on it. Vista 1272593
  (`EVP_nz40_90d_health`, gh-dev, 2 h) repeats the 90-day forward run with September forcing; 1271449 and 1271736
  released, so they run on the fix. The January-forced file is kept as `…_january_forcing_1271735.jld2`.
- **Vista 1272593 (the 90-day forward run again, September forcing): COMPLETED in 41 min, finite, season right, one
  coastal cell going unstable on day 90.** Northern ice 5.77 → 14.19 × 10³ km³, extent 5.4 → 13.0 × 10⁶ km²; southern ice
  peaks at 15.98 near day 20, then 6.89 on day 90 (extent 19.2 → 11.9). 20–40°N cools 26.4 → 21.9 °C. T −2.3 to 34.1 °C,
  ice thickness ≤ 8.2 m, AMOC (daily) 8.7 ± 4.0 Sv, last 30 days 10.6.
  - Day 90: |u| 4.0 m/s and η +1.82 m in cell (290, 253), 11.2°E 65.1°N (land to the east, not wet at 98 m), with
    neighbors at η −0.9 m; on day 89 the cell was at rest. JRA55 wind there ≤ 12 m/s on day 90, so not a storm. The only
    other cell more than 0.5 m off its neighbors in any daily snapshot is at 167.3°W 65.3°N (Bering Strait) on day 71, which
    recovered. Not in the January-forced run. Daily output cannot show whether it grows or recovers.
- **Vista 1271736: the first 90-day adjoint with sea ice dynamics, from the spun-up September state, is bounded.** EVP
  forward with free drift's derivative, frozen mixing and buoyancy gradients, September forcing; 101 min (compile 31.0,
  gradient 44.7). J 14.1911 × 10³ km³ (1272593: 14.19), 0 of 18 shadows non-finite.
  - Trace, day 89 → 0: T max 6.2e-4 → 4.7e-4, S 1.2e-4 → 2.4e-3, u 1.5e-4 → 4.0e-4 (peak 9.7e-4), η ≤ 1.0e-3, ice h
    8.7e-3 → 2.4e-3, ice u, v ≤ 7.2e-4. No exponential growth in any field.
  - Ice-concentration adjoint: above 0.5 on 26 of 91 days in single cells (largest 1.2e2, day 84), falling back each time.
  - Forcing: wind max|g| 4.1e-4 at 7°W 77.3°N, day 59.88; air T +1.1e-3 and −6.0e-4 at 99°E 82.4°N, days 89.62 and
    89.50; 99.99 % of the non-zero entries are below 2.8e-6 and 8.7e-7, so these are isolated needles. The unstable
    forward cell off Norway has ≤ 1.5e-7. Air-T sums: ≥70°N −0.220, 60–70°N −0.067, 40–60°N −0.034, south of 40°N 4e-5.
  - Not compared with forward perturbations. Frozen mixing and free drift's derivative are approximations.
- Vista 1271449 (ocean only) started 08:28 with its original config: `frozen_eddy_stratification` everywhere, no threshold.
- **Vista 1271449: the ocean-only 90-day adjoint with live CATKE mixing, from the spun-up September state, is bounded.**
  120 min (compile 57.1, gradient 41.4). J (AMOC, last 30 days) 11.0436 Sv, 0 of 14 shadows non-finite. Derivative
  options: `frozen_entrainment`, `frozen_eddy_stratification` (everywhere), small-TKE threshold 1e-5.
  - Trace maxima at days 89, 60, 30, 0: T 41, 93, 47, 32; S 180, 480, 200, 170; u 35, 27, 4.6, 2.9; η 1.7, 3.3, 0.87,
    0.63. They build up to day 60, while the 30-day mean still feeds the adjoint, then decay. T never grows tenfold in a
    day after day 89.
  - TKE adjoint: single-cell bursts up to 3.0e4 (e.g. 7.8e3 on day 20 at (242, 155, 31)) that fall back.
  - Wind max|g| 4.8e-4 Sv per m/s, near 76°W 30°N, days 48–53; 99.99 % of the non-zero entries below 2.3e-5.
  - 1241698 (small-TKE threshold alone, heat content, another state and window) reached 7e47. Which of the differences
    bounds this one is not separated. Not compared with forward perturbations.
- User: go ahead. The live-mixing EVP configuration now has `weak_stratification_gradient_threshold` 1e-7 (`aa8d4d3b4`,
  pushed, on Vista). **Vista 1273667** (`EVP_nz40_90d_live`, gh, 5 h) submitted.
- Figures and movies of 1272593, 1271736 and 1271449 (`papers/figures/*spun_up_september*`, new `configs/plot_*`).
  `plot_adjoint_animation.jl` and `plot_sea_ice_window.jl` take `color_quantile`: single-cell spikes set the color range
  (ice-concentration adjoint max 2.9e-8 against a 99.9th percentile of 4.7e-12 per m²); 0.999 in these configs.
  - 1271736: 24 % of the wind gradient's squared norm sits in one 3-hourly slice (day 59.875), 74 % of that in one forcing
    cell. In the sum over the window that slice is ~1 % (u 7.8e-4 of −7.8e-2, v 7.4e-4 of 4.5e-2).
  - 1271449: patch of large surface T adjoint off Norway (13.4°E 71.1°N: 92 % of the 68–74°N Atlantic squared norm on day
    75), fading and spreading to day 0. Not explained.
- `fd_regions` takes `warming` (K): a uniform air-temperature change (`air_temperature_direction`). Config
  `…_fd_arctic_warming.json`: ±1 K north of 70°N over the 90 days; 1271736 predicts −0.220 × 10³ km³ per K. Direction
  checked on the Mac against that gradient; the scan itself has not run before.
- User: go ahead. Committed and pushed (`d36ccd217`), Vista updated after 1273667 had started (15:08, code already loaded).
  **Vista 1274073** (`EVP_nz40_90d_fd_T`, gh, 3 h, ADCIRC) submitted: the ±1 K Arctic check.
- **Vista 1273667 (EVP ice, live mixing, stratification threshold 1e-7): finite, but the ocean adjoint grows in single
  cells and the gradient before about day 27 is not usable.** 129 min (compile 56.9, gradient 46.7), J 14.1911, 0 of 18
  shadows non-finite, wind max|g| 0.44 × 10³ km³ per m/s (frozen mixing, 1271736: 4.1e-4).
  - Trace, going back in time: 70.3°S 23°E near 200–240 m, days 56–50 (T to 0.18, S to 4.6; falls back to ~4e-3 and
    ~3e-2); **45.7°N 47.4°W near 108 m, days 26–23 (T 4e-3 → 6e4, S → 2.7e5)**, then T ~30–100 down to day 0; ice h up to
    1.6 at 76.6°S 166°E from day 15. Frozen mixing: T ≤ 7e-4 throughout.
  - Differences from the bounded ocean-only run 1271449: the threshold (there ∂zb is constant everywhere), sea ice, the
    objective. In the forward run the smallest N² of the Newfoundland column is 3.9e-7 to 7e-7 s⁻² on days 20–30 (daily
    states), so the threshold never acts there and the eddy closure's 1 / N² derivatives stay live. Suspected, not tested.
    The 7-day check of the threshold (1271821) was too short to show this.
  - Air T north of 70°N: −0.2166 × 10³ km³ per K, frozen mixing −0.2202. The totals agree by compensation: days 0–27
    −0.082 / −0.057, 27–60 −0.0735 / −0.0737, 60–90 −0.061 / −0.090. So 1274073 cannot validate this gradient's early part.
  - Figure `adjoint_trace_…_live_mixing.png`. Config `…_live_mixing_frozen_eddy_stratification.json` (no threshold,
    otherwise the same) written, not submitted.
- User: yes. Pushed (`696dec755`), Vista updated after 1274073 had started (18:03, model already built). **Vista 1274459**
  (`EVP_nz40_90d_eddyN2`, gh, 5 h, ADCIRC) submitted: `…_live_mixing_frozen_eddy_stratification.json`.
- **Vista 1274073: the frozen-mixing 90-day EVP gradient agrees with forward runs to 2.3 % for uniform Arctic warming.**
  46 min (compile 7.9, about 2.6 min per 90-day run). J 14.19116; air ±1 K north of 70°N over the window: −0.21363 (+1 K),
  +0.21645 (−1 K), central −0.2150 × 10³ km³ per K against gᵀd −0.2202 (1271736). The two one-sided changes differ by
  1.3 %, so the response is close to linear at 1 K. Repeat of the primal: |ΔJ| 0; J against the saved gradient's 2.4e-6.
  - First check of a 90-day gradient. One direction, a sum over 36 forcing rows and 721 slices: says nothing about winds
    or about single-cell entries. 1273667's −0.2166 is closer still, but by compensation (above), so not a validation.
- **Vista 1274459 (EVP ice, live CATKE mixing, ∂zb constant everywhere in the eddy closure's derivatives): bounded, the
  first such 90-day gradient with sea ice; a few single-cell spikes remain.** 131 min (compile 58.7, gradient 46.8),
  J 14.1911, 0 of 18 shadows non-finite. Only the threshold differs from 1273667.
  - The Newfoundland growth is gone: T max 4.6e-3 on day 23 (6.0e4 with the threshold), 4.3e-3 on day 0 (31). So the
    eddy closure's stratification derivatives above 1e-7 s⁻² caused it.
  - Still there, as in 1273667: the burst at 70.3°S 23°E, days 56–50 (T 0.25, S 6.3; falls back). Smaller bursts near
    65°S 0–4°E, days 10–0 (T ≤ 0.03, S ≤ 0.8). Day 0 T is about 9 times frozen mixing's.
  - Wind max|g| 7.3e-3 at 66°S 64°E, day 43.25 (one cell; 95 % of the u gradient's squared norm); frozen mixing 4.1e-4.
    Window-summed winds north of 60°N against frozen mixing: cosine 0.94 (u), 0.87 (v); over the globe 0.62, 0.63.
  - **Air T north of 70°N −0.1947 × 10³ km³ per K, 9.4 % short of the forward runs' −0.2150 (1274073).** Two forcing cells
    at 76°N 4.5°W, days 76.5–76.9, contribute +0.0221 (frozen mixing −2e-7); without them −0.2168 (0.8 % too large).
    Leaving them out is after the fact; whether the spike is false is not tested. 60–70°N: −0.0668 (frozen −0.0667).
  - Config `…_fd_greenland_sea_spike.json`: ±1 K in those two cells, and 60–70°N over the window. Region checked on the
    Mac (2 cells × 4 slices). Not submitted. Trace figure `adjoint_trace_…_live_mixing_frozen_eddy_stratification.png`.
- User: yes. Pushed (`1b29085d9`), Vista updated (no other job queued). **Vista 1275256** (`EVP_nz40_90d_fd_spike`, gh, 3 h,
  ADCIRC) submitted: `…_fd_greenland_sea_spike.json`.
- **Vista 1275256: the Greenland Sea spike of the live-mixing gradient is false.** 53 min; J 14.19116, repeat |ΔJ| 0.
  - Two cells at 76°N 4.5°W, days 76.5–76.9, air ±1 K: −7.9e-6 (+1 K), +7.1e-7 (−1 K), central −4.3e-6 × 10³ km³ per K.
    Live mixing (1274459) predicts +0.0221, about 5000 times larger and of the other sign; frozen mixing (1271736) −2.1e-7.
    The two sides differ by a factor of 11, so this does not verify the frozen value either, only that the response is tiny.
  - With the forward response in place of the spike, live mixing's air T north of 70°N is −0.2168, 0.8 % from the forward
    runs' −0.2150 (1274073); the 9.4 % gap was the spike.
  - 60–70°N, ±1 K over the window: −0.06771, +0.06816, central −0.06794. Live −0.0668 (1.7 % small), frozen −0.0667 (1.8 %).
  - Not tested: winds, the 66°S 64°E wind cell, the 70.3°S 23°E burst, and which mixing derivative makes the spike.
  - From the saved 1274459 trace: the spike is also in the ice thickness adjoint, 2.8e-2 at 76.0°N 5.5°W on day 76 (at most
    3.2e-3 anywhere on day 77), and in the winds of the same two cells (v +2.4e-3, u −8.9e-4). It enters within a day.
    Candidate, not tested: the surface buoyancy flux in CATKE (`frozen_convective_flux`, off here). It had no effect alone on
    the 2° Flemish Cap mode (1190022), but that was a different mode, at 130 m.
- User: yes. Pushed (`2beb78ac2`), Vista updated (queue empty). **Vista 1278454** (`EVP_nz40_90d_convflux`, gh, 5 h, ADCIRC)
  submitted: 1274459 with `frozen_convective_flux` and the adjoint recorded every step
  (`…_frozen_eddy_stratification_frozen_convective_flux.json`).
- **Vista 1278454 (1274459 with CATKE's averaged surface buoyancy flux constant in derivatives): bounded, the three known
  spots are gone, new small spikes appear elsewhere.** 163 min (compile 38.3, gradient 99.7 with the adjoint recorded every
  step), J 14.1913 (1274459: 14.1911), 0 of 18 shadows non-finite. Wind max|g| 5.7e-4 (7.3e-3).
  - Gone: 76°N 4.5°W (air T −2.2e-7, was +0.0221), 66°S 64°E, 70.3°S 23°E. Day 0 T max 4.9e-4 (frozen mixing 4.7e-4, was 4.3e-3).
  - New, not checked with forward runs: 74°N 127°W days 70.8–70.9 (air T +0.0045, v −0.0013), first in the ice's top surface
    temperature, not in an ocean field; 72°N 74°W days 39–39.8 (S to 1.6, u to 0.67 at day 39.7, about ×20 per step, levels
    37–38, falls back). Forwards of separately compiled runs differ by 1e-5 in J, and spikes have moved with such changes
    before (1190022), so one run does not show that the flux caused the old ones.
  - Air T north of 70°N −0.2143 (forward −0.2150), but +0.0045 of that is the new spike; without it −0.2188 (1.8 % too large;
    frozen mixing 2.4 %). 60–70°N −0.0668 (forward −0.0679).
  - **Winds: frozen and live mixing disagree broadly, not in spikes.** Sums over 90 days, 10³ km³ per m/s, this run / 1274459 /
    frozen mixing: u north of 70°N −0.0667 / −0.0633 / −0.0970 (the 300 largest entries of the difference carry 2 % of it);
    v north of 70°N, 30°W–60°E +0.0440 / +0.0478 / +0.0211. No forward run has checked a 90-day wind gradient.
  - Config `…_fd_arctic_winds.json`: 10-m wind ±1 m/s over the window, eastward north of 70°N (22400 forcing cells) and
    northward north of 70°N, 30°W–60°E (5600 cells), through `fd_directions` files `results/direction_*_90day.jld2` (ones on
    those cells in all 721 slices; not in git). Predicted per m/s, 1278454 / 1274459 / frozen mixing: −0.0668 / −0.0635 /
    −0.0972 and +0.0440 / +0.0478 / +0.0212.
- User: yes. Pushed (`d2b76cd0a`), direction files copied (checksums match), Vista updated (queue empty). **Vista 1279887**
  (`EVP_nz40_90d_fd_winds`, gh, 3 h, ADCIRC) submitted: `…_fd_arctic_winds.json`.
- **Vista 1279887: for Arctic winds live mixing is closer to the forward runs than frozen mixing, but still 18–40 % off; the
  forward run with 1 m/s more eastward wind north of 70°N ends in NaN.** 55 min, J 14.19116, repeat |ΔJ| 0.
  10³ km³ per m/s, forward | 1278454 / 1274459 / frozen mixing (1271736):
  - Northward, north of 70°N, 30°W–60°E: +0.0532 (+1), −0.0632 (−1), central +0.0582 | +0.0440 (24 % small) / +0.0478 (18 %
    small) / +0.0212 (64 % small). The two sides differ by 17 % of the mean.
  - Eastward, north of 70°N: +1 m/s NaN, −1 m/s +0.0478, so no central difference. One-sided −0.0478 | −0.0668 (40 % large)
    / −0.0635 (33 % large) / −0.0972 (103 % large).
  - Open: where and when the +1 m/s run fails (not recorded); whether the 18–40 % is curvature at 1 m/s or an error of the
    gradients. All three use the free-drift derivative for EVP ice, an approximation that acts on the winds (not tested here).
- User: yes, and plots and movies. Pushed (`6145e79a7`), Vista updated (queue empty). **Vista 1280289**
  (`EVP_nz40_90d_fd_winds_small`, gh, 3 h, ADCIRC) submitted: the same two directions at ±0.5 and ±0.25 m/s
  (`…_fd_arctic_winds_small_steps.json`).
- Figures of 1278454 (configs `plot_{sea_ice_window_evp,forcing_sea_ice_evp,adjoint_trace_sea_ice_evp}_…_frozen_convective_flux.json`):
  movies and stills at 5, 99, 193, 494 and 1004 m, forcing maps against frozen mixing, adjoint trace. `plot_forcing_sensitivity.jl`
  takes `wind_limit` and `temperature_limit`, so rows with a spike can share a color range with rows without.
- **Vista 1280289: the wind gap is an error of the gradients, not curvature at 1 m/s.** 64 min, J 14.19116, repeat |ΔJ| 0, all
  eight runs finite. Central differences, 10³ km³ per m/s, at ±1 / ±0.5 / ±0.25 m/s | 1278454 / 1274459 / frozen mixing against ±0.25:
  - Northward, north of 70°N, 30°W–60°E: +0.0582 / +0.0586 / +0.0589 | +0.0440 (25 % small) / +0.0478 (19 % small) / +0.0212
    (64 % small). Halving the step moves the forward slope by under 1 %.
  - Eastward, north of 70°N: none (NaN) / −0.0541 / −0.0557 | −0.0668 (20 % large) / −0.0635 (14 % large) / −0.0972 (74 % large).
    +1 m/s ended in NaN (1279887), +0.5 does not.
  - Cause not separated. All three gradients use `free_drift_derivative`; the live-mixing ones also hold the eddy stratification
    constant, and holding the convective flux constant moves both directions 5–6 points further off. Not tried at 90 days:
    `frozen_ice_viscosities` (the EVP subcycle's own derivative), bounded over 7 days with relaxed fluxes (1252846).
  - Figure: `plot_fd_steps.jl` with `configs/plot_fd_steps_…_arctic_winds.json`. Both fd results copied to the Mac.
- User: yes. Config `…_live_mixing_frozen_eddy_stratification_frozen_convective_flux_frozen_viscosities.json`: 1278454 with
  `frozen_ice_viscosities` in place of `free_drift_derivative`. To compare with the forward slopes of 1280289 (+0.0589
  northward, −0.0557 eastward per m/s); no new forward runs. 4 h limit (1278454 took 163 min).
- Pushed (`240e5ce36`), Vista updated (queue empty). **Vista 1280812** (`EVP_nz40_90d_frozen_visc`, gh, 4 h, ADCIRC) submitted.
- Advisor report `adjoint/papers/omip_adjoint_sea_ice_90day_advisor_report_20261227.tex` (user's request, 7 pages): the 90-day EVP
  gradients, their forward checks and the wind error; corrects the 12-23 report's forcing date. New in it, from saved gradients:
  30°W–15°E carries −0.083 of the eastward −0.067 and +0.035 of the northward +0.044 (1278454); days 60–90 hold 81 % and 61 % of
  the frozen–live difference. Figure config `plot_adjoint_trace_…_five_gradients.json` (four when first written). Written before 1280812's result.
- Date of the spun-up state (user: the run started from 1959, the checkpoint is at year 295). 108,000 days after 1 January 1959 (day
  and month assumed) is 11 September on the calendar, or 7–9 September of the forcing year when the forcing repeats from 1959 to
  the end of 2017 or 2018. So `start_date` 1990-09-10 has the right season; 1990 is only the repeat-year forcing's year. The report says so now.
- User: remove `adjoint/papers/` from the fork's history. The eight `ajs/*` branches were rewritten without that folder and force-pushed
  (398 commits changed, 9 that held nothing else dropped); all other files are identical. Commit ids from 2026-11-10 on that appear in
  earlier entries are the old ones; old → new is in `commit-map.txt` of the Mac backup `~/NumericalEarth-history-backup-20261227`.
  The folder stays on disk, listed in `.git/info/exclude`. The Vista checkout moves to the new history after 1280812.
- **Vista 1280812 (1278454 with `frozen_ice_viscosities` in place of `free_drift_derivative`): bounded over 90 days, smaller spikes; the
  eastward wind error falls from 20 to 8 %, the northward one stays at 25 %.** 161 min (gradient 99.6), J 14.1911, 0 of 18 shadows
  non-finite. 10³ km³ per m/s or per K, forward | this run / 1278454:
  - Northward, north of 70°N, 30°W–60°E: +0.0589 | +0.0443 (25 % small) / +0.0440 (25 % small).
  - Eastward, north of 70°N: −0.0557 | −0.0513 (8 % small) / −0.0668 (20 % large). 30°W–15°E gives −0.044 of it (was −0.083); no
    forward run has checked a single sector.
  - Air T north of 70°N: −0.2150 | −0.2186 (1.7 % large) / −0.2143. 60–70°N: −0.0679 | −0.0659 (3 % small) / −0.0668.
  - Wind max|g| 7.6e-5 (was 5.7e-4). The 72°N 74°W spike (day 39.7) is about 35 times smaller in u, the 74°N 127°W one is gone from
    the forcing gradients. Largest air T entry +1.2e-3 at 82°N 98°E, day 89.6; the 200 largest sum to +0.0003 (were +0.0048).
  - So the free-drift derivative caused much of the eastward error but not the northward one. Left for that: the terms still held constant
    (ice viscosities, eddy stratification, entrainment, convective flux), not separated.
- Vista checkout moved to the rewritten history (`805818a2e`; the other `ajs/*` branches too), papers folder excluded and unchanged on disk.
  Its two stashes were left alone; the stash ref still reaches old commits with papers, locally only.
- User: update the report. Now has 1280812 as the recommended gradient (7 pages, not in git); figures redrawn from it. `plot_fd_steps.jl`
  also takes a gradient's results file. New from the saved gradients: the streaks of alternating sign over the pack ice are in all three
  free-drift gradients and not in 1280812, whose summed wind maps north of 70°N are 2.5 (v) to 2.9 (u) times weaker in rms than 1278454's.
- Committed and pushed (`3d32c6dca`), Vista on it (queue empty).
- User: look at the other work on Atlantic heat content sensitivities. Read back the 12-10 to 12-18 runs (North Atlantic 0–700 m, June and
  December means, no ice, WOA at rest plus 5 years, multi-year 1993 forcing, so not touched by the repeat-year date fault):
  - Frozen gradients bounded (1208871, 1208872). Strengthening the wind by 1 m/s for the 3 months, ZJ, forward | gradient: June box
    −0.26 | −0.68, 26.5–45°N −0.23 | −0.48, 50–65°N −0.049 | −0.144, trade winds +0.078 | +0.075; December box −1.13 | −1.29
    (1211511, 1211512; linear from 1 to 1/8 m/s). So frozen mixing overstates June 2 to 3 times, December 6 to 19 %.
  - The one live-mixing 90-day attempt (1241698) held only TKE below 1e-5 constant and reached 7e47, from single columns off southeast
    Greenland near 670 m. Never tried there: `frozen_eddy_stratification`, `frozen_entrainment`, `frozen_convective_flux`, which bound the
    ice-volume gradient. Whether they bound this one is not known.
  - Config `sea_ice_evp_orca_nz40_90day_spun_up_september_heat_content.json`: 1280812's setup with `objective` heat_content, region
    north_atlantic, 700 m, `average_days` 30 (9 November to 9 December). CPU, 2 steps, 9 forcing slices: builds and runs, heat content
    653.4976 → 653.4556 ZJ (the WOA-based state had 634.5). No cluster job yet.
- Corral (user: set it up). The `Transfer-of-ECCO-glo` allocation's 160 TB are at `/corral/utexas/Transfer-of-ECCO-glo` (group `G-816140`,
  on Vista and LS6 login nodes; not for job I/O; 200,000 files per TB). New folder `ajseth` there (setgid). Links
  `/work/09603/ajseth/corral` → it and `adjoint/corral` → `ajseth/omip-adjoint` (in the checkout's `.git/info/exclude`). Copy of the
  Vista `adjoint/results/` (517 files, 115.6 GB) to `ajseth/omip-adjoint/results` started with `rsync -a --no-g`; originals stay on `$WORK`.
- User: run the heat-content configuration. To be scored later against its own forward runs (none yet).
- Pushed (`8c176e893`), Vista on it (queue empty). **Vista 1281968** (`OHC_nz40_90d_evp`, gh, 4 h, ADCIRC) submitted:
  `sea_ice_evp_orca_nz40_90day_spun_up_september_heat_content.json`.
- Corral copy done and identical by checksum (517 files, 115,592,276,202 bytes; `rsync -a -n -c` lists nothing). `rsync -a` had
  cleared the setgid bit, so the files landed in the primary group; fixed with `chgrp -R G-816140` and `chmod g+s` on the directories.
  For later copies: `rsync -a --chown=:G-816140 --chmod=Dg+s`.
- **Vista 1281968 done: the live-mixing 90-day heat-content gradient is bounded** (157 min, gradient 97.1 min, J 644.7322 ZJ from
  653.4976, 0 of 18 shadows non-finite, max|g| 6.1e-4 ZJ per m/s). Results on the Mac (sha256 matches). Not checked against forward runs.
  - Forcing held over the 90 days, summed over the box (26.5–65°N, 80°W–0°), ZJ: eastward wind −0.316 per m/s (26.5–45°N −0.213,
    45–65°N −0.103; 10–26.5°N −0.199), northward +0.330 per m/s, air temperature +1.093 per K (26.5–45°N +0.597, 45–65°N +0.496).
  - Maps: eastward wind negative in a band along 26.5°N (Ekman transport out of the box), northward wind positive along the American
    and African coasts, air temperature positive over the whole box. Initial temperature at 99 to 494 m keeps all its heat (1.0), at
    5 m 0.3 to 0.5.
  - The backward sweep has short peaks (1 to 30 steps) in the mixed layer; largest over median: temperature 125, salinity 132,
    velocity 640, TKE 2.4e4, ice concentration 1e4. Mostly 29–32°N 37–45°W at 30 to
    57 m (days 37, 42, 68, 73), also 58°N 20°W (day 57), 44°N 30°W (day 58.5), 38°N 67°W (TKE, day 64) and 44.5°N 37°W (day 0.3). They
    return to the background each time. The largest forcing entries sit on them (day 0.4 holds 12 % of the wind ‖g‖², day 48.5 7.5 %),
    but a 5-slice median in time changes the 10–65°N sums by only 1e-4 (u), 0.005 (v, 1.3 %) and 0.002 (T, 0.2 %).
  - The stripes in the air-temperature map are the grids, not the adjoint: 1° ocean cells sampling 0.5625° forcing cells beat at
    1.29° (86 % of the zonal variance at 30–45°N, 56–20°W), which the map's 2.25° boxes alias to 9°. Boxes of 16 cells would remove them.
  - Plot configs `plot_forcing_sea_ice_evp_…_heat_content.json` and `plot_heat_content_sea_ice_evp_…_september.json`.
- User: ok to the forward check. Config `…_heat_content_fd.json`: 1281968's setup, `stages` fd_scan, `fd_controls` u, v and
  air_temperature, 3 steps (1, 0.5, 0.25 m/s or K) along `results/direction_{eastward,warmer}_north_atlantic_90day.jld2` (ones on
  forcing cells 499:640 × 208:276, 9798 cells, in all 721 slices; not in git). Predicted: −0.3160 ZJ per m/s, +1.0928 ZJ per K.
  - `test_omip_adjoint.jl`: the scan's checkpointed pieces now honor `split_stages`, so it compiles what the gradient job compiled
    (it only steps forward; the unsplit reverse was never compiled with ice dynamics at this size).
  - Not committed: config, script line and direction files went to Vista by `scp` (checksums match), so the Vista checkout has a
    modified `test_omip_adjoint.jl` and an untracked config. Before the next pull there: `git checkout -- adjoint/test_omip_adjoint.jl`
    and remove the untracked config if the commit brings it.
  - **Vista 1282656** (`OHC_nz40_90d_fd`, gh, 3.5 h, ADCIRC) submitted. Expected about 2 h 15 min: 57 min build and compile, then
    14 forward windows.
- **Vista 1282656 done: the heat-content gradient is within 2.4 % (eastward wind) and 4.9 % (air temperature) of the forward runs**
  (100 min; 14 windows in 40 min; f0 matches 1281968's J to 2e-8). Results on the Mac (sha256 matches).
  - Central differences over the box, at 1 / 0.5 / 0.25 m/s or K, against the gradient's −0.3160 ZJ per m/s and +1.0928 ZJ per K:
    eastward wind −0.3090 / −0.3085 / −0.3087 (gradient 2.2–2.4 % too large); air temperature +1.0391 / +1.0411 / +1.0416
    (4.7–4.9 % too large). The differences do not move with the step, so the gaps are the gradient's.
  - One-sided responses are not symmetric at 1 m/s (−0.339 and +0.280 ZJ) and nearly so at 0.25 m/s (−0.0790 and +0.0754).
  - For comparison: the frozen-mixing no-ice gradients were 14 % (December) to 2.6 times (June) too large for wind speed, and this
    setup's ice-volume gradient is 8 to 25 % off for Arctic winds. Only two directions checked; northward wind is not.
