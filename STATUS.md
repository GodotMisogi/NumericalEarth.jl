# OMIP adjoint: status as of 2026-12-02

Branch `ajs/omip-adjoint-oc117` (fork GodotMisogi, Oceananigans 0.117.2, Reactant 0.2.309), checked out in the
main checkouts only: `~/.julia/dev/NumericalEarth.jl` on the Mac and `/work/09603/ajseth/vista/.julia/dev/NumericalEarth.jl`,
shared by Vista and LS6 (no other worktrees since 11-27; the agents' rsync copies under `$WORK/omip_*` and `shard_fix/` retired 12-11, LOGBOOK 12-11). The pre-0.117.2 code (Oceananigans 0.113.5, `ss/for-omip`)
is branch `ajs/omip-adjoint`; its TACC outputs are in `adjoint/{logs,results}/omip-adjoint-0113/`. Records: `LOGBOOK.md`
(decisions, dead ends, jobs), `experiments/OMIPSimulations/adjoint/PROGRESS.md` (detail to 11-06),
`adjoint/REACTANT_ENZYME_ISSUES.md`, reports in `adjoint/papers/`.
On 2026-11-23 the branch was squashed into nine commits on `ss/omip-prototype` (`c5ad24b9`); the commit
hashes cited in these records before then are on `ajs/omip-adjoint-oc117-history` (fork).

## Where we are

| Item | State |
|---|---|
| Short-window gradient (ECCO4 prescribed fluxes, 2° × 20 levels, Δt = 2 h) | **exact**: 2-step Taylor verified on LS6 (3577970) and Vista (1144920, 1150765); 8-step checkpointed gradient on 0.117.2 is the reference (3577970) |
| Checkpointed (Revolve) gradient | compile flat in window length (~23–30 min); averaged objective; forcing gradients wrt monthly stress, heat and freshwater flux |
| Vista (aarch64) gradients | work since the per-step thunks (1144920); the `fixup` failure is gone |
| Long windows on 0.117.2 | **adjoint explodes** (see below), forward model healthy; bounded with GM/Redi off (1155069) and with frozen buoyancy gradients (1157589); 1 year with frozen gradients finite but bursts to 2.7e11 (1157526) |
| Adjoint-only damping (`AdjointDamping`, `939d9986`) | implemented and verified (dot product 2.6e-15 LS6, 3.9e-14 Vista; zero damping reproduces the 8-step gradient to 2e-12); does **not** contain the growth |
| Reactant 0.2.313 (registered, Reactant_jll 0.0.452) | **shared environments since 12-10, committed 12-11**; **on Julia 1.13.3 by default since 12-10** (`omip_adjoint.slurm`; every job script and the IFRT and MPI-probe environments since 12-11, `7421494f`), reproducing 1.12 at 2° (1209593, 1209594) and eORCA1 × 40 (1209595); on LS6 A100s too (3670831 Taylor verified, 3670832 J and gᵀd equal to 1209594 in every printed digit); 2° reference checks on A100s reproduce 0.2.312: 2-step Taylor verified (LS6 3661978), 8-step with the same known 4.255e-3 mismatch (3661979). Before it, 0.2.312 (Reactant_jll 0.0.451) from 12-09, with the type-stable salt flux in the shared checkout; from the private tree it reproduced 0.2.311 in every printed digit (Vista 1206322, 1206323); from the shared checkout on A100s too (LS6 3659531: primal 8.02e-13, Taylor verified; 3659532: equal to 3577970 in every digit). Before it, 0.2.311 (Reactant_jll 0.0.450) **on Vista since 12-04**: reproduces 0.2.309 on the 2° reference, 2-step Taylor verified (1193591), 8-step gradient equal to 1153870 to 1.5e-12 (stress) and 4.9e-10 (fluxes) (1193592); manifest moved by the scheme in LOGBOOK 12-04. Before it, 0.2.309 (git `2bb32e28`) from 11-19 (`8cfba671`): 2-step Taylor verified (1153869); 8-step gradient matches 3577970 to 1.7e-12 (stress) and 5e-10 (fluxes), compile 21.6 min, **first call 27 s instead of 14 min** (1153870); under Julia 1.13 the first compile stalls > 3 h 49 min (1147598). **Vista job scripts default to Julia 1.12 since 12-14** (`afc8da22`): 1.13 segfaults or hangs in its own JIT there (GlobalISel, 7 of 12 compile jobs; A/B 12-14: 1.12 2 of 2 clean), reported as EnzymeAD/Reactant.jl#3958; LS6 stays on 1.13 |
| 1° (360 × 180) | forward model NaN by day 1 at Δt = 2 h, 50 substeps (3591885, 1158106); finite for 90 days with 100 substeps (1158107) or Δt = 1 h (1158108); 90-day adjoint NaN even with frozen mixing and buoyancy gradients (1158947); one-step Jacobian 19–24 per step with frozen gradients, 6.5–10 with GM/Redi off, in momentum (1160770/1, 1160555), 0.99 with upwind3 advection (1161247); **90-day adjoint bounded with upwind3** and frozen gradients: ≤ 7.2e2, max\|g\| 1.2, J 14.51 Sv (1161433) |
| Calibration of GM/Redi κ (twin, 2° 90 days, upwind3, frozen) | BFGS recovers κ = 1000, 1000 from 600, 600 to 0.05 % in 9 iterations (1164314); the frozen adjoint's ∂J/∂log κ is 0.31 and 0.76 of the central difference (LOGBOOK finding 22), and the 14-day misfit is rough in κ; **4 windows over MPI recover κ = 1000.0, 1000.0** by iteration 8 (1166675); with MPICH's progress thread and preallocated checkpoints **an iteration of 4 windows costs one window, ~1.5 min** (1170933, finding 26). The frozen-CATKE adjoint is the right one: the CATKE-differentiated adjoint is wrong from ~120 steps (finding 24). The flux sensitivities' grid-scale part is real; the stress gradient is smoothed by its face interpolation (finding 25); flux controls through 2 passes of the smoothing S are as smooth as the stress (`flux_smoothing_passes`, finding 28). The frozen-CATKE bias in convecting columns is accepted (11-26). The remaining grid-scale flux structure is the section, the boundary paths and a row-to-row stripe in convecting columns at 2° and 1°; S removes the stripe, a band-averaged objective does not (finding 30). Along smoothed regional flux directions (1° 90 days, convecting and stable columns) the frozen adjoint matches central differences to their noise, ±5–25 % (1175918, finding 31). J(κ) scans (1172435, 1172436, finding 29): J has a derivative at h ≥ 0.0125, and the frozen adjoint is 0.25–0.6 of it in κ_skew and 0.6–0.9 in κ_symmetric; central differences are exact and cheaper for κ |
| 0.5° (720 × 360), ECCO4, upwind3, frozen | forward 90 days at Δt = 1 h and 2 h for Nz = 20 and 40; NaN within 10 days at 3 h (vertical CFL, finding 33). One reverse step: 57.3 GiB at Nz = 20 (**fits one GH200**, peak 62.3 of 71.3 GiB), 102.9 GiB at Nz = 40 (**does not fit**); ~11 kB per cell at every resolution; checkpoint 2.33 / 3.61 GiB on the host (1174920–29, finding 32). 8-step gradient at Δt = 2 h: **runs** with the pool at 0.9 of the GPU (reverse step ~61 GiB), 19.5 s per evaluation, secants within 0.3 % at large h (1178569, finding 34). With each RK3 stage reversed on its own (`split_stages`, equal to the unsplit gradient to round-off): reverse step 26.4 GiB at Nz = 20, 42.8 GiB at Nz = 40, **both fit** the default pool (1180170–72, finding 37); 90-day frozen adjoint **bounded**, 38.5 min per gradient (1180253, finding 40). Gradient 16–19 forward windows from 1 to 90 days (1969 s against 105 s at 90 days), half of it host checkpoint copies; device need 31 GiB whatever the window, host 77–80 GiB on 24 checkpoints (finding 42); on 12 checkpoints 1939.5 s on 49 GiB of host memory (1192774, findings 48–49). 90-day adjoint **~2 % below central differences** along the stress gradient at small h (1192773, finding 49); its lead maps match 1°'s patterns and magnitudes (finding 50). |
| Ocean + thermodynamic sea ice (S1; `sea_ice` key, `src/ocean_sea_ice_model.jl`) | Simone's forward OMIP ice without dynamics, advection and snow, JRA55 atmosphere, objective northern ice volume. **2-step checkpointed gradient wrt the 10-m winds exact**: Taylor 3.3e-7, 0 of 14 shadows non-finite, primal within 1.08e-6 of the CPU twin (1178719, 1178716, finding 35). The fused window fails in MLIR (`enzyme.get` does not dominate its use), so ice runs use `checkpoints`. **14-day frozen window bounded** (1179928, finding 36): J 20.96, max\|g\| 3.4e-5, ocean and ice-thickness adjoints flat, the concentration shadow rises ×30 (0.29 → 8.5) over the first five days. Not tested: longer windows, other controls, secants at 14 days |
| eORCA1 × 40 (Simone's `:orca` mesh, 360 × 296 × 40, static z), ECCO4 fluxes with shortwave penetration and WOA salinity restoring; from 12-04, committed 12-11 | Stage 0–2 of the staged plan in LOGBOOK 12-04 done. Forward 90 days finite with WENO and upwind3 at Δt = 5400 s and 7200 s, 300 substeps: J 17.35 Sv (WENO), 16.02 Sv (upwind3) on day 90 (1193784–7); compiled step equal to the CPU model to 4.1e-12 over 2 steps (1193783); 0.15–0.22 s per step on a GH200, step compile 6–6.6 min. Ran from the source-only copy `omip_stage2` (retired 12-11, outputs in the main checkout). Not done: any gradient on this mesh (stage 3: memory, 2-step Taylor, 8-step); every metric is zero in the seven outer south halo rows, a candidate for NaN shadows **Stage 3 (12-05, one GH200):** reverse step fits with upwind3 unsplit (peak 45.0 GiB of 71.3; 17.4 GiB split) and with WENO only with `split_stages` (34.4 GiB; unsplit needs one 84–116 GiB allocation). 2-step exact gradients verified by the Taylor check (upwind3 5.3e-6, WENO split 2.9e-5), no NaN shadows; 8-step frozen upwind3 gradient within 0.2 % of finite differences, 14.4 s per evaluation (1194312–18, 1194458). **Stage 4 (12-05):** frozen upwind3 adjoint is stable (one-step growth 0.988 at days 45 and 87; 14-day shadows bounded, max\|g\| 1.1), frozen WENO is not (one-step growth 62 and 41, local; 14-day shadows grow ×1e6 at 79.5°W 23–26°N, max\|g\| 1.4e6), so the long adjoint uses upwind3 (1195968–71). **Stage 5 (12-05):** 90-day upwind3 frozen adjoint bounded (J 17.33 Sv, max\|g\| 1.01), 18 min per evaluation after a 25 min compile on one GH200, ~2 % below central differences along the stress gradient (1196266–67); heat and freshwater gradients show grid-scale noise north of 26.5°N and are unchecked. **12-06:** every forward and checkpointed-gradient run saves surface fields and overturning (`forward_state`; 1198216); report `papers/omip_eorca1_adjoint_advisor_report_20261206.tex`. **12-06 spin-up:** 5 years under repeated 1993 ECCO4 fluxes done in 46 min (Vista 1198791; AMOC annual cycle 13–19.5 Sv without trend, SST rms from ECCO4 2.3 °C at year 5 and still rising; restart per year in `results/restart_ecco4_orca_nz40_upwind3_year<N>.jld2`; `initial_state` config key starts a forward or gradient run from one). **12-07:** 90-day frozen upwind3 gradient from the year-5 state is bounded (J 15.14 Sv, max\|g\| 1.07; 1199281); summed gradients correlate 0.95–0.97 (stress) and 0.86–0.87 (heat, freshwater) with those from rest; the heat and freshwater noise is unchanged. Central differences from that state (1199995, 1199996): the grid-scale part of the heat and freshwater gradients is real sensitivity (matched as well as the smooth part); the adjoint is ~10–15 % above central differences for both fluxes, and the forward response is not smooth below ΔJ ≈ 2e-3 Sv. Checkpointed gradients now save daily adjoint snapshots (Hovmöller and animation scripts); adjoint-only damping runs on eORCA1: viscosity alone leaves the flux checkerboard, tracer diffusivity 1000–4000 m² s⁻¹ removes it at 8–16 % of the smooth part (1201293–95). Next: stage 6, closer to Simone (z-star first). |
| Simone's forward model, eORCA1 × 70 (`omip_simulation(:orca)`, launcher defaults, from 1993-01-01), daily snapshots at 0, 50, 100, 200, 500, 1000 m; 12-09, committed 12-11 | **runs on one GH200**: 10 days finite, 0.15 s per step, setup 11 min (Vista 1207498); `snapshot_depths` in `add_omip_diagnostics!`, driver `scripts/run_forward.jl`, `scripts/omip_forward.slurm`, configs `scripts/configs/orca_daily_snapshots_*.json`; runs from the main checkout since 12-11 (the copy `omip_forward/` retired), output on scratch. 1-year run 1207746 failed at day 45 (chlorophyll series window, fixed); since 12-10 the run uses Julia 1.13 with the experiment's own Manifest (Simone's) and his `43bb03346`, **1-year run 1208340 completed** (45 min, 0.134 s per step, no NaN; 366 daily snapshot records, 2.0 GB). Open: S runs away in a few bottom cells next to straits (max 104 at day 365, first seen in the Dardanelles); snapshot levels stay ≤ 43.5. Movies and maps per depth: `scripts/plot_snapshots.jl`, output `scripts/plots/orca_daily_snapshots_1year/`. Adjoint on its 70 levels (ocean-only JRA55 model, `dz_top` 1.5): **2-step gradient verified** (1210469: rel_err 4.8e-6, compile 51 min, 67 s per gradient). With thermodynamic sea ice (needs `split_stages`: unsplit asks 118.75 GiB, 1211543) the **2-step gradient is verified** from h = 1/32 (1213426: rel_err 3.1e-6, second order over five halvings; compile 50 min, 82 s per gradient); from h = 1 the finite differences are not yet in the linear range (1211463). The 40-level ice checks settled nothing: split 1213425 has Δf/h still climbing at h = 1e-3 (needs smaller h), unsplit 1213424 segfaulted in Julia's LLVM while compiling. Details LOGBOOK 12-09 |
| North Atlantic 0–700 m heat content, eORCA1 × 40 under JRA55 bulk fluxes (Simone's initial state, no ice; 12-10, committed 12-11) | **2-step gradient verified** (Taylor 2.6e-7, Vista 1208870), with `split_stages`; 5-year spin-up under repeated 1993 done (1208779). June and December 3-month forwards (1208780, 1208782) and frozen gradients (1208871, 1208872) **done, finite and bounded**: J 638.20 and 645.70 ZJ; daily snapshots at 0, 100, 200, 500, 1000 m; maps and movies by `adjoint/plot_heat_content.jl` in `adjoint/papers/figures/`. Not done: finite-difference check of the 3-month gradients. Runs from the main checkout since 12-11 (the copy `omip_ohc` retired). Open: whether to add thermodynamic ice |
| eORCA1 gradient over MPI, one GPU per rank; private copies `~/.julia/dev/orca_mpi` (0.117.2) and `orca_mpi119` (0.119 + Oceananigans PR #6541), nothing in the repo | **exact on two A100s**, 20 levels, 2 steps, on 0.119 (LS6 3664862): gradients within 3.5e-12 of one GPU's, 2.4 s against 4.4 s, 13.3 GiB a GPU against 24.3. Frozen mixing, no shortwave penetration or salinity restoring. 0.117.2 likewise (3664863, ≤ 2.0e-11). 40 levels on 0.117.2 runs (3664659: 4.7 s, 22.2 GiB a GPU), not yet compared with one GPU. Moving to 0.119 changes u by up to 2 % of its maximum in two steps (bottom-drag fix, Oceananigans #6484). **In the repo since 12-14** (`adjoint/mpi_gradient.jl`, `mpi_messages.jl`, `compare_mpi_gradient.jl`; `adjoint` on Oceananigans 0.119 from `GodotMisogi/Oceananigans.jl#omip-0.119`): eORCA1 × 8 on the Mac, one process against two ranks, same J and gradients within 1e-17. Two ranks split in y only. **G1 gate passed 12-14 on Oceananigans 0.119: eORCA1 × 40, 2 steps, two GH200 nodes against one** (Vista 1224291, 1224290; `mpi_gradient_orca_nz40_gpu.json`): J to 9e-16, forcing gradients within 3e-14 and state gradients within 6e-13 of one GPU's; gradient call 3.0 s against 3.2 s, 22.6 GiB a GPU against 40.7, gradient compile 22–24 min on both. The shared TACC environment is on 0.119 since then (0.117.2 manifests kept beside it); references on 0.117.2 not yet rerun |
| Sharding within a window | **paused 11-26** (finding 27): PJRT corrupts sharded copies (Reactant.jl #3844); under IFRT the build fails across processes (`copyto!` to a non-addressable device, 1171559) and in one process (aliased reshard, `TODO(#2234)`, 3615047), and each gradient call is ~4× slower. Reactant.jl #3847 and an MWE on #2234 posted. Retest on Reactant 0.2.311 (12-04): still no sharded build, each further along. PJRT (LS6 3643988) passes #3844 and fails in `Simulation` on `Int64(Inf)`, because NumericalEarth's `default_stop_time` has no method for `Distributed{ReactantState}`; IFRT in one process and across two nodes (3643989, Vista 1193699) both stop at `TODO(#2234)`, which is a setup error (12-06, finding 51): the split-explicit free surface widens the halos on a distributed architecture, and Oceananigans' `with_halo` returns the tripolar grid unsharded, so the PJRT run was not on a sharded grid either; IFRT's gradient call still ~80 s against 8 s. Root of it: Oceananigans' sharded `TripolarGrid` has a `Connected` northern side instead of the fold. Fixed in the working copy 12-06 (`with_topology_of` in `omip_adjoint_grid`; `default_stop_time` on the child architecture), uncommitted; locally (two virtual CPU devices) the sharded model then builds and the step compile aborts in XLA's partitioner (`spmd_partitioner.cc:5571`). With two more fixes (forcing series copied whole; type-stable zero salt flux) the sharded model **builds on two A100s under PJRT and IFRT** (3648957, 3648958, private tree `/work/09603/ajseth/vista/shard_fix/`). **Open blocker:** compiling the forward window aborts in XLA (`spmd_partitioner.cc:6104`, `HandleDynamicUpdateSlice`; the same on two Vista nodes, 1198929). Reduced 12-07 to a three-operation StableHLO module (a `dynamic_update_slice` into a transposed sharded array, the update sliced from an array of another size along the sharded dimension) that aborts with the same check on two A100s and on two host CPU devices, PJRT and IFRT; posted 12-08 as Reactant.jl #3921. Alternative tried 12-09: Oceananigans' MPI decomposition with a Reactant child and traced MPI halo exchange; on two CPU ranks a small forward model matches serial bit for bit (scratch, patched Oceananigans copy; needs a blocking-receive workaround for a Reactant Irecv!/Waitall bug, issue drafted, not posted); On two A100s (12-09, NCCL, Reactant 0.2.311 and 0.2.312) it matches serial CPU to round-off too, with sends and receives posted as matched pairs (the form Reactant's MPI-to-NCCL lowering takes); its gradient too, on 2 and 4 CPU ranks, equal to the serial one to round-off (Enzyme cannot differentiate Reactant's MPI operations, so messages are traced as rotations and replaced by MPI after Enzyme; two A100s too, 3660504, 12-10); **on eORCA1 × 8 the gradient on two CPU ranks equals one process's to ≤ 4.4e-15 (12-10)**, from the test copy `~/.julia/dev/orca_mpi` (fixes it needs: LOGBOOK 12-10); next eORCA1 on two GPUs. Reactant 0.2.312 (latest) needs the type-stable salt flux (`zero(eltype(S))`) to compile the 2° model; that fix is in the shared checkout since 12-09 and the shared environments are on 0.2.312 (see the Reactant row). (A second, CPU-only abort at line 5571 was found on the way; it does not occur on GPUs.) No workaround yet. The four fixes are in the Mac working copy only, not in the shared cluster checkout. Separate, not investigated: the single-device 2-step check dies with `CUDA_ERROR_ILLEGAL_ADDRESS` on the LS6 A100s from the unmodified shared checkout (3648879). **12-14, Reactant 0.2.313: the PJRT-sharded gradient builds, runs and is correct** (Reactant.jl #3921 fixed by Enzyme-JAX #4094; LS6 3678301, 2° × 20, 8 steps, two A100s on one node: J within 3e-13 and gradients within 3e-12 to 8e-10 of one device), **but 35× slower per call** (52.9 s against 1.5 s; gradient compile 82 min against 25). IFRT across two Vista nodes not retested past Julia 1.13's JIT fault (1222281) |

## The long-window adjoint growth

The adjoint grows by about one e-fold per 17 h and reaches 10¹³–10²³ (or NaN) within one to three months
before the end of the window, near coasts and fronts. What is known:

| Run (2°, frozen mixing, AMOC averaged over the last 30 days) | Code | Result |
|---|---|---|
| 90 days from 1993-01 (3574422) | 0.113.5 | bounded, max\|∂J/∂τx\| 3.9; J 16.71 Sv |
| 90 days from 1993-01 (3588711) | 0.117.2 | **4.9e22–1.2e23** at 50°W 42–48°N (Grand Banks); J 17.91 Sv |
| 60 days from 1993-11 (1149976) | 0.117.2 | 8.9e18 at 60°W 43°N |
| 1 year and 180 days, all variants | both | NaN or ≥ 1e13 in the last two months |
| 1 year from 1993-01, frozen buoyancy gradients (1157526) | 0.117.2 | finite; S 2.7e11 at 297°E 61°S on day 204, max\|g\| 7.6e5; J 21.21 Sv |

- Ruled out for the 1-year blow-up (each run still NaN): Δt 1 h (3576780), no GM/Redi (3576463), linear
  third-order upwind advection (3576772, 1.5e161), Laplacian (1000 m²/s) and biharmonic (λ = 50 d) tracer
  diffusion, convective adjustment 10 m²/s (1146808), forward Laplacian viscosity 10⁴ and 5×10⁴ m²/s
  (1147584, 1147586), adjoint-only damping 10⁴ and 5×10⁴ m²/s (3588713/4), and forward drift (1149976 starts
  from ECCO's own November state).
- **The forward model does not have this growth.** Twin forward runs of the compiled step with 10⁻⁶ K noise
  (1150762 from 1993-11, 1150763 from 1993-01): rms ΔT grows ×60–110 in 60 days (e-fold 12–15 days, not 17 h);
  10⁻³ K saturates (×4–9). The ε = 0 twins are bitwise identical. Single cells jump 100× within 3 days, i.e.
  the forward map has steep switches. So the explosion is an artifact of the linearization: a steep but
  continuous term whose derivative, chained over many steps, explodes.
- **The 0.117.2 migration made it worse**: same window, J moved 1.2 Sv and the January adjoint went from 3.9 to
  1e23. **Not because of the near-boundary WENO change**: with linear third-order upwind (no WENO) the same
  window still explodes, to 2.3e101 (1154000).
- **Where and how it grows (11-19, `AdjointTrace`, LOGBOOK finding 10).** In both runs the adjoint stays near
  2e4, then jumps several decades per day in short bursts: first at the Kuroshio separation (145–160°E,
  39–43°N), then at the Grand Banks (310°E, 43°N), both in the top levels, led by S and the momentum
  tendencies. WENO bursts at days 83–79 and 56–51 of the window, upwind3 at days 69–66 and 64–60.
- **GM/Redi drives the 90-day explosion (11-19, LOGBOOK finding 11).** With GM/Redi off the same traced
  window is bounded: adjoint ≤ 1.25e5, max\|∂J/∂τx\| 2.7, J 18.29 Sv (1155069). Power iteration of one step's
  reverse pass at a fixed state (`step_jacobian`, 1155076) grows 16.2 per step at day 81.5 and 3.99 at day 87,
  each in one cell at level 18 (Barents Sea; Grand Banks) where Redi's `ϵκR₃₃` shadow peaks. The tangent-linear
  step has the same eigenvalue. Frozen mixing holds CATKE constant but still differentiates the isopycnal
  slopes, whose derivative scales with 1/N². The 1-year blow-up on 0.113.5 is NaN without GM/Redi too
  (3576463), so it has a second cause.
- **Frozen buoyancy gradients bound the 90-day adjoint (11-20, LOGBOOK finding 12).** Config key
  `frozen_buoyancy_gradients` holds ∂xᵣb, ∂yᵣb, ∂zb (so the slopes and N²) constant in derivatives. One-step
  growth 16.2 → 1.00 and 3.99 → 0.99 per step (1156065; GM/Redi off: 1.21, 1.30, 1156053). The traced 90-day
  window stays bounded: prognostic adjoint ≤ 2.8e3, max|g| 3.9, J 2.1e-6 from the inline-gradient run
  (1157589). The first try (1156066) moved J 1.1e-4 because CATKE's TKE step read lagged stored N²; fixed
  in `6df20f28` (CPU agreement to rounding, `buoyancy_gradient_check.jl`).
- **The 1-year window with frozen gradients is finite but not bounded (11-20, LOGBOOK finding 13).** 1157526:
  ≤ 7e3 back to day 242 (one u spike of 2.5e6 on day 240), then S grows 1.8e5 → 2.7e11 within two days (day 204, 297°E 61°S, levels 6–8)
  and stays near 1e9 in that column to day 0; max|∂J/∂τx| 7.6e5 (129°E 1°S).
- Adjoint damping at 10⁴ m²/s lowers the 90-day explosion only ~17×, and costs 1–2 % of the 8-step gradient.

## Waiting on the user

1. Done 11-19: `ajs/omip-adjoint-oc117` is on Reactant 0.2.309 (git pin until registered).
2. Done 11-19: the upwind3 90-day window also explodes (1154000), so WENO's boundary change is not the cause.
3. Done 11-19: reverse sweep traced (`AdjointTrace`; 1153999, 1154000); GM/Redi off is bounded (1155069);
   one-step Jacobian 16.2 per step at the burst (1155076). Done 11-20: GM/Redi off gives 1.2–1.3 (1156053);
   frozen buoyancy gradients give 1.00 and a bounded 90-day adjoint (1156065, 1157589); the J shift was
   lagged N² in CATKE's TKE step (`6df20f28`); the 1-year window is finite but bursts (1157526). Next
   (proposed): `step_jacobian` at the day-204 burst (states 2448–2472) to find the growing term.
4. Done 11-21: 1° forward health; Δt = 2 h needs 100 barotropic substeps (LOGBOOK finding 14). Next
   was the 1° 90-day gradient (1158947): adjoint NaN, bursts from day 85 in the southwest Indian Ocean
   (finding 15). Done 11-22: the 2° frozen-gradient 90-day adjoint matches secants along its own direction to
   0.2–0.6 % (1159299, finding 16). The 1° one-step Jacobian grows 19–24 per step with frozen gradients
   (1160770, 1160771) and 6.5–10 with GM/Redi off (1160555), in momentum: not the 2° mechanism (finding 17).
   With upwind3 advection it is 0.99 per step (1161247); at Δt = 1 h with WENO 2.9 and 4.7 (1161248): WENO's
   weights carry the 1° growth (finding 18). The 1° 90-day adjoint with upwind3 and frozen gradients is bounded
   (1161433, finding 19). Open: why WENO is benign at 2°; frozen WENO weights. JAMES manuscript draft in
   `adjoint/papers/`.
5. Done 12-10: Julia 1.13 compiles with Reactant 0.2.313, so the 0.2.309 stall needs no upstream report.
6. Calibration (11-23 to 11-26): twin recovery works with 1 and 4 windows (1166514, 1166675) and uses the
   frozen-CATKE adjoint (finding 24). Chosen 11-26: a J(κ) scan rather than a slope taper; done 11-27
   (finding 29). Proposed: central-difference gradients for κ in `calibrate.jl`.
7. Done 11-27: both handoffs closed (findings 24–29). Merged: the checkerboard and parallel work
   (`6a775aa6`, `b38c2d84`) and the flux smoothing (`1bc70878`). Left on the branches, not merged:
   `frozen_tke`, `frozen_mixing_above` (`ajs/omip-adjoint-checkerboard`) and the sharding-probe logs
   (`ajs/omip-adjoint-parallel`); `adjoint/handoffs/` removed from `oc117` (logs at `74d7eb5c`, `14c43725`).
   Not applied: the two sharding fixes (LOGBOOK, Open). Deferred: central-difference κ gradients; flux controls
   in `calibrate.jl`.
8. Set aside (user, 11-28): a smooth convective-mixing surrogate used only in the adjoint, for the frozen-CATKE bias in
   grid-scale convecting directions (findings 25, 28); along smoothed regional directions the bias is inside the
   finite differences' noise (finding 31).
9. Sea ice (from 11-28): S1 done (finding 35); 14-day frozen window bounded (finding 36). The ice-volume wind
   gradient is the exact derivative (0.04–0.2 % against clean central differences); the frozen and unfrozen
   adjoints agree to 4 % over 7 days; J is piecewise smooth (jumps ~1e-6 of J from thermodynamic switches), so
   finite wind changes of ⅛–1 m s⁻¹ give 12–35 % less response than the gradient over open water, a few percent
   over the pack (findings 38, 39). Comparison with Fenty and Heimbach (2013): with ice that does not move, the
   Labrador and Baffin ice area after 30 days depends on the top 30 m only, not on the Irminger Water layer, and
   the box fills with ice (finding 41); their mechanism needs ice advection. S2 (12-01, finding 43): free drift
   (`sea_ice_free_drift`), with our own solver and drag whose derivatives stay finite, and first-order upwind
   advection (incremental remapping does not compile under Reactant); the 2-step gradient with nothing frozen
   passes Taylor (5.9e-7), no NaN shadows, but that check barely sees the drift. The 14-day frozen gradient is
   finite and bounded but misses regional central differences by factors of −4 to 5 (finding 44): freezing CATKE
   is wrong once the ice drifts with the ocean's top cell. Unfrozen, the 7-day adjoint matches them to 0.89–1.10
   (finding 45). The 14-day unfrozen adjoint is bounded and matches in five of six regions; the central Arctic over
   days 9–14 has the wrong sign down to 1/64 m s⁻¹ (finding 46; candidate: the per-cell ridging/lead kink). Gate 5,
   the Labrador Sea ice area over 30 and 75 days, unfrozen (finding 47): finite, bounded, does not saturate (the box
   loses ice through winter), but before day 16 the adjoint is one spurious mode at Flemish Cap (316°E, 45–48°N,
   30–180 m) that central differences at 1 m s⁻¹ reject; after day 18 it is a derivative. The mode is born in one cell
   (130 m, day 17) as a T → κ → T loop through CATKE's κc and the Redi ϵκR₃₃, gain ≈ 10 per step. Freezing the
   buoyancy gradients and/or CATKE's Jᵇ does not fix it (Jᵇ: no change; N²: worse, max|g| 3e3–2e4). Down to
   1e-6 m s⁻¹ the forward jumps by 1e-6–4e-4 from switches; the early adjoint is ≥ 10× the smooth response wherever
   that is visible. Freezing κc and κe (κu live) is worse too and breaks the late window (central differences
   3.6–7.9 × gᵀd). Whole-field freezes are out. The step Jacobian locates the loop: TKE in cells just above
   CATKE's `minimum_tke`, where the TKE step's derivatives go as 1 / e and 1 / √e (650–3500 per step). Testing
   `freeze_small_tke!` (e below a threshold constant in derivatives): with 1e-5 the backward growth is gone (e
   shadow 2.7e7 → 2.4, every shadow decays toward step 0), late window kept; a bounded T/S sensitivity remains in
   the Flemish Cap columns from days 12–16 that switch noise keeps central differences from checking. 1e-4 grows a
   new mode. Paused here (12-04) with 1e-5 as the working setting. On resuming: the 75-day gradient and the F&H
   comparison with it, or a step Jacobian with 1e-5 at steps 144–192 for the Flemish Cap residual, or S3 (EVP).

## Constraints to remember

- LS6 jobs charge `ADCIRC`; Vista jobs too (`-A ADCIRC`). Every job mails ajseth@utexas.edu. `gh-dev` allows 3
  queued jobs per user, ≤ 2 h. LS6 H100 node c318-002 fails to create a CUDA context (exclude it).
- Push via the ssh remote; `git pull --ff-only fork <branch>` on TACC. Pulling into the shared oc117 worktree
  changes the code of every queued job there.
- ECCO's JPL server has been unreachable at times (11-15, 11-17); Vista's depot cache has 1993-01 to 1994-03.
- No environment variables for the Julia scripts; everything comes from the JSON configs.
- Local plots with `julia +1.12 --project=adjoint/plots`; Reactant cannot lower kernels on macOS.
- Manifests and `omip_adjoint_handoff/` stay uncommitted.
