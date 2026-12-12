# Forward OMIP run on one GPU, in the launcher's default physics for the chosen configuration
# (`scripts/launch.sh`), with instantaneous depth slices on top of the standard diagnostics.
#
#   julia --project=. scripts/run_forward.jl scripts/configs/<config>.json
#
# Config keys:
#   configuration       "orca" (eORCA1)
#   run_name            output file prefix; output goes to <output_dir>/<run_name>_run
#   start_date, end_date  "yyyy-mm-dd"; the forcing is loaded for this window
#   stop_days           model days to run (optional; default: to end_date)
#   forcing_dir         JRA55-do files
#   restoring_dir       WOA, SeaWiFS and ECCO4 sea-ice files
#   output_dir
#   snapshot_depths     depths (m) of the instantaneous slices (optional)
#   snapshot_interval_days  (optional; default 1)
#   pickup              resume from the latest checkpoint (optional; default false)

using OMIPSimulations
using Oceananigans
using Oceananigans.Units
using CUDA
using Dates

# JSON is only an indirect dependency in the experiment's Manifest, so it is loaded by identity.
const JSON = Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"), "JSON"))

# %%
length(ARGS) == 1 || error("usage: run_forward.jl <config.json>")
config_path = ARGS[1]
isfile(config_path) || error("config not found: $config_path")
P = JSON.parsefile(config_path)

configuration = Symbol(P["configuration"])
configuration == :orca || error("launcher defaults are only transcribed for \"orca\", got $configuration")

start_date = DateTime(P["start_date"])
end_date   = DateTime(P["end_date"])
stop_time  = haskey(P, "stop_days") ? P["stop_days"] * days : Dates.value(Second(end_date - start_date))
stop_time ≤ Dates.value(Second(end_date - start_date)) ||
    error("stop_days = $(P["stop_days"]) runs past end_date = $end_date, beyond the loaded forcing")

for key in ("forcing_dir", "restoring_dir")
    isdir(P[key]) || error("$key = $(P[key]) is not a directory")
end

snapshot_depths = get(P, "snapshot_depths", nothing)
mkpath(P["output_dir"])   # `omip_simulation` creates only the run directory inside it
run_name = P["run_name"]

# %%
# Keywords are `launch.sh orca` with no options set, where they differ from `omip_simulation`'s defaults.
sim = omip_simulation(configuration;
                      arch = GPU(),
                      Nz = 70,
                      Δz_top = 1.5,
                      Cᵇ = 0.01,
                      flux_configuration = :corrected,
                      sea_ice_flux_configuration = :corrected,
                      with_snow = true,
                      thickness_categories = 4,
                      piston_velocity = 0.254,
                      background_vertical_viscosity = 3e-5,
                      normalize_freshwater = :timestep,
                      start_date,
                      end_date,
                      forcing_dir = P["forcing_dir"],
                      restoring_dir = P["restoring_dir"],
                      snapshot_depths,
                      snapshot_interval = get(P, "snapshot_interval_days", 1) * days,
                      output_dir = joinpath(P["output_dir"], run_name * "_run"),
                      filename_prefix = run_name)

# %%
sim.stop_time = stop_time
run!(sim; pickup = get(P, "pickup", false) ? :latest : false)
