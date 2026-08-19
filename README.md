# Sampling-Guided Policy Search (SGPS)

Zeroth-order sampling MPC (DIAL-MPC) as a teacher for first-order policy
gradients (BPTT through MuJoCo MJX). Every task runs the same three-stage
pipeline:

1. **Reference generation** — the DIAL-MPC sampler runs on the *training*
   plant and produces a dynamically feasible kinematic reference
   (`qpos`/`qvel`, plus the executed expert actions).
2. **BC warm start** — an actor is behavior-cloned on the reference so
   gradient training starts inside the right gait basin (from-scratch
   first-order training reliably converges to a wrong gait: the
   base-tracking rewards are blind to limb phase).
3. **First-order policy gradient training (`fopg`)** — a JAX
   implementation of a decoupled first-order actor with an asymmetric
   TD-λ critic, trained by backpropagation through the MJX dynamics.

Each task has a **state** pipeline (proprioceptive MLP actor) and an
**egocentric-vision** pipeline (depth + proprio actor, trained end-to-end
with the MJX-Warp batch renderer — no state-policy distillation required).

Robots: Unitree **Go2** (quadruped), **H1** and **G1** (humanoids),
including G1 loco-manipulation (crate pushing).

## Install

```bash
git clone git@github.com:YilangLiu/Sampling-Guided-Policy-Search.git
cd Sampling-Guided-Policy-Search
pip install -U "jax[cuda12]"     # pick the CUDA build for your machine
pip install -e .
# Training eval videos shell out to ffmpeg — put one on PATH if the
# machine has none, e.g.  conda install -c conda-forge ffmpeg
```

All training, evaluation, and reference generation run on the vendored
XMLs/meshes under `sgps/envs/xmls` and need nothing extra.

**Optional: dial-mpc** — only the DIAL-faithful plant envs used by the
offline reference tasks (`sgps/scripts/play_go2_sampling.py`, tasks
`trot`/`seq_jump`) need it, and its upstream `setup.py` builds a broken
wheel, so it must be an editable source install:

```bash
git clone https://github.com/LeCAR-Lab/dial-mpc && cd dial-mpc
git checkout 871c84f1cefbe9fa9d83a06b05ab4f0243c1a05c
pip install -e .
```

## Layout

- `sgps/envs` — MJX environments: `go2_sample_apg.Go2SampleAPG` (reference
  imitation with ensemble support, RSI, terrain variants), `h1_sample_apg`
  / `g1_sample_apg` (humanoid subclasses via morphology hooks),
  `*_online_ref` (in-training-plant DIAL reference generators),
  `g1_crate_ref` (push-crate generator), `go2_sampling` (DIAL-faithful
  sampler envs), vendored XMLs/meshes.
- `sgps/planning` — `dial.DialNodeController`, the DIAL-MPC
  node-trajectory planner (reference generation, in-loop teacher).
- `sgps/training` — `fopg_train` (the first-order trainer), `dial_refine`
  (optional in-loop DIAL teacher), `params` (trainer hyperparameter
  tables).
- `sgps/cfgs` — one YAML per task (the task name IS the filename; adding
  a task = adding a file, no registration). Each YAML documents its
  task's recipe and rationale in comments.
- `sgps/scripts` — entry points: `runner.py` (training; configured by
  `SGPS_*` env vars) and `play_go2_sampling.py` (offline DIAL-faithful
  reference sampling).
- `sgps/utils` — pipeline tools: reference generation
  (`generate_*_reference.py`), reference verification (`verify_*.py`),
  BC warm starts (`bc_trot_warmstart.py`, `bc_union_warmstart.py`),
  vision graft (`graft_vision_warmstart.py`), reference post-processing
  (`truncate_reference.py`, `make_multiref.py`,
  `fix_reference_leg_order.py`).
- `references/` — where generated references and warm starts live
  (gitignored; you generate them with the commands below).

## Running the trainer

Everything is driven by `sgps/scripts/runner.py` and environment
variables (run from the repo root):

| Variable | Meaning |
| --- | --- |
| `SGPS_TASK` | task name = a YAML in `sgps/cfgs` |
| `SGPS_ALGO` | `fopg` (the SGPS trainer; `dva` is an alias) or `apg` (brax analytic policy gradient) |
| `SGPS_REFERENCE_PATH` | reuse a previously generated reference npz |
| `SGPS_GENERATE_ONLY=1` | run stage-1 reference generation + validation, then exit |
| `SGPS_FOPG_RESTORE` | warm-start actor params (a `.warmstart` from the BC tools, or a checkpoint) |
| `SGPS_FOPG_OVERRIDES` | JSON overrides on the trainer recipe, e.g. `'{"vision": true, "seed": 1}'` |
| `SGPS_ENV_OVERRIDES` | dotted-path JSON overrides on the env config, e.g. `'{"env.rsi_max_frame": 60}'` |
| `SGPS_GEN_SEED` | seed for online reference generation |
| `SGPS_LOGDIR`, `SGPS_RUN_SUFFIX` | output location / run-name suffix |

Runs are written to `logs/<run>/` (checkpoints, config JSONs, a final
eval video, and `generated_reference.npz` when the task generates its
reference at startup). Training logs to the wandb project `sgps` when
credentials exist (`WANDB_API_KEY` or `~/.netrc`), otherwise it falls
back to offline mode; set `WANDB_MODE` to force either.

Numerics: contact-heavy sampling wants `JAX_ENABLE_X64=1` (the trainer
enables x64 itself), and on Hopper-class GPUs set
`JAX_DEFAULT_MATMUL_PRECISION=highest` for any f32 MJX sampling (TF32
kernels destabilize the contact solver).

Tasks whose YAML has `online_reference: true` generate their reference
with the DIAL sampler at trainer startup when no `SGPS_REFERENCE_PATH`
is given. The generate-once-and-reuse workflow below is the recommended
one: generate a canonical reference (dedicated script where one exists,
`SGPS_GENERATE_ONLY=1` otherwise), keep it in `references/`, and point
every training run at it.

---

## Go2 quadruped tasks

### Trot (`trot_online`) — the flagship recipe

```bash
# 0. Reference (once): 1000-frame trot + expert actions, sampled on the
#    training plant.
python sgps/utils/generate_trot_reference.py
# -> references/go2_trot_online_1000f.npz

# --- state pipeline: BC warm start + fopg ---
python sgps/utils/bc_trot_warmstart.py
SGPS_TASK=trot_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_trot_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_trot_online_bc.warmstart \
python sgps/scripts/runner.py

# --- vision pipeline (egocentric depth + proprio; no state stage) ---
python sgps/utils/bc_trot_warmstart.py --vision
SGPS_TASK=trot_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_trot_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_trot_online_bc_vision.warmstart \
SGPS_FOPG_OVERRIDES='{"vision": true}' \
python sgps/scripts/runner.py
```

Optional in-loop DIAL teacher (refines the policy's own rollouts at
block boundaries and distills them via an annealed aux BC term): add
`"refine_enable": true, "refine_keep_threshold": 17.0` to
`SGPS_FOPG_OVERRIDES`.

### Canter (`canter_online`) and gallop (`gallop_online`)

Same recipe; the gait is chosen by the task YAML's `gen_overrides`
(gait tables ported from dial-mpc, retimed for the position-PD plant —
see the YAML comments). No dedicated generation script — use the
runner's generate-only path, then reuse the npz:

```bash
# 0. Reference (once per gait)
SGPS_TASK=gallop_online SGPS_GENERATE_ONLY=1 python sgps/scripts/runner.py
cp logs/<run>/generated_reference.npz references/go2_gallop_online_1000f.npz

# BC warm start on that reference
python sgps/utils/bc_trot_warmstart.py \
    references/go2_gallop_online_1000f.npz \
    references/go2_gallop_online_bc.warmstart

# state fopg
SGPS_TASK=gallop_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_gallop_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_gallop_online_bc.warmstart \
python sgps/scripts/runner.py

# vision fopg: graft a trained state checkpoint into the vision actor
# (for these asymmetric gaits the graft is the stronger init; the
# grafted policy equals the state policy exactly at step 0 and the
# depth encoder comes online through training)
python sgps/utils/graft_vision_warmstart.py \
    logs/<state_run>/checkpoints/<steps> \
    references/go2_gallop_online_vision.warmstart
SGPS_TASK=gallop_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_gallop_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_gallop_online_vision.warmstart \
SGPS_FOPG_OVERRIDES='{"vision": true}' \
python sgps/scripts/runner.py
```

Canter is identical with `canter_online` in place of `gallop_online`.

### Crawl (`crawl_online`) and hurdle (`hurdle_online`)

Obstacle tasks on dedicated scenes (an overhead lintel to crawl under; a
0.10 m bar to gallop over). The generator plans the obstacle via
position-indexed height waypoints (see the YAML comments). Same flow as
above, with the terrain flag on the BC step; the vision stage here uses
direct vision BC (the obstacle is in frame from the start):

```bash
# 0. Reference (once per task)
SGPS_TASK=crawl_online SGPS_GENERATE_ONLY=1 python sgps/scripts/runner.py
cp logs/<run>/generated_reference.npz references/go2_crawl_online_1000f.npz
python sgps/utils/verify_crawl_ref.py   # reference acceptance gates
# (hurdle: verify_hurdle_ref.py)

# state pipeline
python sgps/utils/bc_trot_warmstart.py --terrain=crawl \
    references/go2_crawl_online_1000f.npz \
    references/go2_crawl_online_bc.warmstart
SGPS_TASK=crawl_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_crawl_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_crawl_online_bc.warmstart \
SGPS_ENV_OVERRIDES='{"env.terminate_on_deviation": true, "env.deviation_threshold": 0.6, "env.rsi_noise_base_xy": 0.05, "env.rsi_noise_base_yaw": 0.05}' \
python sgps/scripts/runner.py

# vision pipeline
python sgps/utils/bc_trot_warmstart.py --vision --terrain=crawl \
    references/go2_crawl_online_1000f.npz \
    references/go2_crawl_online_bc_vision.warmstart
SGPS_TASK=crawl_online SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_crawl_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_crawl_online_bc_vision.warmstart \
SGPS_FOPG_OVERRIDES='{"vision": true}' \
SGPS_ENV_OVERRIDES='{"env.terminate_on_deviation": true, "env.deviation_threshold": 0.6, "env.rsi_noise_base_xy": 0.05, "env.rsi_noise_base_yaw": 0.05}' \
python sgps/scripts/runner.py
```

For the hurdle task, swap `crawl` → `hurdle` throughout and add the
launch-window RSI stage documented in `sgps/cfgs/hurdle_online.yaml`
(train with the full window first, then restore and continue with
`"env.rsi_max_frame": 60` added to `SGPS_ENV_OVERRIDES` so every episode
practices launch → jump → cruise).

### Multi-skill generalist (`multiskill`, `multiskill2`)

One policy for several skills, conditioned purely by which reference
member the episode tracks. Needs the per-skill 1000-frame references
generated first (trot, canter, crawl, hurdle above):

```bash
# Build the lane ensemble (4-skill; the 2-skill variant is
#   make_multiref.py references/go2_multiskill_2ref.npz crawl,hurdle)
python sgps/utils/make_multiref.py

# Union BC warm start over the skills' recorded expert actions
python sgps/utils/bc_union_warmstart.py \
    references/go2_multiskill_bc.warmstart \
    references/go2_trot_online_1000f.npz \
    references/go2_canter_online_1000f.npz \
    references/go2_crawl_online_1000f.npz \
    references/go2_hurdle_online_1000f.npz

# Train
SGPS_TASK=multiskill SGPS_ALGO=fopg \
SGPS_FOPG_RESTORE=references/go2_multiskill_bc.warmstart \
python sgps/scripts/runner.py
```

### Rough-terrain trot (`trot_online_rough`)

Reuses the flat trot reference as a gait prior on the ±5 cm hfield:

```bash
SGPS_TASK=trot_online_rough SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/go2_trot_online_1000f.npz \
SGPS_FOPG_RESTORE=references/go2_trot_online_bc.warmstart \
python sgps/scripts/runner.py
```

### Offline dial-mpc references (`trot`, `seq_jump`)

The original offline route (needs the editable dial-mpc install): sample
a reference on the DIAL-faithful plant, convert its joint order from
dial-mpc to playground convention, then train on it:

```bash
python sgps/scripts/play_go2_sampling.py --task seq_jump \
    --reference_output_path references/go2_seqjump_sampling_ref.npz
python sgps/utils/fix_reference_leg_order.py \
    references/go2_seqjump_sampling_ref.npz   # writes *_pg.npz

SGPS_TASK=seq_jump SGPS_ALGO=fopg python sgps/scripts/runner.py
```

Prefer the `*_online` tasks: their references are generated on the
training plant, need no leg-order conversion, and record the expert
actions the BC warm start clones.

---

## Humanoid tasks

### G1 trot (`g1_trot`)

29-DoF Unitree G1 (restricted feet-only MJX plant vendored from
mujoco_playground). "Humanoid trot" = the jog gait (both feet half a
cycle apart with a flight phase) at G1-rescaled timing:

```bash
# 0. Reference (once; footfall-gated)
JAX_ENABLE_X64=1 python sgps/utils/generate_g1_reference.py
python sgps/utils/verify_h1_ref.py --robot=g1 \
    references/g1_trot_online_1000f.npz jog

# --- state pipeline ---
python sgps/utils/bc_trot_warmstart.py --robot=g1
SGPS_TASK=g1_trot SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/g1_trot_online_1000f.npz \
SGPS_FOPG_RESTORE=references/g1_trot_online_bc.warmstart \
python sgps/scripts/runner.py

# --- vision pipeline ---
python sgps/utils/bc_trot_warmstart.py --vision --robot=g1
SGPS_TASK=g1_trot SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/g1_trot_online_1000f.npz \
SGPS_FOPG_RESTORE=references/g1_trot_online_bc_vision.warmstart \
SGPS_FOPG_OVERRIDES='{"vision": true}' \
python sgps/scripts/runner.py
```

### H1 trot (`humanoid_trot`)

The 19-DoF Unitree H1 pipeline is identical in structure: swap
`--robot=h1`, `generate_h1_reference.py`, task `humanoid_trot`, and
`references/h1_trot_online_1000f.npz` in the G1 commands above.

### G1 push-crate (`g1_push_crate`) — loco-manipulation

A 0.9 m, 18 kg crate on a slide joint starting 0.35 m ahead of the
robot; the reference records the push and the tracking stages reproduce
it on schedule (a dedicated `crate_tracking` reward term — see the YAML):

```bash
# 0. Reference (once): quasi-static braced creep-push from a
#    contact-start pose. If the trajectory degrades late, keep its
#    clean prefix with sgps/utils/truncate_reference.py.
JAX_ENABLE_X64=1 python sgps/utils/generate_g1_crate_reference.py
# -> references/g1_push_crate_ref.npz

# --- state pipeline (--terrain=crate applies the push-pose action
#     anchor used at generation) ---
python sgps/utils/bc_trot_warmstart.py --robot=g1 --terrain=crate \
    references/g1_push_crate_ref.npz references/g1_crate_bc.warmstart
SGPS_TASK=g1_push_crate SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/g1_push_crate_ref.npz \
SGPS_FOPG_RESTORE=references/g1_crate_bc.warmstart \
python sgps/scripts/runner.py

# --- vision pipeline ---
python sgps/utils/bc_trot_warmstart.py --vision --robot=g1 --terrain=crate \
    references/g1_push_crate_ref.npz references/g1_crate_bc_vision.warmstart
SGPS_TASK=g1_push_crate SGPS_ALGO=fopg \
SGPS_REFERENCE_PATH=references/g1_push_crate_ref.npz \
SGPS_FOPG_RESTORE=references/g1_crate_bc_vision.warmstart \
SGPS_FOPG_OVERRIDES='{"vision": true}' \
python sgps/scripts/runner.py
```

---

## Adding a new task

Copy the closest YAML in `sgps/cfgs` (the task name is the filename),
set `gen_overrides` (gait, speed, waypoints) and `env_overrides`, and
run the same three stages. Gait names come from
`go2_sampling._GAIT_PHASES` (stand/walk/trot/canter/gallop; humanoids
add jog/walk in their `*_online_ref` modules).

## Notes

- The vendored Go2/H1/G1 XMLs and meshes derive from MuJoCo Menagerie
  (BSD-3-Clause) and google-deepmind/mujoco_playground (Apache-2.0),
  with project-specific scenes; dial-mpc (MIT) is the source of the
  DIAL-MPC algorithm and the H1 plant/gait tables.
- `sgps/training/fopg_train.py` is a JAX port of the D.VA update
  (decoupled first-order actor with an asymmetric TD-λ critic); see the
  module docstring.
