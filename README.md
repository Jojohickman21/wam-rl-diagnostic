# wam-rl-diagnostic

Whole-arm manipulation with an active end-effector constraint: an xArm 7 pushes doors, drawers and boxes closed with
its forearm while keeping a plate level with a loose object on it. The question is which parts of that should be
learned, and how far a learned push generalises to articulations it never trained on.

It started as a diagnostic of model-free RL on CloseCabinet from WACL (Huang, Seita, Bıyık, CoRL 2026, Sec. 4.1). The
current setup splits the arm: **RL controls joints 1–4 and a damped-least-squares leveler controls joints 5–7** to
keep the plate level.

## Status (2026-11-30, work in progress)

Simulation only. Nothing here has run on hardware. Most comparisons use 3 training seeds.

- **Env v3 is current.** It fixes a collision bug in v2: family objects (F and H) resized at reset kept the
  collision box of their original size, so in C MuJoCo the arm could pass into them. **Every F and H number in
  [RESULTS.md](RESULTS.md) is v2 and superseded.** T0, T1, T2, T4x and T4xneg are never resized, so their v2 physics
  was valid, but policies scored on them may have trained on the buggy F. v3 also interpolates joint targets across
  each control step and makes inertia follow an object's size. RESULTS.md has not been extended to v3 yet.
- **Training runs in MuJoCo Warp, and every reported score comes from C MuJoCo 3.3.7.**
- **Interface diagnostic.** `scripts/interface_probe.py` replaces the simulator's perfect, live contact target with what
  a camera could plausibly give: one look, biased, then frozen once the forearm covers the target. Policies can be
  trained on that interface (`--oneshot`). The error sizes it uses (1 cm, 5°, 5 cm occlusion) are assumptions, not
  measurements. Its results are not published here.
- **Not claimed yet.** The tasks above are development tasks: many policies were scored on them and several fixes
  came from their failures. A sealed generalisation test set is drafted but not built.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
uv sync
```

Python 3.11 or 3.12. Dependencies are pinned in `pyproject.toml` and `uv.lock` (MuJoCo 4.0.1).
**Reported scores use MuJoCo 3.3.7 instead:** install `requirements-results.txt` in a separate environment for those.
GPU training additionally needs `mujoco-warp==4.0.1` and `warp-lang==1.19.0` (NVIDIA GPU; a V100 needs Warp's
CUDA 12 build, and a P100 cannot compile the contact kernel).

On Linux the package sets `MUJOCO_GL=egl` for headless rendering. If the node has no EGL,
run with `MUJOCO_GL=osmesa`.

## Verify

```bash
python -m pytest                    # 161 tests (2 skipped), about 75 s with the requirements-results.txt environment
python scripts/verify_env.py        # the first-env checks below, throughput, artifacts/verify_scene.mp4
```

Warp against C MuJoCo, on a Warp-capable environment: `scripts/warp/parity.py` (one-step parity) and
`scripts/warp/oneshot_parity.py` (the one-look interface).

The rest of this section describes the original CloseCabinet env (2026-11-13), which the tests still cover.

The checks:

- 10,000 bang-bang actions (every joint at full rate, held 1 to 25 steps): no non-finite
  observation or reward, no MuJoCo solver warning, penetration under 2 mm.
- An open-loop forearm sweep (constant base-yaw rate, nothing else moves) closes the door. Contact
  force appears on link 5 only: zero on the plate, flange, links 1 to 4, link 6, carcass and floor.
  The forearm is in contact on more than 90% of the steps while the door moves.
- Reset starts out of contact. Collision capsules cover the visual meshes of links 4 to 6.

Measured 2026-11-13, Apple M-series laptop, 10 cores, under memory pressure:

| Check | Result |
|---|---|
| Random actions, 3 seeds | max penetration 1.3 to 1.5 mm, 0 warnings, 0 non-finite |
| Forearm sweep | door 1.29 rad to 0.00 rad, link 5 in contact 100% of pushing steps, 10 to 55 N while pushing, 108 N peak against the stop, plate tilt at most 2.4° |
| Env throughput | 5,000 to 5,700 steps/s on one core |
| PPO smoke run, 4 envs | 3,400 steps/s including updates |

At these rates a 2M-step run is a few minutes on 10 or more cores.

## Train and evaluate

GPU training in MuJoCo Warp (4,096 worlds; about 13k steps/s on a V100 and 17–20k on an A40, so 200M steps take
about 3 to 4.5 h):

```bash
# F+H families, one-look interface with biased frozen targets, physical stop at F's goal
python scripts/train_ppo_warp.py --exp s2k --seed 1 --tasks F+H --fixed-std 0.5 --goal-stop --oneshot freeze \
    --total-timesteps 200000000
```

The trainer checkpoints and resumes if the same command is run again. Start pools are drawn on CPU and cached.

Scoring in C MuJoCo:

```bash
python scripts/eval_policy.py WamFamilyContactFK-v0 1 T1 200 20 det --exp v3n      # 46-input policies
python scripts/interface_probe.py K H out.npz policy s2k 1                          # one-look interface, 43 inputs
python scripts/interface_probe.py K F out.npz script staged2 stop                   # a scripted baseline, F with its stop
```

CPU training (CleanRL PPO on C MuJoCo, one process per env):

```bash
python scripts/train_ppo.py --env-id WamFamilyContactFK-v0 --num-envs 8 --num-steps 1024 --total-timesteps 20000000 \
    --seed 1 --ent-coef 0.01 --update-epochs 5 --save-model
```

## Tasks

| ID | Object | Role |
|---|---|---|
| F | Box on a rail, push direction, size and position redrawn each episode | training |
| H | Hinged door, mirrored T0, size and placement redrawn | training |
| T0 | Hinged door (unmirrored) | development |
| T1 | Sliding door, pushed by a handle bar | development |
| T2 | Drawer | development |
| T4x, T4xneg | Box on a rail, near and far side | development |

Success is the joint reaching its goal. **Forearm-only success** also requires at least 90% of the motion to come
from links 4–6 with nothing else touching. An episode ends on success, when the tray object falls, or after 5 s.
[TASK_SET.md](TASK_SET.md) has the original definitions.

The 46-number observation is arm state (28), a constant tilt, the contact target relative to the forearm (3), the push
direction (3), distance to the goal and its rate (2), and forward-kinematics positions (9). The one-look interface
drops the tilt, the distance and the rate (43).

## The original CloseCabinet env

| | |
|---|---|
| Robot | xArm 7, no gripper, from `mujoco_menagerie` at `370c439`. Menagerie position actuators (kp 1500/1000/800, torque limits 50/30/20 N m). |
| Primary task | A plate held by its rim on link 7. Level means the link 7 y-axis within 25° of vertical, WACL's AxisCone. |
| Contact set | Links 4 to 6, as in WACL. Link 5 is the forearm tube. |
| Door | 0.22 m wide, 2 kg, hinge damping 2 N m s/rad, friction loss 1 N m, opens across the front of the robot. Starts at 1.0 to 1.4 rad. Success below 0.05 rad. |
| Timing | 1 kHz physics, 50 Hz control (`frame_skip` 20), 250-step episodes (5 s). |
| Action | 7 joint position-target deltas, 0.04 rad per step at full scale (2 rad/s). The target may lead the measured joint by at most 0.1 rad. |
| Observation (35; 41 in A7) | joint position 7, joint velocity 7, target minus position 7, door angle and velocity 2, previous action 7, cabinet hinge xy 2, cabinet yaw as cos and sin 2, plate tilt limit 1 (25°; in A7 the tray object's slide angle). A7 appends the object's position and velocity in the plate frame, 6. Optional tails, in this order: μ_req 1 (`observe_risk`), joint-limit margin of joints 2, 4 and 6, 3 (`observe_joint_margin`). |
| Contact model | Elliptic cone, `impratio` 10, `condim` 3, friction 0.5, `solref` 0.002 1, `solimp` 0.95 0.99 0.001 0.5 2. |

Why these choices:

- **Position deltas, not torque.** Torque control needs the policy to learn gravity compensation
  before it can hold a plate. The PD loop gives compliance for free: contact force is bounded by
  the lead clamp times kp, then by the actuator torque limit.
- **The target is in the observation.** It is integrator state. Without it two identical joint
  states can produce different torques.
- **1 kHz.** At 500 Hz the stiffest legal contact (`solref` time constant 2 × dt) let the plate
  sink 3 to 4 mm into the floor on a full-speed hit. At 1 kHz the worst case is 1.5 mm.
- **Force is averaged over substeps.** Read at the last substep only, a push on an earlier,
  lighter door (damping 0.5) showed contact on 5% of control steps; the constraint switches on
  and off at kHz under light load.
- **Isotropic friction.** MuJoCo only takes directional friction on explicit `<contact><pair>`
  entries, and the two tangent axes follow the contact frame, not the forearm. It would not
  model sliding along the link.
- **Is it Markov?** Contact forces in MuJoCo are a function of positions, velocities and
  controls, so the observation above determines them on a fixed scene. What it leaves out: the
  cabinet pose (fixed in v0, must be added once randomised) and the time left in the episode.

## Layout

```
assets/                        scenes and the xArm 7 model (header lists every difference from menagerie)
wam/close_cabinet.py           the original env; the tray, the leveler and the reward terms
wam/tasks.py                   the task set and families, contact targets, env v3
wam/warp_env.py                batched MuJoCo Warp version used for training
wam/checks.py                  random-action stress, forearm sweep, capsule coverage
scripts/train_ppo_warp.py      GPU PPO
scripts/train_ppo.py           CleanRL PPO at fe8d8a0; header lists every change
scripts/eval_policy.py         scores a policy on any task in C MuJoCo
scripts/scripted_baseline.py   the scripted pushes, direct and staged2
scripts/interface_probe.py     corrupts the contact target a policy or script sees (with interface_score*.py)
scripts/t0_*.py                the T0 failure diagnosis
scripts/warp/                  Warp vs C checks and the diagnosis of the v2 collision bug
scripts/diagnose_timeouts/     earlier failure analyses
tests/                         physics, v3 regression and interface tests
REWARD_DESIGN.md, TASK_SET.md, RESULTS.md   reward specification, task set, results through env v2
```

## Training stack

`train_ppo_warp.py` is CleanRL's `ppo_continuous_action.py` rewritten for tensors that already live on the GPU.
`train_ppo.py` is the CPU version with one process per env; its PPO update is unmodified.

## Known limits

- The arm does not collide with itself.
- Contact targets come from the simulator, with or without added bias. There is no perception.
- On F, T4x and T4xneg the goal is an arbitrary point on a rail. Without `--goal-stop` nothing stops the box there,
  and a policy that crosses the goal and keeps going still scores a success.
- Episodes end on first reaching the goal, so holding the object there is never tested.
- The Warp reach distance is approximated (five points per forearm capsule).
- Capsules approximate links 4 to 6 to within 5 mm for about 90% of mesh vertices. Links 1 to 3
  are one capsule each and are rough.
- CleanRL treats the 250-step time limit as termination and does not bootstrap from it.
- `--save-model` writes `obs_rms.npz` next to the model: each env process's
  observation-normalisation mean, variance and count, one row per process. Runs before 2026-11-18
  have no such file, so their replays rebuild the statistics and are approximate (RESULTS.md §7.1).

## Provenance

- Robot model and meshes: `google-deepmind/mujoco_menagerie`, `ufactory_xarm7/`, commit
  `370c43965323c0944b433b202aac5058b5f907a9`. UFACTORY's BSD 3-clause licence, `assets/xarm7/LICENSE`.
- PPO: `vwxyzjn/cleanrl`, `cleanrl/ppo_continuous_action.py`, commit
  `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`. MIT, `scripts/CLEANRL_LICENSE`.
