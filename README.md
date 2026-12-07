# wam-rl-diagnostic

Whole-arm manipulation with an active end-effector constraint: an xArm 7 pushes doors, drawers and boxes closed with
its forearm while keeping a plate level with a loose object on it. The question is which parts of that should be
learned, and how far a learned push generalises to articulations it never trained on.

It started as a diagnostic of model-free RL on CloseCabinet from WACL (Huang, Seita, Bıyık, CoRL 2026, Sec. 4.1). The
arm is split: **RL controls joints 1–4 and a damped-least-squares leveler controls joints 5–7** to keep the plate level.

## Status (work in progress)

Simulation only. Nothing here has run on hardware. Most comparisons use 3 training seeds.

- **Env v3.** Family objects (F and H) resized at reset get their inertia, solver weights and collision tree refit.
  Every F and H number in [RESULTS.md](RESULTS.md) is env v2 and superseded.
- **Training runs in MuJoCo Warp; every reported score comes from C MuJoCo.**
- **The policy sees a one-look contact target:** one biased look, frozen once the forearm covers the target. The error
  sizes (1 cm and 5° when scoring, up to 3 cm and 10° in training, 5 cm occlusion) are assumptions, not measurements.
- **Not claimed yet.** The tasks below are development tasks: many policies were scored on them and several fixes came
  from their failures.

**History.** Tag `pre-simplify` is the code before the 2026-12-06 simplification: the original CloseCabinet env and
its ablation variants (A0–A27), the CPU CleanRL trainer, the descriptor, label and multi-task conditionings, the
substep-credit and recovery-practice options, and every diagnostic script that log.md cites. Check it out to rerun
any of those. The simplified env reproduces that code bit for bit on the current method (`tests/golden.npz`).

## Setup

```bash
uv sync                    # Python 3.11 or 3.12; MuJoCo 4.0.1
uv sync --extra warp       # GPU training: mujoco-warp 4.0.1, warp-lang 1.19.0 (NVIDIA GPU; P100s cannot compile it)
```

On Linux the package sets `MUJOCO_GL=egl` for headless rendering; without EGL, run with `MUJOCO_GL=osmesa`.
`requirements-results.txt` pins MuJoCo 3.3.7 for the earlier reported numbers.

## Check

```bash
uv run pytest                                  # golden replays (C and Warp-on-CPU), resize and contact physics
uv run ruff check . && uv run basedpyright     # lint and strict types; first: pybind11-stubgen mujoco -o typings
```

## Train and evaluate

```bash
# F+H families, one-look frozen targets, F's physical goal stop, action std 0.5, 200M steps (3-4.5 h on one GPU)
python scripts/train.py --exp s2k --seed 1
sbatch --array=1-3 --export=ALL,MANIFEST=seeds.txt,EXP=s2k,PROGRESS=progress.txt slurm/train_warp.sh

python scripts/evaluate.py T0 onelook --policy s2k:1 --out rows.npz   # 200 paired scenes, C MuJoCo
python scripts/evaluate.py H perfect --script staged2 --video clips/  # the scripted baseline, one clip per scene
```

Rerunning a training command resumes from its last checkpoint. Start pools are drawn on CPU by the C env and cached in
`runs/`.

## Tasks

| ID | Object | Role |
|---|---|---|
| F | Box on a rail; push direction, size and position redrawn each episode; a stop at the goal | training |
| H | Hinged door, mirrored T0; size and placement redrawn | training |
| T0 | Hinged door (unmirrored) | development |
| T1 | Sliding door, pushed by a handle bar | development |
| T2 | Drawer | development |
| T4x, T4xneg | Box on a rail, near and far side, stop at the goal | development |

Success is the joint reaching its goal. **Forearm-only success** also requires at least 90% of the motion to come from
links 4–6 with nothing else touching. An episode ends on success, when the tray object leaves the plate, or after 5 s.
[TASK_SET.md](TASK_SET.md) has the original definitions, [REWARD_DESIGN.md](REWARD_DESIGN.md) the reward.

The observation (43 numbers): joint positions, velocities and target leads (21), the previous action (7, joints 5–7 as
the leveler moved them), the seen contact target relative to the forearm (3), the push direction (3), and the elbow,
forearm and wrist positions (9).

| | |
|---|---|
| Robot | xArm 7, no gripper, from `mujoco_menagerie` at `370c439`. Position actuators (kp 1500/1000/800, torque limits 50/30/20 N m). |
| Tray | A 3 cm radius cylinder on a 9 cm radius plate on link 7; friction drawn so it slides at 15–35° of tilt. |
| Timing | 1 kHz physics, 50 Hz control, targets ramped across the 20 substeps, 250-step episodes. |
| Action | Joint 1–4 position-target deltas, 0.04 rad per step at full scale; a target may lead its joint by at most 0.1 rad. |
| Contact | Elliptic cone, `impratio` 10, `condim` 3, friction 0.5, `solref` 0.002 1, noslip and multiccd on for the tray. |

Why these choices:

- **Position deltas, not torque.** Torque control needs the policy to learn gravity compensation before it can hold a
  plate. The PD loop gives compliance: contact force is bounded by the lead clamp times kp, then the torque limit.
- **The target is in the observation.** It is integrator state; without it two identical joint states can produce
  different torques.
- **1 kHz.** At 500 Hz the stiffest legal contact let the plate sink 3–4 mm into the floor on a full-speed hit.
- **Force is averaged over substeps.** Under light load the contact constraint switches on and off at kHz.

## Known limits

- The arm does not collide with itself. Links 1–3 are one capsule each.
- Contact targets come from the simulator, with or without added bias. There is no perception.
- Episodes end on first reaching the goal, so holding the object there is never tested.
- Warp's reach distance is approximated (five points per forearm capsule).
- CleanRL treats the 250-step time limit as termination and does not bootstrap from it.

## Layout

```
assets/             scenes and the xArm 7 model (header lists every difference from menagerie)
wam/env.py          the C MuJoCo env: tasks, reset draws, leveler, reward, contact target and view
wam/warp_env.py     the batched Warp env used for training, and the C-drawn start pools
wam/policy.py       the PPO agent and a frozen trained policy
scripts/train.py    PPO on the Warp env
scripts/evaluate.py a policy or the scripted push on paired scenes, in C MuJoCo
slurm/train_warp.sh snoopy1 array job
tests/              golden replays and physics checks
```

## Provenance

- Robot model and meshes: `google-deepmind/mujoco_menagerie`, `ufactory_xarm7/`, commit
  `370c43965323c0944b433b202aac5058b5f907a9`. UFACTORY's BSD 3-clause licence, `assets/xarm7/LICENSE`.
- PPO: `vwxyzjn/cleanrl`, `cleanrl/ppo_continuous_action.py`, commit `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`. MIT,
  `scripts/CLEANRL_LICENSE`.
