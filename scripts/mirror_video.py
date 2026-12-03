"""Original and mirrored episodes side by side: same policy, same scene, same start, same corruption (arm K).

Left: the policy sees the scene as it is. Right: a mirrored training episode -- it sees the sagittal reflection and its
action is reflected back -- drawn as the reflected world, i.e. what the policy perceives. The reflection is exact: the
camera is reflected across y = 0 and the image flipped. Top row overview camera, bottom row from above.
Orange ball and stick: the target and push direction the policy is given. Scenes: the first two of each group.

    python scripts/mirror_video.py <exp> <seed> <out dir>
"""
import sys
from pathlib import Path

import imageio.v2 as iio
import mujoco
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "scripts")
import interface_probe as ip  # noqa: E402
from wam.tasks import TaskEnv  # noqa: E402

exp, seed, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
W, H, FPS = 560, 420, 25  # 50 Hz control shown at half speed
BAR, HEAD = 80, 40
font, big = (ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s) for s in (17, 22))
sign, act_sign = np.ones(46, np.float32), np.array([-1, 1, -1, 1], np.float32)  # as warp_env.MIRROR_OBS / MIRROR_ACTION
sign[[b + j for b in (0, 7, 14, 21) for j in (0, 2, 4, 6)] + [30, 33, 38, 41, 44]] = -1
path, mean, var = ip.normaliser(exp, seed)
w = torch.load(path, map_location="cpu", weights_only=True)
keep = [i for i in range(46) if i not in (28, 35, 36)]
actor = nn.Sequential(nn.Linear(43, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = "K", True


def act(obs, mirror):
    x = np.clip(((obs * sign if mirror else obs)[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
    with torch.no_grad():
        a = actor(torch.tensor(x)[None])[0].clamp(-1, 1).numpy()
    return a * act_sign if mirror else a


def camera(view, mirror):
    cam, s = mujoco.MjvCamera(), -1.0 if mirror else 1.0
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if view == "overview":  # the scenes' overview camera as a free camera
        pos, forward, cam.distance = np.array([1.25, -0.95 * s, 1.15]), np.array([-0.64, 0.48 * s, -0.6]), 1.5
        cam.azimuth, cam.elevation = np.degrees(np.arctan2(forward[1], forward[0])), np.degrees(np.arcsin(forward[2]))
        cam.lookat[:] = pos + cam.distance * forward
    else:
        cam.distance, cam.azimuth, cam.elevation = 1.75, 0.0, -90.0
        cam.lookat[:] = [0.25, 0.0, 0.45]
    return cam


def draw(env, renderer, view, mirror):
    renderer.update_scene(env.data, camera(view, mirror))
    target, direction = env.contact_target()
    for k in range(9):
        g = renderer.scene.geoms[renderer.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.02 if k == 0 else 0.007] * 3, target + 0.022 * k * direction,
                            np.eye(3).ravel(), np.array([1.0, 0.5, 0.0, 1.0], np.float32))
        renderer.scene.ngeom += 1
    image = renderer.render()
    return image[:, ::-1] if mirror else image


def episode(task, scene, mirror):
    env = ip.InterfaceEnv(task=task, conditioning="contact_fk", goal_stop=True)
    for _ in range(scene + 1):  # the scored run's resets: MuJoCo's derived constants depend on them at rounding level
        obs, _ = env.reset()
    renderer, frames, touched = mujoco.Renderer(env.model, H, W), [], []
    _, d = TaskEnv.contact_target(env)
    azimuth = np.degrees(np.arctan2(d[1] * (-1 if mirror else 1), d[0])) % 360
    for t in range(250):
        obs, _, done, _, info = env.step(act(obs, mirror))
        now = [n for n in ("upper", "link4", "link5", "link6", "ee") if info[f"force/door_{n}"] > 1.0]
        touched += [n for n in now if n not in touched]
        frames.append((np.vstack([draw(env, renderer, v, mirror) for v in ("overview", "top")]), t + 1,
                       100 * (1 - env._distance() / env.start_distance), "+".join(now) or "-"))
        if done:
            break
    renderer.close()
    outcome = "SPILL" if info["task/spill"] else "REACHED GOAL" if info["task/success"] else "TIMEOUT"
    if info["task/success"] and info["task/spill"]:
        outcome = "REACHED GOAL + SPILL"
    return frames, outcome, info["task/valid_fraction"], azimuth, info["task/success"], "+".join(touched) or "none"


def clip(task, scene, group):
    sides = [episode(task, scene, m) for m in (False, True)]
    frames, n = [], max(len(s[0]) for s in sides)
    for t in range(n + FPS + FPS // 2):
        canvas = Image.new("RGB", (2 * W + 8, HEAD + 2 * H + BAR), (12, 12, 12))
        pen = ImageDraw.Draw(canvas)
        pen.text((10, 8), f"{task}  scene {scene}  {group}   |   {exp} seed {seed}, one-look inputs (K), half speed, MuJoCo {mujoco.__version__}", font=big, fill="white")
        for k, (fr, outcome, valid, az, _, touched) in enumerate(sides):
            image, step, progress, now = fr[min(t, len(fr) - 1)]
            x = k * (W + 8)
            canvas.paste(Image.fromarray(image), (x, HEAD))
            y = HEAD + 2 * H + 6
            title = "MIRRORED (as the policy sees it)" if k else "ORIGINAL"
            pen.text((x + 10, y), f"{title}   push {az:.0f} deg", font=big, fill=(255, 200, 120) if k else (150, 200, 255))
            end = t >= len(fr) - 1
            line = f"{outcome}   valid motion {100 * valid:.0f}%   touched {touched}" if end else f"t {step * 0.02:.2f} s   moved {progress:.0f}%   touching: {now}"
            pen.text((x + 10, y + 32), line, font=font, fill=(255, 255, 140) if end else "white")
        frames.append(np.asarray(canvas))
    return frames, sides


env = ip.InterfaceEnv(task="F", conditioning="contact_fk", goal_stop=True)
bins = {"-10..10 deg": (350, 20), "50..80 deg": (50, 30), "80..110 deg": (80, 30), "210..230 deg": (210, 20), "230..250 deg": (230, 20)}
groups = {k: [] for k in bins}
for i in range(ip.SCENES):
    env.reset()
    _, d = TaskEnv.contact_target(env)
    az = np.degrees(np.arctan2(d[1], d[0])) % 360
    for k, (lo, width) in bins.items():
        if (az - lo) % 360 < width and len(groups[k]) < 2:
            groups[k].append(i)
jobs = [("F", s, k) for k, v in groups.items() for s in v] + [(t, s, "") for t in ("H", "T0", "T1") for s in (0, 1)]
out.mkdir(parents=True, exist_ok=True)
scored = {t: np.load(f"runs/diagnostics/iface/s2/K_{t}_{exp}_{seed}.npz")["rows"] for t in ("F", "H", "T0", "T1")}
writers = {}
for task, scene, group in jobs:
    frames, (a, b) = clip(task, scene, group)
    row = scored[task][scene]
    match = bool(a[4]) == bool(row[0]) and abs(a[2] - row[1]) < 1e-9
    print(f"{task} scene {scene} {group} | original {a[1]} valid {a[2]:.2f} touched {a[5]} | mirrored {b[1]} valid {b[2]:.2f} touched {b[5]} | matches scored run: {match}", flush=True)
    for name in ("all", task):
        if name not in writers:
            writers[name] = iio.get_writer(out / f"mirror_{exp}_seed{seed}_{name}.mp4", fps=FPS, codec="libx264", macro_block_size=4, quality=7)
        for f in frames:
            writers[name].append_data(f)
for writer in writers.values():
    writer.close()
