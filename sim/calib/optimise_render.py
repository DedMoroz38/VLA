"""Tune the sim's render settings so the policy plans the same from sim images as from real ones.

    cd sim
    /opt/anaconda3/envs/lerobot/bin/python calib/optimise_render.py calib/pairs/20261123_202747

Why: feature_gap.py showed that cosine similarity of SmolVLA's (frozen) image features doesn't
predict how much the plan changes, so the plan itself is the objective here.

Objective (mm, lower is better): for every pair (real frames + the measured joints and cube pose),
render both cameras with settings theta (randomise_render.py's renderer, without randomness), plan
from them, and take the gripper path (forward kinematics) of the 50-step plan vs the plan from the
real frames, same joints, same flow-matching noise (--seeds). Mean over the 50 steps, seeds and pairs.
0 would mean the policy can't tell this render from the real cameras at these frames.

Search: CMA-ES (compact numpy version below) over --groups of settings, scaled to [0, 1] within the
bounds in PARAMS, starting from the scene as it is (theta0 = today's sim). Out-of-bounds samples are
clipped for rendering and penalised.

Checks against fitting noise or one model's quirks:
  - held-out poses (--test-poses, default 311): not used by the search, reported at theta0 and the best
  - --check-checkpoint (default: the other cube model): the objective at theta0 and the best, with a
    model the search never saw (the frozen VLM is the same; only the action expert differs)

Output, in <pairs folder>/render_opt_<run>_<step>/: history.jsonl (every evaluation), best.json
(settings, as randomise_render.py episode parameters too, plus train/test/check objectives),
progress.png, compare.png (real | sim today | sim optimised, per camera, for a few pairs).
Best-so-far is written after every generation, so an interrupted run still leaves a result.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import cv2
import mujoco
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(HERE))

import joint_units  # noqa: E402
from demo_io import task_for  # noqa: E402
from eval_policy import checkpoint_joint_units, load_policy  # noqa: E402
from feature_gap import axes, panel, rng as axis_range  # noqa: E402
from pick_place_task import reset_to_ready, set_eraser_pose, task_object  # noqa: E402
from randomise_render import Randomiser  # noqa: E402
from run_policy_real import SimView  # noqa: E402
from wrist_lens import orient_wrist  # noqa: E402

DEFAULT_CKPT = "outputs/train/smolvla_cube_dr/030000/pretrained_model"
OTHER_CKPT = {"smolvla_cube_dr": "outputs/train/smolvla_cube/020000/pretrained_model",
              "smolvla_cube": "outputs/train/smolvla_cube_dr/030000/pretrained_model"}
CAMS = {"side": "ext_cam", "wrist": "wrist_cam"}

# name, group, lo, hi. Bounds: randomise_render.py's ranges, a bit wider.
PARAMS = [
    ("light_total", "light", 0.6, 1.3),            # x today's total light (headlight + ceiling)
    ("ambient_frac", "light", 0.3, 0.95),          # share of it that is ambient (higher: fainter shadows)
    ("ceiling_share", "light", 0.0, 1.0),          # of the directional rest: ceiling (casts shadows) vs headlight
    ("ceiling_bulbradius", "light", 0.02, 1.0),    # ceiling light size (softer shadow edges)
    ("white_gain", "material", 0.6, 1.1),          # white PLA arm
    ("black_gain", "material", 0.4, 1.6),          # black servos
    ("cube_grey", "material", 0.0, 0.2),
    ("table_gain", "material", 0.8, 1.15),
    ("floor_gain", "material", 0.75, 1.2),
    ("container_alpha", "material", 0.05, 0.6),
]
for _cam, _pen, _blur in (("side", 12.0, 1.5), ("wrist", 30.0, 3.5)):
    PARAMS += [
        (f"{_cam}_shadow_blur", "image", 0.3, _pen),   # px, penumbra of the (post-blurred) shadows
        (f"{_cam}_shadow_strength", "image", 0.2, 1.0),
        (f"{_cam}_gain", "image", 0.75, 1.25),
        (f"{_cam}_gamma", "image", 0.75, 1.3),
        (f"{_cam}_sat", "image", 0.6, 1.4),
        (f"{_cam}_blur", "image", 0.0, _blur),          # px, Gaussian sigma
        (f"{_cam}_noise", "image", 0.0, 4.0),           # grey levels
    ]
PARAMS += [("wrist_vignette", "image", 0.0, 0.3)]
for _cam, _dp, _dr in (("side", 0.015, 2.0), ("wrist", 0.008, 4.0)):
    PARAMS += [(f"{_cam}_d{a}", "camera", -_dp, _dp) for a in "xyz"]           # m
    PARAMS += [(f"{_cam}_r{a}", "camera", -_dr, _dr) for a in "xyz"]           # deg (rotation vector)
PARAMS += [("side_dfovy", "camera", -2.0, 2.0)]


# -- settings <-> randomise_render episode parameters ----------------------------------------------

def nominal(R):
    """Today's scene as settings."""
    m, b = R.m, R.base
    amb, hd = float(b.head_ambient.mean()), float(b.head_diffuse.mean())
    ce = float(b.light_diffuse[R.light0].mean())
    v = {"light_total": 1.0, "ambient_frac": amb / (amb + hd + ce), "ceiling_share": ce / (hd + ce),
         "ceiling_bulbradius": float(m.light_bulbradius[R.light0]), "white_gain": 1.0, "black_gain": 1.0,
         "cube_grey": float(b.mat_rgba[R.mats["cube"], 0]), "table_gain": 1.0, "floor_gain": 1.0,
         "container_alpha": float(b.mat_rgba[R.mats["container"], 3]), "wrist_vignette": 0.0}
    for cam in CAMS:
        v.update({f"{cam}_shadow_blur": 0.3, f"{cam}_shadow_strength": 1.0, f"{cam}_gain": 1.0,
                  f"{cam}_gamma": 1.0, f"{cam}_sat": 1.0, f"{cam}_blur": 0.0, f"{cam}_noise": 0.0})
        v.update({f"{cam}_{k}{a}": 0.0 for k in ("d", "r") for a in "xyz"})
    v["side_dfovy"] = 0.0
    return v


def rotvec_quat(deg_xyz):
    v = np.radians(np.asarray(deg_xyz, float))
    a = np.linalg.norm(v)
    return [1.0, 0.0, 0.0, 0.0] if a < 1e-12 else [math.cos(a / 2), *(math.sin(a / 2) * v / a)]


def episode_params(v, R):
    """Settings -> a randomise_render.py episode dict (no randomness: no extra lights, distractors,
    tints, illumination field or JPEG)."""
    total = v["light_total"] * float(R.base.head_ambient.mean() + R.base.head_diffuse.mean()
                                     + R.base.light_diffuse[R.light0].mean())
    amb = total * v["ambient_frac"]
    rest = total - amb
    p = {"head_ambient": amb, "head_diffuse": rest * (1 - v["ceiling_share"]),
         "ceiling": rest * v["ceiling_share"], "extra_lights": [], "ceiling_bulbradius": v["ceiling_bulbradius"],
         "light_tint": [1.0] * 3, "white_gain": v["white_gain"], "white_tint": [1.0] * 3,
         "black_gain": v["black_gain"], "cube_grey": v["cube_grey"], "table_gain": v["table_gain"],
         "table_tint": [1.0] * 3, "floor_gain": v["floor_gain"], "floor_tint": [1.0] * 3,
         "container_alpha": v["container_alpha"], "container_tint": [1.0] * 3, "tape_tint": [1.0] * 3,
         "side_dfovy": v["side_dfovy"], "distractors": [], "cube_in_container": False}
    for cam in CAMS:
        p[f"{cam}_dpos"] = [v[f"{cam}_d{a}"] for a in "xyz"]
        p[f"{cam}_drot"] = rotvec_quat([v[f"{cam}_r{a}"] for a in "xyz"])
        p[f"{cam}_img"] = {"shadow_blur": v[f"{cam}_shadow_blur"], "shadow_strength": v[f"{cam}_shadow_strength"],
                           "field_amp": 0.0, "field_seed": 0, "vignette": v["wrist_vignette"] if cam == "wrist" else 0.0,
                           "gain": v[f"{cam}_gain"], "gamma": v[f"{cam}_gamma"], "wb": [1.0] * 3,
                           "sat": v[f"{cam}_sat"], "blur": v[f"{cam}_blur"], "noise": v[f"{cam}_noise"], "jpeg": None}
    return p


class FixedJitter:
    """Stands in for the frame rng in Randomiser.look: no per-frame gain/blur jitter (scalar draws
    return their mean), but real pixel noise from a seeded generator (same per pair every time)."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc if size is None else self.g.normal(loc, scale, size)


def render_pair(R, q_sim, pose, seed):
    """Both cameras at these joints and cube pose with R's current episode settings, as the policy
    sees them (wrist lens-distorted and rotated)."""
    m, d = R.m, R.d
    reset_to_ready(m, d)
    d.qpos[:6] = q_sim
    set_eraser_pose(m, d, *pose, object_body=task_object(m))
    m.light_diffuse[:] = R.light_diffuse_ep
    m.vis.headlight.ambient[:] = R.head_ep[0]
    for cam, (pos, quat) in R.cam_ep.items():
        m.cam_pos[R.cam[cam]], m.cam_quat[R.cam[cam]] = pos, quat
    mujoco.mj_forward(m, d)
    cast = m.light_castshadow.copy()
    jit = FixedJitter(seed)
    out = {}
    for tag, cam in CAMS.items():
        img = R.soft_shadows(cam, tag, cast)
        if tag == "wrist":
            img = orient_wrist(R.lens.distort(img))
        out[tag] = R.look(img, tag, jit)
    return out


# -- batched planning -------------------------------------------------------------------------------

class BatchPlanner:
    def __init__(self, ckpt, device, task, seeds, batch):
        self.device = device
        self.policy, self.pre, self.post = load_policy(str(ckpt), device)
        self.units = checkpoint_joint_units(self.pre)
        self.task, self.batch = task, batch
        cfg = self.policy.config
        self.shape = (cfg.chunk_size, cfg.max_action_dim)
        self.set_seeds(seeds)

    def set_seeds(self, n, first=1000):
        self.noises = [torch.randn((1, *self.shape), generator=torch.Generator().manual_seed(first + s))
                       for s in range(n)]

    def _obs(self, state, imgs):
        from lerobot.policies.utils import prepare_observation_for_inference
        obs = {"observation.state": np.asarray(state, np.float32)}
        for tag, cam in CAMS.items():
            obs[f"observation.images.{cam}"] = np.ascontiguousarray(imgs[tag])
        return self.pre(prepare_observation_for_inference(obs, torch.device(self.device), self.task, "so101"))

    @staticmethod
    def _collate(parts):
        out = {}
        for k, v in parts[0].items():
            if torch.is_tensor(v):
                out[k] = torch.cat([p[k] for p in parts], 0)
            elif isinstance(v, list):
                out[k] = [x for p in parts for x in p[k]]
            else:
                out[k] = v
        return out

    def plan(self, states, imgs):
        """len(states) observations x every seed -> (seeds, n, chunk, 6) actions, checkpoint units."""
        jobs = [(s, i) for s in range(len(self.noises)) for i in range(len(states))]
        obs = [self._obs(st, im) for st, im in zip(states, imgs)]
        out = np.zeros((len(self.noises), len(states), self.shape[0], 6), np.float32)
        for k in range(0, len(jobs), self.batch):
            part = jobs[k:k + self.batch]
            b = self._collate([obs[i] for _, i in part])
            noise = torch.cat([self.noises[s] for s, _ in part], 0).to(self.device)
            self.policy.reset()
            with torch.inference_mode():
                a = self.post(self.policy.predict_action_chunk(b, noise=noise))
            a = a.float().cpu().numpy().reshape(len(part), -1, 6)
            for (s, i), x in zip(part, a):
                out[s, i] = x
        return out


# -- CMA-ES (Hansen's standard (mu/mu_w, lambda) update, no restarts) ------------------------------

class CMA:
    def __init__(self, x0, sigma, popsize=None, seed=0):
        n = len(x0)
        self.n, self.m, self.sigma = n, np.array(x0, float), sigma
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C, self.B, self.D = np.eye(n), np.eye(n), np.ones(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        return self.m + self.sigma * (z * self.D) @ self.B.T

    def tell(self, xs, fs):
        self.gen += 1
        idx = np.argsort(fs)[:self.mu]
        old = self.m.copy()
        ys = (np.asarray(xs)[idx] - old) / self.sigma
        yw = self.w @ ys
        self.m = old + self.sigma * yw
        c_isqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * c_isqrt @ yw
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin
                < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (ys.T * self.w) @ ys)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.C = (self.C + self.C.T) / 2
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))


# -- objective --------------------------------------------------------------------------------------

class Problem:
    def __init__(self, R, sim, jmap, pairs, folder, names, base):
        self.R, self.sim, self.jmap, self.names, self.base = R, sim, jmap, names, base
        self.lo = np.array([p[2] for p in PARAMS if p[0] in names])
        self.hi = np.array([p[3] for p in PARAMS if p[0] in names])
        self.pairs = pairs
        self.real = {e["n"]: {tag: cv2.cvtColor(cv2.imread(str(folder / e["files"][f"real_{tag}"])), cv2.COLOR_BGR2RGB)
                              for tag in CAMS} for e in pairs}
        self.q_real = {e["n"]: np.array(e["joints_real"], np.float32) for e in pairs}

    def values(self, z):
        """[0, 1] vector of the searched settings -> full settings dict."""
        v = dict(self.base)
        v.update(zip(self.names, self.lo + np.clip(z, 0, 1) * (self.hi - self.lo)))
        return v

    def to_z(self, v):
        return np.array([(v[n] - lo) / (hi - lo) for n, lo, hi in zip(self.names, self.lo, self.hi)])

    def render(self, v, pairs):
        self.R.set_episode(episode_params(v, self.R))
        return [render_pair(self.R, self.jmap.real_to_sim(self.q_real[e["n"]]), tuple(e["pose"]), 7 + e["n"])
                for e in pairs]

    def paths(self, planner, acts):
        """(seeds, n, T, 6) -> (seeds, n, T, 3) gripper positions, m."""
        flat = acts.reshape(-1, 6)
        q = self.jmap.real_to_sim(flat) if planner.units == "real" else flat
        return self.sim.gripper_path(q).reshape(*acts.shape[:3], 3)

    def real_paths(self, planner, pairs):
        acts = planner.plan([self.q_real[e["n"]] for e in pairs], [self.real[e["n"]] for e in pairs])
        return self.paths(planner, acts)

    def score(self, planner, v, pairs, ref, imgs=None):
        """Mean gripper-path distance (mm) of plans from sim renders vs from the real frames, plus the
        endpoint's radial offset (mm, negative = short of the cube) and per-pair values."""
        imgs = imgs or self.render(v, pairs)
        p = self.paths(planner, planner.plan([self.q_real[e["n"]] for e in pairs], imgs))
        d = np.linalg.norm(p - ref, axis=-1).mean(-1) * 1000                # (seeds, n)
        u = np.array([np.asarray(e["pose"][:2]) / np.linalg.norm(e["pose"][:2]) for e in pairs])
        rad = ((p[:, :, -1, :2] - ref[:, :, -1, :2]) * u).sum(-1).mean(0) * 1000   # sim end vs real end
        return float(d.mean()), float(rad.mean()), d.mean(0).tolist()


# -- figures ----------------------------------------------------------------------------------------

def compare_figure(prob, pairs, v0, v1, ids):
    sel = [e for e in pairs if e["n"] in ids]
    a, b = prob.render(v0, sel), prob.render(v1, sel)
    rows = []
    for e, i0, i1 in zip(sel, a, b):
        tiles = []
        for tag in CAMS:
            for name, img in (("real", prob.real[e["n"]][tag]), ("sim today", i0[tag]), ("sim optimised", i1[tag])):
                h, w = img.shape[:2]
                t = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (round(w * 240 / h), 240), interpolation=cv2.INTER_AREA)
                cv2.putText(t, f"{e['n']:03d} {tag} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def progress_figure(hist, f0_train, f0_test, best_test):
    img = panel((640, 320))
    gens = sorted({h["gen"] for h in hist})
    best, mean = [], []
    for g in gens:
        f = [h["train_mm"] for h in hist if h["gen"] == g]
        best.append(min(f))
        mean.append(float(np.mean(f)))
    run_best = list(np.minimum.accumulate(best))
    allv = best + mean + [f0_train] + [x for x in (f0_test, best_test) if x is not None]
    to_px = axes(img, (0, max(gens[-1], 1)), axis_range(allv), "objective (mm): train best/gen, mean/gen, "
                 "best so far; today = dashed", "generation")
    for ys, col in ((mean, (200, 200, 200)), (best, (220, 160, 60)), (run_best, (180, 80, 0))):
        cv2.polylines(img, [np.array([to_px(g, y) for g, y in zip(gens, ys)], np.int32)], False, col, 2, cv2.LINE_AA)
    for y, col in ((f0_train, (180, 80, 0)), (f0_test, (0, 0, 200))):
        if y is not None:
            p0, p1 = to_px(0, y), to_px(max(gens[-1], 1), y)
            for x in range(p0[0], p1[0], 12):
                cv2.line(img, (x, p0[1]), (min(x + 6, p1[0]), p0[1]), col, 1)
    if best_test is not None:
        cv2.circle(img, to_px(gens[-1], best_test), 5, (0, 0, 200), -1)
        cv2.putText(img, "test at best", (to_px(gens[-1], best_test)[0] - 90, to_px(gens[-1], best_test)[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1, cv2.LINE_AA)
    return img


# -- main ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="?", default="calib/pairs/20261123_202747")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--check-checkpoint", default="auto", help="second model for the final check ('none' to skip)")
    ap.add_argument("--groups", nargs="+", default=["light", "material", "image"],
                    choices=["light", "material", "image", "camera"],
                    help="settings to search (default: light material image; camera pose is calibrated)")
    ap.add_argument("--test-poses", type=int, nargs="*", default=[311])
    ap.add_argument("--exclude-poses", type=int, nargs="*", default=[300],
                    help="default 300: a second cube sits in the real container there")
    ap.add_argument("--seeds", type=int, default=1, help="noise seeds during the search (default 1)")
    ap.add_argument("--final-seeds", type=int, default=3,
                    help="fresh seeds (never searched with) for the final scores of today's and the best settings")
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--sigma", type=float, default=0.2, help="initial step, in [0, 1] units of each range")
    ap.add_argument("--batch", type=int, default=24, help="observations per forward pass")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rescore", action="store_true",
                    help="skip the search: final scores for the best evaluation in <out>/history.jsonl")
    a = ap.parse_args()

    folder = pathlib.Path(a.pairs)
    folder = folder if folder.is_absolute() else SIM / folder
    ckpt = pathlib.Path(a.checkpoint)
    ckpt = ckpt if ckpt.is_absolute() else SIM / ckpt
    run = f"{ckpt.parent.parent.name}_{ckpt.parent.name}" if ckpt.name == "pretrained_model" else ckpt.name
    out = pathlib.Path(a.out) if a.out else folder / f"render_opt_{run}"
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((folder / "pairs.json").read_text())
    pairs = [e for e in index["pairs"] if e["pose_id"] not in set(a.exclude_poses)]
    train = [e for e in pairs if e["pose_id"] not in set(a.test_poses)]
    test = [e for e in pairs if e["pose_id"] in set(a.test_poses)]
    device = a.device or ("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    R = Randomiser(SIM / index["scene"])
    sim = SimView(SIM / index["scene"])
    jmap = joint_units.JointMap.load()
    base = nominal(R)
    names = [p[0] for p in PARAMS if p[1] in a.groups]
    prob = Problem(R, sim, jmap, pairs, folder, names, base)
    planner = BatchPlanner(ckpt, device, task_for(sim.obj), a.seeds, a.batch)

    # sanity: today's settings through this renderer vs the sim frames saved with the pairs
    e0 = train[0]
    r0 = prob.render(base, [e0])[0]
    diff = {tag: float(np.abs(r0[tag].astype(float) - cv2.cvtColor(cv2.imread(str(folder / e0["files"][f"sim_{tag}"])),
                                                                   cv2.COLOR_BGR2RGB).astype(float)).mean())
            for tag in CAMS}
    print(f"{len(train)} train pairs, {len(test)} test pairs (poses {a.test_poses}); {len(names)} settings "
          f"({', '.join(a.groups)}); {ckpt.parent.parent.name}/{ckpt.parent.name} on {device}, {a.seeds} seeds")
    print(f"renderer check, today's settings vs saved sim frames: mean abs diff side {diff['side']:.1f}, "
          f"wrist {diff['wrist']:.1f} grey levels (soft-shadow path; small is fine)")

    t0 = time.time()
    ref_train, ref_test = prob.real_paths(planner, train), prob.real_paths(planner, test) if test else None
    f0, r0_rad, f0_pairs = prob.score(planner, base, train, ref_train)
    g0_test = prob.score(planner, base, test, ref_test) if test else None
    t_eval = time.time() - t0
    print(f"today's sim: train {f0:.2f} mm (end radial {r0_rad:+.1f}), test "
          f"{g0_test[0] if g0_test else float('nan'):.2f} mm; ~{t_eval / 2:.0f} s per evaluation")

    z0 = prob.to_z(base)
    es = CMA(z0, a.sigma, a.popsize, a.seed)
    if not a.rescore:
        print(f"CMA-ES: {es.lam} per generation x {a.generations} generations = {es.lam * a.generations} "
              f"evaluations, ~{es.lam * a.generations * t_eval / 2 / 60:.0f} min")

    def write_best(best, finished=False):
        vb = prob.values(np.array(best["z"]))
        (out / "best.json").write_text(json.dumps({
            "pairs_folder": str(folder), "checkpoint": str(ckpt), "groups": a.groups, "seeds": a.seeds,
            "train_poses": sorted({e["pose_id"] for e in train}), "test_poses": a.test_poses,
            "today": {"train_mm": f0, "end_radial_mm": r0_rad, "test_mm": g0_test and g0_test[0]},
            "best": {"train_mm": best["train_mm"], "end_radial_mm": best.get("end_radial_mm"), "generation": best["gen"]},
            "settings": {n: float(vb[n]) for n in names}, "settings_today": {n: float(base[n]) for n in names},
            "episode_params": episode_params(vb, R), "finished": finished}, indent=1))

    best = {"train_mm": f0, "end_radial_mm": r0_rad, "z": z0.tolist(), "gen": 0}
    if a.rescore:
        # no search: take the best evaluation of an earlier run's history (its settings as rendered)
        hist = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines() if line.strip()]
        h = min(hist, key=lambda h: h["train_mm"])
        v = dict(base)
        v.update(h["values"])
        best = {"train_mm": h["train_mm"], "end_radial_mm": h["end_radial_mm"], "z": prob.to_z(v).tolist(),
                "gen": h["gen"]}
        print(f"rescoring the best of {len(hist)} evaluations in history.jsonl: {h['train_mm']:.2f} mm "
              f"(gen {h['gen']})")
        write_best(best)
    hist_f = open(out / "history.jsonl", "a" if a.rescore else "w")
    hist = hist if a.rescore else []
    for gen in range(1, 0 if a.rescore else a.generations + 1):
        xs = es.ask()
        fs = []
        for x in xs:
            pen = 100.0 * float(((x - np.clip(x, 0, 1)) ** 2).sum())
            vx = prob.values(x)
            f, rad, _ = prob.score(planner, vx, train, ref_train)
            h = {"gen": gen, "train_mm": f, "end_radial_mm": rad, "penalty": pen,
                 "values": {n: float(vx[n]) for n in names}}
            hist.append(h)
            hist_f.write(json.dumps(h) + "\n")
            fs.append(f + pen)                           # the penalty steers CMA-ES back inside the bounds;
            if f < best["train_mm"]:                     # what was rendered and scored is the clipped point
                best = {"train_mm": f, "end_radial_mm": rad, "z": np.clip(x, 0, 1).tolist(), "gen": gen}
        hist_f.flush()
        es.tell(xs, fs)
        print(f"gen {gen:3d}: best {min(fs):6.2f}  mean {np.mean(fs):6.2f}  best so far {best['train_mm']:6.2f} "
              f"(gen {best['gen']})  sigma {es.sigma:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        write_best(best)
    hist_f.close()

    # final scores, with fresh noise seeds the search never used
    vb = prob.values(np.array(best["z"]))
    planner.set_seeds(a.final_seeds, first=5000)
    ref_train = prob.real_paths(planner, train)
    ref_test = prob.real_paths(planner, test) if test else None
    final = {}
    for key, v in (("today", base), ("best", vb)):
        tr = prob.score(planner, v, train, ref_train)
        te = prob.score(planner, v, test, ref_test) if test else (None, None, None)
        final[key] = {"train_mm": tr[0], "train_end_radial_mm": tr[1], "train_per_pair_mm": tr[2],
                      "test_mm": te[0], "test_end_radial_mm": te[1], "test_per_pair_mm": te[2]}
    f0_search = f0
    f0, r0_rad, f0_pairs = final["today"]["train_mm"], final["today"]["train_end_radial_mm"], final["today"]["train_per_pair_mm"]
    fb_test = (final["best"]["test_mm"], final["best"]["test_end_radial_mm"]) if test else None
    g0_test = (final["today"]["test_mm"], final["today"]["test_end_radial_mm"]) if test else None
    result = json.loads((out / "best.json").read_text())
    result["final_seeds"] = a.final_seeds
    result["final"] = final
    check = None
    other = OTHER_CKPT.get(ckpt.parent.parent.name) if a.check_checkpoint == "auto" else a.check_checkpoint
    if other and other != "none":
        del planner
        if device == "mps":
            torch.mps.empty_cache()
        cp = pathlib.Path(other)
        cp = cp if cp.is_absolute() else SIM / cp
        chk = BatchPlanner(cp, device, task_for(sim.obj), a.final_seeds, a.batch)
        chk.set_seeds(a.final_seeds, first=5000)
        ref_all = prob.real_paths(chk, pairs)
        c0, c0r, _ = prob.score(chk, base, pairs, ref_all)
        c1, c1r, _ = prob.score(chk, vb, pairs, ref_all)
        check = {"checkpoint": str(cp), "all_pairs_today_mm": c0, "all_pairs_best_mm": c1,
                 "today_end_radial_mm": c0r, "best_end_radial_mm": c1r}
    result["check"] = check
    result["finished"] = True
    (out / "best.json").write_text(json.dumps(result, indent=1))

    test_ids = [e["n"] for e in test][:2]
    train_ids = [e["n"] for e in sorted(train, key=lambda e: -f0_pairs[train.index(e)])][:2]
    cv2.imwrite(str(out / "compare.png"), compare_figure(prob, pairs, base, vb, set(train_ids + test_ids)))
    cv2.imwrite(str(out / "progress.png"), progress_figure(hist, f0_search, None, None))

    print("\nsettings (today -> optimised; * = at a bound)")
    for n, lo, hi in zip(names, prob.lo, prob.hi):
        flag = "*" if min(vb[n] - lo, hi - vb[n]) < 0.02 * (hi - lo) else " "
        print(f"  {n:22s} {base[n]:8.3f} -> {vb[n]:8.3f} {flag}  [{lo:g}, {hi:g}]")
    print(f"\nplan gap to real (mm)   today   optimised   (search seeds: {f0_search:.2f} -> {best['train_mm']:.2f}; "
          f"below: {a.final_seeds} fresh seeds)")
    print(f"  train ({len(train):2d} pairs)      {f0:6.2f}   {final['best']['train_mm']:6.2f}")
    if test:
        print(f"  test  ({len(test):2d} pairs)      {g0_test[0]:6.2f}   {fb_test[0]:6.2f}   (poses {a.test_poses}, not searched)")
    if check:
        print(f"  other model, all pairs {check['all_pairs_today_mm']:6.2f}   {check['all_pairs_best_mm']:6.2f}   "
              f"({pathlib.Path(check['checkpoint']).parent.parent.name})")
    print(f"  end radial offset (sim plan end minus real plan end, along base->cube): train "
          f"{r0_rad:+.1f} -> {final['best']['train_end_radial_mm']:+.1f} mm"
          + (f", test {g0_test[1]:+.1f} -> {fb_test[1]:+.1f} mm" if test else ""))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
