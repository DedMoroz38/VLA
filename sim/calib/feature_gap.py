"""Sim-to-real gap as the policy sees it: cosine similarity of SmolVLA's image features on matched
real / sim pairs, and whether it predicts how much the policy's plan changes.

    cd sim
    /opt/anaconda3/envs/lerobot/bin/python calib/feature_gap.py calib/pairs/20261123_202747 \
        --checkpoint outputs/train/smolvla_cube_dr/030000/pretrained_model

Input: a capture_pairs.py folder (real and sim side + wrist frames at the same measured joints and
cube pose) and a SmolVLA checkpoint. SmolVLA's vision encoder and VLM are frozen, so the policy
never sees pixels, only these features; if real and sim give the same features, the action
expert can't tell them apart.

Each pair is planned 4 times, from the 4 mixes of real / sim images (same joints, same task):
RR real+real, SS sim+sim, RS real side + sim wrist, SR sim side + real wrist. Flow-matching noise
is fixed per seed and shared by the 4 mixes, so plans differ only through the images.

Features, compared token by token (cosine), real vs sim, at three depths:
  vision     SigLIP output, 32x32 patches of the 512x512 padded image (16 px each)
  connector  the 64 tokens (8x8 grid, 64 px each) the VLM receives per image
  kv         the VLM's keys/values at that image's tokens, every layer: what the action expert
             attends to. Side tokens from RS vs SS, wrist tokens from SR vs SS (only that camera
             differs; the prefix attends across images, so these include the other image's influence)
Each is summarised over the image (pad excluded), over a region of interest (cube + both jaws, from
the sim's segmentation, dilated by --roi-dilate px), per scene region, and as a pooled (mean-token)
cosine, which is expected to sit near 1 and say little.

Action gap: the gripper path (forward kinematics, mm) of each mix's 50-step plan vs SS's, plus arm
joint RMS. Side camera effect = RS vs SS, wrist = SR vs SS, both = RR vs SS. Noise floor: SS vs SS
with different seeds. Spearman correlation of each similarity with the matching camera's gap
says whether the similarity is a usable proxy (expected sign: negative).

Output, in <pairs folder>/feature_gap_<run>_<step>/: feature_gap.json (per pair + summary),
summary.png (scatter plots, per-layer curve) and pairs/NNN.png (per pair: real, sim, then
dissimilarity 1-cos heatmaps over the real image, cube outline green, jaws cyan).
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(HERE))

import joint_units  # noqa: E402
from demo_io import task_for  # noqa: E402
from eval_policy import checkpoint_joint_units, load_policy  # noqa: E402
from measure_gap import CATS, Labeller  # noqa: E402
from run_policy_real import SimView  # noqa: E402

CAMS = {"side": "ext_cam", "wrist": "wrist_cam"}
MIXES = {"RR": ("real", "real"), "SS": ("sim", "sim"), "RS": ("real", "sim"), "SR": ("sim", "real")}
CAM_MIX = {"side": "RS", "wrist": "SR"}              # the mix where only this camera is real
ROI_CATS = ("cube", "jaw_fixed", "jaw_moving")
LEVELS = ("vision", "connector", "kv")
DEFAULT_CKPT = "outputs/train/smolvla_cube_dr/030000/pretrained_model"
TILE = 256


# -- tapping the model ------------------------------------------------------------------------

def cache_layers(cache):
    """DynamicCache -> [(keys, values)] per layer, each [B, heads, seq, head_dim]."""
    if hasattr(cache, "layers"):
        return [(lay.keys, lay.values) for lay in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(cache[i][0], cache[i][1]) for i in range(len(cache))]


class Tap:
    """Records, during one plan: SigLIP output and connector output per image (in the model's
    image order), and the prefix K/V cache the action expert reads."""

    def __init__(self, policy):
        vwe = policy.model.vlm_with_expert
        vlm = vwe.get_vlm_model()
        self.on = False
        self.vision, self.conn, self.kv = [], [], None
        # forward hooks must return None (a returned value replaces the module's output)
        def on_vision(m, i, o):
            if self.on:
                self.vision.append(o.last_hidden_state[0].float().cpu())

        def on_connector(m, i, o):
            if self.on:
                self.conn.append(o[0].float().cpu())
        vlm.vision_model.register_forward_hook(on_vision)
        vlm.connector.register_forward_hook(on_connector)
        orig = vwe.forward

        def forward(*args, **kw):
            out = orig(*args, **kw)
            embeds = kw.get("inputs_embeds")
            if self.on and embeds is not None and embeds[1] is None:       # the prefix pass
                self.kv = [(k[0].float().cpu().clone(), v[0].float().cpu().clone())
                           for k, v in cache_layers(out[1])]
            return out
        vwe.forward = forward

    def start(self):
        self.vision, self.conn, self.kv, self.on = [], [], None, True

    def stop(self):
        self.on = False
        return {"vision": self.vision, "connector": self.conn, "kv": self.kv}


def image_spans(policy, n_tok, n_img):
    """Prefix token ranges of each image (images come first in SmolVLA's prefix)."""
    m = policy.model
    special = bool(getattr(m, "add_image_special_tokens", False))
    s_len = m.global_image_start_token.numel() if special else 0
    e_len = m.image_end_token.numel() if special else 0
    spans, off = [], 0
    for _ in range(n_img):
        off += s_len
        spans.append((off, off + n_tok))
        off += n_tok + e_len
    return spans


def camera_order(policy, pre):
    """Our camera tag ('side'/'wrist') of each image the model embeds, in its order."""
    rename = {}
    for step in getattr(pre, "steps", []):
        rename.update(getattr(step, "rename_map", None) or {})
    back = {v: k for k, v in rename.items()}
    tags = {f"observation.images.{cam}": tag for tag, cam in CAMS.items()}
    order = []
    for key in policy.config.image_features:
        src = back.get(key, key)
        if src in tags:
            order.append(tags[src])
    if sorted(order) != sorted(CAMS):
        raise SystemExit(f"can't map the model's image inputs {list(policy.config.image_features)} "
                         f"(rename map {rename}) onto {list(CAMS.values())}")
    return order


# -- geometry: camera image -> the model's padded 512x512 frame --------------------------------

def to_model_frame(mask, size=512):
    """(H, W) float mask -> (size, size), as SmolVLA's resize_with_pad (pad on the left/top)."""
    from lerobot.policies.common.vla_utils import resize_with_pad
    t = torch.from_numpy(np.ascontiguousarray(mask, np.float32))[None, None]
    return resize_with_pad(t, size, size, pad_value=0)[0, 0]


def grid_cover(mask, g):
    """Fraction of each of the g x g tokens' cells covered by the mask."""
    return F.adaptive_avg_pool2d(to_model_frame(mask)[None, None], g)[0, 0].numpy()


def tile_image(img):
    """RGB camera image -> TILE x TILE in the model's frame (black pad on the left/top)."""
    h, w = img.shape[:2]
    s = TILE / max(h, w)
    rw, rh = round(w * s), round(h * s)
    out = np.zeros((TILE, TILE, 3), np.uint8)
    out[TILE - rh:, TILE - rw:] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    return out


def tile_mask(mask):
    h, w = mask.shape
    s = TILE / max(h, w)
    rw, rh = round(w * s), round(h * s)
    out = np.zeros((TILE, TILE), np.uint8)
    out[TILE - rh:, TILE - rw:] = cv2.resize(mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
    return out


# -- similarity -----------------------------------------------------------------------------------

def token_cos(a, b):
    """(N, D) x (N, D) -> (N,) cosine per token."""
    return F.cosine_similarity(a, b, dim=-1).numpy()


def wmean(v, w):
    s = float(w.sum())
    return float((v * w).sum() / s) if s > 1e-6 else None


def pooled_cos(a, b, w):
    """Cosine of the coverage-weighted mean tokens (one vector per image)."""
    w = torch.from_numpy(w.reshape(-1, 1).astype(np.float32))
    pa, pb = (a * w).sum(0), (b * w).sum(0)
    return float(F.cosine_similarity(pa[None], pb[None])[0])


def summarise_grid(cos, weights):
    """cos: (g, g). weights: dict of (g, g) coverages ('valid', 'roi', regions)."""
    out = {"all": wmean(cos, weights["valid"]), "roi": wmean(cos, weights["roi"]), "regions": {}}
    for c in CATS:
        w = weights[c]
        out["regions"][c] = wmean(cos, w) if w.sum() >= 0.5 else None        # at least half a token
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return None, len(x)

    def rank(v):
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for val in np.unique(v):                         # average ranks for ties
            m = v == val
            r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None, len(x)
    return float(np.corrcoef(rx, ry)[0, 1]), len(x)


# -- one pair -------------------------------------------------------------------------------------

class Planner:
    def __init__(self, ckpt, device, task, seeds):
        self.device = device
        self.policy, self.pre, self.post = load_policy(str(ckpt), device)
        if self.policy.config.type != "smolvla":
            raise SystemExit(f"{ckpt} is a {self.policy.config.type} policy; this script reads SmolVLA internals")
        self.units = checkpoint_joint_units(self.pre)
        self.task = task
        self.tap = Tap(self.policy)
        self.order = camera_order(self.policy, self.pre)
        cfg = self.policy.config
        shape = (1, cfg.chunk_size, cfg.max_action_dim)
        self.noises = [torch.randn(shape, generator=torch.Generator().manual_seed(1000 + s)).to(device)
                       for s in range(seeds)]

    def plan(self, state, imgs, noise, capture):
        from lerobot.policies.utils import prepare_observation_for_inference
        self.policy.reset()
        self.pre.reset()
        obs = {"observation.state": np.asarray(state, np.float32)}
        for tag, cam in CAMS.items():
            obs[f"observation.images.{cam}"] = np.ascontiguousarray(imgs[tag])
        batch = self.pre(prepare_observation_for_inference(obs, torch.device(self.device), self.task, "so101"))
        if capture:
            self.tap.start()
        with torch.inference_mode():
            a = self.post(self.policy.predict_action_chunk(batch, noise=noise))
        feats = self.tap.stop() if capture else None
        return a.float().cpu().numpy().reshape(-1, 6), feats


def by_camera(feats, order, spans):
    """Per camera tag: vision (N, D), connector (n, D), kv [(K (n, H*Dh), V (n, H*Dh))] per layer."""
    out = {}
    for i, tag in enumerate(order):
        a, b = spans[i]
        kv = [(k[:, a:b].permute(1, 0, 2).reshape(b - a, -1), v[:, a:b].permute(1, 0, 2).reshape(b - a, -1))
              for k, v in feats["kv"]]
        out[tag] = {"vision": feats["vision"][i], "connector": feats["connector"][i], "kv": kv}
    return out


def analyse_pair(e, folder, planner, lbl, sim, jmap, roi_dilate):
    imgs = {src: {tag: cv2.cvtColor(cv2.imread(str(folder / e["files"][f"{src}_{tag}"])), cv2.COLOR_BGR2RGB)
                  for tag in CAMS} for src in ("real", "sim")}
    q_real = np.array(e["joints_real"], np.float32)
    q_sim = jmap.real_to_sim(q_real)
    labels = lbl.labels(q_sim, tuple(e["pose"]))
    state = q_real if planner.units == "real" else q_sim

    # plans: every mix x every seed; features from seed 0
    plans, feats = {}, {}
    for mix, (side, wrist) in MIXES.items():
        mix_imgs = {"side": imgs[side]["side"], "wrist": imgs[wrist]["wrist"]}
        plans[mix] = []
        for s, noise in enumerate(planner.noises):
            acts, f = planner.plan(state, mix_imgs, noise, capture=(s == 0))
            plans[mix].append(acts)
            if f is not None:
                feats[mix] = f

    n_tok = feats["SS"]["connector"][0].shape[0]
    spans = image_spans(planner.policy, n_tok, len(planner.order))
    cams = {mix: by_camera(f, planner.order, spans) for mix, f in feats.items()}

    # action gaps
    def path(acts):
        return sim.gripper_path(jmap.real_to_sim(acts) if planner.units == "real" else acts)

    def arm_deg(acts):
        return acts[:, :5] if planner.units == "real" else np.degrees(acts[:, :5])

    paths = {mix: [path(a) for a in plans[mix]] for mix in MIXES}
    u = np.asarray(e["pose"][:2], float)
    u /= np.linalg.norm(u)                               # base -> cube (the arm base is at the world origin)
    v = np.array([-u[1], u[0]])
    gaps = {}
    for mix in ("RR", "RS", "SR"):
        d = [np.linalg.norm(p - q, axis=1) for p, q in zip(paths[mix], paths["SS"])]
        j = [np.sqrt(((arm_deg(a) - arm_deg(b)) ** 2).mean()) for a, b in zip(plans[mix], plans["SS"])]
        end = np.mean([p[-1, :2] - q[-1, :2] for p, q in zip(paths[mix], paths["SS"])], 0)
        gaps[mix] = {"path_mm": float(np.mean([x.mean() for x in d]) * 1000),
                     "final_mm": float(np.mean([x[-1] for x in d]) * 1000),
                     "end_radial_mm": float(end @ u * 1000),       # negative: short of the cube
                     "end_tangential_mm": float(end @ v * 1000),   # positive: anticlockwise from above
                     "joint_rms_deg": float(np.mean(j))}
    ss = paths["SS"]
    floor = [np.linalg.norm(ss[i] - ss[k], axis=1).mean() * 1000
             for i in range(len(ss)) for k in range(i + 1, len(ss))]
    gaps["noise_floor_path_mm"] = float(np.mean(floor)) if floor else None

    # similarities per camera
    res = {"n": e["n"], "pose_id": e["pose_id"], "dist_mm": e["gripper_to_cube_mm"], "gaps": gaps, "cams": {}}
    maps, masks = {}, {}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * roi_dilate + 1,) * 2)
    for tag in CAMS:
        L = labels[tag]
        roi = np.isin(L, [CATS.index(c) for c in ROI_CATS])
        roi_d = cv2.dilate(roi.astype(np.uint8), kernel) > 0
        masks[tag] = {"cube": tile_mask(L == CATS.index("cube")),
                      "jaws": tile_mask(np.isin(L, [CATS.index("jaw_fixed"), CATS.index("jaw_moving")]))}
        real_f, sim_f, mix_f = cams["RR"][tag], cams["SS"][tag], cams[CAM_MIX[tag]][tag]
        r, maps[tag] = {}, {}
        for level in LEVELS:
            if level == "kv":
                per_layer = [(token_cos(km, ks), token_cos(vm, vs))
                             for (km, vm), (ks, vs) in zip(mix_f["kv"], sim_f["kv"])]
                cos = np.mean([(ck + cv) / 2 for ck, cv in per_layer], 0)
            else:
                a, b = real_f[level], sim_f[level]
                cos = token_cos(a, b)
            g = int(round(np.sqrt(cos.size)))
            cos = cos.reshape(g, g)
            w = {"valid": grid_cover(np.ones(L.shape), g), "roi": grid_cover(roi_d, g)}
            w.update({c: grid_cover(L == i, g) for i, c in enumerate(CATS)})
            s = summarise_grid(cos, w)
            if level != "kv":
                s["pooled"] = pooled_cos(real_f[level], sim_f[level], w["valid"])
            else:
                s["layers"] = {kind: [wmean(pl[j].reshape(g, g), w["valid"]) for pl in per_layer]
                               for j, kind in enumerate("KV")}
                s["layers_roi"] = {kind: [wmean(pl[j].reshape(g, g), w["roi"]) for pl in per_layer]
                                   for j, kind in enumerate("KV")}
            r[level] = s
            maps[tag][level] = (cos, w["valid"])
        res["cams"][tag] = r

    # sanity check of the token layout: block-averaged vision map vs connector map
    checks = []
    for tag in CAMS:
        v, valid = maps[tag]["vision"]
        c, _ = maps[tag]["connector"]
        gv, gc = v.shape[0], c.shape[0]
        vb = v.reshape(gc, gv // gc, gc, gv // gc).mean((1, 3))
        ok = grid_cover(np.ones(labels[tag].shape), gc) > 0.5
        if ok.sum() > 4 and vb[ok].std() > 0 and c[ok].std() > 0:
            checks.append(float(np.corrcoef(vb[ok], c[ok])[0, 1]))
    res["layout_check_corr"] = float(np.mean(checks)) if checks else None
    return res, maps, masks, imgs


# -- figures (OpenCV: the lerobot env has no matplotlib) ------------------------------------------

def label_bar(img, text, h=18):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def heat_tile(real_rgb, cos, valid, vmax, masks):
    base = cv2.cvtColor(cv2.cvtColor(tile_image(real_rgb), cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR)
    d = np.clip((1 - cos) / vmax, 0, 1)
    hm = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    hm = cv2.resize(hm, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    a = cv2.resize((valid > 0.5).astype(np.float32), (TILE, TILE), interpolation=cv2.INTER_NEAREST)[..., None] * 0.6
    out = (base * (1 - a) + hm * a).astype(np.uint8)
    return draw_outlines(out, masks)


def draw_outlines(img, masks):
    for key, col in (("cube", (0, 255, 0)), ("jaws", (255, 255, 0))):
        cs, _ = cv2.findContours(masks[key], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)
    return img


def pair_figure(res, maps, masks, imgs, vmax):
    rows = []
    for tag in CAMS:
        t_real = draw_outlines(cv2.cvtColor(tile_image(imgs["real"][tag]), cv2.COLOR_RGB2BGR), masks[tag])
        t_sim = draw_outlines(cv2.cvtColor(tile_image(imgs["sim"][tag]), cv2.COLOR_RGB2BGR), masks[tag])
        tiles = [label_bar(t_real, f"real {tag}"), label_bar(t_sim, f"sim {tag}")]
        for level in LEVELS:
            cos, valid = maps[tag][level]
            s = res["cams"][tag][level]
            txt = f"{level} cos {s['all']:.3f} roi {s['roi']:.3f}" if s["roi"] is not None else \
                f"{level} cos {s['all']:.3f}"
            tiles.append(label_bar(heat_tile(imgs["real"][tag], cos, valid, vmax[level], masks[tag]), txt))
        rows.append(np.hstack(tiles))
    g = res["gaps"]
    head = (f"pair {res['n']:03d}  pose {res['pose_id']}  gripper-cube {res['dist_mm']:.0f} mm   plan gap vs SS: "
            f"side {g['RS']['path_mm']:.1f} mm, wrist {g['SR']['path_mm']:.1f} mm, both {g['RR']['path_mm']:.1f} mm "
            f"(noise floor {g['noise_floor_path_mm'] or 0:.1f})   heat = 1-cos, 0..{'/'.join(f'{vmax[k]:.2f}' for k in LEVELS)}")
    return label_bar(np.vstack(rows), head, 22)


def panel(size=(380, 290)):
    return np.full((size[1], size[0], 3), 255, np.uint8)


def axes(img, xr, yr, title, xl, m=(56, 14, 30, 38)):
    h, w = img.shape[:2]
    l, r, t, b = m
    cv2.rectangle(img, (l, t), (w - r, h - b), (0, 0, 0), 1)
    cv2.putText(img, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    for v, x in ((xr[0], l), (xr[1], w - r - 40)):
        cv2.putText(img, f"{v:.3g}", (x, h - b + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
    for v, y in ((yr[0], h - b), (yr[1], t + 10)):
        cv2.putText(img, f"{v:.3g}", (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, xl, (l, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)

    def to_px(x, y):
        fx = (x - xr[0]) / (xr[1] - xr[0] or 1)
        fy = (y - yr[0]) / (yr[1] - yr[0] or 1)
        return int(l + fx * (w - r - l)), int(h - b - fy * (h - b - t))
    return to_px


def rng(v, pad=0.05):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return (0.0, 1.0)
    lo, hi = min(v), max(v)
    d = (hi - lo) or abs(hi) or 1.0
    return lo - pad * d, hi + pad * d


def scatter(xs, ys, title, xl, colours):
    img = panel()
    to_px = axes(img, rng(xs), rng(ys), title, xl)
    for x, y, c in zip(xs, ys, colours):
        if x is not None and y is not None:
            cv2.circle(img, to_px(x, y), 4, c, -1, cv2.LINE_AA)
    return img


def layer_plot(curves, title):
    img = panel()
    allv = [v for _, ys, _ in curves for v in ys if v is not None]
    n = max(len(ys) for _, ys, _ in curves)
    to_px = axes(img, (0, n - 1), rng(allv), title, "VLM layer")
    for k, (name, ys, col) in enumerate(curves):
        pts = [to_px(i, y) for i, y in enumerate(ys) if y is not None]
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, 2, cv2.LINE_AA)
        cv2.putText(img, name, (70 + 75 * k, img.shape[0] - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1,
                    cv2.LINE_AA)
    return img


POSE_COLOURS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
                (140, 86, 75), (227, 119, 194), (127, 127, 127)]


def summary_figure(rows, summary):
    poses = sorted({r["pose_id"] for r in rows})
    col = {p: POSE_COLOURS[i % len(POSE_COLOURS)][::-1] for i, p in enumerate(poses)}   # RGB -> BGR
    out = []
    for tag in CAMS:
        gap = [r["gaps"][CAM_MIX[tag]]["path_mm"] for r in rows]
        tiles = []
        for level in LEVELS:
            xs = [r["cams"][tag][level]["roi"] for r in rows]
            rho = summary["correlation"][tag][f"{level}_roi"]["rho"]
            tiles.append(scatter(xs, gap, f"{tag}: {level} roi cos vs plan gap (mm)  rho "
                                          f"{'n/a' if rho is None else f'{rho:+.2f}'}",
                                 f"{level} cos (roi)", [col[r["pose_id"]] for r in rows]))
        lay = summary["cams"][tag]["kv_layers"]
        tiles.append(layer_plot([("K all", lay["K"], (200, 120, 0)), ("V all", lay["V"], (0, 140, 0)),
                                 ("K roi", lay["K_roi"], (220, 180, 120)), ("V roi", lay["V_roi"], (120, 200, 120))],
                                f"{tag}: kv cos per layer (mean over pairs)"))
        out.append(np.hstack(tiles))
    legend = panel((out[0].shape[1], 24))
    x = 6
    for p in poses:
        cv2.circle(legend, (x + 5, 12), 5, col[p], -1)
        cv2.putText(legend, f"pose {p}", (x + 14, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        x += 90
    return np.vstack(out + [legend])


# -- summary --------------------------------------------------------------------------------------

def stats(vals):
    v = [x for x in vals if x is not None]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} if v else None


def summarise(rows):
    s = {"cams": {}, "gaps": {}, "correlation": {}}
    for tag in CAMS:
        c = {}
        for level in LEVELS:
            c[level] = {k: stats([r["cams"][tag][level][k] for r in rows])
                        for k in ("all", "roi") + (("pooled",) if level != "kv" else ())}
            c[level]["regions"] = {cat: stats([r["cams"][tag][level]["regions"][cat] for r in rows]) for cat in CATS}
        nl = len(rows[0]["cams"][tag]["kv"]["layers"]["K"])
        c["kv_layers"] = {}
        for kind in "KV":
            for key, suffix in (("layers", ""), ("layers_roi", "_roi")):
                per = [stats([r["cams"][tag]["kv"][key][kind][i] for r in rows]) for i in range(nl)]
                c["kv_layers"][kind + suffix] = [p["mean"] if p else None for p in per]
        s["cams"][tag] = c
        gap = [r["gaps"][CAM_MIX[tag]]["path_mm"] for r in rows]
        corr = {}
        for level in LEVELS:
            for k in ("all", "roi") + (("pooled",) if level != "kv" else ()):
                rho, n = spearman([r["cams"][tag][level][k] if r["cams"][tag][level][k] is not None else np.nan
                                   for r in rows], gap)
                corr[f"{level}_{k}"] = {"rho": rho, "n": n}
        s["correlation"][tag] = corr
    for mix in ("RR", "RS", "SR"):
        s["gaps"][mix] = {k: stats([r["gaps"][mix][k] for r in rows])
                          for k in ("path_mm", "final_mm", "end_radial_mm", "end_tangential_mm", "joint_rms_deg")}
        for k in ("end_radial_mm", "end_tangential_mm"):
            x = np.array([r["gaps"][mix][k] for r in rows])
            s["gaps"][mix][k]["median"] = float(np.median(x))
            s["gaps"][mix][k]["sem"] = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    s["gaps"]["noise_floor_path_mm"] = stats([r["gaps"]["noise_floor_path_mm"] for r in rows])
    s["layout_check_corr"] = stats([r["layout_check_corr"] for r in rows])
    return s


def report(s):
    f = lambda d: "   -  " if d is None else f"{d['mean']:.3f}"   # noqa: E731
    print("\nfeature cosine, real vs sim (mean over pairs; 1 = identical)")
    print(f"  {'':6s} {'level':10s} {'image':>6s} {'roi':>6s} {'pooled':>6s}   " + " ".join(f"{c[:7]:>7s}" for c in CATS))
    for tag in CAMS:
        for level in LEVELS:
            c = s["cams"][tag][level]
            print(f"  {tag:6s} {level:10s} {f(c['all']):>6s} {f(c['roi']):>6s} {f(c.get('pooled')):>6s}   "
                  + " ".join(f"{f(c['regions'][cat]):>7s}" for cat in CATS))
    g = s["gaps"]
    print("\nplan gap vs sim+sim, gripper path (mm, mean over the 50 steps; mean over pairs)")
    for mix, name in (("RS", "real side only"), ("SR", "real wrist only"), ("RR", "both real")):
        rad, tan = g[mix]["end_radial_mm"], g[mix]["end_tangential_mm"]
        print(f"  {mix} {name:16s} path {g[mix]['path_mm']['mean']:6.1f}   end {g[mix]['final_mm']['mean']:6.1f}   "
              f"arm joints rms {g[mix]['joint_rms_deg']['mean']:5.2f} deg   end offset radial "
              f"{rad['mean']:+5.1f} (median {rad['median']:+5.1f}, sem {rad['sem'] or 0:.1f})  tangential "
              f"{tan['mean']:+5.1f} (median {tan['median']:+5.1f})")
    if g["noise_floor_path_mm"]:
        print(f"  noise floor (SS, different seeds): path {g['noise_floor_path_mm']['mean']:.1f} mm")
    print("\nSpearman rho, similarity vs that camera's plan gap (negative = higher similarity, smaller gap)")
    for tag in CAMS:
        corr = s["correlation"][tag]
        parts = [f"{k} " + ("n/a" if v["rho"] is None else f"{v['rho']:+.2f}") for k, v in corr.items()]
        print(f"  {tag:6s} (n={next(iter(corr.values()))['n']}): " + "  ".join(parts))
    lc = s["layout_check_corr"]
    print("\ntoken layout check (vision 4x4-block mean vs connector map, corr): "
          + ("n/a" if lc is None else f"{lc['mean']:.2f}"))


# -- main -----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="?", default="calib/pairs/20261123_202747")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", type=int, default=3, help="flow-matching noise seeds per mix (default 3)")
    ap.add_argument("--exclude-poses", type=int, nargs="*", default=[300],
                    help="pose ids to skip (default 300: a second cube sits in the real container there)")
    ap.add_argument("--roi-dilate", type=int, default=12, help="px the cube+jaws ROI is grown by (default 12)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (smoke test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    folder = pathlib.Path(a.pairs)
    folder = folder if folder.is_absolute() else SIM / folder
    ckpt = pathlib.Path(a.checkpoint)
    ckpt = ckpt if ckpt.is_absolute() else SIM / ckpt
    index = json.loads((folder / "pairs.json").read_text())
    pairs = [e for e in index["pairs"] if e["pose_id"] not in set(a.exclude_poses)][:a.limit]
    run = f"{ckpt.parent.parent.name}_{ckpt.parent.name}" if ckpt.name == "pretrained_model" else ckpt.name
    out = pathlib.Path(a.out) if a.out else folder / f"feature_gap_{run}"
    (out / "pairs").mkdir(parents=True, exist_ok=True)

    device = a.device or ("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    sim = SimView(SIM / index["scene"])
    lbl = Labeller(sim)
    jmap = joint_units.JointMap.load()
    planner = Planner(ckpt, device, task_for(sim.obj), a.seeds)
    print(f"{len(pairs)} pairs from {folder.name} (excluded poses {a.exclude_poses}); {ckpt} on {device}, "
          f"{planner.units} joint units, cameras in model order {planner.order}, {a.seeds} seed(s) x 4 mixes")

    rows, figs = [], []
    t0 = time.time()
    for k, e in enumerate(pairs):
        res, maps, masks, imgs = analyse_pair(e, folder, planner, lbl, sim, jmap, a.roi_dilate)
        rows.append(res)
        figs.append((res, maps, masks, imgs))
        c, g = res["cams"], res["gaps"]
        print(f"pair {e['n']:3d} pose {e['pose_id']}  side roi cos v/c/kv {c['side']['vision']['roi']:.3f}/"
              f"{c['side']['connector']['roi']:.3f}/{c['side']['kv']['roi']:.3f}  wrist "
              f"{c['wrist']['vision']['roi']:.3f}/{c['wrist']['connector']['roi']:.3f}/{c['wrist']['kv']['roi']:.3f}"
              f"  gap side {g['RS']['path_mm']:5.1f} wrist {g['SR']['path_mm']:5.1f} both {g['RR']['path_mm']:5.1f} mm"
              f"  ({time.time() - t0:.0f} s)", flush=True)

    # one colour scale per level across all pairs and both cameras: 95th percentile of 1-cos
    vmax = {}
    for level in LEVELS:
        d = np.concatenate([(1 - m[t][level][0])[m[t][level][1] > 0.5].ravel() for _, m, _, _ in figs for t in CAMS])
        vmax[level] = float(max(np.percentile(d, 95), 1e-3))
    for res, maps, masks, imgs in figs:
        cv2.imwrite(str(out / "pairs" / f"{res['n']:03d}.png"), pair_figure(res, maps, masks, imgs, vmax))

    summary = summarise(rows)
    summary["heatmap_vmax"] = vmax
    meta = {"pairs_folder": str(folder), "checkpoint": str(ckpt), "device": device, "seeds": a.seeds,
            "excluded_poses": a.exclude_poses, "roi": list(ROI_CATS), "roi_dilate_px": a.roi_dilate,
            "joint_units": planner.units, "model_camera_order": planner.order}
    (out / "feature_gap.json").write_text(json.dumps({"meta": meta, "summary": summary, "pairs": rows}, indent=1))
    cv2.imwrite(str(out / "summary.png"), summary_figure(rows, summary))
    report(summary)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
