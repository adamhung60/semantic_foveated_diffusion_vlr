"""Build the figures and numbers for REPORT.md and the published report page from session-1 results.

    .venv/Scripts/python.exe scripts/make_report_assets.py

Reads outputs/experiments/2026-11-22_* (local copies) and writes docs/report/assets/*.jpg|png|mp4 plus
docs/report/report_data.json (all numbers quoted in the report, so text and data cannot drift apart).
"""

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.semantic_foveation.eval_plus import bootstrap_ci, paired_bootstrap_ci  # noqa: E402

E = os.path.join(ROOT, "outputs", "experiments")
I1A = os.path.join(E, "2026-11-22_idea1_multi_object")
I1B = os.path.join(E, "2026-11-22_idea1_multi_object_t095")
I2 = os.path.join(E, "2026-11-22_idea2_pareto")
I2X = os.path.join(E, "2026-11-22_idea2_pareto_extra")
I3A = os.path.join(E, "2026-11-22_idea3a_hires2k")
I3B = os.path.join(E, "2026-11-22_idea3b_single_pass")
OUT = os.path.join(ROOT, "docs", "report", "assets")
os.makedirs(OUT, exist_ok=True)
DATA = {}


def img(exp, sid, method):
    return Image.open(os.path.join(exp, "images", f"{sid:03d}", f"{method}.jpg")).convert("RGB")


def save(im, name, size=None, q=86):
    if size:
        im = im.copy()
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
    im.save(os.path.join(OUT, name), quality=q)
    return name


def box_of(df, sid, method, k=0):
    r = df[(df.id == sid) & (df.method == method)]
    if "focus_idx" in r.columns and r.focus_idx.notna().any():
        r = r[r.focus_idx == k]
    return json.loads(r.iloc[0].crop_box)


def crop(exp, df, sid, method, k=0, size=360):
    im = img(exp, sid, method)
    return im.crop(tuple(box_of(df, sid, method, k))).resize((size, size), Image.Resampling.LANCZOS)


def tint(im, mask_png, color=(255, 190, 0), alpha=0.42):
    m = Image.open(mask_png).convert("L").resize(im.size, Image.Resampling.NEAREST)
    a = np.asarray(m, dtype=np.float32)[..., None] / 255 * alpha
    base = np.asarray(im, dtype=np.float32)
    return Image.fromarray((base * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8))


def heat_overlay(base, heat, alpha=0.8):
    """Heatmap [h,w] in [0,1] over an image, with a perceptual orange-to-yellow ramp."""
    heat = np.clip((heat - heat.min()) / max(1e-6, heat.max() - heat.min()), 0, 1) ** 0.7
    h = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(base.size, Image.Resampling.BILINEAR),
                   dtype=np.float32) / 255
    ramp = np.stack([255 * np.ones_like(h), 80 + 175 * h, 40 * (1 - h)], -1)
    b = np.asarray(base.convert("L").convert("RGB"), dtype=np.float32) * 0.55
    a = (alpha * h)[..., None]
    return Image.fromarray((b * (1 - a) + ramp * a).astype(np.uint8))


def ci(v):
    m, lo, hi = bootstrap_ci(list(v))
    return {"mean": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


# ---------------------------------------------------------------- Idea 1
d1a = pd.read_csv(os.path.join(I1A, "results.csv"))
d1b = pd.read_csv(os.path.join(I1B, "results.csv"))
for tag, d in (("t085", d1a), ("t095", d1b)):
    gen = d[~d.method.str.startswith("loc_")]
    tab = {}
    for (m, s), g in gen.groupby(["method", "scale"], sort=False):
        tab.setdefault(m, {})[s] = {"topiq": ci(g.focus_topiq_nr), "musiq": ci(g.focus_musiq), "coverage": ci(g.coverage),
                                    "missed": round(float((g.coverage < 0.5).mean()), 3) if g.coverage.notna().any() else None}
    per = gen.drop_duplicates(["id", "method"]).groupby("method", sort=False)
    for m, g in per:
        tab[m]["scene"] = {"latency": ci(g.latency_s), "pick": ci(g.pickscore), "hr_area": ci(g.hr_area), "tokens": ci(g.stage2_tokens)}
    loc = d[d.method.str.startswith("loc_")].groupby(["method", "scale"]).point_hit.mean().round(3)
    DATA[f"idea1_{tag}"] = {"table": tab, "pointing": {f"{a}|{b}": v for (a, b), v in loc.items()},
                            "scenes": int(gen.id.nunique()), "objects": int(len(gen[gen.method == "ours_pp"]))}
A = d1b[(d1b.method == "ours_pp") & (d1b.scale == "far")].sort_values(["id", "focus_idx"])
B = d1b[(d1b.method == "ours_single") & (d1b.scale == "far")].sort_values(["id", "focus_idx"])
DATA["idea1_t095"]["pp_minus_single_far_topiq"] = [round(x, 3) for x in paired_bootstrap_ci(A.focus_topiq_nr.values, B.focus_topiq_nr.values)]

# Scene 202 (golden retriever + far red kite): masks and kite crops
s = 202
base = img(I1B, s, "ours_pp")
save(base, "i1_202_ours.jpg", 720)
save(tint(base, os.path.join(I1B, "images", "202", "mask_ours_max.png")), "i1_202_mask_max.jpg", 720)
save(tint(base, os.path.join(I1B, "images", "202", "mask_ours_pp.png")), "i1_202_mask_pp.jpg", 720)
save(img(I1B, s, "full_hr_28"), "i1_202_fullhr.jpg", 720)
for name, exp, m in [("fullhr", I1B, "full_hr_28"), ("single", I1B, "ours_single"), ("pp085", I1A, "ours_pp"),
                     ("pp095", I1B, "ours_pp")]:
    save(crop(exp, d1a if exp == I1A else d1b, s, m, k=1), f"i1_202_kite_{name}.jpg")
# Scene 200 (the cricket example): both objects
s = 200
save(img(I1B, s, "full_hr_28"), "i1_200_fullhr.jpg", 720)
save(img(I1B, s, "ours_attn_df2"), "i1_200_attn.jpg", 720)
save(tint(img(I1B, s, "ours_attn_df2"), os.path.join(I1B, "images", "200", "mask_ours_attn_df2.png")), "i1_200_attn_mask.jpg", 720)
for k, obj in ((0, "people"), (1, "cricket")):
    for name, m in [("fullhr", "full_hr_28"), ("single", "ours_single"), ("pp", "ours_pp"), ("attn", "ours_attn_df2")]:
        save(crop(I1B, d1b, s, m, k=k), f"i1_200_{obj}_{name}.jpg")

# Localization: DiT attention vs CLIPSeg on the 512^2 draft, scene 202 (kite) and 219 (scarecrow)
for s, k, obj in ((202, 1, "kite"), (219, 2, "scarecrow")):
    arr = np.load(os.path.join(I1B, "arrays", f"{s:03d}.npz"))
    draft = img(I1B, s, "draft_df2")
    save(heat_overlay(draft, arr["attn_heat"][k]), f"loc_{s}_{obj}_attn.jpg", 480)
    save(heat_overlay(draft, arr["clipseg_df2"][k]), f"loc_{s}_{obj}_clipseg.jpg", 480)

# ---------------------------------------------------------------- Idea 2
d2 = pd.read_csv(os.path.join(I2, "results.csv"))
if os.path.exists(os.path.join(I2X, "results.csv")):
    d2 = pd.concat([d2, pd.read_csv(os.path.join(I2X, "results.csv"))], ignore_index=True)
med = d2[d2.timed_repeats].groupby("method").latency_med_s.median()
pts = {}
for st in ("small", "large"):
    sub = d2[d2.set == st]
    for m, g in sub.groupby("method", sort=False):
        pts.setdefault(st, []).append({"method": m, "latency_median": round(float(med.get(m, np.nan)), 3),
                                       "latency_mean": round(float(g.latency_s.mean()), 3), "topiq": ci(g.focus_topiq_nr),
                                       "musiq": ci(g.focus_musiq), "pick": ci(g.pickscore), "n": int(len(g))})
DATA["idea2"] = {"points": pts, "prompts": int(d2.id.nunique())}
sm = d2[d2.set == "small"]
pairs = {}
for a, b in [("ours_t095_s14_r10", "full_hr_10"), ("ours_t095_s14_r7", "full_hr_7"), ("ours_t095_s5_r7", "full_hr_5"),
             ("ours_t095_s14_r14", "full_hr_14"), ("ours_t095_s14_r10", "full_hr_7")]:
    if a in set(sm.method) and b in set(sm.method):
        A = sm[sm.method == a].set_index("id")
        B = sm[sm.method == b].set_index("id")
        ids = A.index.intersection(B.index)  # pair on prompt id (runs may cover different prompts)
        pairs[f"{a} - {b}"] = {"n": int(len(ids)),
                               "topiq": [round(x, 3) for x in paired_bootstrap_ci(A.loc[ids].focus_topiq_nr.values, B.loc[ids].focus_topiq_nr.values)],
                               "pick": [round(x, 3) for x in paired_bootstrap_ci(A.loc[ids].pickscore.values, B.loc[ids].pickscore.values)]}
DATA["idea2"]["paired_small"] = pairs
# t_switch example crops: prompts where 0.85 -> 0.95 matters most
w = sm.pivot_table(index="id", columns="method", values="focus_topiq_nr")
gain = (w["ours_t095_s14_r14"] - w["ours_s14_r14"]).sort_values(ascending=False)
ex = [int(i) for i in gain.index[:6] if w.loc[i, "full_hr_10"] > 0.6][:2]
DATA["idea2"]["tswitch_examples"] = ex
for s in ex:
    for name, m in [("fullhr10", "full_hr_10"), ("t085", "ours_s14_r14"), ("t095", "ours_t095_s14_r10")]:
        save(crop(I2, d2, s, m), f"i2_{s:03d}_{name}.jpg")

# Chart for the README (the page draws its own interactive version)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
P = {p["method"]: p for p in pts["small"]}
fh = sorted([p for m, p in P.items() if m.startswith("full_hr_")], key=lambda p: p["latency_median"])
ou = sorted([p for m, p in P.items() if m.startswith("ours_t095_s")], key=lambda p: p["latency_median"])
for series, col, lab in ((fh, "#2a78d6", "Full HR (5→28 steps)"), (ou, "#eb6834", "Ours, t_switch 0.95")):
    x = [p["latency_median"] for p in series]
    y = [p["topiq"]["mean"] for p in series]
    e = [[p["topiq"]["mean"] - p["topiq"]["lo"] for p in series], [p["topiq"]["hi"] - p["topiq"]["mean"] for p in series]]
    ax.errorbar(x, y, yerr=e, color=col, marker="o", ms=6, lw=2 if series is fh else 0, elinewidth=1.2, capsize=0, label=lab)
    for p in series:
        ax.annotate(p["method"].replace("full_hr_", "").replace("ours_t095_", ""), (p["latency_median"], p["topiq"]["mean"]),
                    textcoords="offset points", xytext=(5, -11), fontsize=7, color="#52514e")
for m, lab in (("ours_s14_r14", "ours, old t 0.85"), ("full_512_up", "512² upscaled"), ("ours_fullmask_t095", "all tokens full-res")):
    if m in P:
        ax.plot(P[m]["latency_median"], P[m]["topiq"]["mean"], "o", color="#1baf7a", ms=6)
        ax.annotate(lab, (P[m]["latency_median"], P[m]["topiq"]["mean"]), textcoords="offset points", xytext=(5, 4), fontsize=7, color="#52514e")
ax.set_xlabel("median latency per image (s), RTX 5090")
ax.set_ylabel("focus-region detail (TOPIQ-NR)")
ax.set_title("Small-object prompts (60): detail vs speed", fontsize=10, loc="left")
ax.grid(color="#e8e7e3", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "i2_curve.png"))

# ---------------------------------------------------------------- Idea 3A (2K)
d3a = pd.read_csv(os.path.join(I3A, "results.csv"))
DATA["idea3a"] = {m: {"topiq": ci(g.focus_topiq_nr), "musiq": ci(g.focus_musiq), "periph_topiq": ci(g.periph_topiq_nr),
                      "pick": ci(g.drop_duplicates("id").pickscore), "latency": ci(g.drop_duplicates("id").latency_s),
                      "n": int(g.id.nunique())} for m, g in d3a.groupby("method", sort=False)}
for s, obj in ((3, "cat"), (100, "fisherman")):
    for name, m in [("full2k", "full_hr_2k_28"), ("sr", "full_hr_1k_sr"), ("bicubic", "full_hr_1k_bicubic"), ("ours", "ours_2k")]:
        save(crop(I3A, d3a, s, m, size=420), f"i3a_{s:03d}_{obj}_{name}.jpg")

# ---------------------------------------------------------------- Idea 3B (single pass)
d3b = pd.read_csv(os.path.join(I3B, "results.csv"))
DATA["idea3b"] = {m: {"topiq": ci(g.focus_topiq_nr), "musiq": ci(g.focus_musiq), "pick": ci(g.drop_duplicates("id").pickscore),
                      "latency": ci(g.drop_duplicates("id").latency_s)} for m, g in d3b.groupby("method", sort=False)}
s = 200
save(tint(img(I3B, s, "sp_0.95_14__preview"), os.path.join(I3B, "images", "200", "mask_sp_0.95_14.png")), "i3b_200_preview_mask.jpg", 520)
save(img(I3B, s, "sp_0.95_14"), "i3b_200_sp.jpg", 520)
save(img(I3B, s, "ts_14_14_t095"), "i3b_200_ts.jpg", 520)

# ---------------------------------------------------------------- Text padding (E1)
tp = os.path.join(ROOT, "outputs")
for name, p in [("pad512", "text_padding_v2/007/padded_ours.png"), ("pad128", "text_padding_v2/007/pad128_ours.png"),
                ("trimmed", "text_padding/007/trimmed_ours.png")]:
    if os.path.exists(os.path.join(tp, p)):
        save(Image.open(os.path.join(tp, p)).convert("RGB"), f"e1_007_{name}.jpg", 420)

# ---------------------------------------------------------------- videos
for src, name in [(os.path.join(I1B, "videos", "202_idea1.mp4"), "v_202_idea1.mp4"),
                  (os.path.join(I1B, "videos", "200_idea1.mp4"), "v_200_idea1.mp4"),
                  (os.path.join(I3B, "videos", "200_idea3b.mp4"), "v_200_idea3b.mp4")]:
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, name))

with open(os.path.join(ROOT, "docs", "report", "report_data.json"), "w") as f:
    json.dump(DATA, f, indent=1)
print("assets:", len(os.listdir(OUT)), "->", OUT)
print("tswitch examples:", DATA["idea2"]["tswitch_examples"])
print(json.dumps(DATA["idea2"]["paired_small"], indent=1))
