"""Build viewer.html for an experiment folder (works offline from file://; data embedded, images relative).

    python scripts/make_viewer.py outputs/experiments/<date>_<name> [more dirs ...]

Features: pick scene (arrow keys), pick which methods to show, synced hover zoom across all images,
toggle high-res mask overlay and object crop boxes, per-object metric table, sort scenes by any metric of
any method (e.g. worst coverage first), open the scene's sheet.jpg.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

KEEP = ["id", "method", "focus_idx", "focus", "scale", "set", "category", "crop_box", "latency_s", "coverage",
        "center_hit", "det_score", "stage2_tokens", "hr_area", "pickscore", "full_clip", "focus_topiq_nr", "focus_musiq",
        "focus_clip_iqa", "focus_hf", "focus_clip", "focus_lpips_vs_fullmask", "lpips_vs_fullmask", "lpips_to_ref",
        "periph_topiq_nr", "point_hit"]


def build(exp_dir: str) -> str:
    cfg = json.load(open(os.path.join(exp_dir, "config.json")))
    df = pd.read_csv(os.path.join(exp_dir, "results.csv"))
    df = df[[c for c in KEEP if c in df.columns]].replace({np.nan: None})
    img_root = os.path.join(exp_dir, "images")
    scenes = {}
    for d in sorted(os.listdir(img_root)):
        p = os.path.join(img_root, d)
        if os.path.isdir(p):
            files = os.listdir(p)
            scenes[d] = {"images": sorted(f[:-4] for f in files if f.endswith(".jpg") and f != "sheet.jpg"),
                         "masks": sorted(f[5:-4] for f in files if f.startswith("mask_") and f.endswith(".png")),
                         "sheet": "sheet.jpg" in files}
    data = {"name": os.path.basename(os.path.normpath(exp_dir)), "methods": cfg.get("methods", []),
            "scenes": scenes, "rows": df.to_dict("records")}
    return HTML.replace("__DATA__", json.dumps(data, default=str))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Experiment viewer</title>
<style>
:root { color-scheme: light; --bg:#f6f6f4; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#deded8; --accent:#c2410c; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --bg:#161615; --card:#21211f; --ink:#ecece8; --muted:#a0a09a; --line:#34342f; --accent:#fb923c; } }
:root[data-theme="dark"] { color-scheme: dark; --bg:#161615; --card:#21211f; --ink:#ecece8; --muted:#a0a09a; --line:#34342f; --accent:#fb923c; }
* { box-sizing:border-box; } body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; }
h1 { font-size:15px; margin:0; } label { color:var(--muted); font-size:13px; }
select, button { font:inherit; font-size:13px; padding:3px 6px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--ink); }
#methods { display:flex; flex-wrap:wrap; gap:4px 10px; padding:8px 16px; font-size:12px; color:var(--muted); }
main { padding:12px 16px; max-width:2000px; margin:0 auto; }
.prompt { color:var(--muted); font-size:13px; margin:0 0 10px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr)); gap:10px; }
figure { margin:0; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px; }
.frame { position:relative; aspect-ratio:1; overflow:hidden; border-radius:4px; background:#000; cursor:crosshair; }
.frame img { width:100%; height:100%; display:block; } .frame .ov { position:absolute; inset:0; width:100%; height:100%; image-rendering:pixelated; mix-blend-mode:screen; opacity:.45; display:none; filter:sepia(1) saturate(6) hue-rotate(-10deg); }
.frame svg { position:absolute; inset:0; width:100%; height:100%; display:none; }
.frame .lens { position:absolute; inset:0; background-repeat:no-repeat; opacity:0; pointer-events:none; }
.zooming .lens { opacity:1; } .showmask .ov { display:block; } .showboxes svg { display:block; }
figcaption { font-size:12px; margin-top:4px; } figcaption b { color:var(--accent); }
table { border-collapse:collapse; font-size:12px; margin-top:14px; background:var(--card); } td,th { border:1px solid var(--line); padding:3px 7px; text-align:right; } td:first-child, th:first-child { text-align:left; }
.best { font-weight:700; color:var(--accent); }
</style></head><body>
<header><h1 id="title"></h1>
<label>Scene <select id="scene"></select></label>
<label>Sort by <select id="sortm"></select> of <select id="sortk"></select> <select id="sortdir"><option value="1">ascending</option><option value="-1">descending</option></select></label>
<label>Zoom <select id="zoom"><option>2</option><option selected>3</option><option>5</option></select>×</label>
<label><input type="checkbox" id="mask"> HR mask</label><label><input type="checkbox" id="boxes"> crop boxes</label>
<label>Table metric <select id="tmetric"></select></label>
<a id="sheet" target="_blank" style="color:var(--muted);font-size:13px">sheet.jpg</a>
<span style="color:var(--muted);font-size:12px">← → scenes · hover to zoom all images at the same spot</span></header>
<div id="methods"></div>
<main><p class="prompt" id="prompt"></p><div class="grid" id="grid"></div><div id="tbl"></div></main>
<script>
const D = __DATA__;
document.getElementById("title").textContent = D.name;
const rows = D.rows, sceneIds = Object.keys(D.scenes);
const allMethods = [...new Set([...D.methods, ...Object.values(D.scenes).flatMap(s => s.images)])];
const numericKeys = [...new Set(rows.flatMap(r => Object.keys(r).filter(k => typeof r[k] === "number" && !["id","focus_idx"].includes(k))))];
let shown = new Set(allMethods.filter(m => !m.includes("__preview")).slice(0, 8));
try { const s = JSON.parse(localStorage.getItem("viewer_methods_" + D.name)); if (s) shown = new Set(s); } catch (e) {}
const $ = id => document.getElementById(id);
numericKeys.forEach(k => { $("sortk").add(new Option(k, k)); $("tmetric").add(new Option(k, k)); });
["id"].concat(D.methods).forEach(m => $("sortm").add(new Option(m, m)));
if (numericKeys.includes("focus_topiq_nr")) $("tmetric").value = "focus_topiq_nr";
const mbox = $("methods");
allMethods.forEach(m => { const l = document.createElement("label"); l.innerHTML = `<input type="checkbox" ${shown.has(m) ? "checked" : ""}> ${m}`;
  l.querySelector("input").onchange = e => { e.target.checked ? shown.add(m) : shown.delete(m);
    try { localStorage.setItem("viewer_methods_" + D.name, JSON.stringify([...shown])); } catch (e2) {} render(); }; mbox.appendChild(l); });
function sceneOrder() {
  const m = $("sortm").value, k = $("sortk").value, dir = +$("sortdir").value;
  if (m === "id") return sceneIds;
  const score = id => { const v = rows.filter(r => String(r.id).padStart(3, "0") === id && r.method === m && typeof r[k] === "number").map(r => r[k]);
    return v.length ? Math.min(...v) : Infinity; };
  return [...sceneIds].sort((a, b) => dir * (score(a) - score(b)));
}
function fillScenes() { const cur = $("scene").value; $("scene").innerHTML = ""; sceneOrder().forEach(id => $("scene").add(new Option(id, id))); if (cur) $("scene").value = cur; }
function render() {
  const id = $("scene").value, sc = D.scenes[id], R = rows.filter(r => String(r.id).padStart(3, "0") === id);
  const first = R.find(r => r.focus);
  $("prompt").textContent = first ? `Scene ${id}: objects ${[...new Set(R.filter(r=>r.focus).map(r => r.focus + (r.scale ? " (" + r.scale + ")" : "")))].join(", ")}` : `Scene ${id}`;
  $("sheet").href = sc.sheet ? `images/${id}/sheet.jpg` : "#";
  const methods = sc.images.filter(m => shown.has(m));
  const grid = $("grid"); grid.innerHTML = "";
  methods.forEach(m => {
    const src = `images/${id}/${m}.jpg`, rr = R.filter(r => r.method === m);
    const boxes = rr.filter(r => r.crop_box).map(r => JSON.parse(r.crop_box));
    const lat = rr.length && rr[0].latency_s != null ? ` · ${(+rr[0].latency_s).toFixed(2)} s` : "";
    const fig = document.createElement("figure");
    fig.innerHTML = `<div class="frame"><img src="${src}" loading="lazy" alt="${m}">` +
      (sc.masks.includes(m) ? `<img class="ov" src="images/${id}/mask_${m}.png" alt="">` : "") +
      `<svg viewBox="0 0 1 1" preserveAspectRatio="none"></svg><div class="lens" style="background-image:url('${src}')"></div></div>` +
      `<figcaption><b>${m}</b>${lat} · <a href="${src}" target="_blank" style="color:var(--muted)">open</a></figcaption>`;
    const img = fig.querySelector("img");
    img.onload = () => { const W = img.naturalWidth; const svg = fig.querySelector("svg");
      svg.innerHTML = boxes.map((b, k) => `<rect x="${b[0]/W}" y="${b[1]/W}" width="${(b[2]-b[0])/W}" height="${(b[3]-b[1])/W}" fill="none" stroke="${["#ff4040","#40a0ff","#40dc60"][k%3]}" stroke-width="0.006"/>`).join(""); };
    grid.appendChild(fig);
  });
  grid.classList.toggle("showmask", $("mask").checked); grid.classList.toggle("showboxes", $("boxes").checked);
  const frames = [...grid.querySelectorAll(".frame")];
  frames.forEach(f => { f.addEventListener("mousemove", e => { const r = f.getBoundingClientRect(), z = +$("zoom").value;
      const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height; grid.classList.add("zooming");
      frames.forEach(g => { const l = g.querySelector(".lens"); l.style.backgroundSize = `${z * 100}%`; l.style.backgroundPosition = `${x * 100}% ${y * 100}%`; }); });
    f.addEventListener("mouseleave", () => grid.classList.remove("zooming")); });
  const k = $("tmetric").value, foci = [...new Set(R.map(r => r.focus_idx))].filter(v => v != null).sort();
  const ms = [...new Set(R.map(r => r.method))];
  let t = `<table><tr><th>method (${k})</th>` + foci.map(f => `<th>${(R.find(r => r.focus_idx === f) || {}).focus || f}</th>`).join("") + "</tr>";
  const best = foci.map(f => Math.max(...R.filter(r => r.focus_idx === f && typeof r[k] === "number").map(r => r[k])));
  ms.forEach(m => { t += `<tr><td>${m}</td>` + foci.map((f, i) => { const r = R.find(x => x.method === m && x.focus_idx === f);
    const v = r && typeof r[k] === "number" ? r[k] : null; return `<td class="${v === best[i] ? "best" : ""}">${v == null ? "—" : v.toFixed(3)}</td>`; }).join("") + "</tr>"; });
  $("tbl").innerHTML = t + "</table>";
}
["sortm", "sortk", "sortdir"].forEach(i => $(i).onchange = () => { fillScenes(); render(); });
["scene", "tmetric", "mask", "boxes"].forEach(i => $(i).onchange = render);
document.addEventListener("keydown", e => { const s = $("scene"), n = s.options.length;
  if (e.key === "ArrowRight") { s.selectedIndex = (s.selectedIndex + 1) % n; render(); }
  if (e.key === "ArrowLeft") { s.selectedIndex = (s.selectedIndex - 1 + n) % n; render(); } });
fillScenes(); render();
</script></body></html>
"""

if __name__ == "__main__":
    for d in sys.argv[1:]:
        out = os.path.join(d, "viewer.html")
        with open(out, "w", encoding="utf-8") as f:
            f.write(build(d))
        print(out)
