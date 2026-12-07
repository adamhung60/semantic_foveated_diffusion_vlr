"""Speed-vs-quality curves for Idea 2 (and any experiment with latency + metric columns).

    python scripts/make_curves.py outputs/experiments/<date>_idea2_pareto  ->  speed_vs_quality.html

One chart per (metric, prompt set): x = median latency (s), y = mean metric with 95% bootstrap CI.
Series: Full HR (line through its step counts), Ours (points + Pareto frontier), references (single points).
Self-contained HTML (no network), light/dark, hover tooltips, table view.
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.semantic_foveation.eval_plus import bootstrap_ci

METRICS = [("focus_topiq_nr", "Focus detail (TOPIQ-NR, higher is better)", True),
           ("pickscore", "Whole-image preference (PickScore, higher is better)", True),
           ("focus_musiq", "Focus detail (MUSIQ)", True),
           ("focus_clip_iqa", "Focus sharpness (CLIP-IQA)", True),
           ("lpips_to_ref", "Distance to own full-step version (LPIPS, lower is better)", False)]


def series_of(method: str) -> str:
    if method.startswith("full_hr_"):
        return "Full HR"
    if method.startswith("ours_t095_s"):
        return "Ours"
    return "Reference"


def build(exp_dir: str, extra_dirs=()) -> str:
    df = pd.concat([pd.read_csv(os.path.join(d, "results.csv")) for d in (exp_dir, *extra_dirs)], ignore_index=True)
    lat_col = "latency_med_s" if "latency_med_s" in df.columns else "latency_s"
    sets = ["all"] + sorted(df["set"].dropna().unique().tolist()) if "set" in df.columns else ["all"]
    charts = []
    for metric, title, higher in METRICS:
        if metric not in df.columns:
            continue
        for s in sets:
            sub = df if s == "all" else df[df["set"] == s]
            pts = []
            for method, g in sub.groupby("method", sort=False):
                timed = g[g["timed_repeats"]] if "timed_repeats" in g.columns and g["timed_repeats"].any() else g
                m, lo, hi = bootstrap_ci(g[metric].astype(float).tolist())
                if pd.isna(m):
                    continue
                pts.append({"method": method, "series": series_of(method), "x": float(timed[lat_col].median()),
                            "y": m, "lo": lo, "hi": hi, "n": int(g[metric].notna().sum())})
            charts.append({"metric": metric, "title": title, "set": s, "higher": higher, "points": pts})
    data = json.dumps({"charts": charts, "exp": os.path.basename(os.path.normpath(exp_dir))})
    return HTML.replace("__DATA__", data)


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Speed vs quality</title>
<style>
:root { color-scheme: light; --surface:#fcfcfb; --card:#ffffff; --ink:#0b0b0b; --ink2:#52514e; --muted:#8a8984; --grid:#e8e7e3;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface:#1a1a19; --card:#222220;
  --ink:#f0efec; --ink2:#c3c2b7; --muted:#8f8e86; --grid:#34332f; --s1:#3987e5; --s2:#d95926; --s3:#199e70; } }
:root[data-theme="dark"] { color-scheme: dark; --surface:#1a1a19; --card:#222220; --ink:#f0efec; --ink2:#c3c2b7; --muted:#8f8e86;
  --grid:#34332f; --s1:#3987e5; --s2:#d95926; --s3:#199e70; }
* { box-sizing:border-box; } body { margin:0; background:var(--surface); color:var(--ink); font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif; }
header { padding:16px; border-bottom:1px solid var(--grid); display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center; }
h1 { font-size:17px; margin:0; } label { color:var(--ink2); } select { font:inherit; padding:3px 6px; background:var(--card); color:var(--ink); border:1px solid var(--grid); border-radius:6px; }
.legend { display:flex; gap:14px; color:var(--ink2); font-size:13px; } .legend i { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:-1px; }
main { padding:16px; display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,520px),1fr)); gap:16px; max-width:1700px; margin:0 auto; }
.card { background:var(--card); border:1px solid var(--grid); border-radius:10px; padding:12px; position:relative; }
.card h2 { font-size:14px; margin:0 0 2px; } .card p { margin:0 0 6px; color:var(--muted); font-size:12px; }
svg { width:100%; height:auto; display:block; overflow:visible; } text { fill:var(--ink2); font-size:11px; }
.tip { position:absolute; pointer-events:none; background:var(--card); border:1px solid var(--grid); border-radius:6px; padding:6px 8px; font-size:12px; color:var(--ink); box-shadow:0 2px 8px rgba(0,0,0,.15); display:none; white-space:nowrap; }
details { padding:0 16px 24px; max-width:1700px; margin:0 auto; } table { border-collapse:collapse; font-size:12px; } td,th { border-bottom:1px solid var(--grid); padding:3px 8px; text-align:right; } th:first-child, td:first-child { text-align:left; }
</style></head><body>
<header><h1>Speed vs quality</h1><span id="exp" style="color:var(--muted)"></span>
<label>Prompt set <select id="set"></select></label>
<span class="legend"><span><i style="background:var(--s1)"></i>Full HR (10→28 steps)</span><span><i style="background:var(--s2)"></i>Ours, t_switch 0.95 (draft s, refine r)</span><span><i style="background:var(--s3)"></i>References (512²↑, old default t, full mask)</span></span>
<span style="color:var(--muted);font-size:12px">Up-left is better (or down-left for LPIPS). Bars: 95% CI.</span></header>
<main id="main"></main>
<details><summary>Table view</summary><div id="table"></div></details>
<script>
const D = __DATA__;
document.getElementById("exp").textContent = D.exp;
const COL = {"Full HR":"var(--s1)", "Ours":"var(--s2)", "Reference":"var(--s3)"};
const sets = [...new Set(D.charts.map(c => c.set))];
const sel = document.getElementById("set"); sets.forEach(s => sel.add(new Option(s, s)));
function short(m){ return m.replace("full_hr_","").replace("ours_t095_","").replace("ours_","old t ").replace("old t fullmask_t095","full mask").replace("full_512_up","512²↑"); }
function frontier(pts, higher){ const p=[...pts].sort((a,b)=>a.x-b.x); const out=[]; let best=-Infinity;
  for(const q of p){ const v=higher?q.y:-q.y; if(v>best){ out.push(q); best=v; } } return out; }
function chart(c){
  const W=520,Hh=300,m={l:52,r:16,t:10,b:36}; const P=c.points; if(!P.length) return null;
  const xs=P.map(p=>p.x), ys=P.flatMap(p=>[p.lo,p.hi]);
  const x0=0, x1=Math.max(...xs)*1.08, yr=Math.max(...ys)-Math.min(...ys)||1, y0=Math.min(...ys)-yr*.08, y1=Math.max(...ys)+yr*.08;
  const X=v=>m.l+(v-x0)/(x1-x0)*(W-m.l-m.r), Y=v=>Hh-m.b-(v-y0)/(y1-y0)*(Hh-m.t-m.b);
  let s=`<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="${c.title}">`;
  for(let i=0;i<=4;i++){ const v=y0+(y1-y0)*i/4; s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(3)}</text>`; }
  for(let i=0;i<=5;i++){ const v=x0+(x1-x0)*i/5; s+=`<text x="${X(v)}" y="${Hh-m.b+16}" text-anchor="middle">${v.toFixed(1)}</text>`; }
  s+=`<text x="${(W+m.l)/2}" y="${Hh-4}" text-anchor="middle">median latency (s)</text>`;
  const line=(pts,col,dash)=>{ if(pts.length<2) return ""; return `<polyline fill="none" stroke="${col}" stroke-width="2" ${dash?'stroke-dasharray="5 4"':''} points="${pts.map(p=>X(p.x)+","+Y(p.y)).join(" ")}"/>`; };
  s+=line(P.filter(p=>p.series==="Full HR").sort((a,b)=>a.x-b.x), COL["Full HR"], false);
  s+=line(frontier(P.filter(p=>p.series==="Ours"), c.higher), COL["Ours"], true);
  P.forEach((p,i)=>{ const cx=X(p.x), cy=Y(p.y);
    s+=`<line x1="${cx}" x2="${cx}" y1="${Y(p.lo)}" y2="${Y(p.hi)}" stroke="${COL[p.series]}" stroke-width="1.5" opacity=".6"/>`;
    s+=`<circle cx="${cx}" cy="${cy}" r="5" fill="${COL[p.series]}" stroke="var(--card)" stroke-width="2"/>`;
    s+=`<text x="${cx+7}" y="${cy-7}" style="font-size:10px">${short(p.method)}</text>`;
    s+=`<circle class="hit" data-i="${i}" cx="${cx}" cy="${cy}" r="12" fill="transparent"/>`; });
  return s+"</svg>";
}
function render(){
  const set=sel.value, main=document.getElementById("main"); main.innerHTML="";
  D.charts.filter(c=>c.set===set).forEach(c=>{ const svg=chart(c); if(!svg) return;
    const card=document.createElement("div"); card.className="card";
    card.innerHTML=`<h2>${c.title}</h2><p>${c.metric} · set: ${c.set}</p>${svg}<div class="tip"></div>`;
    const tip=card.querySelector(".tip");
    card.querySelectorAll(".hit").forEach(h=>{ const p=c.points[+h.dataset.i];
      h.addEventListener("mouseenter",()=>{ tip.style.display="block"; tip.innerHTML=`<b>${p.method}</b><br>${p.x.toFixed(2)} s · ${c.metric} ${p.y.toFixed(4)}<br>95% CI [${p.lo.toFixed(4)}, ${p.hi.toFixed(4)}] · n=${p.n}`;
        const r=card.getBoundingClientRect(), b=h.getBoundingClientRect(); tip.style.left=Math.min(r.width-200,b.left-r.left+14)+"px"; tip.style.top=(b.top-r.top-10)+"px"; });
      h.addEventListener("mouseleave",()=>tip.style.display="none"); });
    main.appendChild(card); });
  const rows=D.charts.filter(c=>c.set===set);
  let t="<table><tr><th>method</th><th>latency s</th>"+rows.map(c=>`<th>${c.metric}</th>`).join("")+"</tr>";
  const methods=[...new Set(rows.flatMap(c=>c.points.map(p=>p.method)))];
  methods.forEach(mth=>{ const any=rows.flatMap(c=>c.points).find(p=>p.method===mth);
    t+=`<tr><td>${mth}</td><td>${any.x.toFixed(2)}</td>`+rows.map(c=>{const p=c.points.find(q=>q.method===mth); return `<td>${p?p.y.toFixed(4):"—"}</td>`;}).join("")+"</tr>"; });
  document.getElementById("table").innerHTML=t+"</table>";
}
sel.addEventListener("change",render); render();
</script></body></html>
"""

if __name__ == "__main__":
    exp_dir, extra = sys.argv[1], sys.argv[2:]  # extra: supplementary runs merged into the same curves
    out = os.path.join(exp_dir, "speed_vs_quality.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(build(exp_dir, extra))
    print(out)
