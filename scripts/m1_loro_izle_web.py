"""Faz 8 arka plan işleri için tarayıcı paneli, yalnızca okur: M1-C LORO eğitimi (F8-1b, logs/m1c_loro_zincir.sh)
ve tuzak hattı (§4b, logs/trap_zincir.sh → logs/g2_sonra.sh: önbellek → RANSAC → hacim → M1 dönmesi → G2 LORO).

  python scripts/m1_loro_izle_web.py            # http://127.0.0.1:8766 (yalnız bu makine)

Kaynaklar: logs/m1c_loro.log (epoch satırları), results/faz8/m1c_loro.json (biten katlar), cache/trap_v1 (dosya
sayısı, bölge başına), data/pairs/trap_v1.csv (beklenen), adımların çıktı dosyaları, logs/trap.log, logs/g2.log,
nvidia-smi, pgrep. Hız geçmişi sunucu açıkken bellekte tutulur (sunucu yeniden başlarsa sıfırlanır).
Sayfa 5 saniyede bir /api/state'i okur. Dışarıdaki bölgenin eğrisi yalnız izleme içindir: seçim yok, 9. epoch alınır.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/faz8/m1c_loro.json"
TRAP_LOG = ROOT / "logs/trap.log"
TRAP = re.compile(r"kare (\d+)/(\d+) \| \d+ dosya \| ([\d.]+) s/dosya \| kalan ≈ ([\d.]+ \S+)")
G2_LOG = ROOT / "logs/g2.log"
TRAP_CACHE = ROOT / "cache/trap_v1"
TRAP_PAIRS = ROOT / "data/pairs/trap_v1.csv"
TRAP_STEPS = [  # (ad, bitti sayılması için gereken dosyalar)
    ("önbellek (RoMa, 4 yön)", [TRAP_CACHE / "MANIFEST.csv"]),
    ("RANSAC öznitelikleri", [ROOT / f"results/faz1/baselines/feats_trap_v1_{s}_px5.csv" for s in ("train", "calib")]),
    ("hacim öznitelikleri", [ROOT / f"results/faz3/m2/vol_feats_trap_v1_{s}.csv" for s in ("train", "calib")]),
    ("M1-C dönmesi (calib)", [ROOT / "results/faz8/trap_m1_rot_calib.csv"]),
    ("G2 LORO (87)", [ROOT / "results/faz8/loro_v2_m3.json"]),
]
_HIST: collections.deque = collections.deque(maxlen=720)       # (zaman, dosya sayısı), 5 s → 1 saat
_EXPECTED: dict = {}
LOGS = [ROOT / "logs/m1c_loro.log", ROOT / "logs/m1c_dev7.log"]
CHAINS = ["m1c_loro_zincir.sh", "m1c_dev7_zincir.sh"]
# (deney adı eki, etiket): F8-1b kat modelleri, F8-3a grup katı, F8-4 son model (7 bölge, 3 tohum)
PLAN = [(f"loro{r}", f"kat {r} dışarıda" + (" (grup sızıntılı, F8-3a)" if r in ("08", "09") else ""))
        for r in ("01", "04", "05", "08", "09", "10", "11")] + [
    ("loro0809", "kat 08+09 dışarıda (grup)"), ("dev7", "son M1-C, tohum 0 (7 bölge)"),
    ("s1_dev7", "son M1-C, tohum 1 (7 bölge)"), ("s2_dev7", "son M1-C, tohum 2 (7 bölge)")]
EPOCHS, FIXED = 12, 9
PREFIX = "D2_olcek_rot90_"
START = re.compile(r"deney D2_olcek_rot90_(\S+) başlıyor")
EPOCH = re.compile(r"deney D2_olcek_rot90_(\S+) epoch (\d+): kayıp ([\d.]+), val medyan hata \(12 açı\) ([\d.]+)°, "
                   r"\(0°\) ([\d.]+)° \[(\d+) s\]")
DONE = re.compile(r"deney D2_olcek_rot90_(\S+) bitti: .*medyan hata \(0°\) ([\d.]+)°, ≤10° ([\d.]+), ≤45° ([\d.]+), "
                  r"12 açı ([\d.]+)° \(n (\d+)\)")


def gpu() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True,
                           timeout=3).stdout.split(",")
        return {"util": int(q[0]), "mem": int(q[1]), "total": int(q[2]), "temp": int(q[3])}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}


def running() -> bool:
    return any(subprocess.run(["pgrep", "-f", c], capture_output=True, check=False).returncode == 0 for c in CHAINS)


def _alive(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True, check=False).returncode == 0


def _expected() -> dict:
    if not _EXPECTED and TRAP_PAIRS.exists():
        with TRAP_PAIRS.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _EXPECTED[r["region"]] = _EXPECTED.get(r["region"], 0) + 4          # 4 yön
    return _EXPECTED


def trap_state() -> dict:
    """Faz 8 §4b tuzak hattı: bölge başına önbellek dosyaları, adımlar, hız geçmişi, günlük kuyruğu."""
    exp = _expected()
    if not exp:
        return {"status": "yok"}
    have = dict.fromkeys(exp, 0)
    if TRAP_CACHE.exists():
        with os.scandir(TRAP_CACHE) as it:
            for e in it:
                if e.name.endswith(".npz") and e.name[:2] in have:
                    have[e.name[:2]] += 1
    n, total = sum(have.values()), sum(exp.values())
    now = time.time()
    if not _HIST or _HIST[-1][1] != n or now - _HIST[-1][0] >= 60:
        _HIST.append((now, n))
    win = [h for h in _HIST if now - h[0] <= 600]                      # son 10 dk
    rate = (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0]) if len(win) >= 2 and win[-1][0] > win[0][0] else None
    text = TRAP_LOG.read_text(encoding="utf-8", errors="replace") if TRAP_LOG.exists() else ""
    g2 = G2_LOG.read_text(encoding="utf-8", errors="replace") if G2_LOG.exists() else ""
    steps = [{"name": nm, "done": all(f.exists() for f in fs)} for nm, fs in TRAP_STEPS]
    cur = next((i for i, x in enumerate(steps) if not x["done"]), None)
    chain = _alive("trap_zincir.sh") or _alive("g2_sonra.sh") or _alive("87_trap_loro.py")
    for i, x in enumerate(steps):
        x["status"] = "bitti" if x["done"] else ("sürüyor" if i == cur and chain else
                                                  ("durdu" if i == cur else "bekliyor"))
    m = list(TRAP.finditer(text))
    left = (total - n) / rate if rate and rate > 0 and n < total else None
    tail = [ln for ln in (text + "\n" + g2).splitlines() if ln.strip() and "apszKnown" not in ln][-8:]
    return {"status": "bitti" if "G2_BITTI" in g2 else ("çalışıyor" if chain else "durdu"),
            "done": n, "total": total, "regions": [[r, {"have": have[r], "exp": exp[r]}] for r in sorted(exp)],
            "rate_per_min": rate * 60 if rate is not None else None, "left_s": left,
            "s_per_file_log": float(m[-1].group(3)) if m else None, "steps": steps,
            "hist": [[round(t - now), c] for t, c in _HIST], "tail": tail}


def state() -> dict:
    folds = {k: {"status": "bekliyor", "label": lab, "epochs": [], "result": None} for k, lab in PLAN}
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in LOGS if p.exists())
    current = None
    for line in text.splitlines():
        if (m := START.search(line)) and m.group(1) in folds:
            current = m.group(1)
            folds[current]["status"] = "eğitiliyor"
            folds[current]["epochs"] = []
        elif (m := EPOCH.search(line)) and m.group(1) in folds:
            f = m.group(1)
            folds[f]["epochs"].append({"epoch": int(m.group(2)), "loss": float(m.group(3)),
                                       "err_all": float(m.group(4)), "err0": float(m.group(5)),
                                       "sec": int(m.group(6))})
        elif (m := DONE.search(line)) and m.group(1) in folds:
            f = m.group(1)
            folds[f]["status"] = "bitti"
            folds[f]["result"] = {"err0": float(m.group(2)), "acc10": float(m.group(3)),
                                  "acc45": float(m.group(4)), "err_all": float(m.group(5)), "n": int(m.group(6))}
    alive = running()
    if current and folds[current]["status"] == "eğitiliyor" and not alive:
        folds[current]["status"] = "durdu"
    done_secs = [x["epochs"][-1]["sec"] for x in folds.values() if x["status"] == "bitti" and x["epochs"]][-3:]
    all_ep = [e for x in folds.values() for e in x["epochs"]]
    per_epoch = (sum(done_secs) / (EPOCHS * len(done_secs)) if done_secs
                 else (all_ep[-1]["sec"] / all_ep[-1]["epoch"] if all_ep else None))
    left_epochs = sum(EPOCHS - len(x["epochs"]) for x in folds.values() if x["status"] in ("bekliyor", "eğitiliyor"))
    eta = per_epoch * left_epochs if per_epoch and alive else None
    return {"folds": folds, "order": [k for k, _ in PLAN], "current": current, "running": alive,
            "finished": "M1_DEV7_BITTI" in text,
            "eta_s": eta, "per_epoch_s": per_epoch, "gpu": gpu(), "now": time.strftime("%H:%M:%S"),
            "log_tail": text.splitlines()[-6:], "epochs": EPOCHS, "fixed": FIXED,
            "json_exists": RES.exists(), "trap": trap_state()}


PAGE = r"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Faz 8 — arka plan işleri</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--line:#e7e5e4;--a:#2563eb;--b:#ea580c;--c:#16a34a;--warn:#dc2626}
@media(prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--a:#60a5fa;--b:#fb923c;--c:#4ade80;--warn:#f87171}}
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1180px;margin:0 auto;padding:20px}
h1{font-size:20px;margin:0 0 4px}.mut{color:var(--mut)}
.top{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}
.kpi b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--a)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.card h2{font-size:15px;margin:0;display:flex;justify-content:space-between}
.tag{font-size:12px;padding:1px 8px;border-radius:9px;border:1px solid var(--line)}
.tag.eğitiliyor{color:var(--a);border-color:var(--a)}.tag.bitti{color:var(--c);border-color:var(--c)}.tag.durdu{color:var(--warn);border-color:var(--warn)}
svg{width:100%;height:170px;display:block}svg text{fill:var(--mut);font-size:10px}
.leg{font-size:12px;color:var(--mut)}.leg span{display:inline-block;width:10px;height:3px;vertical-align:middle;margin:0 4px 0 10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;overflow:auto;font-size:12px}
</style></head><body><main>
<h1>Faz 8 — arka plan işleri</h1>
<nav class="mut" style="margin:2px 0 6px"><a href="#egitim">M1-C LORO eğitimi</a> · <a href="#tuzak">tuzak hattı (§4b → G2)</a></nav>
<h2 id="egitim" style="font-size:17px;margin:16px 0 2px">M1-C eğitimleri (F8-1b kat modelleri, F8-3a grup katı, F8-4 son model)</h2>
<div class="mut">D2_olcek_rot90, tohum 0, 12 epoch çizelgesi, <b>9. epoch ağırlığı alınır</b> — dışarıdaki bölgenin eğrisi yalnız izleme içindir, seçim yapılmaz. <span id="now"></span></div>
<div class="top" id="kpis"></div>
<div class="card" style="margin-bottom:12px"><table id="tbl"></table></div>
<div class="grid" id="folds"></div>
<h3>Eğitim günlüğü (son satırlar)</h3><pre id="tail"></pre>
<h2 id="tuzak" style="font-size:17px;margin:22px 0 2px">Tuzak hattı (§4b → G2)</h2>
<div class="mut">Bölge içi tuzak karoları (GNSS önceliğinden ≥ 2,8 km): RoMa önbelleği 4 yön → RANSAC → hacim → calib'de M1-C dönmesi → G2 LORO (87). Önbellek bölge başına diskteki dosyalardan sayılır.</div>
<div class="top" id="tkpis"></div>
<div class="card" style="margin-bottom:12px" id="tsteps"></div>
<div class="grid" style="grid-template-columns:repeat(auto-fill,minmax(520px,1fr))">
 <div class="card"><h2>bölge başına önbellek</h2><div id="tregions"></div></div>
 <div class="card"><h2>ilerleme (son 1 saat, panel açıkken)</h2><div id="thist"></div></div>
</div>
<h3>Tuzak hattı günlüğü (son satırlar)</h3><pre id="ttail"></pre>
</main><script>
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const hms=s=>s==null?'–':`${Math.floor(s/3600)} sa ${Math.round(s%3600/60)} dk`;
function chart(eps,E,F){
  const W=360,H=170,L=34,R=34,T=10,B=22,w=W-L-R,h=H-T-B;
  if(!eps.length)return `<svg viewBox="0 0 ${W} ${H}"><text x="${W/2}" y="${H/2}" text-anchor="middle">henüz epoch yok</text></svg>`;
  const errMax=Math.max(45,...eps.map(e=>Math.max(e.err0,e.err_all)));
  const lossMin=Math.min(...eps.map(e=>e.loss)),lossMax=Math.max(...eps.map(e=>e.loss));
  const x=ep=>L+(ep-1)/(E-1)*w,ye=v=>T+h-v/errMax*h,yl=v=>T+h-(v-lossMin)/((lossMax-lossMin)||1)*h;
  const path=(f,y)=>eps.map((e,i)=>`${i?'L':'M'}${x(e.epoch).toFixed(1)},${y(f(e)).toFixed(1)}`).join('');
  let g='';for(const v of [0,10,20,45].filter(v=>v<=errMax)){g+=`<line x1="${L}" x2="${W-R}" y1="${ye(v)}" y2="${ye(v)}" stroke="${css('--line')}" ${v==10?'stroke-dasharray="4 3"':''}/><text x="${L-4}" y="${ye(v)+3}" text-anchor="end">${v}°</text>`}
  for(let ep=1;ep<=E;ep++)g+=`<text x="${x(ep)}" y="${H-6}" text-anchor="middle">${ep}</text>`;
  g+=`<line x1="${x(F)}" x2="${x(F)}" y1="${T}" y2="${T+h}" stroke="${css('--c')}" stroke-dasharray="3 3"/><text x="${x(F)+3}" y="${T+9}" style="fill:${css('--c')}">alınan</text>`;
  g+=`<text x="${W-R+4}" y="${T+8}">${lossMax.toFixed(2)}</text><text x="${W-R+4}" y="${T+h}">${lossMin.toFixed(2)}</text>`;
  const dots=(f,y,c)=>eps.map(e=>`<circle cx="${x(e.epoch)}" cy="${y(f(e))}" r="2.5" fill="${c}"><title>epoch ${e.epoch}: ${f(e).toFixed(2)}</title></circle>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}">${g}
   <path d="${path(e=>e.loss,yl)}" fill="none" stroke="${css('--mut')}" stroke-width="1.2" stroke-dasharray="2 2"/>
   <path d="${path(e=>e.err_all,ye)}" fill="none" stroke="${css('--b')}" stroke-width="2"/>
   <path d="${path(e=>e.err0,ye)}" fill="none" stroke="${css('--a')}" stroke-width="2"/>
   ${dots(e=>e.err0,ye,css('--a'))}${dots(e=>e.err_all,ye,css('--b'))}</svg>`;
}
function histChart(h){
  const W=520,H=170,L=46,R=10,T=10,B=22,w=W-L-R,hh=H-T-B;
  if(h.length<2)return `<svg viewBox="0 0 ${W} ${H}"><text x="${W/2}" y="${H/2}" text-anchor="middle">veri birikiyor (panel açık kaldıkça dolar)</text></svg>`;
  const t0=Math.min(...h.map(x=>x[0])),c0=Math.min(...h.map(x=>x[1])),c1=Math.max(...h.map(x=>x[1]));
  const x=t=>L+(t-t0)/((0-t0)||1)*w,y=c=>T+hh-(c-c0)/((c1-c0)||1)*hh;
  const d=h.map((p,i)=>`${i?'L':'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
  let g='';for(const f of [0,0.5,1]){const c=Math.round(c0+f*(c1-c0));g+=`<line x1="${L}" x2="${W-R}" y1="${y(c)}" y2="${y(c)}" stroke="${css('--line')}"/><text x="${L-4}" y="${y(c)+3}" text-anchor="end">${c}</text>`}
  g+=`<text x="${L}" y="${H-6}">${Math.round(t0/60)} dk</text><text x="${W-R}" y="${H-6}" text-anchor="end">şimdi</text>`;
  return `<svg viewBox="0 0 ${W} ${H}">${g}<path d="${d}" fill="none" stroke="${css('--b')}" stroke-width="2"/></svg><div class="leg">y: önbellekteki dosya sayısı (çift × yön)</div>`;
}
function trap(t){
  if(!t||t.status=='yok'){document.getElementById('tkpis').innerHTML='<div class="kpi">durum<b>başlamadı</b></div>';return}
  const pct=100*t.done/t.total, col=t.status=='bitti'?css('--c'):t.status=='çalışıyor'?css('--b'):css('--warn');
  document.getElementById('tkpis').innerHTML=`
   <div class="kpi">durum<b style="color:${col}">${t.status}</b></div>
   <div class="kpi">önbellek<b>${t.done.toLocaleString('tr')} / ${t.total.toLocaleString('tr')}</b><span class="mut">dosya (%${pct.toFixed(1)})</span><div class="bar"><i style="width:${pct}%;background:${css('--b')}"></i></div></div>
   <div class="kpi">hız (son 10 dk)<b>${t.rate_per_min!=null?t.rate_per_min.toFixed(0)+' /dk':'–'}</b><span class="mut">${t.s_per_file_log?'günlük: '+t.s_per_file_log+' s/dosya':''}</span></div>
   <div class="kpi">önbellek kalan<b>${t.done>=t.total?'bitti':hms(t.left_s)}</b><span class="mut">sonra öznitelikler + G2 (≈ 15–25 dk)</span></div>`;
  document.getElementById('tsteps').innerHTML='<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">'+t.steps.map((x,i)=>
    `${i?'<span class="mut">→</span>':''}<span class="tag ${x.status=='bitti'?'bitti':x.status=='sürüyor'?'eğitiliyor':x.status=='durdu'?'durdu':''}">${i+1}. ${x.name} · ${x.status}</span>`).join('')+'</div>';
  document.getElementById('tregions').innerHTML='<table>'+t.regions.map(([r,v])=>{const p=v.exp?100*v.have/v.exp:0;
    return `<tr><td style="width:40px">${r}</td><td><div class="bar" style="margin:0"><i style="width:${p}%;background:${p>=100?css('--c'):css('--b')}"></i></div></td><td style="width:140px">${v.have} / ${v.exp}</td></tr>`}).join('')+
    '</table><div class="leg" style="margin-top:6px">05: 117 kare (harita küçük), 10: tuzak yok → Faz 6 eşiği (F8-2a).</div>';
  document.getElementById('thist').innerHTML=histChart(t.hist);
  document.getElementById('ttail').textContent=t.tail.join('\n');
}
async function tick(){
  let s;try{s=await (await fetch('/api/state')).json()}catch(e){document.getElementById('now').textContent='— sunucuya ulaşılamıyor';return}
  document.getElementById('now').textContent='· güncellendi '+s.now;
  const F=s.order.map(k=>[k,s.folds[k]]),done=F.filter(([,f])=>f.status=='bitti').length;
  const epDone=F.reduce((a,[,f])=>a+f.epochs.length,0),epAll=F.length*s.epochs;
  const g=s.gpu||{};
  document.getElementById('kpis').innerHTML=`
   <div class="kpi">durum<b style="color:${s.finished?css('--c'):s.running?css('--a'):css('--warn')}">${s.finished?'bitti':s.running?'çalışıyor':'çalışmıyor'}</b></div>
   <div class="kpi">modeller<b>${done} / ${F.length}</b><div class="bar"><i style="width:${100*done/F.length}%"></i></div></div>
   <div class="kpi">epoch (toplam)<b>${epDone} / ${epAll}</b><div class="bar"><i style="width:${100*epDone/epAll}%"></i></div></div>
   <div class="kpi">kalan süre (tahmini)<b>${hms(s.eta_s)}</b><span class="mut">${s.per_epoch_s?Math.round(s.per_epoch_s)+' s/epoch':''}</span></div>
   <div class="kpi">GPU<b>${g.util??'–'}%</b><span class="mut">${g.mem?(g.mem/1024).toFixed(1)+' / '+(g.total/1024).toFixed(0)+' GB · '+g.temp+' °C':''}</span></div>`;
  document.getElementById('tbl').innerHTML='<tr><th>model</th><th>durum</th><th>epoch</th><th>0° medyan hata</th><th>≤ 10°</th><th>≤ 45°</th><th>12 açı medyan</th><th>n</th></tr>'+
   F.map(([k,f])=>{const r=f.result,last=f.epochs[f.epochs.length-1];return `<tr><td>${f.label}</td><td><span class="tag ${f.status}">${f.status}</span></td><td>${f.epochs.length} / ${s.epochs}</td>
    <td>${r?r.err0.toFixed(1)+'°':last?'<span class="mut">'+last.err0.toFixed(1)+'° (şu an)</span>':'–'}</td><td>${r?r.acc10.toFixed(3):'–'}</td><td>${r?r.acc45.toFixed(3):'–'}</td>
    <td>${r?r.err_all.toFixed(1)+'°':'–'}</td><td>${r?r.n:'–'}</td></tr>`}).join('');
  document.getElementById('folds').innerHTML=F.map(([k,f])=>`<div class="card"><h2>${f.label} <span class="tag ${f.status}">${f.status}</span></h2>
   ${chart(f.epochs,s.epochs,s.fixed)}<div class="leg"><span style="background:${css('--a')}"></span>0° hata<span style="background:${css('--b')}"></span>12 açı hata<span style="background:${css('--mut')}"></span>kayıp (sağ eksen)</div></div>`).join('');
  document.getElementById('tail').textContent=s.log_tail.join('\n');
  trap(s.trap);
}
tick();setInterval(tick,5000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/state"):
            body, ctype = json.dumps(state(), ensure_ascii=False).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    print(f"M1-C LORO paneli: http://127.0.0.1:{a.port}  (Ctrl+C ile çık)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
