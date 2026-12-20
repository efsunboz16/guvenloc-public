"""AerialVL tek koşusu (99_aerialvl_run.py --final) için tarayıcı paneli; yalnızca okur, koşuya dokunmaz.

  python scripts/99_aerialvl_izle_web.py            # http://127.0.0.1:8767 (yalnız bu makine)

Kaynaklar: cache/aerialvl_v1 (dosya adı ve yazılma zamanı), data/pairs/aerialvl*_v1.csv (beklenen sayılar),
results/post/aerialvl (adım dosyalarının varlığı), nvidia-smi, pgrep. Eşleşme dosyalarının İÇİ okunmaz ve ara sonuç
gösterilmez; E1–E3 kararları yalnız kilit dosyası yazıldıktan (koşu tamamen bittikten) sonra görünür.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE, OUT = ROOT / "cache/aerialvl_v1", ROOT / "results/post/aerialvl"
LOCK = OUT / "locks/aerialvl.done"
EVAL_S = 300                       # değerlendirme payı: calib provasında 3.805 çift ≈ 5 dk, burada 2.640 çift


def expected() -> tuple[dict, dict, dict]:
    """Uçuş → beklenen uydu eşleşmesi (pozitif + negatif × 4 yön, tuzak × 1), ardışık kare çifti, uçuş adı."""
    pair, pos, name = Counter(), Counter(), {}
    for f, k in (("aerialvl_v1.csv", 4), ("aerialvl_trap_v1.csv", 1)):
        with (ROOT / "data/pairs" / f).open(encoding="utf-8") as h:
            for r in csv.DictReader(h):
                pair[r["region"]] += k
                pos[r["region"]] += r["label"] == "pos"
                name[r["region"]] = r["drone_path"].split("/")[1]
    return dict(pair), {r: n - 1 for r, n in pos.items()}, name


PAIR, SEQ, NAME = expected()


def scan(d: Path) -> list[tuple[str, float]]:
    if not d.exists():
        return []
    with os.scandir(d) as it:
        return [(e.name[:3], e.stat().st_mtime) for e in it if e.name.endswith(".npz") and not e.name.endswith(".tmp.npz")]


def gpu() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True, timeout=3).stdout.split(",")
        return {"util": int(q[0]), "mem": int(q[1]), "total": int(q[2]), "temp": int(q[3])}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}


def state() -> dict:
    now = time.time()
    p, s = scan(CACHE), scan(CACHE / "seq")
    np_, ns = Counter(r for r, _ in p), Counter(r for r, _ in s)
    t = sorted(x for _, x in p + s)
    n, total = len(t), sum(PAIR.values()) + sum(SEQ.values())
    recent = [x for x in t if now - x <= 600]
    rate = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 5 and recent[-1] > recent[0] else None
    alive = subprocess.run(["pgrep", "-f", "99_aerialvl_run.py --final"], capture_output=True, check=False).returncode == 0
    finished = LOCK.exists()
    flags = [(OUT / "m1_probs.csv").exists(), len(p) >= sum(PAIR.values()), len(s) >= sum(SEQ.values()),
             (OUT / "report.json").exists(), finished]
    names = ["M1-C: yön olasılıkları", "RoMa: drone ↔ uydu", "RoMa: ardışık kareler", "Öznitelikler, filtre, ölçütler", "Rapor ve kilit"]
    done = [all(flags[:i + 1]) for i in range(5)]
    cur = next((i for i, x in enumerate(done) if not x), None)
    steps = [{"name": a, "status": "bitti" if d else ("sürüyor" if alive else "durdu") if i == cur else "bekliyor"}
             for i, (a, d) in enumerate(zip(names, done, strict=True))]
    eta = None
    if alive and not finished:
        eta = (total - n) / rate + EVAL_S if rate and n < total else (max(0, EVAL_S - (now - t[-1])) if t and n >= total else None)
    hist = []
    if t:
        step = max(60, (t[-1] - t[0]) / 120)
        x = t[0]
        i = 0
        while x < t[-1] + step:
            while i < n and t[i] <= x:
                i += 1
            hist.append([round(min(x, t[-1])), i])
            x += step
        hist[-1][1] = n
    verdict = []
    if finished and (OUT / "report.md").exists():
        verdict = [x[2:].replace("**", "") for x in (OUT / "report.md").read_text(encoding="utf-8").splitlines() if x.startswith("- **E")]
    return {"now": time.strftime("%H:%M:%S"), "status": "bitti" if finished else "çalışıyor" if alive else "durdu",
            "done": n, "total": total, "rate_min": rate * 60 if rate else None, "eta_s": eta,
            "eta_clock": time.strftime("%H:%M", time.localtime(now + eta)) if eta is not None else None,
            "elapsed_s": (t[-1] if finished else now) - t[0] if t else None, "idle_s": now - t[-1] if t else None,
            "matching": n < total, "steps": steps, "hist": hist, "gpu": gpu(), "verdict": verdict,
            "flights": [{"id": r, "name": NAME[r], "have": np_[r] + ns[r], "exp": PAIR[r] + SEQ[r]} for r in sorted(PAIR)]}


PAGE = r"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AerialVL tek koşu</title>
<style>
:root{--bg:#f7f7f7;--card:#fff;--ink:#191919;--mut:#666;--grid:#e7e7e7;--blue:#257de0;--track:#d6e6fa;--good:#0aac23;--crit:#dc3c3d}
@media(prefers-color-scheme:dark){:root{--bg:#111;--card:#191919;--ink:#efefef;--mut:#9c9c9c;--grid:#303030;--blue:#338ced;--track:#1c3350;--good:#53c556;--crit:#dc3c3d}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:1040px;margin:0 auto;padding:24px 16px 40px}h1{font-size:22px;margin:0}h2{font-size:15px;margin:0 0 12px}
.mut{color:var(--mut)}.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.card{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:16px;margin-top:14px}
.big{font-size:40px;font-weight:600;line-height:1.1}.row{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap}
.bar{height:8px;border-radius:4px;background:var(--track);overflow:hidden}.bar i{display:block;height:100%;background:var(--blue);border-radius:4px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:14px}.kpis .card{margin:0;padding:12px 14px}
.kpis span{color:var(--mut);font-size:13px}.kpis b{display:block;font-size:21px;font-weight:600}
.two{display:grid;grid-template-columns:1fr 1.5fr;gap:14px}.two>.card{min-width:0}@media(max-width:760px){.two{grid-template-columns:1fr}}
ol{list-style:none;margin:0;padding:0}li{display:flex;gap:10px;padding:6px 0}li .ic{width:18px;text-align:center}li .st{margin-left:auto;color:var(--mut);font-size:13px}
.bitti .ic{color:var(--good)}.sürüyor .ic{color:var(--blue)}.durdu .ic{color:var(--crit)}.bekliyor{color:var(--mut)}
table{width:100%;border-collapse:collapse}td{padding:6px 8px 6px 0}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td.b{width:45%}
svg{width:100%;height:auto;display:block}svg text{fill:var(--mut);font-size:11px}#tip{position:fixed;display:none;background:var(--ink);color:var(--card);padding:4px 8px;border-radius:6px;font-size:12px;pointer-events:none}
.alert{border-color:var(--crit)}
</style></head><body><main>
<div class="head"><h1>AerialVL tek koşu</h1><div id="st"></div></div>
<div id="alert"></div><div id="verdict"></div>
<div class="card"><div class="row"><div><div class="big" id="pct">–</div><div class="mut" id="cnt"></div></div><div style="text-align:right"><div class="mut">Tahmini bitiş</div><div style="font-size:21px;font-weight:600" id="eta">–</div></div></div>
<div class="bar" style="margin-top:12px"><i id="tot"></i></div></div>
<div class="kpis" id="kpis"></div>
<div class="two"><div class="card"><h2>Adımlar</h2><ol id="steps"></ol></div>
<div class="card"><h2>Biten eşleştirme</h2><div id="chart"></div></div></div>
<div class="card"><h2>Uçuşlar</h2><table id="fl"></table></div>
<p class="mut">Ara sonuç gösterilmez; ölçütler koşu bitince burada görünür. Sayfa 5 saniyede bir yenilenir ve koşuyu etkilemez.</p>
</main><div id="tip"></div><script>
const $=i=>document.getElementById(i),nf=x=>x.toLocaleString('tr-TR'),IC={bitti:'✓','sürüyor':'▶',durdu:'✕',bekliyor:'○','çalışıyor':'▶'};
const dur=s=>s==null?'–':s>=3600?`${Math.floor(s/3600)} sa ${Math.floor(s%3600/60)} dk`:s>=60?`${Math.round(s/60)} dk`:`${Math.round(s)} sn`;
const clk=t=>new Date(t*1000).toLocaleTimeString('tr-TR',{hour:'2-digit',minute:'2-digit'});
let H=[],G=null;
function chart(h,total){H=h;if(h.length<2)return '<p class="mut">Birkaç dakika sonra çizilecek.</p>';
 const W=560,Ht=220,L=46,R=14,T=10,B=24,x0=h[0][0],x1=h[h.length-1][0],x=t=>L+(t-x0)/(x1-x0||1)*(W-L-R),y=v=>T+(1-v/total)*(Ht-T-B);G={x0,x1,L,R,W,x,y};
 let s='';for(const f of [0,.25,.5,.75,1]){const v=Math.round(total*f);s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${nf(v)}</text>`}
 for(const f of [0,.5,1]){const t=x0+(x1-x0)*f;s+=`<text x="${x(t)}" y="${Ht-6}" text-anchor="${f==0?'start':f==1?'end':'middle'}">${clk(t)}</text>`}
 const d=h.map((p,i)=>(i?'L':'M')+x(p[0]).toFixed(1)+','+y(p[1]).toFixed(1)).join('');
 return `<svg id="sv" viewBox="0 0 ${W} ${Ht}" role="img" aria-label="Zamana göre biten eşleştirme sayısı">${s}<path d="${d}" fill="none" stroke="var(--blue)" stroke-width="2"/><g id="cur" style="display:none"><line y1="${T}" y2="${Ht-B}" stroke="var(--mut)"/><circle r="4" fill="var(--blue)" stroke="var(--card)" stroke-width="2"/></g></svg>`}
$('chart').addEventListener('pointermove',e=>{const v=$('sv');if(!v||!G)return;const r=v.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*G.W,t=G.x0+(px-G.L)/(G.W-G.L-G.R)*(G.x1-G.x0);
 const p=H.reduce((a,b)=>Math.abs(b[0]-t)<Math.abs(a[0]-t)?b:a),c=$('cur');c.style.display='';c.children[0].setAttribute('x1',G.x(p[0]));c.children[0].setAttribute('x2',G.x(p[0]));c.children[1].setAttribute('cx',G.x(p[0]));c.children[1].setAttribute('cy',G.y(p[1]));
 const q=$('tip');q.style.display='block';q.textContent=`${clk(p[0])} · ${nf(p[1])} biten`;q.style.left=Math.min(e.clientX+12,innerWidth-150)+'px';q.style.top=e.clientY-34+'px'});
$('chart').addEventListener('pointerleave',()=>{$('tip').style.display='none';if($('cur'))$('cur').style.display='none'});
async function tick(){let s;try{s=await(await fetch('/api/state')).json()}catch(e){$('st').textContent='Panel sunucusuna ulaşılamıyor';return}
 $('st').innerHTML=`<span class="${s.status=='çalışıyor'?'sürüyor':s.status}"><span class="ic">${IC[s.status]}</span></span> ${s.status[0].toUpperCase()+s.status.slice(1)} <span class="mut">· ${s.now}</span>`;
 const stuck=s.status=='çalışıyor'&&s.matching&&s.idle_s>180;
 $('alert').innerHTML=s.status=='durdu'?'<div class="card alert"><b>✕ Koşu durdu.</b> Biten eşleştirmeler saklanıyor; Claude\'a haber verin, kaldığı yerden sürdürebilir.</div>':stuck?`<div class="card alert"><b>✕ ${dur(s.idle_s)} yeni dosya yazılmadı.</b> Koşu takılmış olabilir.</div>`:'';
 $('verdict').innerHTML=s.verdict.length?'<div class="card"><h2>Ön-kayıtlı ölçütler</h2>'+s.verdict.map(v=>`<div style="padding:3px 0">${v}</div>`).join('')+'</div>':'';
 const f=s.done/s.total*100;$('pct').textContent='%'+(f>=99.95?'100':f.toFixed(1).replace('.',','));$('cnt').textContent=`${nf(s.done)} / ${nf(s.total)} eşleştirme`;$('tot').style.width=f+'%';
 $('eta').textContent=s.status=='bitti'?'Bitti':s.eta_clock?`${s.eta_clock} (${dur(s.eta_s)})`:'–';
 const g=s.gpu;$('kpis').innerHTML=[['Geçen süre',dur(s.elapsed_s)],['Hız (son 10 dk)',s.rate_min&&s.matching?`${Math.round(s.rate_min)} / dk`:'–'],['Ekran kartı',g.util!=null?`%${g.util}`:'–'],['Kart belleği',g.mem!=null?`${(g.mem/1024).toFixed(1).replace('.',',')} / ${Math.round(g.total/1024)} GB`:'–'],['Kart sıcaklığı',g.temp!=null?`${g.temp} °C`:'–']].map(([a,b])=>`<div class="card"><span>${a}</span><b>${b}</b></div>`).join('');
 $('steps').innerHTML=s.steps.map(x=>`<li class="${x.status}"><span class="ic">${IC[x.status]}</span>${x.name}<span class="st">${x.status}</span></li>`).join('');
 $('tip').style.display='none';$('chart').innerHTML=chart(s.hist,s.total);
 $('fl').innerHTML=s.flights.map(x=>`<tr><td>${x.id} <span class="mut">${x.name.slice(5,16).replace(/-(\d\d)-(\d\d)$/,' $1:$2')}</span></td><td class="b"><div class="bar"><i style="width:${x.have/x.exp*100}%"></i></div></td><td class="n">${nf(x.have)} / ${nf(x.exp)}</td><td class="n">%${Math.floor(x.have/x.exp*100)}</td></tr>`).join('')}
tick();setInterval(tick,5000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/state":
            body, ct = json.dumps(state(), ensure_ascii=False).encode(), "application/json"
        elif self.path == "/":
            body, ct = PAGE.encode(), "text/html"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", f"{ct}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    a = ap.parse_args()
    print(f"http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
