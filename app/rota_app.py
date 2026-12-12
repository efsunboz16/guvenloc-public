"""Uçuş rotası deneme arayüzü (yalnızca deneme; hiçbir şey kaydedilmez).

  python app/rota_app.py                 # http://127.0.0.1:7861

Mod 2'nin oynatıcısı + rota ayarları: orijinal / ters / rastgele parça / rastgele atlama / YENİ RASTGELE ROTA (bölgede
tamamen yeni bir yol; adımların drone↔drone hareketi RoMa ile yeni hesaplanır, GPU gerekir), kare düşürme %, filtre
tohumu ve modu (7 = drone↔drone odometri, 7-cv = sabit hız). Aynı uçuşun orijinaline göre sonucu tabloda görürsün.
app.py ve core.py'ye dokunmaz: core.flight'ı seçili rotayla değiştirip core.flight_frame'i olduğu gibi kullanır.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C
import rota as R

ACTIVE: tuple | None = None          # (mod, tohum, düşürme %, uzunluk, atlama, filtre) — tek kullanıcılı yerel deneme
_ORIG_FLIGHT = C.flight


def _flight(rid):
    return R.routed_flight(rid, *ACTIVE) if ACTIVE else _ORIG_FLIGHT(rid)


C.flight = _flight                   # flight_frame global C.flight yerine bunu çağırır


def free_range(slider):
    """Gradio 6 sunucu tarafında kaydırıcıyı ilk min/max'a göre denetler; aralığı gr.update değiştirir."""
    slider.preprocess = lambda payload: payload
    return slider


def summary(fl, ref):
    df, rf = fl["df"], ref["df"]

    def row(name, d):
        return (f"| {name} | {len(d)} | {d.err7.median():.1f} | {d.err7.mean():.1f} | {d.err6.median():.1f} | "
                f"{(d.err7 <= fl['kappa'] * d.spread).mean():.0%} | {1 - d.matched.mean():.0%} | "
                f"{int(d.reset.sum())} |")

    info = fl.get("info") or {}
    extra = (f"\n\nYeni rota: {info['adim']} adım, ≈ {info['yol_m'] / 1000:.1f} km yol, hareket ölçümü başarısız "
             f"{info['basarisiz_hareket']} adım (filtre son iyi adımı kullandı)." if info else "")
    return ("| rota | kare | filtre medyan (m) | filtre ort. (m) | tek kare medyan (m) | kapsama | atlanan | sıfırlama |\n"
            "|---|---|---|---|---|---|---|---|\n" + row("**seçili rota**", df) + "\n" + row("orijinal (aynı filtre)", rf) + extra)


def load(rid, mode, filt, seed, drop, length, smax, min_pct, max_pct, straight, progress=gr.Progress()):  # noqa: B008
    global ACTIVE
    R.PROGRESS = progress if mode == "yeni rastgele rota" else None
    key = (mode, int(seed), int(drop), int(length), int(smax), filt, int(min_pct), int(max_pct), float(straight))
    ACTIVE = key
    fl = R.routed_flight(rid, *key)
    ref = R.routed_flight(rid, "orijinal", int(seed), 0, int(length), int(smax), filt)
    n = len(fl["nums"])
    if n < 3:
        raise gr.Error("Bu ayarlarla rota çok kısa kaldı (komşu kare bulunamadı). 'En küçük adım'ı azalt, "
                       "'en büyük adım'ı artır ya da başka bir tohum dene.")
    img, thumb, md = C.flight_frame(rid, 0)
    return gr.update(minimum=0, maximum=n - 1, value=0, step=1), img, thumb, md, summary(fl, ref)


def show(rid, k, view):
    n = len(C.flight(rid)["nums"])
    return C.flight_frame(rid, max(0, min(int(k), n - 1)), float(view))


def tick(rid, k, step, view):
    n = len(C.flight(rid)["nums"])
    k2 = min(int(k) + int(step), n - 1)
    img, thumb, md = C.flight_frame(rid, k2, float(view))
    return k2, img, thumb, md, gr.update(active=k2 < n - 1)


def build() -> gr.Blocks:
    regs = C.region_choices()
    default = next((v for _, v in regs if v == "03"), regs[0][1])
    with gr.Blocks(title="GüvenLoc — rota denemesi") as demo:
        gr.Markdown("# GüvenLoc — uçuş rotası denemesi\nYeni RoMa hesabı yok: mevcut ölçüm ve hareketlerle rota "
                    "değiştirilir. Hata her zaman gerçek GPS'e göre ölçülür. Hiçbir şey kaydedilmez.")
        with gr.Row():
            with gr.Column(scale=1):
                r2 = gr.Dropdown(regs, value=default, label="Uçuş (bölge)")
                mode = gr.Dropdown(R.MODES, value="ters", label="Rota")
                filt = gr.Dropdown([("7 — drone↔drone odometri", "7"), ("7-cv — sabit hız", "7-cv")], value="7",
                                   label="Filtre modu")
                seed = gr.Slider(0, 99, value=0, step=1, label="Tohum (rota + filtre)")
                drop = gr.Slider(0, 60, value=0, step=5, label="Kare düşürme (%) — uydu ölçümü yok sayılır")
                length = gr.Slider(20, 768, value=200, step=10, label="Rastgele parça / yeni rota: uzunluk (kare)")
                smax = gr.Slider(1, 8, value=4, step=1, label="Rastgele atlama: en çok kaç kare")
                min_pct = gr.Slider(0, 50, value=5, step=5, label="Yeni rota: en küçük adım (kadraj kısa kenarının %'si)")
                max_pct = gr.Slider(10, 90, value=50, step=5, label="Yeni rota: en büyük adım (kadraj kısa kenarının %'si)")
                straight = gr.Slider(0, 6, value=1, step=0.5,
                                     label="Yeni rota: düz gidiş (0 = tam rastgele, yüksek = yönünü korur)")
                b2 = gr.Button("Rotayı kur ve koştur", variant="primary")
                k2 = free_range(gr.Slider(0, 1, value=0, step=1, label="Kare (sıra)"))
                with gr.Row():
                    play = gr.Button("▶ Oynat")
                    pause = gr.Button("⏸ Duraklat")
                step = gr.Slider(1, 10, value=2, step=1, label="Adım (kare/tık)")
                view = gr.Slider(600, 4000, value=1500, step=100, label="Harita genişliği (m)")
                th2 = gr.Image(label="Drone karesi", interactive=False, height=240)
            with gr.Column(scale=2):
                tbl = gr.Markdown()
                im2 = gr.Image(label="Uydu haritası: GT, filtre, parçacıklar, güven bölgesi", interactive=False,
                               height=640)
                md2 = gr.Markdown()
        timer = gr.Timer(0.6, active=False)
        b2.click(load, [r2, mode, filt, seed, drop, length, smax, min_pct, max_pct, straight],
                 [k2, im2, th2, md2, tbl])
        k2.release(show, [r2, k2, view], [im2, th2, md2])
        view.release(show, [r2, k2, view], [im2, th2, md2])
        play.click(lambda: gr.update(active=True), None, timer)
        pause.click(lambda: gr.update(active=False), None, timer)
        timer.tick(tick, [r2, k2, step, view], [k2, im2, th2, md2, timer])
    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    build().queue().launch(server_name=a.host, server_port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
