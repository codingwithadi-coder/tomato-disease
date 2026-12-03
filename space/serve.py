"""Minimal local demo server for the tomato disease classifier.

No web framework: a tiny stdlib HTTP server plus the LiteRT interpreter, so it
starts in seconds and needs only numpy, pillow and ai-edge-litert.

    .venv\\Scripts\\python.exe space\\serve.py
    # http://localhost:7860
"""
from __future__ import annotations

import argparse
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

try:  # LiteRT 2.x
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover - older package layout
    from tflite_runtime.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "model" / "metadata.json").read_text(encoding="utf-8"))
LABELS: list[str] = META["labels"]
DISPLAY: list[str] = META.get("display_names") or [l.split("___")[-1].replace("_", " ") for l in LABELS]
INFO: dict[str, dict] = META.get("class_info", {})
SIZE = int(META.get("input_size", 128))
THRESHOLD = 0.45

INTERPRETER = Interpreter(model_path=str(HERE / "model" / "model.tflite"), num_threads=4)
INTERPRETER.allocate_tensors()
INPUT = INTERPRETER.get_input_details()[0]
OUTPUT = INTERPRETER.get_output_details()[0]

PHOTO_DIR = HERE / "examples"
PHOTOS: dict[str, Path] = {}

SEVERITY_EMOJI = {"none": "✅", "medium": "🟠", "high": "🔴", "critical": "🚨", "unknown": "❔"}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tomato Doctor</title>
<style>
 :root{--g:#1f7a3f;--bg:#f6faf7;--card:#fff;--muted:#5c6b61}
 *{box-sizing:border-box}
 body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:#13221a}
 header{padding:22px 18px;background:var(--g);color:#fff}
 header h1{margin:0;font-size:1.35rem}
 header p{margin:6px 0 0;opacity:.85;font-size:.85rem}
 main{max-width:760px;margin:0 auto;padding:18px}
 .card{background:var(--card);border:1px solid #e2ece5;border-radius:14px;padding:16px;margin-bottom:16px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
 h3{margin:0 0 10px;font-size:1rem}
 #drop{border:2px dashed #b9d3c2;border-radius:12px;padding:26px;text-align:center;color:var(--muted);cursor:pointer}
 #drop.hot{border-color:var(--g);background:#eef7f1}
 img#preview{max-width:100%;max-height:320px;border-radius:10px;margin-top:12px;display:none}
 button.go{margin-top:12px;width:100%;padding:12px;border:0;border-radius:10px;background:var(--g);color:#fff;font-size:1rem;font-weight:600;cursor:pointer}
 button.go:disabled{opacity:.5;cursor:default}
 .bar{height:8px;background:#e8f0eb;border-radius:6px;overflow:hidden;margin:4px 0 10px}
 .bar>i{display:block;height:100%;background:var(--g)}
 .row{display:flex;justify-content:space-between;font-size:.9rem;margin-bottom:2px}
 .badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#eef7f1;color:var(--g);font-size:.75rem;font-weight:600;text-transform:uppercase}
 .muted{color:var(--muted);font-size:.82rem}
 .warn{background:#fff4e5;border:1px solid #ffd8a8;color:#8a4b00;padding:10px;border-radius:10px;font-size:.85rem;margin-top:10px}
 #gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));gap:8px;max-height:300px;overflow:auto;padding-right:4px}
 .thumb{padding:0;border:1px solid #e2ece5;border-radius:10px;background:#fff;cursor:pointer;overflow:hidden;text-align:left;font:inherit}
 .thumb:hover{border-color:var(--g);box-shadow:0 0 0 2px #d8ecdf}
 .thumb img{width:100%;height:74px;object-fit:cover;display:block}
 .thumb span{display:block;padding:4px 5px;font-size:.64rem;line-height:1.2;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style></head><body>
<header><h1>🍅 Tomato Doctor</h1>
<p>MobileNetV2 · 10 leaf conditions · __ACC__% test accuracy · offline</p></header>
<main>
 <div class="card">
  <div id="drop">Click or drop a tomato leaf photo here<br><span class="muted">JPG or PNG, single leaf works best</span></div>
  <input id="file" type="file" accept="image/*" hidden>
  <img id="preview" alt="leaf preview">
  <button class="go" id="go" disabled>Diagnose</button>
 </div>
 <div class="card" id="result"><span class="muted">No prediction yet — pick a photo below or upload your own.</span></div>
 <div class="card">
  <h3>Test photos <span class="muted" id="count"></span></h3>
  <div id="gallery"></div>
 </div>
 <p class="muted">Educational decision support only — confirm treatment with a local agronomist. Dataset: PlantVillage.</p>
</main>
<script>
const drop=document.getElementById('drop'),file=document.getElementById('file'),
      img=document.getElementById('preview'),go=document.getElementById('go'),
      out=document.getElementById('result'),gallery=document.getElementById('gallery');
let blob=null;
drop.onclick=()=>file.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('hot')};
drop.ondragleave=()=>drop.classList.remove('hot');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('hot');if(e.dataTransfer.files[0])load(e.dataTransfer.files[0])};
file.onchange=()=>{if(file.files[0])load(file.files[0])};
function load(f){blob=f;img.src=URL.createObjectURL(f);img.style.display='block';go.disabled=false;out.innerHTML='<span class="muted">Ready — press Diagnose.</span>'}
async function pick(url){
  const r=await fetch(url); const b=await r.blob();
  load(new File([b],'sample.jpg',{type:b.type||'image/jpeg'}));
  go.click();
}
fetch('/api/photos').then(r=>r.json()).then(list=>{
  document.getElementById('count').textContent='('+list.length+')';
  for(const p of list){
    const b=document.createElement('button');
    b.className='thumb'; b.title=p.label;
    b.innerHTML='<img loading="lazy" src="'+p.url+'" alt=""><span>'+p.label+'</span>';
    b.onclick=()=>pick(p.url);
    gallery.appendChild(b);
  }
});
go.onclick=async()=>{
  if(!blob)return; go.disabled=true; out.innerHTML='<span class="muted">Analysing…</span>';
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':blob.type||'image/jpeg'},body:blob});
    const j=await r.json();
    if(j.error){out.innerHTML='<b>Error:</b> '+j.error;go.disabled=false;return}
    const top=j.predictions[0];
    let html='<div class="badge">'+top.severity+'</div><h2 style="margin:8px 0 4px">'+top.label+'</h2>'+
      '<div class="muted">Confidence '+(top.confidence*100).toFixed(1)+'% · '+(j.latency_ms||0).toFixed(0)+' ms · '+(j.backend||'')+'</div>'+
      '<p>'+top.advice+'</p>';
    if(!j.is_confident)html+='<div class="warn">Low confidence — retake with one leaf, plain background and good light.</div>';
    html+='<hr style="border:0;border-top:1px solid #e2ece5;margin:14px 0">';
    for(const p of j.predictions){
      html+='<div class="row"><span>'+p.label+'</span><span>'+(p.confidence*100).toFixed(1)+'%</span></div>'+
            '<div class="bar"><i style="width:'+(p.confidence*100).toFixed(1)+'%"></i></div>';
    }
    out.innerHTML=html;
  }catch(err){out.innerHTML='<b>Error:</b> '+err}
  go.disabled=false;
};
</script></body></html>
"""


def predict(raw: bytes) -> dict:
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)[None, ...]
    start = time.perf_counter()
    INTERPRETER.set_tensor(INPUT["index"], arr)
    INTERPRETER.invoke()
    probs = INTERPRETER.get_tensor(OUTPUT["index"])[0]
    latency_ms = (time.perf_counter() - start) * 1000

    order = np.argsort(probs)[::-1][:3]
    predictions = []
    for i in order:
        label = LABELS[int(i)]
        info = INFO.get(label, {})
        predictions.append(
            {
                "label": DISPLAY[int(i)],
                "class": label,
                "confidence": round(float(probs[int(i)]), 4),
                "severity": info.get("severity", "unknown"),
                "advice": info.get("advice", "Consult a local agronomist."),
            }
        )
    best = predictions[0]
    return {
        "prediction": best["label"],
        "confidence": best["confidence"],
        "is_confident": best["confidence"] >= THRESHOLD,
        "predictions": predictions,
        "latency_ms": round(latency_ms, 2),
        "backend": "tflite (litert)",
        "model": {
            "name": META.get("model"),
            "input_size": SIZE,
            "test_accuracy": META.get("test_accuracy"),
        },
    }


def photo_label(path: Path) -> str:
    stem = path.stem
    if "__" in stem:
        stem = stem.split("__")[0]
    return stem.replace("_", " ")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?")[0])
        if path in ("/", "/index.html"):
            acc = META.get("test_accuracy", 0) * 100
            html = PAGE.replace("__ACC__", f"{acc:.2f}")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/health":
            self._send(200, json.dumps({"status": "ok", "model": META.get("model")}).encode(), "application/json")
        elif path == "/api/photos":
            items = [
                {"name": name, "label": photo_label(p), "url": f"/photo/{name}"}
                for name, p in PHOTOS.items()
            ]
            self._send(200, json.dumps(items).encode(), "application/json")
        elif path.startswith("/photo/"):
            name = path[len("/photo/"):]
            photo = PHOTOS.get(name)
            if not photo:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, photo.read_bytes(), "image/jpeg")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/predict":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 10 * 1024 * 1024:
            self._send(400, json.dumps({"error": "send a JPG/PNG under 10 MB"}).encode(), "application/json")
            return
        try:
            result = predict(self.rfile.read(length))
        except Exception as exc:  # pragma: no cover - demo path
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        self._send(200, json.dumps(result).encode(), "application/json")

    def log_message(self, fmt: str, *args) -> None:
        print(f"[demo] {self.address_string()} {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--photos", default=None, help="Folder of test photos (default: ../test-photos)")
    args = parser.parse_args()

    global PHOTO_DIR
    if args.photos:
        PHOTO_DIR = Path(args.photos).resolve()
    elif (HERE.parent / "test-photos").is_dir():
        PHOTO_DIR = HERE.parent / "test-photos"

    for p in sorted(PHOTO_DIR.glob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            PHOTOS[p.name] = p

    print(f"[demo] model {META.get('model')} | {SIZE}px | test acc {META.get('test_accuracy', 0) * 100:.2f}%")
    print(f"[demo] {len(PHOTOS)} test photos from {PHOTO_DIR}")
    print(f"[demo] http://localhost:{args.port}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
