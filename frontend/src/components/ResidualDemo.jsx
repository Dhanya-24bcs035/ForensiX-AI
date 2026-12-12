import { useEffect, useRef, useState } from "react";

/**
 * Hero illustration. It is computed live in the browser: a generated scene whose
 * centre patch was given a different noise level, and the same median-filter
 * residual the model's noise branch uses. It is an explanation, not a detection result.
 */
const W = 520, H = 330;

function makeScene() {
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, "#3b5a9a"); sky.addColorStop(0.6, "#c58b6b"); sky.addColorStop(1, "#2c3a2f");
  g.fillStyle = sky; g.fillRect(0, 0, W, H);
  g.fillStyle = "#1d2a22"; g.beginPath(); g.moveTo(0, 250);
  for (let x = 0; x <= W; x += 40) g.lineTo(x, 215 + 28 * Math.sin(x / 70));
  g.lineTo(W, H); g.lineTo(0, H); g.fill();
  g.fillStyle = "#e9d9b4"; g.beginPath(); g.arc(90, 80, 28, 0, 7); g.fill();
  const img = g.getImageData(0, 0, W, H); const d = img.data;
  const patch = { x: 290, y: 105, w: 150, h: 110 };
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const inside = x >= patch.x && x < patch.x + patch.w && y >= patch.y && y < patch.y + patch.h;
    const s = inside ? 26 : 5; const i = (y * W + x) * 4;
    for (let k = 0; k < 3; k++) d[i + k] = Math.max(0, Math.min(255, d[i + k] + rnd() * s));
  }
  g.putImageData(img, 0, 0);
  return { data: img, patch };
}

function residual(src) {
  const out = new ImageData(W, H); const s = src.data, o = out.data; const win = new Array(9);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4; let m = 0;
    for (let k = 0; k < 3; k++) {
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = Math.min(H - 1, Math.max(0, y + dy)), xx = Math.min(W - 1, Math.max(0, x + dx));
        win[n++] = s[(yy * W + xx) * 4 + k];
      }
      win.sort((a, b) => a - b); m += Math.abs(s[i + k] - win[4]);
    }
    const v = Math.min(255, (m / 3) * 14);
    o[i] = v * 0.55; o[i + 1] = 40 + v * 0.45; o[i + 2] = 80 + v; o[i + 3] = 255;
  }
  return out;
}

export default function ResidualDemo() {
  const base = useRef(null), res = useRef(null);
  const [pos, setPos] = useState(0);
  const [touched, setTouched] = useState(false);

  useEffect(() => {
    const { data } = makeScene();
    base.current.getContext("2d").putImageData(data, 0, 0);
    res.current.getContext("2d").putImageData(residual(data), 0, 0);
  }, []);
  useEffect(() => {  // one introductory sweep, stops when the visitor interacts
    if (touched || window.matchMedia("(prefers-reduced-motion: reduce)").matches) { if (!touched) setPos(55); return; }
    let t = 0, id;
    const step = () => { t += 0.012; setPos(Math.min(55, t * 100)); if (t * 100 < 55) id = requestAnimationFrame(step); };
    id = requestAnimationFrame(step);
    return () => cancelAnimationFrame(id);
  }, [touched]);

  return (
    <figure>
      <div className="relative overflow-hidden rounded-xl border border-white/10 shadow-2xl shadow-electric-500/10 touch-none select-none"
           onPointerDown={(e) => { setTouched(true); e.currentTarget.setPointerCapture(e.pointerId); const r = e.currentTarget.getBoundingClientRect(); setPos(((e.clientX - r.left) / r.width) * 100); }}
           onPointerMove={(e) => { if (!e.buttons) return; const r = e.currentTarget.getBoundingClientRect(); setPos(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100))); }}>
        <canvas ref={base} width={W} height={H} className="block w-full" aria-label="Generated landscape photo" />
        <canvas ref={res} width={W} height={H} className="absolute inset-0 h-full w-full" style={{ clipPath: `inset(0 0 0 ${pos}%)` }} aria-label="Noise residual of the same photo" />
        <div className="absolute inset-y-0 w-0.5 bg-white/90" style={{ left: `${pos}%` }} />
      </div>
      <figcaption className="mt-3 text-sm text-slate-400">
        Drag to see the noise residual. The rectangle looks natural in the photo, but its noise level differs from the
        rest of the image. This illustration is generated in your browser to explain the idea; it is not a detection result.
      </figcaption>
    </figure>
  );
}
