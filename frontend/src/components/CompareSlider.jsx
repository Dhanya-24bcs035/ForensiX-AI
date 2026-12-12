import { useRef, useState } from "react";
import { useAuthImage } from "../hooks/useAuthImage";

/** Drag to compare the original (left) with an analysis layer (right). */
export default function CompareSlider({ id, kind = "overlay", label = "Analysis" }) {
  const a = useAuthImage(id, "upload");
  const b = useAuthImage(id, kind);
  const [pos, setPos] = useState(50);
  const box = useRef(null);

  const move = (clientX) => {
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  };
  if (!a || !b) return <div className="aspect-[4/3] animate-pulse rounded-lg bg-white/5" aria-label="Loading comparison" />;
  return (
    <div>
      <div
        ref={box}
        className="relative select-none overflow-hidden rounded-lg border border-white/10 touch-none"
        onPointerMove={(e) => e.buttons && move(e.clientX)}
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); move(e.clientX); }}
      >
        <img src={b} alt={`${label} layer`} className="block w-full" draggable={false} />
        <img src={a} alt="Original upload" className="absolute inset-0 h-full w-full object-fill" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} draggable={false} />
        <div className="absolute inset-y-0 w-0.5 bg-white shadow" style={{ left: `${pos}%` }}>
          <span className="absolute left-1/2 top-1/2 grid h-8 w-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-white text-xs font-bold text-navy-900">↔</span>
        </div>
        <span className="absolute left-2 top-2 rounded bg-black/60 px-2 py-0.5 text-xs">Original</span>
        <span className="absolute right-2 top-2 rounded bg-black/60 px-2 py-0.5 text-xs">{label}</span>
      </div>
      <input type="range" min="0" max="100" value={pos} onChange={(e) => setPos(+e.target.value)} className="mt-3 w-full accent-electric-500" aria-label="Comparison position" />
    </div>
  );
}
