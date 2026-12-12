import { Loader2, ShieldAlert } from "lucide-react";
import { useAuthImage } from "../hooks/useAuthImage";

export const Logo = ({ size = 28 }) => (
  <span className="inline-flex items-center gap-2.5 font-display font-semibold text-white">
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#2f7bff" />
      <path d="M9 22V10h12M9 16h8" stroke="#fff" strokeWidth="3" fill="none" />
      <rect x="19" y="17" width="5" height="5" fill="#a78bfa" />
    </svg>
    ForensiX AI
  </span>
);

export const Spinner = ({ label }) => (
  <div className="flex items-center gap-2 text-slate-400" role="status">
    <Loader2 className="h-4 w-4 animate-spin" /> {label || "Loading"}
  </div>
);

export const ErrorBox = ({ children }) =>
  children ? <div role="alert" className="rounded-lg border border-red-400/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">{children}</div> : null;

export const Empty = ({ title, children }) => (
  <div className="rounded-xl border border-dashed border-white/15 px-6 py-10 text-center">
    <p className="font-display text-white">{title}</p>
    <div className="mt-1 text-sm text-slate-400">{children}</div>
  </div>
);

export const Disclaimer = ({ text }) => (
  <div className="flex gap-3 rounded-lg border border-amber-400/25 bg-amber-400/5 px-4 py-3 text-sm text-amber-100/90">
    <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
    <p>{text || "AI predictions are probabilistic and may be wrong. Do not treat them as definitive or legal proof of manipulation."}</p>
  </div>
);

export const ResultBadge = ({ result }) => (
  <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${result === "forged" ? "bg-rose-500/15 text-rose-300" : "bg-emerald-500/15 text-emerald-300"}`}>
    {result === "forged" ? "Forged" : "Authentic"}
  </span>
);

export const prettyCat = (c) => (c ? { splicing: "Splicing", copy_move: "Copy-move" }[c] || c : "None");
export const pct = (v, d = 1) => (v == null ? "n/a" : `${(v * 100).toFixed(d)}%`);
export const num = (v, d = 4) => (v == null ? "n/a" : Number(v).toFixed(d));
export const fmtDate = (s) => new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export const Stat = ({ icon: Icon, label, value, tone = "blue" }) => {
  const tones = { blue: "text-electric-400 bg-electric-500/10", violet: "text-violet-400 bg-violet-500/10", green: "text-emerald-300 bg-emerald-500/10", red: "text-rose-300 bg-rose-500/10" };
  return (
    <div className="card flex items-center gap-4">
      <span className={`grid h-11 w-11 place-items-center rounded-lg ${tones[tone]}`}><Icon className="h-5 w-5" /></span>
      <div><p className="muted">{label}</p><p className="font-display text-2xl text-white">{value}</p></div>
    </div>
  );
};

export function AuthImage({ id, kind, alt, className = "" }) {
  const url = useAuthImage(id, kind);
  return url ? <img src={url} alt={alt} className={className} /> : <div className={`animate-pulse bg-white/5 ${className}`} style={{ minHeight: 120 }} aria-label="Loading image" />;
}
