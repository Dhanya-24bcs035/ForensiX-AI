import { Link } from "react-router-dom";
import { ScanSearch, Crosshair, Eye, History, FileText, ShieldCheck } from "lucide-react";
import { Logo } from "../components/ui";
import ResidualDemo from "../components/ResidualDemo";
import { useAuth } from "../hooks/useAuth";

const FEATURES = [
  { icon: ScanSearch, t: "Authentic or forged", d: "A dual-branch network reads both the visible image and its noise residual to decide whether an image was edited." },
  { icon: Crosshair, t: "Pixel-level localization", d: "A segmentation decoder draws the suspected region on your image so you can see where to look." },
  { icon: Eye, t: "Explainable by design", d: "Grad-CAM shows where the model focused. It is labelled as model attention, never as proof." },
  { icon: History, t: "Searchable history", d: "Every analysis is saved to your private account. Filter, reopen or delete it at any time." },
  { icon: FileText, t: "PDF forensic reports", d: "Export the result, mask, heatmap, measured model metrics and a disclaimer in one document." },
  { icon: ShieldCheck, t: "Honest about limits", d: "Splicing and copy-move are predicted. Object removal is not, because no reliable labels exist for it." },
];
const STEPS = [
  ["Upload", "Drop a JPG or PNG. It is validated for type, size and content before anything runs."],
  ["Extract", "The RGB image goes to ResNet-50. A median filter produces the noise residual for a custom CNN."],
  ["Fuse", "Both feature maps are concatenated and passed through self-attention over image positions."],
  ["Decide and localize", "One head classifies the image, another predicts a mask. Grad-CAM explains the decision."],
];
const STACK = ["React + Vite", "Tailwind CSS", "Recharts", "FastAPI", "Pydantic", "PyTorch", "ResNet-50", "OpenCV", "scikit-image", "MongoDB", "ReportLab", "Albumentations"];

export default function Landing() {
  const { user } = useAuth();
  const cta = user ? "/app/analyze" : "/register";
  return (
    <div className="min-h-full bg-[radial-gradient(ellipse_at_top_right,rgba(139,92,246,0.18),transparent_55%),radial-gradient(ellipse_at_top_left,rgba(47,123,255,0.16),transparent_50%)]">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-5 py-5">
        <Logo />
        <nav className="flex items-center gap-2 text-sm">
          <a href="#how" className="hidden px-3 py-2 text-slate-300 hover:text-white sm:block">How it works</a>
          <a href="#method" className="hidden px-3 py-2 text-slate-300 hover:text-white sm:block">Methodology</a>
          {user ? <Link to="/app" className="btn-primary">Open dashboard</Link> : (<><Link to="/login" className="btn-ghost">Sign in</Link><Link to="/register" className="btn-primary">Create account</Link></>)}
        </nav>
      </header>

      <section className="mx-auto grid max-w-6xl items-center gap-10 px-5 pb-20 pt-10 lg:grid-cols-[1fr_1.05fr] lg:pt-16">
        <div>
          <h1 className="text-4xl font-semibold leading-[1.1] sm:text-5xl">Find out whether a photo was edited, and where.</h1>
          <p className="mt-5 max-w-xl text-lg text-slate-300">
            ForensiX AI analyzes an image for splicing and copy-move manipulation, outlines the suspicious region, and shows
            what the model looked at. Results are probabilities, presented with their limits.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to={cta} className="btn-primary px-5 py-3">Upload an image</Link>
            <a href="#how" className="btn-ghost px-5 py-3">See how it works</a>
          </div>
        </div>
        <ResidualDemo />
      </section>

      <section className="mx-auto max-w-6xl px-5 py-16">
        <h2 className="max-w-2xl text-3xl font-semibold">Evidence you can inspect, not just a verdict</h2>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map(({ icon: Icon, t, d }) => (
            <div key={t} className="card"><Icon className="h-5 w-5 text-electric-400" /><h3 className="mt-4 text-lg">{t}</h3><p className="mt-2 text-sm text-slate-400">{d}</p></div>
          ))}
        </div>
      </section>

      <section id="how" className="mx-auto max-w-6xl px-5 py-16">
        <h2 className="text-3xl font-semibold">How an analysis works</h2>
        <ol className="mt-8 grid gap-4 md:grid-cols-4">
          {STEPS.map(([t, d], i) => (
            <li key={t} className="card"><span className="font-mono text-sm text-violet-400">{i + 1}</span><h3 className="mt-2 text-lg">{t}</h3><p className="mt-2 text-sm text-slate-400">{d}</p></li>
          ))}
        </ol>
      </section>

      <section id="method" className="mx-auto max-w-6xl px-5 py-16">
        <div className="grid gap-8 lg:grid-cols-2">
          <div>
            <h2 className="text-3xl font-semibold">Research methodology</h2>
            <p className="mt-4 text-slate-300">Editing leaves statistical traces that are invisible to the eye: a pasted region can carry a different noise pattern or compression history. The noise branch looks for these inconsistencies; the RGB branch looks for visual and texture cues. Self-attention lets every position compare itself to the rest of the image.</p>
            <p className="mt-4 text-slate-300">The system is evaluated with an ablation (RGB only, noise only, both, both with attention) and with robustness tests for JPEG compression, resizing and blur. Only measured results are ever displayed.</p>
            <Link to={user ? "/app/methodology" : "/register"} className="btn-ghost mt-6">Read the full methodology</Link>
          </div>
          <div>
            <h2 className="text-3xl font-semibold">Technology</h2>
            <div className="mt-4 flex flex-wrap gap-2">{STACK.map((s) => <span key={s} className="rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-sm">{s}</span>)}</div>
          </div>
        </div>
      </section>

      <footer className="border-t border-white/10 py-8 text-center text-sm text-slate-500">
        <p>ForensiX AI is a research project. Predictions are probabilistic and are not legal proof.</p>
      </footer>
    </div>
  );
}
