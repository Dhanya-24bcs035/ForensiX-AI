import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { FileText, Trash2 } from "lucide-react";
import { analysisApi, errorMessage, reportApi } from "../services/api";
import { AuthImage, Disclaimer, ErrorBox, ResultBadge, Spinner, fmtDate, pct, prettyCat } from "../components/ui";
import CompareSlider from "../components/CompareSlider";

const LAYERS = [
  ["overlay", "Mask overlay", "Predicted manipulated region outlined on your image."],
  ["heatmap", "Localization heatmap", "Per-pixel manipulation probability from the segmentation decoder."],
  ["gradcam", "Grad-CAM", "Where the classifier's decision was most sensitive. This is model attention, not verified evidence."],
  ["residual", "Noise residual", "Image minus its median-filtered version, amplified. The input of the noise branch."],
];

export default function Results() {
  const { id } = useParams();
  const nav = useNavigate();
  const [a, setA] = useState(null);
  const [err, setErr] = useState("");
  const [layer, setLayer] = useState("overlay");
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);

  useEffect(() => { analysisApi.get(id).then(setA).catch((e) => setErr(errorMessage(e))); }, [id]);
  if (err) return <ErrorBox>{err}</ErrorBox>;
  if (!a) return <Spinner label="Loading analysis" />;
  const forged = a.result === "forged";
  const cur = LAYERS.find((l) => l[0] === layer);

  const makeReport = async () => {
    setBusy(true); setErr("");
    try { const r = await reportApi.create(a.id); await reportApi.download(r.id); } catch (e) { setErr(errorMessage(e)); } finally { setBusy(false); }
  };
  const del = async () => { try { await analysisApi.remove(a.id); nav("/app/history"); } catch (e) { setErr(errorMessage(e)); } };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-3"><h1 className="truncate text-2xl">{a.filename}</h1><ResultBadge result={a.result} /></div>
          <p className="muted mt-1">{fmtDate(a.created_at)} · {a.image.width}×{a.image.height} {a.image.format}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-primary" onClick={makeReport} disabled={busy}><FileText className="h-4 w-4" />{busy ? "Building PDF" : "Download PDF report"}</button>
          {confirm ? (<><button className="btn-danger" onClick={del}>Confirm delete</button><button className="btn-ghost" onClick={() => setConfirm(false)}>Cancel</button></>)
            : <button className="btn-danger" onClick={() => setConfirm(true)}><Trash2 className="h-4 w-4" />Delete</button>}
        </div>
      </div>
      <ErrorBox>{err}</ErrorBox>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[["Forgery probability", pct(a.forged_probability)], ["Decision confidence", pct(a.confidence)],
          ["Manipulation category", forged ? prettyCat(a.category) : "None"], ["Processing time", `${(a.processing_ms / 1000).toFixed(2)} s`]].map(([k, v]) => (
          <div key={k} className="card"><p className="muted">{k}</p><p className={`mt-1 font-display text-2xl ${k === "Forgery probability" && forged ? "text-rose-300" : "text-white"}`}>{v}</p></div>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <div className="card">
          <div className="mb-4 flex flex-wrap gap-2" role="tablist">
            {LAYERS.map(([k, l]) => (
              <button key={k} role="tab" aria-selected={layer === k} onClick={() => setLayer(k)}
                className={`rounded-lg px-3 py-1.5 text-sm transition ${layer === k ? "bg-electric-500 text-white" : "bg-white/5 text-slate-300 hover:bg-white/10"}`}>{l}</button>
            ))}
          </div>
          <CompareSlider id={a.id} kind={layer} label={cur[1]} />
          <p className="muted mt-3">{cur[2]}</p>
        </div>

        <div className="space-y-6">
          <div className="card">
            <h2 className="text-lg">Class probabilities</h2>
            <div className="mt-4 space-y-3">
              {Object.entries(a.category_probs).map(([k, v]) => (
                <div key={k}><div className="flex justify-between text-sm"><span>{k === "authentic" ? "Authentic" : prettyCat(k)}</span><span className="font-mono text-slate-300">{pct(v)}</span></div>
                  <div className="mt-1 h-2 rounded bg-white/10"><div className={`h-full rounded ${k === "authentic" ? "bg-emerald-400" : "bg-violet-500"}`} style={{ width: `${v * 100}%` }} /></div></div>
              ))}
            </div>
            <p className="muted mt-4">Suspected area: {a.forged_area_pct.toFixed(2)}% of the image.</p>
          </div>
          <div className="card"><h2 className="text-lg">Localization mask</h2>
            <AuthImage id={a.id} kind="mask" alt="Binary localization mask" className="mt-3 w-full rounded-lg border border-white/10" /></div>
        </div>
      </div>

      <div className="card text-sm text-slate-400">
        <p>Model: <span className="font-mono text-slate-300">{a.model.mode}</span>, checkpoint epoch {a.model.epoch}, input {a.model.img_size}px. {a.category_note}</p>
        <p className="mt-2">See <Link className="text-electric-400 hover:underline" to="/app">the dashboard</Link> for the model's measured evaluation results.</p>
      </div>
      <Disclaimer text={a.disclaimer} />
    </div>
  );
}
