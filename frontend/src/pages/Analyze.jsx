import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { UploadCloud, X } from "lucide-react";
import { analysisApi, dashApi, errorMessage } from "../services/api";
import { Disclaimer, ErrorBox } from "../components/ui";

const MAX_MB = 10;
const OK = ["image/jpeg", "image/png"];

export default function Analyze() {
  const nav = useNavigate();
  const input = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState("");
  const [progress, setProgress] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => { dashApi.health().then(setHealth).catch(() => {}); }, []);
  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  const pick = useCallback((f) => {
    setErr("");
    if (!f) return;
    if (!OK.includes(f.type) || !/\.(jpe?g|png)$/i.test(f.name)) return setErr("Only JPG, JPEG and PNG images are supported.");
    if (f.size > MAX_MB * 1024 * 1024) return setErr(`That file is ${(f.size / 1048576).toFixed(1)} MB. The limit is ${MAX_MB} MB.`);
    setFile(f); setPreview(URL.createObjectURL(f));
  }, []);

  const run = async () => {
    setErr(""); setProgress(0);
    try {
      const a = await analysisApi.analyze(file, (p) => setProgress(p));
      nav(`/app/results/${a.id}`);
    } catch (e) { setErr(errorMessage(e)); setProgress(null); }
  };
  const busy = progress !== null;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div><h1 className="text-2xl">Analyze an image</h1><p className="muted mt-1">JPG or PNG, up to {MAX_MB} MB. The image is stored privately in your account.</p></div>
      {health && !health.model_ready && <ErrorBox>The model is not loaded: {health.model_error} Analysis is unavailable until a trained checkpoint exists.</ErrorBox>}
      <ErrorBox>{err}</ErrorBox>

      {!file ? (
        <div role="button" tabIndex={0} aria-label="Choose an image to upload"
          onClick={() => input.current.click()} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
          className={`grid cursor-pointer place-items-center rounded-xl border-2 border-dashed px-6 py-16 text-center transition ${drag ? "border-electric-500 bg-electric-500/10" : "border-white/15 hover:border-white/30"}`}>
          <div><UploadCloud className="mx-auto h-9 w-9 text-electric-400" /><p className="mt-3 font-display text-white">Drop an image here, or click to browse</p><p className="muted mt-1">JPG, JPEG or PNG</p></div>
          <input ref={input} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="hidden" onChange={(e) => { pick(e.target.files[0]); e.target.value = ""; }} />
        </div>
      ) : (
        <div className="card space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0"><p className="truncate text-white">{file.name}</p><p className="muted">{(file.size / 1024).toFixed(0)} KB</p></div>
            {!busy && <button className="btn-ghost !px-2.5" onClick={() => { setFile(null); setPreview(null); }} aria-label="Remove image"><X className="h-4 w-4" /></button>}
          </div>
          <img src={preview} alt="Selected upload preview" className="max-h-[420px] w-full rounded-lg bg-black/30 object-contain" />
          {busy && <div><div className="h-2 overflow-hidden rounded bg-white/10"><div className="h-full bg-electric-500 transition-all" style={{ width: `${progress < 1 ? progress * 100 : 100}%` }} /></div>
            <p className="muted mt-2">{progress < 1 ? "Uploading" : "Analyzing: extracting features, localizing and generating Grad-CAM. This can take a few seconds on CPU."}</p></div>}
          <button className="btn-primary w-full" onClick={run} disabled={busy || (health && !health.model_ready)}>{busy ? "Analyzing" : "Run analysis"}</button>
        </div>
      )}
      <Disclaimer />
    </div>
  );
}
