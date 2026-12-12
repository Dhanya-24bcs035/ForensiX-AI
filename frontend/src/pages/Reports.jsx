import { useEffect, useState } from "react";
import { Download, FilePlus } from "lucide-react";
import { analysisApi, errorMessage, reportApi } from "../services/api";
import { Empty, ErrorBox, ResultBadge, Spinner, fmtDate } from "../components/ui";

export default function Reports() {
  const [reports, setReports] = useState(null); const [items, setItems] = useState([]);
  const [sel, setSel] = useState(""); const [busy, setBusy] = useState(""); const [err, setErr] = useState("");

  const load = () => { reportApi.list().then(setReports).catch((e) => setErr(errorMessage(e))); analysisApi.history({ limit: 200 }).then((d) => setItems(d.items)).catch(() => {}); };
  useEffect(load, []);

  const create = async () => {
    setBusy("create"); setErr("");
    try { const r = await reportApi.create(sel); await reportApi.download(r.id); setSel(""); load(); } catch (e) { setErr(errorMessage(e)); } finally { setBusy(""); }
  };
  const dl = async (id) => { setBusy(id); try { await reportApi.download(id); } catch (e) { setErr(errorMessage(e)); } finally { setBusy(""); } };

  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl">Reports</h1><p className="muted mt-1">PDF reports include the result, mask, Grad-CAM, measured model metrics and a forensic disclaimer.</p></div>
      <ErrorBox>{err}</ErrorBox>
      <div className="card">
        <h2 className="text-lg">Generate a report</h2>
        <div className="mt-3 flex flex-col gap-3 sm:flex-row">
          <select className="input" value={sel} onChange={(e) => setSel(e.target.value)} aria-label="Choose an analysis">
            <option value="">Choose an analysis</option>
            {items.map((a) => <option key={a.id} value={a.id}>{a.filename} · {a.result} · {fmtDate(a.created_at)}</option>)}
          </select>
          <button className="btn-primary shrink-0" disabled={!sel || busy === "create"} onClick={create}><FilePlus className="h-4 w-4" />{busy === "create" ? "Building PDF" : "Generate PDF"}</button>
        </div>
        {items.length === 0 && <p className="muted mt-3">Analyze an image first; reports are created from saved analyses.</p>}
      </div>
      <div className="card">
        <h2 className="text-lg">Generated reports</h2>
        {!reports ? <div className="mt-3"><Spinner /></div> : reports.length === 0 ? <div className="mt-3"><Empty title="No reports yet">Generated reports will be listed here for download.</Empty></div> : (
          <ul className="mt-3 divide-y divide-white/5">
            {reports.map((r) => (
              <li key={r.id} className="flex items-center justify-between gap-3 py-3">
                <div className="min-w-0"><p className="truncate text-white">{r.filename || "Analysis"}</p><p className="muted font-mono">{r.id} · {fmtDate(r.created_at)}</p></div>
                <button className="btn-ghost shrink-0" disabled={busy === r.id} onClick={() => dl(r.id)}><Download className="h-4 w-4" />Download</button>
              </li>))}
          </ul>)}
      </div>
    </div>
  );
}
