import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { analysisApi, errorMessage } from "../services/api";
import { AuthImage, Empty, ErrorBox, ResultBadge, Spinner, fmtDate, pct, prettyCat } from "../components/ui";

export default function HistoryPage() {
  const [q, setQ] = useState(""); const [result, setResult] = useState(""); const [category, setCategory] = useState("");
  const [data, setData] = useState(null); const [err, setErr] = useState(""); const [confirm, setConfirm] = useState(null);

  const load = () => {
    const params = {}; if (q.trim()) params.q = q.trim(); if (result) params.result = result; if (category) params.category = category;
    analysisApi.history(params).then(setData).catch((e) => setErr(errorMessage(e)));
  };
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [q, result, category]); // eslint-disable-line

  const del = async (id) => { try { await analysisApi.remove(id); setConfirm(null); load(); } catch (e) { setErr(errorMessage(e)); } };
  const filtered = q || result || category;

  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl">Analysis history</h1><p className="muted mt-1">{data ? `${data.total} ${data.total === 1 ? "analysis" : "analyses"}${filtered ? " match your filters" : ""}` : ""}</p></div>
      <div className="grid gap-3 sm:grid-cols-[1fr_auto_auto]">
        <input className="input" placeholder="Search by file name" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search by file name" />
        <select className="input" value={result} onChange={(e) => setResult(e.target.value)} aria-label="Filter by result"><option value="">All results</option><option value="authentic">Authentic</option><option value="forged">Forged</option></select>
        <select className="input" value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Filter by category"><option value="">All categories</option><option value="splicing">Splicing</option><option value="copy_move">Copy-move</option></select>
      </div>
      <ErrorBox>{err}</ErrorBox>
      {!data ? <Spinner /> : data.items.length === 0 ? (
        <Empty title={filtered ? "No matching analyses" : "No analyses yet"}>{filtered ? "Try a different search or clear the filters." : <Link className="text-electric-400 hover:underline" to="/app/analyze">Analyze your first image</Link>}</Empty>
      ) : (
        <ul className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {data.items.map((a) => (
            <li key={a.id} className="card flex flex-col gap-3 !p-4">
              <Link to={`/app/results/${a.id}`}><AuthImage id={a.id} kind="overlay" alt={`Analysis of ${a.filename}`} className="aspect-[4/3] w-full rounded-lg bg-black/30 object-cover" /></Link>
              <div className="flex items-start justify-between gap-2"><p className="min-w-0 truncate text-white">{a.filename}</p><ResultBadge result={a.result} /></div>
              <p className="muted">{fmtDate(a.created_at)} · {pct(a.forged_probability, 0)} forged{a.category ? ` · ${prettyCat(a.category)}` : ""}</p>
              <div className="mt-auto flex gap-2">
                <Link to={`/app/results/${a.id}`} className="btn-ghost flex-1">Open</Link>
                {confirm === a.id ? (<><button className="btn-danger" onClick={() => del(a.id)}>Delete</button><button className="btn-ghost" onClick={() => setConfirm(null)}>Cancel</button></>)
                  : <button className="btn-danger" onClick={() => setConfirm(a.id)} aria-label={`Delete ${a.filename}`}><Trash2 className="h-4 w-4" /></button>}
              </div>
            </li>))}
        </ul>)}
    </div>
  );
}
