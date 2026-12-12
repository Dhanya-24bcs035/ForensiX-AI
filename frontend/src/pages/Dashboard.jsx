import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Cpu, ImageIcon, ScanSearch, ShieldCheck, TriangleAlert } from "lucide-react";
import { dashApi, errorMessage } from "../services/api";
import { Empty, ErrorBox, ResultBadge, Spinner, Stat, fmtDate, num, pct, prettyCat } from "../components/ui";

const tip = { contentStyle: { background: "#141a27", border: "1px solid rgba(255,255,255,.1)", borderRadius: 8, color: "#e2e8f0" } };

export default function Dashboard() {
  const [s, setS] = useState(null);
  const [m, setM] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    dashApi.stats().then(setS).catch((e) => setErr(errorMessage(e)));
    dashApi.metrics().then(setM).catch(() => {});
  }, []);
  if (err) return <ErrorBox>{err}</ErrorBox>;
  if (!s) return <Spinner label="Loading dashboard" />;

  const pie = [{ name: "Splicing", v: s.categories.splicing, c: "#2f7bff" }, { name: "Copy-move", v: s.categories.copy_move, c: "#8b5cf6" }].filter((d) => d.v > 0);
  const mt = m?.metrics;

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div><h1 className="text-2xl">Dashboard</h1><p className="muted mt-1">Your analysis activity and the model's measured performance.</p></div>
        <Link to="/app/analyze" className="btn-primary"><ScanSearch className="h-4 w-4" />Analyze image</Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat icon={ImageIcon} label="Images analyzed" value={s.total} />
        <Stat icon={ShieldCheck} label="Authentic" value={s.authentic} tone="green" />
        <Stat icon={TriangleAlert} label="Forged" value={s.forged} tone="red" />
        <Stat icon={Cpu} label="Model" value={s.model.ready ? "Ready" : "Not loaded"} tone={s.model.ready ? "violet" : "red"} />
      </div>
      {!s.model.ready && <ErrorBox>{s.model.error}</ErrorBox>}

      <div className="grid gap-6 lg:grid-cols-[1.6fr_1fr]">
        <div className="card">
          <h2 className="text-lg">Activity, last 14 days</h2>
          {s.total === 0 ? <div className="mt-4"><Empty title="No analyses yet">Upload your first image to see activity here.</Empty></div> : (
            <div className="mt-4 h-64"><ResponsiveContainer>
              <BarChart data={s.activity.map((d) => ({ ...d, date: d.date.slice(5) }))}>
                <CartesianGrid stroke="rgba(255,255,255,.06)" vertical={false} />
                <XAxis dataKey="date" stroke="#64748b" fontSize={12} /><YAxis allowDecimals={false} stroke="#64748b" fontSize={12} />
                <Tooltip {...tip} /><Legend />
                <Bar dataKey="authentic" stackId="a" fill="#34d399" name="Authentic" /><Bar dataKey="forged" stackId="a" fill="#fb7185" name="Forged" />
              </BarChart></ResponsiveContainer></div>)}
        </div>
        <div className="card">
          <h2 className="text-lg">Forgery categories</h2>
          {pie.length === 0 ? <div className="mt-4"><Empty title="No forged images">Categories appear when an image is classified as forged.</Empty></div> : (
            <div className="mt-4 h-64"><ResponsiveContainer><PieChart>
              <Pie data={pie} dataKey="v" nameKey="name" innerRadius={55} outerRadius={85} paddingAngle={3}>{pie.map((d) => <Cell key={d.name} fill={d.c} />)}</Pie>
              <Tooltip {...tip} /><Legend /></PieChart></ResponsiveContainer></div>)}
        </div>
      </div>

      <div className="card">
        <h2 className="text-lg">Recent activity</h2>
        {s.recent.length === 0 ? <div className="mt-4"><Empty title="Nothing here yet">Your latest analyses will be listed here.</Empty></div> : (
          <ul className="mt-3 divide-y divide-white/5">
            {s.recent.map((r) => (
              <li key={r.id}><Link to={`/app/results/${r.id}`} className="flex items-center justify-between gap-3 py-3 hover:bg-white/[.03]">
                <span className="min-w-0"><span className="block truncate text-white">{r.filename}</span><span className="muted">{fmtDate(r.created_at)}</span></span>
                <span className="flex shrink-0 items-center gap-3"><span className="muted hidden sm:block">{r.category ? prettyCat(r.category) : ""}</span><span className="font-mono text-sm">{pct(r.forged_probability, 0)}</span><ResultBadge result={r.result} /></span>
              </Link></li>))}
          </ul>)}
      </div>

      <section className="space-y-5">
        <div><h2 className="text-xl">Model evaluation</h2><p className="muted mt-1">Values below are read from files written by the evaluation scripts. Nothing is estimated.</p></div>
        {!m?.available ? (
          <Empty title="No evaluation results yet">Train a model, then run <code className="font-mono text-slate-300">python -m deep_learning.evaluation.evaluate</code> to populate this section.</Empty>
        ) : (<>
          <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
            {[["Accuracy", mt.accuracy], ["Precision", mt.precision], ["Recall", mt.recall], ["F1", mt.f1], ["ROC-AUC", mt.roc_auc], ["IoU", mt.iou]].map(([k, v]) => (
              <div key={k} className="card !p-4"><p className="muted">{k}</p><p className="font-display text-xl text-white">{num(v, 3)}</p></div>))}
          </div>
          <p className="muted">Test split: {mt.n_test} images ({mt.n_forged} forged). Dice {num(mt.dice, 3)}. Inference {mt.inference_ms_per_image?.toFixed(0)} ms/image on the evaluation device. Model variant: {mt.mode}.</p>
          {m.history && <div className="card"><h3 className="text-lg">Training curves</h3><div className="mt-4 h-60"><ResponsiveContainer>
            <LineChart data={m.history.train.map((t, i) => ({ epoch: i + 1, train: t.loss, validation: m.history.val[i].loss }))}>
              <CartesianGrid stroke="rgba(255,255,255,.06)" vertical={false} /><XAxis dataKey="epoch" stroke="#64748b" fontSize={12} /><YAxis stroke="#64748b" fontSize={12} />
              <Tooltip {...tip} /><Legend /><Line dataKey="train" stroke="#2f7bff" dot={false} /><Line dataKey="validation" stroke="#8b5cf6" dot={false} /></LineChart></ResponsiveContainer></div></div>}
          {m.ablation && <div className="card overflow-x-auto"><h3 className="text-lg">Ablation study</h3>
            <table className="mt-3 w-full min-w-[520px] text-left text-sm"><thead className="text-slate-400"><tr><th className="py-2">Variant</th><th>Acc</th><th>F1</th><th>ROC-AUC</th><th>IoU</th><th>Dice</th></tr></thead>
              <tbody>{Object.entries(m.ablation).map(([k, r]) => <tr key={k} className="border-t border-white/5"><td className="py-2 font-mono">{k}</td><td>{num(r.accuracy, 3)}</td><td>{num(r.f1, 3)}</td><td>{num(r.roc_auc, 3)}</td><td>{num(r.iou, 3)}</td><td>{num(r.dice, 3)}</td></tr>)}</tbody></table></div>}
          {m.robustness && <div className="card"><h3 className="text-lg">Robustness (accuracy)</h3><div className="mt-4 h-60"><ResponsiveContainer>
            <BarChart data={Object.entries(m.robustness).map(([k, v]) => ({ name: k, accuracy: v.accuracy }))}><CartesianGrid stroke="rgba(255,255,255,.06)" vertical={false} />
              <XAxis dataKey="name" stroke="#64748b" fontSize={11} interval={0} angle={-25} textAnchor="end" height={60} /><YAxis domain={[0, 1]} stroke="#64748b" fontSize={12} /><Tooltip {...tip} /><Bar dataKey="accuracy" fill="#2f7bff" /></BarChart></ResponsiveContainer></div></div>}
        </>)}
      </section>
    </div>
  );
}
