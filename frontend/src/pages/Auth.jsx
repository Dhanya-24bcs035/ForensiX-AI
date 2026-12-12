import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";
import { errorMessage } from "../services/api";
import { ErrorBox, Logo } from "../components/ui";

export default function Auth({ mode }) {
  const isReg = mode === "register";
  const { login, register } = useAuth();
  const nav = useNavigate();
  const from = useLocation().state?.from || "/app";
  const [f, setF] = useState({ name: "", email: "", password: "" });
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  const submit = async (e) => {
    e.preventDefault(); setErr(""); setBusy(true);
    try {
      if (isReg) await register(f.name, f.email, f.password); else await login(f.email, f.password);
      nav(from, { replace: true });
    } catch (x) { setErr(errorMessage(x)); } finally { setBusy(false); }
  };

  return (
    <div className="grid min-h-full place-items-center bg-[radial-gradient(ellipse_at_top,rgba(47,123,255,0.18),transparent_60%)] p-5">
      <div className="w-full max-w-sm">
        <Link to="/" className="mb-8 flex justify-center"><Logo /></Link>
        <form onSubmit={submit} className="card space-y-4">
          <h1 className="text-xl">{isReg ? "Create your account" : "Sign in"}</h1>
          <ErrorBox>{err}</ErrorBox>
          {isReg && <div><label htmlFor="n" className="muted">Name</label><input id="n" className="input mt-1" required maxLength={80} value={f.name} onChange={set("name")} autoComplete="name" /></div>}
          <div><label htmlFor="e" className="muted">Email</label><input id="e" type="email" className="input mt-1" required value={f.email} onChange={set("email")} autoComplete="email" /></div>
          <div><label htmlFor="p" className="muted">Password{isReg && " (at least 8 characters)"}</label>
            <input id="p" type="password" className="input mt-1" required minLength={isReg ? 8 : 1} value={f.password} onChange={set("password")} autoComplete={isReg ? "new-password" : "current-password"} /></div>
          <button className="btn-primary w-full" disabled={busy}>{busy ? "Please wait" : isReg ? "Create account" : "Sign in"}</button>
          <p className="muted text-center">{isReg ? "Already registered?" : "New to ForensiX AI?"}{" "}
            <Link className="text-electric-400 hover:underline" to={isReg ? "/login" : "/register"}>{isReg ? "Sign in" : "Create an account"}</Link></p>
        </form>
      </div>
    </div>
  );
}
