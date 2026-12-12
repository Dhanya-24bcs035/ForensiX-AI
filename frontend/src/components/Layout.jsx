import { useState } from "react";
import { NavLink, Outlet, Link, useNavigate } from "react-router-dom";
import { LayoutDashboard, ScanSearch, History, FileText, Info, FlaskConical, LogOut, Menu, X } from "lucide-react";
import { useAuth } from "../hooks/useAuth";
import { Logo } from "./ui";

const NAV = [
  { to: "/app", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/app/analyze", label: "Analyze image", icon: ScanSearch },
  { to: "/app/history", label: "History", icon: History },
  { to: "/app/reports", label: "Reports", icon: FileText },
  { to: "/app/methodology", label: "Methodology", icon: FlaskConical },
  { to: "/app/about", label: "About", icon: Info },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const nav = useNavigate();
  const [open, setOpen] = useState(false);

  const links = (
    <nav className="flex flex-1 flex-col gap-1" aria-label="Main">
      {NAV.map(({ to, label, icon: Icon, end }) => (
        <NavLink key={to} to={to} end={end} onClick={() => setOpen(false)}
          className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${isActive ? "bg-electric-500/15 text-white" : "text-slate-400 hover:bg-white/5 hover:text-white"}`}>
          <Icon className="h-4 w-4" /> {label}
        </NavLink>
      ))}
    </nav>
  );
  const account = (
    <div className="border-t border-white/10 pt-4">
      <p className="truncate text-sm text-white">{user?.name}</p>
      <p className="mb-3 truncate text-xs text-slate-500">{user?.email}</p>
      <button className="btn-ghost w-full" onClick={() => { logout(); nav("/"); }}><LogOut className="h-4 w-4" /> Sign out</button>
    </div>
  );

  return (
    <div className="flex min-h-full bg-navy-900">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col gap-6 border-r border-white/10 bg-charcoal-900 p-5 lg:flex">
        <Link to="/"><Logo /></Link>{links}{account}
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-white/10 bg-charcoal-900 px-4 py-3 lg:hidden">
          <Link to="/"><Logo size={24} /></Link>
          <button className="btn-ghost !px-2.5" onClick={() => setOpen(true)} aria-label="Open menu"><Menu className="h-5 w-5" /></button>
        </header>
        {open && (
          <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true">
            <div className="absolute inset-0 bg-black/60" onClick={() => setOpen(false)} />
            <aside className="absolute inset-y-0 left-0 flex w-72 flex-col gap-6 bg-charcoal-900 p-5">
              <div className="flex items-center justify-between"><Logo /><button onClick={() => setOpen(false)} aria-label="Close menu"><X className="h-5 w-5" /></button></div>
              {links}{account}
            </aside>
          </div>
        )}
        <main className="mx-auto w-full max-w-6xl flex-1 p-4 sm:p-6 lg:p-8"><Outlet /></main>
      </div>
    </div>
  );
}
