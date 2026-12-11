import { Suspense } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { IS_MOCK, PRODUCT_NAME } from "../brand";
import { Banner } from "./Banner";
import { StatusDock } from "./StatusDock";
import { Toasts } from "./toasts";

export const NAV = [
  { to: "/chat", label: "Chat", milestone: "M3.1" },
  { to: "/projects", label: "Projects", milestone: "M3.2" },
  { to: "/library", label: "Library", milestone: "M3.2" },
  { to: "/dashboard", label: "Dashboard", milestone: "M3.4" },
  { to: "/runs", label: "Runs", milestone: "M3.3" },
  { to: "/system", label: "System", milestone: "M3.3" },
  { to: "/settings", label: "Settings", milestone: "M3.3" },
] as const;

export function Shell() {
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark" aria-hidden />
          <span>{PRODUCT_NAME}</span>
          {IS_MOCK ? <span className="badge" title="Answers come from docs/contracts/fixtures">mock</span> : null}
        </div>
        <nav aria-label="Main">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
              {n.label}
            </NavLink>
          ))}
          <div className="nav-sep" />
          <NavLink to="/design" className={({ isActive }) => `nav-link small${isActive ? " active" : ""}`}>
            Design system
          </NavLink>
        </nav>
        <StatusDock />
      </aside>
      <main className="main">
        <Banner />
        <Suspense fallback={<div className="page"><div className="skeleton" style={{ height: 24, width: 200 }} /></div>}>
          <Outlet />
        </Suspense>
      </main>
      <Toasts />
    </div>
  );
}
