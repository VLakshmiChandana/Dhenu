import { useQuery } from "@tanstack/react-query";
import { NavLink } from "react-router-dom";
import InstallButton from "./InstallButton";
import { api, setToken } from "../lib/api";

const LINKS = [
  { to: "/", label: "Dashboard", icon: "📊" },
  { to: "/disease", label: "Disease Scan", icon: "🔬" },
  { to: "/yield", label: "Yield Forecast", icon: "🌾" },
  { to: "/advisor", label: "Advisor", icon: "💬" },
  { to: "/schemes", label: "Schemes", icon: "🏛️" },
  { to: "/models", label: "Model Registry", icon: "🧠" },
  { to: "/interview", label: "Mock Interview", icon: "🎤" },
];

const ROLE_LABEL: Record<string, string> = {
  farmer: "Farmer",
  agro_officer: "Agri officer",
  admin: "Administrator",
};

export default function Nav() {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me });
  const role = me.data?.role ?? "";
  const who = me.data?.full_name ?? me.data?.email ?? "Signed in";

  const logout = () => {
    setToken(null);
    window.location.reload();
  };

  return (
    <aside className="sidebar">
      <div className="brand">
        <span>🌾</span>
        <div>
          Dhenu
          <small>CROP INTELLIGENCE</small>
        </div>
      </div>
      <nav className="nav">
        {LINKS.map((l) => (
          <NavLink key={l.to} to={l.to} end={l.to === "/"} className={({ isActive }) => (isActive ? "active" : "")}>
            <span>{l.icon}</span> {l.label}
          </NavLink>
        ))}
      </nav>
      <div style={{ marginTop: 18 }}>
        <InstallButton />
      </div>

      <div
        style={{
          marginTop: 20, padding: "10px 12px", borderRadius: 10,
          background: "rgba(255,255,255,0.04)", border: "1px solid var(--line)",
        }}
      >
        <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--text)" }}>{who}</div>
        <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 3 }}>
          {ROLE_LABEL[role] ?? role} · {me.data?.email ?? ""}
        </div>
        <button
          onClick={logout}
          style={{ marginTop: 9, width: "100%", fontSize: 12, padding: "6px 10px" }}
        >
          Sign out
        </button>
      </div>

      <div style={{ marginTop: 20, fontSize: 11.5, color: "var(--muted)", lineHeight: 1.7 }}>
        <div style={{ fontWeight: 700, color: "var(--text)", marginBottom: 6 }}>ML CORE</div>
        MobileNetV3 · calibrated<br />LightGBM + conformal<br />Sentinel-2 NDVI/EVI<br />Hybrid BM25 + dense RAG
      </div>
    </aside>
  );
}
