import { useState } from "react";
import { api, DEMO, setToken } from "../lib/api";

export default function Login({ onSuccess }: { onSuccess: () => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (DEMO) {
        setToken("demo-token");
        onSuccess();
        return;
      }
      const res = await api.login(email, password);
      setToken(res.access_token);
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-wrap">
      <div className="card">
        <div className="brand" style={{ marginBottom: 18 }}>
          <span>🌾</span>
          <div>Dhenu<small>CROP INTELLIGENCE</small></div>
        </div>
        <form onSubmit={submit}>
          <div className="field">
            <label>Email</label>
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
          </div>
          <div className="field">
            <label>Password</label>
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
          </div>
          {error && <div className="msg system" style={{ marginBottom: 12 }}>{error}</div>}
          <button type="submit" disabled={busy} style={{ width: "100%" }}>
            {busy ? <><span className="spinner" /> Signing in…</> : "Sign in"}
          </button>
        </form>
        <p className="hint" style={{ marginTop: 14 }}>
          {DEMO
            ? "Demo mode — any credentials work. Fixtures are served locally."
            : <>Demo accounts are created by <code>scripts/seed_demo.py</code>.</>}
        </p>
      </div>
    </div>
  );
}
