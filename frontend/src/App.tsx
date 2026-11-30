import { useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import Nav from "./components/Nav";
import Dashboard from "./pages/Dashboard";
import DiseaseScan from "./pages/DiseaseScan";
import YieldForecast from "./pages/YieldForecast";
import Advisor from "./pages/Advisor";
import Schemes from "./pages/Schemes";
import Models from "./pages/Models";
import Login from "./pages/Login";
import Interview from "./pages/Interview";
import OfflineBanner from "./components/OfflineBanner";
import { api, getToken } from "./lib/api";

const qc = new QueryClient({
  defaultOptions: { queries: { staleTime: 30_000, retry: 1, refetchOnWindowFocus: false } },
});

function Shell() {
  const [authed, setAuthed] = useState(!!getToken());

  useEffect(() => {
    if (!getToken()) return;
    api.me().then(() => setAuthed(true)).catch(() => setAuthed(false));
  }, []);

  if (!authed) {
    return (
      <Login
        onSuccess={() => {
          setAuthed(true);
          qc.invalidateQueries();
        }}
      />
    );
  }

  return (
    <div className="app">
      <Nav />
      <main className="main">
        <OfflineBanner />
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/disease" element={<DiseaseScan />} />
          <Route path="/yield" element={<YieldForecast />} />
          <Route path="/advisor" element={<Advisor />} />
          <Route path="/schemes" element={<Schemes />} />
          <Route path="/models" element={<Models />} />
          <Route path="/interview" element={<Interview />} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={qc}>
      <BrowserRouter>
        <Shell />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
