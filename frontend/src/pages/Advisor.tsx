import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, DEMO } from "../lib/api";
import { openAdvisorStream } from "../lib/ws";
import type { Citation } from "../lib/types";

interface Turn { role: "user" | "bot" | "system"; text: string; citations?: Citation[] }

const LANGS = [
  { code: "en", label: "English" }, { code: "hi", label: "हिन्दी" },
  { code: "kn", label: "ಕನ್ನಡ" }, { code: "te", label: "తెలుగు" },
];

import { mock } from "../lib/mock";

function mockAnswer() {
  return mock.ask();
}

/** Roles that answer on behalf of the platform rather than for one farm. */
const STAFF_ROLES = ["agro_officer", "admin"];

export default function Advisor() {
  const [question, setQuestion] = useState("");
  const [language, setLanguage] = useState("en");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [status, setStatus] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);
  const profile = useQuery({ queryKey: ["profile"], queryFn: api.profile });
  const me = useQuery({ queryKey: ["me"], queryFn: api.me });
  const fields = profile.data?.fields ?? [];
  const isStaff = STAFF_ROLES.includes(me.data?.role ?? "");

  const pushBot = (text: string, citations?: Citation[]) => {
    setTurns((t) => {
      const copy = [...t];
      const last = copy[copy.length - 1];
      if (last?.role === "bot") copy[copy.length - 1] = { ...last, text, citations: citations ?? last.citations };
      else copy.push({ role: "bot", text, citations });
      return copy;
    });
  };

  /** Plain-HTTP path: the same grounded answer, without token streaming. */
  const askOverHttp = async (q: string) => {
    setStatus("answering…");
    try {
      const res = await api.ask(q, fields[0]?.id, language);
      pushBot(res.answer, (res.citations ?? []) as Citation[]);
      if (res.needs_officer) {
        setTurns((t) => [...t, { role: "system", text: "Low confidence in the knowledge base — an agri officer has been notified for follow-up." }]);
      }
    } catch (err) {
      setTurns((t) => [...t, { role: "system", text: `Could not reach the advisor: ${(err as Error).message}` }]);
    } finally {
      setStreaming(false);
      setStatus("");
    }
  };

  const send = () => {
    const q = question.trim();
    if (!q || streaming) return;
    setTurns((t) => [...t, { role: "user", text: q }]);
    setQuestion("");
    setStreaming(true);
    setStatus("retrieving…");

    if (DEMO) {
      const res = mockAnswer();
      setTurns((t) => [...t, { role: "bot", text: res.answer, citations: res.citations }]);
      setStreaming(false);
      setStatus("");
      return;
    }

    let botText = "";
    const ws = openAdvisorStream(q, fields[0]?.id, language, {
      onStatus: setStatus,
      onCitations: (c) => setTurns((t) => {
        const last = t[t.length - 1];
        if (last?.role === "bot" && !last.text) last.citations = c as Citation[];
        return [...t];
      }),
      onDelta: (d) => {
        botText += d;
        setTurns((t) => {
          const copy = [...t];
          const last = copy[copy.length - 1];
          if (last?.role === "bot") copy[copy.length - 1] = { ...last, text: botText };
          else copy.push({ role: "bot", text: botText });
          return copy;
        });
      },
      onDone: (info) => {
        setStreaming(false);
        setStatus("");
        if (info.needs_officer) {
          setTurns((t) => [...t, { role: "system", text: "Low confidence in the knowledge base — an agri officer has been notified for follow-up." }]);
        }
      },
      onError: (m) => {
        // The socket is optional: fall back to the HTTP endpoint so the
        // advisor never leaves the user staring at a spinner.
        setTurns((t) => [...t, { role: "system", text: m }]);
        void askOverHttp(q);
      },
    });
    ws.onclose = () => { if (!botText) setStreaming(false); };
    setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), 60);
  };

  return (
    <>
      <div className="page-head">
        <h1>Grounded Agronomy Advisor</h1>
        <p>Hybrid retrieval (BM25 + dense, RRF fusion, cross-encoder rerank). Every claim carries a citation.</p>
      </div>

      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1fr) 280px" }}>
        <div className="card">
          <div className="chat">
            {turns.length === 0 && (
              <div className="empty">
                Try: <i>"my rice has brown spots, what should I spray?"</i><br />
                <i>"Is my 2-acre farm eligible for PM-KISAN?"</i>
              </div>
            )}
            {turns.map((t, i) => (
              <div key={i} className={`msg ${t.role}`}>
                {t.text}
                {t.citations && t.citations.length > 0 && (
                  <div className="cite">
                    {t.citations.slice(0, 4).map((c, j) => (
                      <div key={c.chunk_id}><b>[{j + 1}]</b> {c.title} — {c.source} · score {c.score}</div>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {streaming && <div className="msg bot"><span className="cursor" /></div>}
            <div ref={bottomRef} />
          </div>

          <div className="row" style={{ marginTop: 14 }}>
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") send(); }}
              placeholder="Ask about a crop problem, a dose, a scheme…"
              style={{ flex: 1, minWidth: 240 }}
            />
            <select value={language} onChange={(e) => setLanguage(e.target.value)} style={{ width: 130 }}>
              {LANGS.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
            </select>
            <button onClick={send} disabled={streaming || !question.trim()}>
              {streaming ? <><span className="spinner" /> {status}</> : "Ask"}
            </button>
          </div>
        </div>

        <div className="card">
          <h3>How this answer is built</h3>
          <ol style={{ paddingLeft: 18, color: "var(--muted)", fontSize: 13, lineHeight: 1.85 }}>
            <li>Query normalised (+ translated if needed)</li>
            <li>BM25 lexical + dense semantic retrieval</li>
            <li>Reciprocal Rank Fusion merges both lists</li>
            <li>Cross-encoder reranks the top candidates</li>
            <li>Answer generated <b style={{ color: "var(--text)" }}>only</b> from the retrieved chunks</li>
            <li>Low coverage ⇒ escalate to an agri officer</li>
          </ol>
          <div style={{ marginTop: 14, fontSize: 12.5, color: "var(--muted)", lineHeight: 1.7 }}>
            <b style={{ color: "var(--text)" }}>Context used</b>
            {isStaff
              ? "general advisory — no field attached to your account"
              : fields[0]
                ? `crop: ${fields[0].crop} · ${fields[0].area_ha} ha`
                : "no field selected"}
            {isStaff && (
              <div style={{ marginTop: 8 }}>
                Answering as <b style={{ color: "var(--text)" }}>{me.data?.role === "admin" ? "administrator" : "agri officer"}</b> — the advisor answers in general
                terms; open a farmer's field on their profile to use field context.
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
