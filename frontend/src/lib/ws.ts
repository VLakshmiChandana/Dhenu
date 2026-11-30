import { getToken } from "./api";

export interface StreamHandlers {
  onStatus?: (stage: string) => void;
  onCitations?: (citations: unknown[]) => void;
  onDelta?: (text: string) => void;
  onDone?: (info: { grounded: boolean; needs_officer: boolean; latency_ms: number; retrieved?: number; field_context?: Record<string, unknown> }) => void;
  onError?: (message: string) => void;
}

/** How long we wait for the first token before falling back to plain HTTP. */
const STREAM_TIMEOUT_MS = 25_000;

/**
 * Token-authenticated WebSocket (browsers cannot set headers on the handshake).
 *
 * The socket is a *progressive enhancement*: the advisor always works over
 * plain HTTP (`POST /api/v1/advisor/ask`), so if the socket cannot be opened
 * - a corporate proxy that blocks the upgrade, a dev proxy without `ws: true`,
 * a locked-down network - the caller can fall back instead of hanging on a
 * spinner forever.
 */
export function openAdvisorStream(
  question: string,
  fieldId: string | undefined,
  language: string,
  handlers: StreamHandlers,
): WebSocket {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const token = getToken() ?? "";
  const base = import.meta.env.VITE_WS_BASE ?? "";
  const url = `${base || `${proto}://${location.host}`}/api/v1/advisor/stream?token=${encodeURIComponent(token)}`;
  const ws = new WebSocket(url);

  let settled = false;
  const finish = (fn: () => void) => {
    if (settled) return;
    settled = true;
    fn();
  };

  // If the socket never produces anything, tell the caller so it can fall
  // back to the HTTP endpoint rather than showing a spinner forever.
  const timer = window.setTimeout(() => {
    finish(() => {
      handlers.onError?.("The live stream did not respond - falling back to a normal request.");
      try { ws.close(); } catch { /* already closing */ }
    });
  }, STREAM_TIMEOUT_MS);

  ws.onopen = () => ws.send(JSON.stringify({ question, field_id: fieldId, language }));
  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "status") handlers.onStatus?.(msg.stage);
      else if (msg.type === "citations") handlers.onCitations?.(msg.citations);
      else if (msg.type === "delta") { window.clearTimeout(timer); handlers.onDelta?.(msg.text); }
      else if (msg.type === "done") { window.clearTimeout(timer); finish(() => handlers.onDone?.(msg)); }
      else if (msg.type === "error") { window.clearTimeout(timer); finish(() => handlers.onError?.(msg.message)); }
    } catch {
      /* ignore malformed frames */
    }
  };
  ws.onerror = () => {
    window.clearTimeout(timer);
    finish(() => handlers.onError?.("The live connection could not be established."));
  };
  ws.onclose = () => window.clearTimeout(timer);
  return ws;
}
