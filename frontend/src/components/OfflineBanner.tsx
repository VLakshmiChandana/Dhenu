import { useEffect, useState } from "react";
import { isOnline, watchConnection } from "../pwa";

/** Shown when the farmer loses connectivity - the PWA keeps serving the cached shell. */
export default function OfflineBanner() {
  const [online, setOnline] = useState(isOnline());
  const [dismissed, setDismissed] = useState(false);

  useEffect(() => watchConnection(setOnline), []);
  useEffect(() => {
    if (online) setDismissed(false);
  }, [online]);

  if (online || dismissed) return null;

  return (
    <div className="offline-banner" role="status">
      <span className="dot" />
      <span>
        <strong>You are offline.</strong> Dhenu is still serving your last synced field data, NDVI history and
        advisories. New scans will sync automatically when the connection returns.
      </span>
      <button className="link-btn" onClick={() => setDismissed(true)}>
        Dismiss
      </button>
    </div>
  );
}
