import { useEffect, useState } from "react";
import { canInstall, promptInstall } from "../pwa";

/** "Install app" button - only appears when the browser fires `beforeinstallprompt`. */
export default function InstallButton() {
  const [available, setAvailable] = useState(canInstall());
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    const update = () => setAvailable(canInstall());
    window.addEventListener("dhenu:install-state", update);
    window.addEventListener("beforeinstallprompt", update);
    return () => {
      window.removeEventListener("dhenu:install-state", update);
      window.removeEventListener("beforeinstallprompt", update);
    };
  }, []);

  if (!available) return null;

  const install = async () => {
    const outcome = await promptInstall();
    if (outcome === "accepted") setMsg("Dhenu installed - open it from your home screen.");
    else if (outcome === "dismissed") setMsg("No problem - you can install it later from the browser menu.");
    else setMsg("This browser does not support PWA installation. Try Chrome or Edge on Android.");
    setTimeout(() => setMsg(null), 4000);
  };

  return (
    <>
      <button className="install-btn" onClick={install} title="Install Dhenu on this device">
        ⬇ Install app
      </button>
      {msg && <div className="toast">{msg}</div>}
    </>
  );
}
