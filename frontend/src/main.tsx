import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./index.css";
import { initInstallPrompt, registerServiceWorker } from "./pwa";

initInstallPrompt();
registerServiceWorker();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
