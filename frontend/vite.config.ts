import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The preview is served through a sandbox proxy host, so allow any Host header
// on the dev/preview servers. In production the app is served by Nginx.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    allowedHosts: true,
    proxy: {
      // `ws: true` is required on the /api rule as well: the advisor streams
      // its answer over a WebSocket on /api/v1/advisor/stream, and without
      // the upgrade flag the dev server answers the handshake with a plain
      // HTTP response, so the browser can never open the socket.
      "/api": { target: "http://localhost:8000", changeOrigin: true, ws: true },
      "/ws": { target: "ws://localhost:8000", ws: true },
    },
  },
  preview: {
    host: "0.0.0.0",
    port: 5173,
    allowedHosts: true,
  },
  build: {
    outDir: "dist",
    sourcemap: true,
    rollupOptions: {
      output: {
        manualChunks: {
          react: ["react", "react-dom", "react-router-dom"],
          charts: ["recharts"],
        },
      },
    },
  },
});
