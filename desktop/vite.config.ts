import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri serves the built assets from `dist`; in development it points the
// webview at this dev server. The fixed port matters: `tauri.conf.json` names
// it, and a port chosen at random would leave the shell pointing at nothing.
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: { port: 5183, strictPort: true },
  build: { target: "es2021", sourcemap: true },
});
