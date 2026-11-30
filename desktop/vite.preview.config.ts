import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "path";

/** The state preview is a visual-validation fixture, built separately so it can
 *  never end up in the desktop bundle. */
export default defineConfig({
  plugins: [react()],
  // Relative asset paths. The default `/assets/...` resolves to the filesystem
  // root when the fixture is opened directly, so the page loaded, ran no
  // JavaScript, and rendered an empty `<div id="root">` — which a screenshot
  // check would have compared against another empty div quite happily.
  base: "./",
  build: {
    outDir: "dist-preview",
    emptyOutDir: true,
    target: "es2021",
    rollupOptions: { input: resolve(__dirname, "preview.html") },
  },
});
