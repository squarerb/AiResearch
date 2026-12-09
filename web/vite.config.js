import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // relative paths, so the site works from any GitHub Pages sub-path
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 2000 },
});
