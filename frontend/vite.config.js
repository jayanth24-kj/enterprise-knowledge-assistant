import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "localhost",
    port: 5173,
    strictPort: true
  },
  build: {
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          const normalized = id.replace(/\\/g, "/");

          if (!normalized.includes("/node_modules/")) {
            return;
          }

          const packagePath = normalized.split("/node_modules/")[1];
          const parts = packagePath.split("/");
          const packageName = parts[0].startsWith("@")
            ? parts.slice(0, 2).join("/")
            : parts[0];

          if (
            packageName === "react" ||
            packageName === "react-dom" ||
            packageName === "scheduler"
          ) {
            return "react-vendor";
          }

          if (packageName.startsWith("@azure/")) {
            return "auth-vendor";
          }

          if (packageName === "lucide-react") {
            return "icons-vendor";
          }

          if (
            packageName === "recharts" ||
            packageName.startsWith("d3-") ||
            packageName === "victory-vendor"
          ) {
            return "charts-vendor";
          }
        }
      }
    }
  }
});
