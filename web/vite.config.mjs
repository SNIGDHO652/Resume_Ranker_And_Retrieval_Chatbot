import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
// One source for the page, worker module and tests.
export default defineConfig({
  plugins: [
    {
      name: "analysis-module",
      generateBundle() {
        this.emitFile({
          type: "asset",
          fileName: "engine.mjs",
          source: readFileSync("shared/engine.mjs", "utf8").replace(
            /^import spec from .*?;/,
            () =>
              "const spec = " +
              readFileSync("shared/sections.json", "utf8") +
              ";",
          ),
        });
      },
    },
  ],
});
