import rawPlugin from "vite-raw-plugin";
import { defineConfig } from "vite";

export default defineConfig({
    build: {
        target: "esnext",
    },
    base: "",
    plugins: [
        rawPlugin({
            fileRegex: /\.wgsl$/,
        }),
    ],
    server: {
        hmr: false, // Disables hot module reload
    },
});
