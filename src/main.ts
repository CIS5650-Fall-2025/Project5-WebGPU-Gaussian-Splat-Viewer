import "./style.css";
import init from "./renderers/renderer";
import { assert } from "./utils/util";

(async () => {
    try {
        if (!("gpu" in navigator)) {
            throw new GPUValidationError(
                "WebGPU is not supported in this browser.",
            );
        }
        console.log(navigator.gpu);
        const adapter = await navigator.gpu.requestAdapter({
            powerPreference: "high-performance",
        });
        console.log(adapter);

        if (adapter === null) {
            throw new GPUValidationError("No adapter is available for WebGPU.");
        }

        const device = await adapter.requestDevice({
            requiredLimits: {
                maxComputeWorkgroupStorageSize:
                    adapter.limits.maxComputeWorkgroupStorageSize,
                maxStorageBufferBindingSize:
                    adapter.limits.maxStorageBufferBindingSize,
                maxBufferSize: adapter.limits.maxBufferSize,
                maxComputeWorkgroupSizeX:
                    adapter.limits.maxComputeWorkgroupSizeX,
                maxComputeWorkgroupSizeY:
                    adapter.limits.maxComputeWorkgroupSizeY,
                maxComputeWorkgroupSizeZ:
                    adapter.limits.maxComputeWorkgroupSizeZ,
                maxComputeInvocationsPerWorkgroup:
                    adapter.limits.maxComputeInvocationsPerWorkgroup,
            },
        });

        const canvas =
            document.querySelector<HTMLCanvasElement>("#webgpu-canvas");

        const context = canvas.getContext("webgpu") as GPUCanvasContext;

        if (device === null || canvas === null || context === null) {
            throw new GPUValidationError(
                "WebGPU is not compatible with this browser.",
            );
        }

        init(canvas, context, device);
    } catch (error) {
        const h = document.querySelector("#title") as HTMLElement;
        h.innerText = error.message;

        document.body.classList.add("fallback-title");
        return;
    }
})();
