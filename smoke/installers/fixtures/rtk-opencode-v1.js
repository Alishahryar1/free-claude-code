"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.RtkOpenCodePlugin = void 0;
// RTK OpenCode plugin — rewrites commands to use rtk for token savings.
// Requires: rtk >= 0.23.0 in PATH.
//
// This is a thin delegating plugin: all rewrite logic lives in `rtk rewrite`,
// which is the single source of truth (src/discover/registry.rs).
// To add or change rewrite rules, edit the Rust registry — not this file.
const RtkOpenCodePlugin = async ({ $ }) => {
    try {
        await $ `which rtk`.quiet();
    }
    catch {
        console.warn("[rtk] rtk binary not found in PATH — plugin disabled");
        return {};
    }
    return {
        "tool.execute.before": async (input, output) => {
            const tool = String(input?.tool ?? "").toLowerCase();
            if (tool !== "bash" && tool !== "shell")
                return;
            const args = output?.args;
            if (!args || typeof args !== "object")
                return;
            const command = args.command;
            if (typeof command !== "string" || !command)
                return;
            try {
                const result = await $ `rtk rewrite ${command}`.quiet().nothrow();
                const rewritten = String(result.stdout).trim();
                if (rewritten && rewritten !== command) {
                    ;
                    args.command = rewritten;
                }
            }
            catch {
                // rtk rewrite failed — pass through unchanged
            }
        },
    };
};
exports.RtkOpenCodePlugin = RtkOpenCodePlugin;
//# sourceMappingURL=rtk-opencode-v1.js.map