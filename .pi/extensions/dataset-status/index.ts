/**
 * dataset-status — pi status bar widget for the autonomous next_loop benchmark.
 *
 * Reads next_loop/STATUS.json (written by next_loop.tasks / next_loop.run_loop)
 * and shows the required compact line:
 *   DATASETS done=<done>/<total> · wins=<vangja_wins> · rejected=<rejected> · left=<left>
 *
 * This extension is independent of the finished old loop's ledger/state and
 * does not write anywhere. It polls while a TUI session is open so an external
 * `next_loop.run_loop` driver updates the bar live.
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { formatDatasetStatus, formatDatasetWidget, readDatasetStatus } from "./status.ts";

const STATUS_KEY = "datasets";
const WIDGET_KEY = "datasets-status";
const POLL_MS = 5000;

export default function (pi: ExtensionAPI) {
	let timer: ReturnType<typeof setInterval> | null = null;

	const rootFor = (ctx: ExtensionContext): string => {
		return process.env.NEXT_LOOP_ROOT || ctx.cwd || process.cwd();
	};

	const refresh = (ctx: ExtensionContext): void => {
		if (ctx.mode !== "tui") return;
		try {
			const snapshot = readDatasetStatus(rootFor(ctx));
			ctx.ui.setStatus(STATUS_KEY, formatDatasetStatus(snapshot));
			ctx.ui.setWidget(WIDGET_KEY, formatDatasetWidget(snapshot), { placement: "belowEditor" });
		} catch (error) {
			const message = `DATASETS error: ${(error as Error).message}`;
			ctx.ui.setStatus(STATUS_KEY, message);
			ctx.ui.setWidget(WIDGET_KEY, [message], { placement: "belowEditor" });
		}
	};

	const startPolling = (ctx: ExtensionContext): void => {
		if (ctx.mode !== "tui" || timer) return;
		timer = setInterval(() => refresh(ctx), POLL_MS);
		(timer as unknown as { unref?: () => void }).unref?.();
	};

	pi.on("session_start", async (_event, ctx) => {
		refresh(ctx);
		startPolling(ctx);
	});
	pi.on("agent_end", async (_event, ctx) => refresh(ctx));
	pi.on("agent_settled", async (_event, ctx) => refresh(ctx));
	pi.on("tool_execution_end", async (_event, ctx) => refresh(ctx));
	pi.on("session_shutdown", async (_event, ctx) => {
		if (timer) {
			clearInterval(timer);
			timer = null;
		}
		if (ctx.mode !== "tui") return;
		ctx.ui.setStatus(STATUS_KEY, undefined);
		ctx.ui.setWidget(WIDGET_KEY, undefined);
	});
}
