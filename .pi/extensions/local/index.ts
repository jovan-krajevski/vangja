/**
 * local — run and watch experiments on this machine.
 *
 * The tools mirror the HPC lifecycle with a detached process: one job at a
 * time, a progress marker, a watchdog, a cancel that requires an instruction,
 * and an artifact manifest with a SHA-256 per file.
 */

import { Type } from "typebox";
import { defineTool, type ExtensionAPI, type ExtensionToolContext } from "@earendil-works/pi-coding-agent";
import { resolveRepoRoot } from "../../lib/paths.ts";
import { parseRole, type LoopRole } from "../../lib/roles.ts";
import {
	failText,
	handleLocalCancel,
	handleLocalFetch,
	handleLocalResume,
	handleLocalStatus,
	handleLocalSubmit,
	handleLocalTail,
	type LocalContext,
} from "./handlers.ts";
import type { ToolTextResult } from "../ledger/store.ts";

function contextFor(ctx: ExtensionToolContext): LocalContext {
	const root = resolveRepoRoot(process.env.PI_LOOP_ROOT ?? ctx.cwd);
	const role: LoopRole = parseRole(process.env.PI_LOOP_ROLE);
	return { root, role, actor: process.env.PI_AGENT_NAME ?? `agent:${role}` };
}

function guard<T>(fn: (params: T, ctx: LocalContext) => ToolTextResult) {
	return (params: T, ctx: LocalContext): ToolTextResult => {
		try {
			return fn(params, ctx);
		} catch (error) {
			return failText((error as Error).message);
		}
	};
}

export default function (pi: ExtensionAPI) {
	pi.registerTool(
		defineTool({
			name: "local_submit",
			label: "Local submit",
			description:
				"Start the queued experiment as a detached local process (single-slot). The record must carry a command, " +
				"checkpoints (dir + progressFile + resumeCommand) and expectedOutputs. Returns the pid and the log path.",
			parameters: Type.Object({ experiment_id: Type.String({ description: "Experiment record id, e.g. E-0007" }) }),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalSubmit)(params as { experiment_id: string }, contextFor(ctx));
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "local_status",
			label: "Local status",
			description:
				"Read progress, CPU time and the watchdog verdict for a local job: running, stalled (no progress and no CPU), " +
				"finished or failed. Writes the watch sample used to decide whether CPU work continued.",
			parameters: Type.Object({ experiment_id: Type.String({ description: "Experiment record id" }) }),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalStatus)(params as { experiment_id: string }, contextFor(ctx));
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "local_tail",
			label: "Local tail",
			description: "Tail the local job's stdout/stderr log.",
			parameters: Type.Object({
				experiment_id: Type.String({ description: "Experiment record id" }),
				lines: Type.Optional(Type.Number({ description: "Lines to tail (1..2000, default 50)" })),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalTail)(params as { experiment_id: string; lines?: number }, contextFor(ctx));
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "local_cancel",
			label: "Local cancel",
			description:
				"Send SIGTERM (then SIGKILL after 30 s) to the local process group. Destructive: refused unless an instruction " +
				"record names the experiment and the cancellation.",
			parameters: Type.Object({
				experiment_id: Type.String({ description: "Experiment record id" }),
				reason: Type.String({ description: "The instruction being executed" }),
				next_status: Type.Optional(
					Type.String({ description: "Experiment status after the cancel (default cancelled; the watchdog uses interrupted_clean)" }),
				),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalCancel)(
					params as { experiment_id: string; reason: string; next_status?: string },
					contextFor(ctx),
				);
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "local_fetch",
			label: "Local fetch",
			description:
				"Verify the declared outputs, hash every file and write .pi/artifacts/<id>/manifest.json. Fails loudly when " +
				"a declared output is missing (the experiment becomes collection-failed, never silently collected).",
			parameters: Type.Object({ experiment_id: Type.String({ description: "Experiment record id" }) }),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalFetch)(params as { experiment_id: string }, contextFor(ctx));
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "local_resume",
			label: "Local resume",
			description:
				"Queue a new attempt of a stopped local experiment with the same idempotency key. The study scripts skip " +
				"completed cells, so the attempt resumes rather than restarts.",
			parameters: Type.Object({
				experiment_id: Type.String({ description: "Experiment record id" }),
				reason: Type.String({ description: "The decision being executed (stall, crash, timeout, …)" }),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				return guard(handleLocalResume)(params as { experiment_id: string; reason: string }, contextFor(ctx));
			},
		}),
	);
}
