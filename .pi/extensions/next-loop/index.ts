/**
 * next-loop — human-triggered, dataset-by-dataset `/loop/dataset/...` commands.
 *
 * Commands are registered in the exact nested slash form requested by the
 * human:
 *   /loop/dataset/list
 *   /loop/dataset/<ID>/explain
 *   /loop/dataset/<ID>/train_eval
 *   /loop/dataset/<ID>/bayesian_workflow
 *   /loop/dataset/<ID>/approve_design
 *   /loop/dataset/<ID>/run
 *   /loop/dataset/<ID>/methodology
 *   /loop/dataset/<ID>/paper
 *   /loop/paper
 *
 * Pi dispatches a slash command using the full token before the first space,
 * so names containing `/` (e.g. `loop/dataset/A2_opsd/explain`) work as
 * extension commands and appear in the menu completion list.  No footer or
 * persistent widget is registered; output is appended to the transcript via a
 * custom entry, only when a command is explicitly invoked.
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { resolveRepoRoot } from "../../lib/paths.ts";

export const DATASET_IDS = [
	"A2_opsd",
	"A7_pedestrian",
	"A5_ozone",
	"A4_mortality",
	"A3_solar",
	"A1_buildingsbench",
	"A8_bikeshare",
	"A6_camels",
	"dev/smart_home",
	"stocks",
] as const;

export const DATASET_COMMANDS = [
	"explain",
	"train_eval",
	"bayesian_workflow",
	"approve_design",
	"run",
	"methodology",
	"paper",
] as const;

export const LIST_COMMAND = "loop/dataset/list";
export const PAPER_COMMAND = "loop/paper";

export interface RegisteredCommandSpec {
	command: string;
	backendArgs: string[];
	dataset_id: string | null;
	subcommand: string;
	description: string;
}

export function buildCommandSpecs(datasetIds: readonly string[] = DATASET_IDS): RegisteredCommandSpec[] {
	const specs: RegisteredCommandSpec[] = [
		{
			command: LIST_COMMAND,
			backendArgs: ["list"],
			dataset_id: null,
			subcommand: "list",
			description: "List datasets and current four-model metrics on both horizons",
		},
		{
			command: PAPER_COMMAND,
			backendArgs: ["paper_checks"],
			dataset_id: null,
			subcommand: "paper_checks",
			description: "Run LLM paper checks (abstract, methodology, results, appendices, terminology) and improve the paper",
		},
	];
	for (const id of datasetIds) {
		for (const action of DATASET_COMMANDS) {
			specs.push({
				command: `loop/dataset/${id}/${action}`,
				backendArgs: [action, id],
				dataset_id: id,
				subcommand: action,
				description:
					action === "explain"
						? `Explain dataset ${id}: data, scaling, pooling, regularization, proposed model`
						: action === "train_eval"
							? `Training-only plots/fits for ${id} (never touches test truth)`
							: action === "bayesian_workflow"
								? `Run/persist Bayesian workflow evidence for ${id} without target/test truth`
								: action === "approve_design"
									? `Human-only approval of current design hashes for ${id}`
									: action === "run"
										? `Run full approved multi-origin experiment for ${id}`
										: action === "methodology"
											? `Non-pause methodology analysis for ${id} from saved artifacts (no refits)`
											: `Update manuscripts/appendix/claims for ${id} and review whole paper`,
			});
		}
	}
	return specs;
}

function rootFor(ctx: ExtensionContext): string {
	try {
		return resolveRepoRoot(process.env.PI_LOOP_ROOT ?? ctx.cwd);
	} catch {
		return ctx.cwd;
	}
}

export default function nextLoopExtension(pi: ExtensionAPI) {
	// Clear any legacy footer/widget keys that may have been restored in an
	// existing session; never paint new persistent status/widget content.
	pi.on("session_start", async (_event, ctx) => {
		if (ctx.mode !== "tui") return;
		for (const key of ["understand-loop", "datasets", "loop"]) ctx.ui.setStatus(key, undefined);
		for (const key of ["understand-loop-progress", "datasets-status", "loop-status"]) ctx.ui.setWidget(key, undefined);
	});

	pi.registerEntryRenderer("next-loop-output", (entry, _options, theme) => {
		const data = (entry.data ?? {}) as { command?: string; text?: string; code?: number };
		const ok = (data.code ?? 0) === 0;
		const header = theme.fg(
			ok ? "success" : "error",
			`/${data.command ?? "loop/dataset"} — ${ok ? "done" : "failed"}`,
		);
		const lines = [header, ...String(data.text ?? "").split("\n")];
		return {
			render(width: number): readonly string[] {
				const w = Math.max(20, width);
				const out: string[] = [];
				for (const line of lines) {
					if (line.length <= w) {
						out.push(line);
						continue;
					}
					for (let i = 0; i < line.length; i += w) out.push(line.slice(i, i + w));
				}
				return out;
			},
			invalidate(): void {},
		};
	});

	for (const spec of buildCommandSpecs()) {
		pi.registerCommand(spec.command, {
			description: spec.description,
			handler: async (args: string, ctx: ExtensionContext) => {
				const root = rootFor(ctx);
				const argv = ["run", "python", "-m", "next_loop.cli", ...spec.backendArgs];
				if (spec.subcommand === "approve_design") {
					const note = args.trim();
					if (note) argv.push("--note", note);
				} else if (spec.subcommand === "paper_checks") {
					const extra = args.trim();
					if (extra) argv.push(...extra.split(/\s+/).filter(Boolean));
				}
				const result = await pi.exec("uv", argv, { cwd: root });
				const text = [result.stdout?.trim(), result.stderr?.trim()].filter(Boolean).join("\n");
				pi.appendEntry("next-loop-output", {
					command: spec.command,
					dataset_id: spec.dataset_id,
					subcommand: spec.subcommand,
					text: text || "(no output)",
					code: result.code ?? 1,
				});
			},
		});
	}
}
