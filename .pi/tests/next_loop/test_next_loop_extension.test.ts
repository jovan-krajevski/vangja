import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { test } from "node:test";
import nextLoopExtension, {
	DATASET_COMMANDS,
	DATASET_IDS,
	buildCommandSpecs,
} from "../../extensions/next-loop/index.ts";
import disabledDatasetStatusExtension from "../../extensions/dataset-status/index.ts";
import disabledLegacyStatusExtension from "../../extensions/status/index.ts";

function makeRuntime(root: string, execCode = 0, stdout = "ok", stderr = "") {
	const commands = new Map<string, { description?: string; handler: (args: string, ctx: unknown) => Promise<void> }>();
	const renderers = new Map<string, unknown>();
	const entries: Array<{ type: string; data: unknown }> = [];
	const execCalls: Array<{ command: string; args: string[]; options: unknown }> = [];
	let statusCalls = 0;
	let widgetCalls = 0;
	const api = {
		registerCommand(name: string, options: { description?: string; handler: (args: string, ctx: unknown) => Promise<void> }) {
			commands.set(name, options);
		},
		registerEntryRenderer(type: string, renderer: unknown) {
			renderers.set(type, renderer);
		},
		on() {
			return () => {};
		},
		exec: async (command: string, args: string[], options: unknown) => {
			execCalls.push({ command, args, options });
			return { code: execCode, stdout, stderr, killed: false, truncated: false };
		},
		appendEntry(type: string, data: unknown) {
			entries.push({ type, data });
		},
	};
	const ctx = {
		mode: "tui",
		cwd: root,
		ui: {
			notify: () => {},
			setStatus: () => {
				statusCalls += 1;
			},
			setWidget: () => {
				widgetCalls += 1;
			},
		},
	};
	return { api, ctx, commands, renderers, entries, execCalls, statusCalls: () => statusCalls, widgetCalls: () => widgetCalls };
}

function scratchRoot(prefix: string): string {
	return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("next-loop registers exact /loop/dataset/... command family and no footer", async () => {
	const root = scratchRoot("vangja-next-loop-ext-");
	const saved = process.env.PI_LOOP_ROOT;
	process.env.PI_LOOP_ROOT = root;
	try {
		const runtime = makeRuntime(root, 0, "explain output", "");
		nextLoopExtension(runtime.api as never);
		assert.equal(runtime.commands.size, 2 + DATASET_IDS.length * DATASET_COMMANDS.length);
		assert.ok(runtime.commands.has("loop/dataset/list"));
		assert.ok(runtime.commands.has("loop/paper"));
		assert.ok(runtime.commands.has("loop/dataset/dev/smart_home/explain"));
		assert.ok(runtime.commands.has("loop/dataset/stocks/methodology"));
		for (const id of DATASET_IDS) {
			for (const action of DATASET_COMMANDS) {
				assert.ok(runtime.commands.has(`loop/dataset/${id}/${action}`), `missing /loop/dataset/${id}/${action}`);
			}
		}
		assert.ok(runtime.renderers.has("next-loop-output"));
		// No lifecycle footer/status/widget hooks were registered.
		assert.equal(runtime.statusCalls(), 0);
		assert.equal(runtime.widgetCalls(), 0);

		const explain = runtime.commands.get("loop/dataset/A2_opsd/explain");
		assert.ok(explain);
		await explain.handler("", runtime.ctx);
		assert.equal(runtime.execCalls.length, 1);
		assert.equal(runtime.execCalls[0].command, "uv");
		assert.deepEqual(runtime.execCalls[0].args, ["run", "python", "-m", "next_loop.cli", "explain", "A2_opsd"]);
		assert.deepEqual((runtime.execCalls[0].options as { cwd: string }).cwd, root);
		assert.equal(runtime.entries.length, 1);
		assert.equal(runtime.entries[0].type, "next-loop-output");
		assert.match(String((runtime.entries[0].data as { text: string }).text), /explain output/);

		const approve = runtime.commands.get("loop/dataset/A2_opsd/approve_design");
		assert.ok(approve);
		await approve.handler("reviewed in chat", runtime.ctx);
		assert.deepEqual(runtime.execCalls[1].args, [
			"run",
			"python",
			"-m",
			"next_loop.cli",
			"approve_design",
			"A2_opsd",
			"--note",
			"reviewed in chat",
		]);
	} finally {
		if (saved === undefined) delete process.env.PI_LOOP_ROOT;
		else process.env.PI_LOOP_ROOT = saved;
		fs.rmSync(root, { recursive: true, force: true });
	}
});

test("specs contain list plus every dataset/action pair with backend args", () => {
	const specs = buildCommandSpecs(["A2_opsd"]);
	assert.equal(specs.length, 2 + DATASET_COMMANDS.length);
	assert.deepEqual(specs[0].backendArgs, ["list"]);
	assert.deepEqual(specs.find((s) => s.command === "loop/dataset/A2_opsd/run")?.backendArgs, ["run", "A2_opsd"]);
});

test("legacy footer extensions register nothing and paint no status/widget", () => {
	for (const ext of [disabledDatasetStatusExtension, disabledLegacyStatusExtension]) {
		let registered = 0;
		const api = {
			registerCommand: () => {
				registered += 1;
			},
			registerTool: () => {
				registered += 1;
			},
			on: () => {
				registered += 1;
				return () => {};
			},
			registerEntryRenderer: () => {
				registered += 1;
			},
			registerToolRenderer: () => {
				registered += 1;
			},
		};
		ext(api as never);
		assert.equal(registered, 0);
	}
});
