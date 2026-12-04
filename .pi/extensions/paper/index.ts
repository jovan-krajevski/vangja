/**
 * paper — build the manuscripts from generated artifacts and enforce claims.
 *
 * The paper phase may not invent numbers: `paper_build` regenerates the tables,
 * compiles the PDF, and runs the claims check. An unbacked decimal fails the
 * build (the PR gate), not the compilation.
 */

import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { Type } from "typebox";
import { defineTool, type ExtensionAPI, type ExtensionToolContext } from "@earendil-works/pi-coding-agent";
import { resolveRepoRoot } from "../../lib/paths.ts";
import { parseRole, roleGate, type LoopRole } from "../../lib/roles.ts";
import { loadLoopState } from "../../lib/state.ts";
import { fail, ok, type ToolTextResult } from "../ledger/store.ts";
import { sha256File } from "../verify/lib.ts";

interface PaperContext {
	root: string;
	role: LoopRole;
	actor: string;
}

function contextFor(ctx: ExtensionToolContext): PaperContext {
	const root = resolveRepoRoot(process.env.PI_LOOP_ROOT ?? ctx.cwd);
	return { root, role: parseRole(process.env.PI_LOOP_ROLE), actor: process.env.PI_AGENT_NAME ?? "agent" };
}

function run(root: string, argv: string[], timeoutMs = 300_000) {
	const result = spawnSync(argv[0], argv.slice(1), { cwd: root, encoding: "utf8", timeout: timeoutMs });
	return { status: result.status ?? 1, out: `${result.stdout ?? ""}${result.stderr ?? ""}`.trim() };
}

function claimsPath(root: string): string {
	return path.join(root, "paper", "CLAIMS.json");
}

function loadClaims(root: string): Record<string, unknown> {
	const file = claimsPath(root);
	if (!fs.existsSync(file)) throw new Error(`missing ${path.relative(root, file)}`);
	return JSON.parse(fs.readFileSync(file, "utf8")) as Record<string, unknown>;
}

function writeClaims(root: string, payload: Record<string, unknown>): void {
	const file = claimsPath(root);
	const tmp = `${file}.${process.pid}.tmp`;
	fs.writeFileSync(tmp, `${JSON.stringify(payload, null, 2)}\n`);
	fs.renameSync(tmp, file);
}

function paperStateAllowed(ctx: PaperContext): ToolTextResult | null {
	const gate = roleGate("paper_write", ctx.role);
	if (!gate.allowed) return fail(gate.reason ?? `role ${ctx.role} may not write the paper`);
	if (ctx.role === "human") return null;
	const state = loadLoopState(ctx.root).state.state;
	if (state !== "PAPER") {
		return fail(`refused: paper/** may only be written in the PAPER state (current state: ${state})`);
	}
	return null;
}

export default function (pi: ExtensionAPI) {
	pi.registerTool(
		defineTool({
			name: "paper_build",
			label: "Paper build",
			description:
				"Regenerate the generated tables from artifacts, compile the manuscript (latexmk), and run the claims check. " +
				"Returns the unbacked decimals when the claims registry is incomplete; the PDF may still compile.",
			parameters: Type.Object({
				paper: Type.Optional(Type.String({ description: "main, jss, or all (default main)" })),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				const c = contextFor(ctx);
				const blocked = paperStateAllowed(c);
				if (blocked) return blocked;
				const target = (params as { paper?: string }).paper ?? "main";
				const gen = run(c.root, ["uv", "run", "python", "paper/generate_tables.py"]);
				const build =
					target === "all"
						? run(c.root, ["make", "-C", "paper", "all"], 600_000)
						: run(c.root, ["make", "-C", "paper", target], 600_000);
				const claims = run(c.root, ["uv", "run", "python", "paper/claims_check.py"]);
				const text = [
					`generate: exit ${gen.status}`,
					gen.out.split("\n").slice(-3).join("\n"),
					`compile: exit ${build.status}`,
					build.out.split("\n").slice(-8).join("\n"),
					`claims: exit ${claims.status}`,
					claims.out,
				].join("\n");
				return {
					content: [{ type: "text", text }],
					details: { generate: gen.status, compile: build.status, claims: claims.status },
					isError: claims.status !== 0 || build.status !== 0,
				} satisfies ToolTextResult;
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "claims_check",
			label: "Claims check",
			description:
				"Scan paper/main and paper/jss (including generated tables) for decimals that have no claims entry, and verify " +
				"that every claimed artifact exists. Exit non-zero when anything is unbacked.",
			parameters: Type.Object({}),
			executionMode: "sequential",
			async execute(_id, _params, _signal, _update, ctx) {
				const c = contextFor(ctx);
				const result = run(c.root, ["uv", "run", "python", "paper/claims_check.py"]);
				return {
					content: [{ type: "text", text: result.out }],
					details: { status: result.status },
					isError: result.status !== 0,
				} satisfies ToolTextResult;
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "claims_add",
			label: "Add claim",
			description:
				"Record one number in paper/CLAIMS.json with the artifact that produced it. The artifact must exist; when the " +
				"manifest carries manifest_sha256 it must match. Duplicate ids are refused (append a new id).",
			parameters: Type.Object({
				claim: Type.Object({
					id: Type.Optional(Type.String({ description: "C-#### (assigned when omitted)" })),
					paper: Type.String({ description: "main or jss" }),
					value: Type.String({ description: "The printed number, e.g. 0.884" }),
					text: Type.String({ description: "What the number says" }),
					artifact: Type.String({ description: "Path to the artifact manifest or directory" }),
					manifest_sha: Type.Optional(Type.String({ description: "Expected manifest SHA-256" })),
				}),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				const c = contextFor(ctx);
				const blocked = paperStateAllowed(c);
				if (blocked) return blocked;
				try {
					const claim = (params as { claim: Record<string, unknown> }).claim;
					const artifact = String(claim.artifact ?? "");
					const artifactPath = path.resolve(c.root, artifact);
					if (!fs.existsSync(artifactPath)) return fail(`artifact does not exist: ${artifact}`);
					const manifestFile = fs.statSync(artifactPath).isDirectory()
						? path.join(artifactPath, "manifest.json")
						: artifactPath;
					if (fs.existsSync(manifestFile)) {
						const manifest = JSON.parse(fs.readFileSync(manifestFile, "utf8")) as Record<string, unknown>;
						const expected = String(claim.manifest_sha ?? manifest.manifest_sha256 ?? "");
						if (expected && typeof manifest.manifest_sha256 === "string" && expected !== manifest.manifest_sha256) {
							return fail(
								`manifest_sha mismatch for ${artifact}: claim ${expected.slice(0, 12)}… != manifest ${manifest.manifest_sha256.slice(0, 12)}…`,
							);
						}
						if (typeof claim.manifest_sha !== "string") claim.manifest_sha = sha256File(manifestFile);
					}
					const payload = loadClaims(c.root);
					const claims = (payload.claims ?? []) as Array<Record<string, unknown>>;
					let id = String(claim.id ?? "");
					if (!id) {
						const next = claims.reduce((max, item) => {
							const m = /^C-(\d+)$/.exec(String(item.id ?? ""));
							return m ? Math.max(max, Number(m[1])) : max;
						}, 0) + 1;
						id = `C-${String(next).padStart(4, "0")}`;
					}
					if (claims.some((item) => item.id === id)) return fail(`claim ${id} already exists; claims are append-only`);
					claims.push({ ...claim, id });
					payload.claims = claims;
					writeClaims(c.root, payload);
					return ok(`claim ${id} recorded: ${String(claim.value)} from ${artifact}`, { id, claim });
				} catch (error) {
					return fail((error as Error).message);
				}
			},
		}),
	);

	pi.registerTool(
		defineTool({
			name: "paper_diff_summary",
			label: "Paper diff",
			description: "Summarise the paper changes in the current branch (git diff --stat plus the changed tex/table files).",
			parameters: Type.Object({
				range: Type.Optional(Type.String({ description: "Git range, default HEAD~1..HEAD" })),
			}),
			executionMode: "sequential",
			async execute(_id, params, _signal, _update, ctx) {
				const c = contextFor(ctx);
				const range = (params as { range?: string }).range ?? "HEAD~1..HEAD";
				const stat = run(c.root, ["git", "diff", "--stat", range, "--", "paper"]);
				const names = run(c.root, ["git", "diff", "--name-only", range, "--", "paper"]);
				return ok(`${stat.out}\n\nchanged files:\n${names.out}`, { range });
			},
		}),
	);
}
