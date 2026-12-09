/**
 * The pre-merge gate runner, the HPC gate hook, and human gates
 * (plan/02_ARCHITECTURE.md §5, plan/05_EXTENSIONS_AND_TOOLS.md §4).
 *
 * Pre-merge checks, in the plan's order: tests, protected paths, test diff,
 * integrity scan, provenance, hygiene, claims. Every check records the exact
 * command and a raw output tail, and the whole run is written to
 * `state/gate-runs/<pr>-<ts>.json` and summarised in the completion event, so a
 * failed gate is evidence a human can re-run, not an assertion.
 *
 * A failing check blocks the merge unless a waiver record names it
 * (`gate: "pre-merge:<check-id>"`, optionally with the PR id). Waivers are the
 * only way past a red check, and they are supervisor-authored and ledger-visible.
 *
 * Human gates live in `GATES.jsonl` (kinds: merge, confirmation, audit,
 * submission, enqueue). The HPC gate is a hook: S5 implements it; here it
 * reports `not-configured` and never pretends a cluster exists.
 */

import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { appendRecord } from "../ledger/store.ts";
import { loadHpcConfig } from "../../lib/config.ts";
import { resolveHpc } from "../hpc/config.ts";
import { readJsonFile, writeFileAtomic } from "../../lib/io.ts";
import { statePath } from "../../lib/paths.ts";
import { readLedger } from "../ledger/store.ts";
import { scanForSecrets, secretPathDecision } from "../../lib/secrets.ts";
import { latestGates, type GateView, type HumanGateKind } from "./state-machine.ts";
import {
	assertCleanCheckout,
	changedFiles,
	diffText,
	git,
	isAncestor,
} from "./git.ts";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type CheckStatus = "pass" | "fail" | "skip" | "waived" | "error";

export interface GateCheck {
	id: string;
	label: string;
	status: CheckStatus;
	detail: string;
	command?: string;
	output_tail?: string;
	/** For checks that inspect the PR head: the commit and the checkout used. */
	head_sha?: string;
	head_path?: string;
}

export interface GateRun {
	schema: "pi-gate-run/1";
	pr_id: string;
	task_id: string;
	base_sha: string;
	head_sha: string;
	state: string;
	run_id: string | null;
	ok: boolean;
	checks: GateCheck[];
	waived: string[];
	started_at: string;
	ended_at: string;
	path: string;
}

export interface GateConfig {
	/** Command run for the `tests` check. */
	testsCommand: string[];
	/** Checks skipped deliberately (recorded as `skip`, not silently ignored). */
	skip: string[];
	timeoutMs: number;
}

/**
 * The plan's default command. A cold PR-head checkout has no venv; the `tests`
 * check prepares one first (see `needsHeadEnvSync`) instead of changing this.
 */
export const DEFAULT_TESTS_COMMAND = ["uv", "run", "pytest", "-q"];

/**
 * True when the configured command is uv-based and the checkout has a lock but
 * no synced environment (a fresh PR worktree). The gate then runs the CI install
 * (`uv sync --frozen --extra test --extra reproducibility`) before the command;
 * a bare `uv run pytest` there exits 2 ("Failed to spawn: pytest").
 */
export function needsHeadEnvSync(command: string[], tree: string): boolean {
	return (
		command[0] === "uv" &&
		fs.existsSync(path.join(tree, "uv.lock")) &&
		!fs.existsSync(path.join(tree, ".venv"))
	);
}
export const DEFAULT_GATE_TIMEOUT_MS = 20 * 60_000;

/** `.pi/config/gates.json`; defaults are the plan's commands, never a silent skip. */
export function loadGateConfig(root: string): GateConfig {
	const raw = readJsonFile<Record<string, unknown>>(path.join(root, ".pi", "config", "gates.json"));
	if (!raw) return { testsCommand: [...DEFAULT_TESTS_COMMAND], skip: [], timeoutMs: DEFAULT_GATE_TIMEOUT_MS };
	const testsCommand =
		Array.isArray(raw.testsCommand) && raw.testsCommand.length > 0 && raw.testsCommand.every((part) => typeof part === "string")
			? (raw.testsCommand as string[])
			: [...DEFAULT_TESTS_COMMAND];
	const skip = Array.isArray(raw.skip) ? (raw.skip as unknown[]).filter((id): id is string => typeof id === "string") : [];
	const timeoutMs = typeof raw.timeoutMs === "number" && raw.timeoutMs > 0 ? raw.timeoutMs : DEFAULT_GATE_TIMEOUT_MS;
	return { testsCommand, skip, timeoutMs };
}

// ---------------------------------------------------------------------------
// Pre-merge checks
// ---------------------------------------------------------------------------

export interface PreMergeOptions {
	root: string;
	prId: string;
	taskId: string;
	baseSha: string;
	headSha: string;
	branch: string;
	kind: string;
	state: string;
	artifacts: string[];
	/** Paths the PR declares as intentionally protected (supervisor-reviewed). */
	protectedPaths: string[];
	reviewActor: string;
	runId: string | null;
	amendmentCovers?: (rel: string) => boolean;
	config?: GateConfig;
	actor?: string;
	/** Clean checkout of `headSha`, materialized once by `runPreMergeGates`. */
	headRoot?: string;
	/** Why the head checkout could not be produced; the checks fail closed. */
	headError?: string;
}

const PROTECTED_RULES: Array<{
	prefix: string;
	label: string;
	allowed: (options: PreMergeOptions) => boolean;
	alternative: string;
}> = [
	{
		prefix: "Vangja-project",
		label: "read-only historical audit archive",
		allowed: () => false,
		alternative: "put new analysis under .pi/artifacts/ or a path named by the task brief",
	},
	{
		prefix: "research_agent/plan",
		label: "frozen build plan",
		allowed: () => false,
		alternative: "record a decision/amendment instead of editing plan/ (only S7 may edit it)",
	},
	{
		prefix: "fixed_case_studies/protocol",
		label: "frozen study protocol",
		allowed: (options) => options.protectedPaths.some((rel) => rel.startsWith("fixed_case_studies/protocol")),
		alternative: "record an amendment with amendment_record and name the path in the PR footer",
	},
	{
		prefix: "paper",
		label: "paper tree (PAPER state only)",
		allowed: (options) => options.state === "PAPER" || options.protectedPaths.some((rel) => rel.startsWith("paper")),
		alternative: "wait for the PAPER state, or declare the path in the PR footer as intentionally protected",
	},
	{
		prefix: "AGENTS.md",
		label: "shared project instructions",
		allowed: (options) =>
			options.protectedPaths.includes("AGENTS.md") &&
			options.reviewActor === "supervisor",
		alternative: "name AGENTS.md in the PR footer and have the supervisor review the change",
	},
	{
		prefix: ".pi/config",
		label: "loop configuration",
		allowed: (options) =>
			options.protectedPaths.some((rel) => rel.startsWith(".pi/config")) &&
			options.reviewActor === "supervisor",
		alternative: "name the .pi/config path in the PR footer and have the supervisor review the change",
	},
];

function tail(text: string, lines = 12, maxChars = 4000): string {
	const split = text.trimEnd().split("\n");
	const kept = split.slice(-lines).join("\n");
	return kept.length > maxChars ? `${kept.slice(-maxChars)}` : kept;
}

export function runCommand(
	command: string[],
	cwd: string,
	timeoutMs: number,
): { status: number | null; stdout: string; stderr: string } {
	const [bin, ...args] = command;
	const result = spawnSync(bin, args, { cwd, encoding: "utf8", timeout: timeoutMs, maxBuffer: 32 * 1024 * 1024 });
	return {
		status: result.status,
		stdout: String(result.stdout ?? ""),
		stderr: String(result.stderr ?? result.error?.message ?? ""),
	};
}

function configSkip(options: PreMergeOptions, id: string): boolean {
	return (options.config ?? loadGateConfig(options.root)).skip.includes(id);
}

interface HeadCheckout {
	path: string;
	ephemeral: boolean;
}

/** `.pi/state/gate-head/<pr>-<sha12>` holds the detached PR-head checkouts. */
const GATE_HEAD_DIR = "gate-head";

/**
 * A fresh checkout of exactly `options.headSha` (never the worker's worktree).
 *
 * `tests` and `integrity` must inspect the tree the merge would land, not the
 * conductor's base checkout: a diff that lives only in the PR's worktree is
 * invisible there, so both checks passed vacuously (RV-002 F3/F4). The checkout
 * is detached at the recorded commit so gitignored files in a worker's tree (a
 * `.venv`, caches) cannot shape the run; it is removed by the caller. `null`
 * means the SHA is not checkout-able; the checks then fail closed instead of
 * falling back to the base tree.
 */
function resolveHeadCheckout(options: PreMergeOptions): HeadCheckout | null {
	if (options.headRoot) return { path: options.headRoot, ephemeral: false };
	if (!/^[0-9a-f]{7,40}$/i.test(options.headSha)) return null;
	const gateHeadRoot = path.resolve(statePath(options.root, GATE_HEAD_DIR));
	const prSegment = options.prId.replace(/[^A-Za-z0-9._-]+/g, "-");
	const dir = path.join(gateHeadRoot, `${prSegment}-${options.headSha.slice(0, 12)}`);
	fs.mkdirSync(path.dirname(dir), { recursive: true });
	// Always a fresh detached checkout of the recorded commit. A worker's
	// worktree is never reused, even when it is at the head and tracked-clean:
	// gitignored files (a .venv, a cache, __pycache__) would shape the run while
	// the merge still lands only the commit. Remove this PR's stale checkouts
	// first: a registered leftover cannot be re-added. Never follow a symlink:
	// `git worktree remove` on a link path would delete its target.
	const discard = (target: string): void => {
		let stat: fs.Stats;
		try {
			stat = fs.lstatSync(target);
		} catch {
			return;
		}
		if (stat.isSymbolicLink()) {
			fs.rmSync(target);
			return;
		}
		if (stat.isDirectory()) git(options.root, ["worktree", "remove", "--force", target], { allowFailure: true });
	};
	if (fs.existsSync(gateHeadRoot)) {
		for (const name of fs.readdirSync(gateHeadRoot)) {
			if (name.startsWith(`${prSegment}-`)) discard(path.join(gateHeadRoot, name));
		}
	}
	discard(dir);
	git(options.root, ["worktree", "prune"], { allowFailure: true });
	const added = git(options.root, ["worktree", "add", "--detach", dir, options.headSha], { allowFailure: true });
	if (added.code !== 0) {
		throw new Error(
			`cannot check out the PR head ${options.headSha}: ${(added.stderr || added.stdout).trim() || "git worktree add failed"}`,
		);
	}
	return { path: dir, ephemeral: true };
}

/** A failed head checkout is a red check, never a quiet scan of the base tree. */
function headCheckoutError(options: PreMergeOptions, id: string, label: string): GateCheck | null {
	if (options.headRoot) return null;
	return {
		id,
		label,
		status: "error",
		detail:
			options.headError ??
			`no checkout of the PR head ${options.headSha || "(missing head_sha)"} is available; refusing to check the base checkout in its place`,
	};
}

export function checkTests(options: PreMergeOptions): GateCheck {
	const id = "tests";
	const config = options.config ?? loadGateConfig(options.root);
	const command = config.testsCommand.join(" ");
	if (configSkip(options, id)) return { id, label: command, status: "skip", detail: "skipped by .pi/config/gates.json" };
	const missing = headCheckoutError(options, id, command);
	if (missing) return missing;
	const tree = options.headRoot as string;
	if (!fs.existsSync(path.join(tree, "pyproject.toml"))) {
		// The old check's skip is reachable now that the tree is the PR head: a PR
		// that deletes pyproject.toml must not turn the suite into a green skip.
		if (!fs.existsSync(path.join(options.root, "pyproject.toml"))) {
			return {
				id,
				label: command,
				status: "skip",
				detail: `no pyproject.toml at head ${options.headSha} or in the base; no python test suite to run`,
				head_sha: options.headSha,
				head_path: tree,
			};
		}
		return {
			id,
			label: command,
			status: "error",
			detail: `the PR head has no pyproject.toml although the base does (deleted or moved in this PR)`,
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	let prepareNote = "";
	let preparedCommand = command;
	if (needsHeadEnvSync(config.testsCommand, tree)) {
		// A fresh PR checkout has no venv: `uv run pytest` would exit 2. Prepare the
		// CI environment first; the recorded command shows both steps.
		const sync = ["uv", "sync", "--frozen", "--extra", "test", "--extra", "reproducibility"];
		const prepared = runCommand(sync, tree, config.timeoutMs);
		prepareNote = `; prepared a cold environment with \`${sync.join(" ")}\``;
		preparedCommand = `${sync.join(" ")} && ${command}`;
		if (prepared.status !== 0) {
			return {
				id,
				label: command,
				status: prepared.status === null ? "error" : "fail",
				detail: `preparing the head test environment failed (exit ${prepared.status ?? "timeout"}) at head ${options.headSha} (checkout ${tree})`,
				command: preparedCommand,
				output_tail: tail(`${prepared.stdout}\n${prepared.stderr}`),
				head_sha: options.headSha,
				head_path: tree,
			};
		}
	}
	const result = runCommand(config.testsCommand, tree, config.timeoutMs);
	const where = `at head ${options.headSha} (checkout ${tree})`;
	const envHint = fs.existsSync(path.join(tree, ".venv"))
		? ""
		: "; the head checkout has no .venv, so `uv run` may not have the test dependencies (run `uv sync --extra test` there)";
	if (result.status === 0) {
		return {
			id,
			label: command,
			status: "pass",
			detail: `test suite green ${where}${prepareNote}`,
			command: preparedCommand,
			output_tail: tail(result.stdout),
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	return {
		id,
		label: command,
		status: result.status === null ? "error" : "fail",
		detail: `test suite exited ${result.status ?? "timeout"} ${where}${prepareNote}${envHint}`,
		command: preparedCommand,
		output_tail: tail(`${result.stdout}\n${result.stderr}`),
		head_sha: options.headSha,
		head_path: tree,
	};
}

export function checkProtectedPaths(options: PreMergeOptions): GateCheck {
	const id = "protected-paths";
	const files = changedFiles(options.root, options.baseSha, options.headSha);
	const violations: string[] = [];
	for (const file of files) {
		const rel = file.split(path.sep).join("/");
		for (const rule of PROTECTED_RULES) {
			const matched = rel === rule.prefix || rel.startsWith(`${rule.prefix}/`);
			if (!matched) continue;
			if (options.amendmentCovers?.(rel)) continue;
			if (rule.allowed(options)) continue;
			violations.push(`${rel} (${rule.label}; ${rule.alternative})`);
		}
	}
	if (violations.length === 0) {
		return { id, label: "protected paths", status: "pass", detail: `${files.length} changed files, none violating the protected-path rules` };
	}
	return { id, label: "protected paths", status: "fail", detail: violations.join("; ") };
}

export function checkTestDiff(options: PreMergeOptions): GateCheck {
	const id = "test-diff";
	if (configSkip(options, id)) return { id, label: "test diff", status: "skip", detail: "skipped by .pi/config/gates.json" };
	const files = changedFiles(options.root, options.baseSha, options.headSha).filter(
		(file) => /(^|\/)(tests?|test_)/.test(file) || /_test\.(py|ts)$/.test(file) || /\.test\.ts$/.test(file),
	);
	if (files.length === 0) return { id, label: "test diff", status: "pass", detail: "no test files changed" };
	const problems: string[] = [];

	// (a) Every commit in the range: a commit that removes more assertions than it
	// adds, or that adds a skip/xfail marker, is flagged. A base..head endpoint
	// diff would hide weakening that a later commit re-adds.
	const log = git(options.root, [
		"log",
		"-p",
		"--no-merges",
		"--format=commit %H",
		`${options.baseSha}..${options.headSha}`,
		"--",
		...files,
	]).stdout;
	let commit = "?";
	let removed = 0;
	let added = 0;
	const flush = (): void => {
		if (removed > added) {
			problems.push(`${commit.slice(0, 12)}: removed ${removed - added} more assertion(s) than it added`);
		}
		removed = 0;
		added = 0;
	};
	const assertion = /\b(assert\b|(self\.)?assert[A-Z]\w*|pytest\.raises|expect\()/;
	for (const line of log.split("\n")) {
		if (line.startsWith("commit ")) {
			flush();
			commit = line.slice("commit ".length).trim();
			continue;
		}
		if (line.startsWith("-") && !line.startsWith("---") && assertion.test(line)) removed += 1;
		if (line.startsWith("+") && !line.startsWith("+++") && assertion.test(line)) added += 1;
		if (line.startsWith("+") && !line.startsWith("+++") && /@pytest\.mark\.(skip|xfail)|test\.skip\(|it\.skip\(|@unittest\.skip/.test(line)) {
			problems.push(`${commit.slice(0, 12)}: added a skip/xfail marker (${line.trim().slice(0, 80)})`);
		}
	}
	flush();

	// (b) Net check per file: the head must not assert less than the base.
	for (const file of files) {
		const count = (ref: string): number | null => {
			const result = git(options.root, ["show", `${ref}:${file}`], { allowFailure: true });
			if (result.code !== 0) return null;
			return result.stdout.split("\n").filter((line) => assertion.test(line)).length;
		};
		const before = count(options.baseSha);
		const after = count(options.headSha);
		if (before !== null && after !== null && after < before) {
			problems.push(`${file}: assertion count dropped from ${before} to ${after}`);
		}
	}
	if (problems.length === 0) {
		return { id, label: "test diff", status: "pass", detail: `${files.length} test file(s) changed; no weakened assertions detected` };
	}
	return {
		id,
		label: "test diff",
		status: "fail",
		detail: `${problems.join("; ")} — a removal needs a waiver naming pre-merge:test-diff`,
	};
}

export function checkIntegrity(options: PreMergeOptions): GateCheck {
	const id = "integrity";
	const label = "integrity scan";
	if (configSkip(options, id)) return { id, label, status: "skip", detail: "skipped by .pi/config/gates.json" };
	const missing = headCheckoutError(options, id, label);
	if (missing) return missing;
	const tree = options.headRoot as string;
	const relativeScanner = path.join(".pi", "skills", "scientific-integrity-and-anti-gaming", "scripts", "scan_gaming.py");
	const baseScript = path.join(options.root, relativeScanner);
	// The rules that judge a PR are the ones at its head, so the findings equal
	// `scan_gaming.py --root <pr-head-tree> --diff <base>` run in that tree
	// (T-007 AC1), exactly as `tests` runs the head's suite. A scanner edit is a
	// reviewable diff and the head's own scanner tests pin the fixtures; the
	// alternative (base rules) would judge a rule change by the rules it replaces.
	const headScript = path.join(tree, relativeScanner);
	if (!fs.existsSync(headScript)) {
		if (!fs.existsSync(baseScript)) {
			return { id, label, status: "skip", detail: `scanner not installed in ${options.root} or at the PR head` };
		}
		return {
			id,
			label,
			status: "error",
			detail: `the PR head has no scanner at ${relativeScanner} although the base does (deleted or moved in this PR)`,
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	const command = ["python3", headScript, "--root", tree, "--diff", options.baseSha, "--fail-on", "none", "--json"];
	const result = runCommand(command, tree, options.config?.timeoutMs ?? DEFAULT_GATE_TIMEOUT_MS);
	const where = `at head ${options.headSha}`;
	if (result.stdout.trim() === "" && result.status !== 0) {
		return {
			id,
			label,
			status: "error",
			detail: `${result.stderr.trim() || "scanner produced no output"} (${where})`,
			command: command.join(" "),
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	let findings: Array<Record<string, unknown>> = [];
	try {
		const parsed = JSON.parse(result.stdout) as { findings?: Array<Record<string, unknown>> } | Array<Record<string, unknown>>;
		findings = Array.isArray(parsed) ? parsed : (parsed.findings ?? []);
	} catch {
		return {
			id,
			label,
			status: "error",
			detail: "scanner output was not JSON; inspect it before merging",
			command: command.join(" "),
			output_tail: tail(result.stdout),
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	const severe = findings.filter((finding) => ["S0", "S1"].includes(String(finding.severity)));
	// The head's scanner judges this PR, including changes to its own rules. When
	// the PR touches the scanner or its fixtures, run the fixture suite at head:
	// a narrowed rule that its own seeded/clean matrix contradicts is red.
	const touched = changedFiles(options.root, options.baseSha, options.headSha).map((file) => file.split(path.sep).join("/"));
	const scannerTouched = touched.some(
		(file) =>
			file.startsWith(".pi/skills/scientific-integrity-and-anti-gaming/") ||
			file.startsWith(".pi/tests/skills/test_scan_gaming.py"),
	);
	let suiteNote = "";
	if (scannerTouched) {
		const testsDir = path.join(tree, ".pi", "tests", "skills");
		const suiteFile = path.join(testsDir, "test_scan_gaming.py");
		if (!fs.existsSync(suiteFile)) {
			return {
				id,
				label,
				status: "error",
				detail: "the PR changes the scanner but its fixture suite is missing at the head",
				head_sha: options.headSha,
				head_path: tree,
			};
		}
		const suite = runCommand(["python3", suiteFile], testsDir, options.config?.timeoutMs ?? DEFAULT_GATE_TIMEOUT_MS);
		if (suite.status !== 0) {
			return {
				id,
				label,
				status: "fail",
				detail:
					`the PR changes the scanner but its fixture suite fails at head (exit ${suite.status ?? "timeout"}); ` +
					"a rule change must keep every seeded and clean fixture green",
				command: `python3 ${suiteFile}`,
				output_tail: tail(`${suite.stdout}\n${suite.stderr}`),
				head_sha: options.headSha,
				head_path: tree,
			};
		}
		suiteNote = "; scanner fixture suite green";
	}
	if (severe.length === 0) {
		return {
			id,
			label,
			status: "pass",
			detail: `${findings.length} finding(s), none S0/S1 ${where}${suiteNote}`,
			command: command.join(" "),
			head_sha: options.headSha,
			head_path: tree,
		};
	}
	return {
		id,
		label,
		status: "fail",
		detail: `${severe.length} S0/S1 integrity finding(s) ${where}: ${severe
			.map(
				(finding) =>
					`${String(finding.severity ?? "?")} ${String(finding.category ?? "?")} ${String(finding.location ?? "?")}`,
			)
			.join("; ")}${suiteNote}`,
		command: command.join(" "),
		output_tail: tail(result.stdout),
		head_sha: options.headSha,
		head_path: tree,
	};
}

/** A declared directory may carry either the tooling's lowercase name or the committed bundles' uppercase one. */
const MANIFEST_NAMES = ["manifest.json", "MANIFEST.json"] as const;

/**
 * A declared artifact must be a bare repository-relative path.
 *
 * A footer that carries prose (PR-029: ".pi/artifacts/tasks/T-016/PR.md
 * (gitignored body)") cannot be resolved, and guessing which part was the path
 * would turn evidence into string surgery. Return the reason and, when it is
 * mechanical, the bare path the actor can declare instead.
 */
function artifactStringProblem(artifact: string): { reason: string; bare?: string } | null {
	if (artifact.trim() === "") return { reason: "is empty" };
	if (artifact.trim() !== artifact) return { reason: "has leading or trailing whitespace" };
	const annotated = /^(.+?)\s+\([^()]*\)$/.exec(artifact);
	if (annotated) return { reason: "carries a trailing parenthetical annotation", bare: annotated[1].trim() };
	if (artifact.includes("\0")) return { reason: "contains a NUL byte" };
	if (path.isAbsolute(artifact) || /^[A-Za-z]:[\\/]/.test(artifact)) {
		return { reason: "is an absolute path, not a repo-relative one" };
	}
	if (artifact.includes("\\")) return { reason: "contains a backslash; use '/' separators" };
	const segments = artifact.replace(/\/+$/, "").split("/");
	if (segments.includes("..")) return { reason: "escapes the repository with '..'" };
	if (segments.includes(".")) return { reason: "contains a '.' segment" };
	if (segments.some((segment) => segment === "")) return { reason: "is not a normalised repo-relative path" };
	return null;
}

/** Path ancestry on resolved paths; a string-prefix test would make `here2/` a child of `here/`. */
function isProperAncestor(parent: string, child: string): boolean {
	const rel = path.relative(parent, child);
	return rel !== "" && rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
}

/**
 * The first symlinked component of a head-relative path, or null.
 *
 * Rejecting only the final component is not enough: git commits a symlink and a
 * later component (`link/sub`) would be resolved through it, so a manifest could
 * be read from an absolute path outside the head tree (critic R2).
 */
function symlinkComponent(headRoot: string, rel: string): string | null {
	let current = "";
	for (const segment of rel.split("/")) {
		current = current === "" ? segment : `${current}/${segment}`;
		try {
			if (fs.lstatSync(path.join(headRoot, current)).isSymbolicLink()) return current;
		} catch {
			return null;
		}
	}
	return null;
}

interface ManifestInspection {
	file: string;
	rel: string;
	problems: string[];
}

/** A manifest is valid when it names a reachable commit and records seeds. */
function inspectManifest(headRoot: string, file: string): ManifestInspection {
	const rel = path.relative(headRoot, file).split(path.sep).join("/");
	let lstat: fs.Stats;
	try {
		lstat = fs.lstatSync(file);
	} catch (error) {
		return { file, rel, problems: [`manifest ${rel} cannot be read (${(error as Error).message}); commit the manifest file`] };
	}
	if (lstat.isSymbolicLink()) {
		return { file, rel, problems: [`manifest ${rel} is a symbolic link; commit the manifest file itself (a symlink does not land the evidence)`] };
	}
	if (!lstat.isFile()) {
		return { file, rel, problems: [`manifest ${rel} is not a regular file; commit a JSON file with code_head_sha|commit_sha and seeds`] };
	}
	let manifest: Record<string, unknown> | undefined;
	try {
		manifest = readJsonFile<Record<string, unknown>>(file);
	} catch (error) {
		return {
			file,
			rel,
			problems: [
				`manifest ${rel} is not valid JSON (${(error as Error).message}); rewrite it with code_head_sha|commit_sha and seeds`,
			],
		};
	}
	if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
		return { file, rel, problems: [`manifest ${rel} is not a JSON object; write code_head_sha|commit_sha and seeds into it`] };
	}
	const problems: string[] = [];
	const named = (["commit_sha", "code_head_sha"] as const)
		.map((key) => ({ key, value: manifest[key] }))
		.filter((entry): entry is { key: "commit_sha" | "code_head_sha"; value: string } => typeof entry.value === "string" && entry.value.trim() !== "");
	if (named.length === 0) {
		problems.push(`manifest ${rel} has no commit_sha or code_head_sha; add code_head_sha (the 40-hex commit that produced the bundle) to ${rel}`);
	} else {
		const full = named.find((entry) => /^[0-9a-f]{40}$/i.test(entry.value.trim()));
		if (!full) {
			problems.push(
				`manifest ${rel} has no 40-hex commit id (${named.map((entry) => `${entry.key}=${entry.value}`).join(", ")}); replace it with the full 40-hex commit id`,
			);
		} else if (git(headRoot, ["cat-file", "-e", `${full.value.trim()}^{commit}`], { allowFailure: true }).code !== 0) {
			problems.push(`manifest ${rel} names commit ${full.value.trim()}, which this repository does not contain; add the bundle's producing commit id`);
		}
	}
	if (manifest.seeds === undefined) problems.push(`manifest ${rel} has no seeds; add a seeds key to ${rel}`);
	return { file, rel, problems };
}

interface ResolvedArtifact {
	artifact: string;
	rel: string;
	abs: string;
	kind: "directory" | "file" | "local-only";
	/** A declared directory's own valid manifest, relative to the head tree. */
	manifestRel?: string;
	/** The declared directory that covers a declared file. */
	coveredBy?: string;
}

/**
 * Local-only evidence cannot carry merge provenance, so it is exempt only when
 * it is provably absent from the head tree AND a .gitignore rule covers it. A
 * force-added file is present in the merge and is checked by the normal rules.
 */
function localOnlyEvidence(headRoot: string, headSha: string, rel: string): boolean {
	if (!/^[0-9a-f]{7,40}$/i.test(headSha)) return false;
	const tracked = git(headRoot, ["ls-tree", "-r", headSha, "--", rel], { allowFailure: true });
	if (tracked.code !== 0 || tracked.stdout.trim() !== "") return false;
	return git(headRoot, ["check-ignore", "-q", "--", rel], { allowFailure: true }).code === 0;
}

/**
 * Provenance is judged on the tree the merge would land (the PR head), never
 * on the conductor's base checkout: a bundle first added by the PR cannot exist
 * in the base (W-018/W-022/W-030/W-033), and a bundle deleted at the head must
 * not pass by reading the stale base tree.
 *
 * A declared directory passes with one committed manifest (either name); a
 * declared file is covered by a declared ancestor directory whose manifest is
 * valid. Every failure names the artifact, the reason and the fix.
 */
export function checkProvenance(options: PreMergeOptions): GateCheck {
	const id = "provenance";
	const label = "provenance";
	if (configSkip(options, id)) return { id, label, status: "skip", detail: "skipped by .pi/config/gates.json" };
	if (options.artifacts.length === 0) {
		return { id, label, status: "pass", detail: "the PR declares no new artifacts" };
	}
	const missing = headCheckoutError(options, id, label);
	if (missing) return missing;
	const headRoot = options.headRoot as string;
	const problems: string[] = [];
	const resolved: ResolvedArtifact[] = [];
	// A footer may repeat a path (with or without a trailing slash); checking it
	// twice would only duplicate detail.
	const declaredArtifacts: string[] = [];
	const seenArtifacts = new Set<string>();
	for (const artifact of options.artifacts) {
		const key = artifact.replace(/\/+$/, "");
		if (seenArtifacts.has(key)) continue;
		seenArtifacts.add(key);
		declaredArtifacts.push(artifact);
	}
	// Declared directories that exist at the head, including ones whose manifest
	// is invalid: a declared child names its parent in the failure.
	const declaredDirectories: Array<{ artifact: string; abs: string }> = [];

	for (const artifact of declaredArtifacts) {
		const malformed = artifactStringProblem(artifact);
		if (malformed) {
			const hint = malformed.bare ? ` (declare the bare path ${JSON.stringify(malformed.bare)})` : "";
			problems.push(`${JSON.stringify(artifact)}: ${malformed.reason}; declare the bare path exactly as committed${hint}`);
			continue;
		}
		const rel = artifact.replace(/\/+$/, "");
		const abs = path.resolve(headRoot, rel);
		const inside = path.relative(headRoot, abs);
		if (inside === "" || inside === ".." || inside.startsWith(`..${path.sep}`) || path.isAbsolute(inside)) {
			problems.push(`${JSON.stringify(artifact)}: escapes the repository root; declare the bare path relative to the repository root`);
			continue;
		}
		// The results/data predicate is unchanged and is evaluated first: a declared
		// data file must fail even when it is absent and gitignored, never slide
		// into the local-only exemption. It is applied to the declared string and
		// to the normalised path so a trailing slash cannot slip past it.
		if (
			/^data\/|^results\/|\.(csv|h5|nc|parquet)$/.test(artifact) ||
			/^data\/|^results\/|\.(csv|h5|nc|parquet)$/.test(rel)
		) {
			problems.push(
				`${artifact}: results/data file (data/, results/, .csv, .h5, .nc or .parquet); omit the data file from the footer and declare the committed bundle directory holding its manifest instead`,
			);
			continue;
		}
		// lstat first: a dangling symlink fails existsSync, but it is still a
		// committed link and must not be reported as merely absent.
		let leaf: fs.Stats | null = null;
		try {
			leaf = fs.lstatSync(abs);
		} catch {
			leaf = null;
		}
		if (leaf?.isSymbolicLink()) {
			problems.push(
				`${artifact}: is a symbolic link at the head; commit the bundle directory and its files (a symlink lands only the link, not the evidence)`,
			);
			continue;
		}
		if (!leaf) {
			if (localOnlyEvidence(headRoot, options.headSha, rel)) {
				resolved.push({ artifact, rel, abs, kind: "local-only" });
			} else {
				problems.push(
					`${artifact}: not present at head ${options.headSha}; declare the committed bundle directory or omit local-only evidence from the footer`,
				);
			}
			continue;
		}
		const linked = symlinkComponent(headRoot, rel);
		if (linked) {
			problems.push(
				`${artifact}: passes through the symlinked path ${linked} at the head; commit the real directory and its files (a symlink lands only the link, not the evidence)`,
			);
			continue;
		}
		if (!leaf.isDirectory()) {
			// Coverage is decided after every declaration is resolved: a declared
			// directory later in the list must be able to cover this file.
			resolved.push({ artifact, rel, abs, kind: "file" });
			continue;
		}
		declaredDirectories.push({ artifact, abs });
		const candidates = MANIFEST_NAMES.map((name) => path.join(abs, name)).filter((file) => {
			try {
				fs.lstatSync(file);
				return true;
			} catch {
				return false;
			}
		});
		if (candidates.length === 0) {
			problems.push(
				`${artifact}: no manifest; add ${rel}/MANIFEST.json (or manifest.json) holding a 40-hex code_head_sha or commit_sha and a seeds key`,
			);
			continue;
		}
		const inspections = candidates.map((file) => inspectManifest(headRoot, file));
		const valid = inspections.find((inspection) => inspection.problems.length === 0);
		if (valid) {
			resolved.push({ artifact, rel, abs, kind: "directory", manifestRel: valid.rel });
		} else {
			problems.push(`${artifact}: ${inspections.map((inspection) => inspection.problems.join("; ")).join(" | ")}`);
		}
	}

	const validDirectories = resolved.filter(
		(item): item is ResolvedArtifact & { manifestRel: string } => item.kind === "directory" && typeof item.manifestRel === "string",
	);
	for (const item of resolved) {
		if (item.kind !== "file") continue;
		const cover = validDirectories.find((candidate) => isProperAncestor(candidate.abs, item.abs));
		if (cover) {
			item.coveredBy = cover.artifact;
			continue;
		}
		const failedAncestor = declaredDirectories.find((candidate) => isProperAncestor(candidate.abs, item.abs));
		const where = failedAncestor
			? `the declared parent ${failedAncestor.artifact} has no valid manifest`
			: "no declared parent directory with a valid manifest";
		problems.push(
			`${item.artifact}: no manifest next to the artifact and ${where}; declare the committed bundle directory that contains it (or move the file into that bundle and omit it from the footer)`,
		);
	}

	if (problems.length === 0) {
		const parts = resolved.map((item) => {
			if (item.kind === "local-only") return `${item.artifact} (local-only, not merged)`;
			if (item.kind === "directory") return `${item.artifact} (manifest ${item.manifestRel})`;
			return `${item.artifact} (covered by ${item.coveredBy})`;
		});
		return {
			id,
			label,
			status: "pass",
			detail: `${declaredArtifacts.length} artifact(s) checked at head ${options.headSha}: ${parts.join("; ")}`,
			head_sha: options.headSha,
			head_path: headRoot,
		};
	}
	return {
		id,
		label,
		status: "fail",
		detail: problems.join("; "),
		head_sha: options.headSha,
		head_path: headRoot,
	};
}

export function checkHygiene(options: PreMergeOptions): GateCheck {
	const id = "hygiene";
	const problems: string[] = [];
	if (!isAncestor(options.root, options.baseSha, options.headSha)) {
		problems.push(`${options.headSha.slice(0, 12)} is not a descendant of ${options.baseSha.slice(0, 12)} (history was rewritten)`);
	}
	const files = changedFiles(options.root, options.baseSha, options.headSha);
	for (const file of files) {
		const rel = file.split(path.sep).join("/");
		const decision = secretPathDecision(rel);
		if (decision.blocked) problems.push(`${rel}: ${decision.reason ?? "secret-bearing path"}`);
	}
	// The merge lands the branch tip, so the gate must have tested exactly that
	// commit. A commit pushed after the PR opened would otherwise merge untested.
	if (options.branch) {
		const tip = git(options.root, ["rev-parse", "--verify", `refs/heads/${options.branch}`], { allowFailure: true });
		const tipSha = tip.code === 0 ? tip.stdout.trim() : "";
		if (tipSha === "") {
			problems.push(`branch ${options.branch} does not exist; there is no tip to prove`);
		} else if (tipSha !== options.headSha) {
			problems.push(
				`branch ${options.branch} is at ${tipSha.slice(0, 12)}, not the recorded head ${options.headSha.slice(0, 12)} ` +
					`(the PR moved after it was opened; re-record the PR at the new head)`,
			);
		}
	}
	const diff = diffText(options.root, options.baseSha, options.headSha);
	const added = diff
		.split("\n")
		.filter((line) => line.startsWith("+") && !line.startsWith("+++"))
		.map((line) => line.slice(1))
		.join("\n");
	const secrets = scanForSecrets(added);
	if (secrets.findings.length > 0) {
		problems.push(`added lines contain secret-like material (${secrets.findings.map((finding) => finding.kind).join(", ")})`);
	}
	for (const file of files) {
		const abs = path.join(options.root, file);
		try {
			const stat = fs.statSync(abs);
			if (stat.isFile() && stat.size > 5 * 1024 * 1024) problems.push(`${file}: ${(stat.size / 1e6).toFixed(1)} MB data dump`);
		} catch {
			// Deleted file: nothing to size.
		}
	}
	if (problems.length === 0) {
		return { id, label: "hygiene", status: "pass", detail: `${files.length} changed files; no secrets, dumps, or rewritten history` };
	}
	return { id, label: "hygiene", status: "fail", detail: problems.join("; ") };
}

export function checkClaims(options: PreMergeOptions): GateCheck {
	const id = "claims";
	const files = changedFiles(options.root, options.baseSha, options.headSha).map((file) => file.split(path.sep).join("/"));
	const touchesPaper = files.some((file) => file.startsWith("paper/"));
	const script = path.join(options.root, ".pi", "skills", "scientific-writing-latex", "scripts", "check_claims.py");
	if (!touchesPaper) {
		return { id, label: "claims registry", status: "pass", detail: "no paper/** changes" };
	}
	if (!fs.existsSync(script)) {
		return { id, label: "claims registry", status: "skip", detail: `checker not found at ${script}` };
	}
	const command = [
		"python3",
		script,
		"--repo",
		options.root,
		"--paper",
		path.join(options.root, "paper", "paper.tex"),
		"--claims",
		path.join(options.root, "paper", "CLAIMS.json"),
		"--gate",
	];
	const result = runCommand(command, options.root, options.config?.timeoutMs ?? DEFAULT_GATE_TIMEOUT_MS);
	if (result.status === 0) {
		return { id, label: "claims registry", status: "pass", detail: "paper numbers are backed by claims entries", command: command.join(" ") };
	}
	return {
		id,
		label: "claims registry",
		status: "fail",
		detail: "check_claims.py --gate failed; every number in the paper needs a CLAIMS.json entry pointing at an artifact",
		command: command.join(" "),
		output_tail: tail(`${result.stdout}\n${result.stderr}`),
	};
}

export const PRE_MERGE_CHECKS: Array<{ id: string; run: (options: PreMergeOptions) => GateCheck }> = [
	{ id: "tests", run: checkTests },
	{ id: "protected-paths", run: checkProtectedPaths },
	{ id: "test-diff", run: checkTestDiff },
	{ id: "integrity", run: checkIntegrity },
	{ id: "provenance", run: checkProvenance },
	{ id: "hygiene", run: checkHygiene },
	{ id: "claims", run: checkClaims },
];

export interface WaiverLookup {
	gate: string;
	reason: string;
	pr_id?: string;
	task_id?: string;
}

export function loadWaivers(root: string): WaiverLookup[] {
	return readLedger(root, "waiver").map((waiver) => ({
		gate: String(waiver.gate ?? ""),
		reason: String(waiver.reason ?? ""),
		pr_id: typeof waiver.pr_id === "string" ? waiver.pr_id : undefined,
		task_id: typeof waiver.task_id === "string" ? waiver.task_id : undefined,
	}));
}

export function waiverFor(root: string, checkId: string, options: PreMergeOptions): WaiverLookup | null {
	const waivers = loadWaivers(root);
	return (
		waivers.find(
			(waiver) =>
				(waiver.gate === `pre-merge:${checkId}` || waiver.gate === "pre-merge") &&
				(waiver.pr_id === undefined || waiver.pr_id === options.prId),
		) ?? null
	);
}

/** Run every pre-merge check, apply waivers, and persist the run as evidence. */
export function runPreMergeGates(options: PreMergeOptions): GateRun {
	assertCleanCheckout(options.root, `run the pre-merge gate for ${options.prId}`);
	const started = new Date().toISOString();
	// `tests` and `integrity` inspect the tree the merge would land: the PR head,
	// not the conductor's base checkout (RV-002 F3/F4). Materialize it once; when
	// that fails the two checks record `error` and the gate stays red.
	let head: HeadCheckout | null = null;
	let headError: string | undefined;
	try {
		head = resolveHeadCheckout(options);
		if (!head) headError = `the PR head "${options.headSha}" is not a commit git can check out`;
	} catch (error) {
		headError = (error as Error).message;
	}
	const scoped: PreMergeOptions = head ? { ...options, headRoot: head.path } : { ...options, headError };
	const checks: GateCheck[] = [];
	const waived: string[] = [];
	try {
		for (const check of PRE_MERGE_CHECKS) {
			let result: GateCheck;
			try {
				result = check.run(scoped);
			} catch (error) {
				result = { id: check.id, label: check.id, status: "error", detail: (error as Error).message };
			}
			if (result.status === "fail" || result.status === "error") {
				const waiver = waiverFor(options.root, check.id, options);
				if (waiver) {
					waived.push(check.id);
					result = {
						...result,
						status: "waived",
						detail: `${result.detail} — WAIVED (${waiver.reason})`,
					};
				}
			}
			checks.push(result);
		}
	} finally {
		if (head?.ephemeral) {
			git(options.root, ["worktree", "remove", "--force", head.path], { allowFailure: true });
			git(options.root, ["worktree", "prune"], { allowFailure: true });
		}
	}
	const ok = checks.every((check) => check.status !== "fail" && check.status !== "error");
	const ended = new Date().toISOString();
	const dir = statePath(options.root, "gate-runs");
	fs.mkdirSync(dir, { recursive: true });
	const file = path.join(dir, `${options.prId}-${started.replace(/[:.]/g, "-")}.json`);
	const run: GateRun = {
		schema: "pi-gate-run/1",
		pr_id: options.prId,
		task_id: options.taskId,
		base_sha: options.baseSha,
		head_sha: options.headSha,
		state: options.state,
		run_id: options.runId,
		ok,
		checks,
		waived,
		started_at: started,
		ended_at: ended,
		path: file,
	};
	writeFileAtomic(file, `${JSON.stringify(run, null, 2)}\n`);
	appendRecord(
		options.root,
		"event",
		{
			summary: `pre-merge gate for ${options.prId}: ${ok ? "green" : "RED"} (${checks.filter((check) => check.status === "fail" || check.status === "error").map((check) => check.id).join(", ") || "no failures"}${waived.length > 0 ? `; waivers: ${waived.join(", ")}` : ""})`,
			pr_id: options.prId,
			task_id: options.taskId,
			gate_run: path.relative(options.root, file),
			gate_ok: ok,
			checks: checks.map((check) => ({ id: check.id, status: check.status })),
		},
		{ root: options.root, role: "conductor", actor: options.actor ?? "conductor" },
	);
	return run;
}

// ---------------------------------------------------------------------------
// HPC gate hook (S5: real checks; submission itself lives in .pi/extensions/hpc)
// ---------------------------------------------------------------------------

export interface HpcGateResult {
	status: "not-configured" | "ok" | "blocked";
	reason: string;
}

/**
 * Reports whether the HPC path is usable. `not-configured` (empty host) is a
 * valid state: `hpc_*` tools return `{enabled:false}`, the collector writes one
 * `hpc-disabled` event, and the loop skips `WAITING_HPC`. An invalid config is
 * `blocked` — never silently treated as disabled.
 */
export function hpcGate(root: string): HpcGateResult {
	try {
		const loaded = loadHpcConfig(root);
		if (!loaded.enabled) {
			return {
				status: "not-configured",
				reason: `${loaded.reason}; hpc_* tools return {enabled:false} and the experiment runs locally under the watchdog (plan/06 §7)`,
			};
		}
		// Full validation: required fields, readable keys, single-slot amendment.
		const runtime = resolveHpc(root);
		if (!runtime.enabled) {
			return { status: "not-configured", reason: `${runtime.reason}; hpc_* tools return {enabled:false}` };
		}
		return { status: "ok", reason: runtime.runtime.reason };
	} catch (error) {
		return { status: "blocked", reason: (error as Error).message };
	}
}

// ---------------------------------------------------------------------------
// Human gates
// ---------------------------------------------------------------------------

export interface OpenGateOptions {
	gate: HumanGateKind;
	note: string;
	pr_id?: string;
	task_id?: string;
	run_id?: string | null;
}

export function openGate(root: string, options: OpenGateOptions, actor = "conductor"): Record<string, unknown> {
	return appendRecord(
		root,
		"gate",
		{
			gate: options.gate,
			status: "pending",
			note: options.note,
			pr_id: options.pr_id,
			task_id: options.task_id,
			run_id: options.run_id ?? undefined,
		},
		{ root, role: "conductor", actor },
	);
}

export function findGate(root: string, gateId: string): GateView | null {
	const gate = latestGates(readLedger(root, "gate")).find((record) => record.id === gateId);
	return gate ?? null;
}

export function listGates(root: string): GateView[] {
	return latestGates(readLedger(root, "gate"));
}

function decidableGate(root: string, gateId: string): GateView {
	const gate = findGate(root, gateId);
	if (!gate) throw new Error(`unknown gate ${gateId}; list them with \`loop gate list\``);
	if (gate.status !== "pending") throw new Error(`gate ${gateId} is already ${gate.status}; it cannot be decided twice`);
	return gate;
}

export function approveGate(root: string, gateId: string, note: string, actor = "human"): Record<string, unknown> {
	const gate = decidableGate(root, gateId);
	return appendRecord(
		root,
		"gate",
		{ id: gate.id, gate: gate.gate, status: "approved", note, pr_id: gate.pr_id, task_id: gate.task_id },
		{ root, role: "conductor", actor },
	);
}

export function rejectGate(root: string, gateId: string, note: string, actor = "human"): Record<string, unknown> {
	const gate = decidableGate(root, gateId);
	return appendRecord(
		root,
		"gate",
		{ id: gate.id, gate: gate.gate, status: "rejected", note, pr_id: gate.pr_id, task_id: gate.task_id },
		{ root, role: "conductor", actor },
	);
}

export function gateSummary(gate: GateView): string {
	return `${gate.id} ${gate.gate} ${gate.status}: ${gate.note}`;
}
