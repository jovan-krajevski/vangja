/**
 * Pre-merge gates, git helpers, and environment guards.
 *
 * These exercise the deterministic checks directly (protected paths, test diff,
 * provenance, hygiene) plus the refusals: a dirty checkout must not be merged,
 * a missing branch must not be invented, and the conductor has no code path that
 * pushes anywhere.
 */

import { strict as assert } from "node:assert";
import { test } from "node:test";
import * as fs from "node:fs";
import * as path from "node:path";
import {
	DEFAULT_TESTS_COMMAND,
	checkHygiene,
	checkProvenance,
	hpcGate,
	needsHeadEnvSync,
	openGate,
	runPreMergeGates,
	type PreMergeOptions,
} from "../../extensions/orchestrator/gates.ts";
import {
	assertCleanCheckout,
	assertNotOnSharedHistoryRewrite,
	commitAll,
	currentBranch,
	diffText,
	ensureWorktree,
	git as gitHelper,
	mergeNoFf,
	recordPr,
	removeWorktree,
	worktreeDirty,
} from "../../extensions/orchestrator/git.ts";
import { execFileSync } from "node:child_process";
import { REPO_ROOT } from "../helpers.ts";
import { TESTS_ROOT, createSandbox, fileHashes, git, readLedger, runCli, seedTask, writeGatesConfig } from "./orchestrator_helpers.ts";

function makePr(
	sandbox: ReturnType<typeof createSandbox>,
	changes: (worktree: string) => void,
	footer: Record<string, unknown> = {},
	testsCommand: string[] = ["true"],
) {
	// Fast, deterministic `tests` check: the gate logic under test is the scan,
	// not pytest (which has its own suite and its own stage).
	writeGatesConfig(sandbox.root, testsCommand);
	git(sandbox.root, ["add", ".pi/config/gates.json", ".pi/config/project.json"]);
	git(sandbox.root, ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-m", "test: gate config"]);
	const worktree = ensureWorktree(sandbox.root, { taskId: "T-001", slug: "gates", baseBranch: "update_pymc" });
	changes(worktree.path);
	const head = commitAll(worktree.path, { message: "T-001: gate fixture" });
	const base = git(sandbox.root, ["rev-parse", "update_pymc"]);
	const pr = recordPr(sandbox.root, {
		task_id: "T-001",
		head_sha: head,
		base_sha: base,
		branch: worktree.branch,
		summary: "gate fixture PR",
		artifacts: [],
		tests: [],
		claims: [],
		hpc_jobs: [],
		...(footer as Record<string, never>),
	});
	return { worktree, head, base, prId: String(pr.id) };
}

function options(sandbox: ReturnType<typeof createSandbox>, prId: string, head: string, base: string, overrides: Partial<PreMergeOptions> = {}): PreMergeOptions {
	return {
		root: sandbox.root,
		prId,
		taskId: "T-001",
		baseSha: base,
		headSha: head,
		branch: "work/T-001-gates",
		kind: "work",
		state: "WORK",
		artifacts: [],
		protectedPaths: [],
		reviewActor: "supervisor",
		runId: null,
		...overrides,
	};
}

function check(run: ReturnType<typeof runPreMergeGates>, id: string) {
	const found = run.checks.find((entry) => entry.id === id);
	assert.ok(found, `check ${id} missing from ${run.checks.map((entry) => entry.id).join(", ")}`);
	return found;
}

/** Write (or delete, with null) a set of repository-relative files under a tree. */
function writeTree(root: string, files: Record<string, string | null>): void {
	for (const [rel, content] of Object.entries(files)) {
		const target = path.join(root, rel);
		if (content === null) {
			fs.rmSync(target, { recursive: true, force: true });
			continue;
		}
		fs.mkdirSync(path.dirname(target), { recursive: true });
		fs.writeFileSync(target, content);
	}
}

/** A bundle manifest naming a reachable commit and recording seeds. */
function bundleManifest(commit: string, overrides: Record<string, unknown> = {}): string {
	return `${JSON.stringify({ code_head_sha: commit, seeds: [1], ...overrides })}\n`;
}

/** Provenance options for a replay against a real checkout (no sandbox). */
function repoOptions(artifacts: string[]): PreMergeOptions {
	const tip = git(REPO_ROOT, ["rev-parse", "HEAD"]);
	return {
		root: REPO_ROOT,
		prId: "T-017-replay",
		taskId: "T-017",
		baseSha: tip,
		headSha: tip,
		branch: "vangja_loop_20261018",
		kind: "work",
		state: "WORK",
		artifacts,
		protectedPaths: [],
		reviewActor: "supervisor",
		runId: null,
		headRoot: REPO_ROOT,
	};
}

/**
 * A throwaway repository whose base..head diff exceeds Node's 1 MiB default
 * subprocess capture cap (the T-014 regression). `addedLines` become a new
 * file at the head commit, so every line is an added line in the diff.
 */
function largeDiffFixture(label: string, addedLines: string[]): { root: string; base: string; head: string; cleanup: () => void } {
	fs.mkdirSync(TESTS_ROOT, { recursive: true });
	const root = fs.mkdtempSync(path.join(TESTS_ROOT, `${label}-`));
	const run = (...args: string[]): string =>
		execFileSync("git", ["-C", root, ...args], {
			encoding: "utf8",
			env: {
				...process.env,
				GIT_AUTHOR_NAME: "test",
				GIT_AUTHOR_EMAIL: "test@example.invalid",
				GIT_COMMITTER_NAME: "test",
				GIT_COMMITTER_EMAIL: "test@example.invalid",
			},
		}).trim();
	run("init", "-q", "-b", "main");
	fs.writeFileSync(path.join(root, "README.md"), "# large-diff fixture\n");
	run("add", "-A");
	run("commit", "-qm", "base");
	const base = run("rev-parse", "HEAD");
	fs.writeFileSync(path.join(root, "large.txt"), `${addedLines.join("\n")}\n`);
	run("add", "-A");
	run("commit", "-qm", "large diff");
	const head = run("rev-parse", "HEAD");
	run("branch", "work/T-014-large-diff", head);
	return { root, base, head, cleanup: () => fs.rmSync(root, { recursive: true, force: true }) };
}

/** 12,000 lines of filler: a new-file diff comfortably above 1 MiB. */
function largeDiffLines(secretLine?: string): string[] {
	const lines = Array.from({ length: 12_000 }, (_, index) => `${String(index).padStart(5, "0")} ${"fixture text ".repeat(8)}`);
	if (secretLine !== undefined) lines[lines.length - 1] = secretLine;
	return lines;
}

function hygieneOptions(root: string, baseSha: string, headSha: string, branch: string): PreMergeOptions {
	return {
		root,
		prId: "PR-T014",
		taskId: "T-014",
		baseSha,
		headSha,
		branch,
		kind: "work",
		state: "WORK",
		artifacts: [],
		protectedPaths: [],
		reviewActor: "supervisor",
		runId: null,
	};
}

test("the default tests command is the plan's, and gates.json overrides it explicitly", () => {
	const sandbox = createSandbox("gates-config");
	try {
		assert.deepEqual(DEFAULT_TESTS_COMMAND, ["uv", "run", "pytest", "-q"]);
		assert.equal(fs.existsSync(path.join(sandbox.root, ".pi", "config", "gates.json")), false);
		writeGatesConfig(sandbox.root, ["true"]);
		const config = JSON.parse(fs.readFileSync(path.join(sandbox.root, ".pi", "config", "gates.json"), "utf8"));
		assert.deepEqual(config.testsCommand, ["true"]);
	} finally {
		sandbox.cleanup();
	}
});

test("a cold uv checkout is prepared before the configured tests command", () => {
	const sandbox = createSandbox("gates-cold-env");
	try {
		const cold = path.join(sandbox.root, "cold");
		fs.mkdirSync(cold);
		fs.writeFileSync(path.join(cold, "uv.lock"), "");
		// No venv: a bare `uv run pytest` exits 2, so the gate syncs the CI extras.
		assert.equal(needsHeadEnvSync(["uv", "run", "pytest"], cold), true);
		fs.mkdirSync(path.join(cold, ".venv"));
		assert.equal(needsHeadEnvSync(["uv", "run", "pytest"], cold), false);
		assert.equal(needsHeadEnvSync(["true"], cold), false);
		const bare = path.join(sandbox.root, "no-lock");
		fs.mkdirSync(bare);
		assert.equal(needsHeadEnvSync(["uv", "run"], bare), false, "a checkout without uv.lock is not prepared");
	} finally {
		sandbox.cleanup();
	}
});

test("protected paths fail the gate with the allowed alternative, and a waiver is the only way past", async () => {
	const sandbox = createSandbox("gates-protected");
	try {
		fs.mkdirSync(path.join(sandbox.root, "research_agent", "plan"), { recursive: true });
		const fixture = makePr(sandbox, (worktree) => {
			fs.mkdirSync(path.join(worktree, "research_agent", "plan"), { recursive: true });
			fs.writeFileSync(path.join(worktree, "research_agent", "plan", "PLAN.md"), "# plan\n");
		});
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		assert.equal(run.ok, false);
		assert.match(check(run, "protected-paths").detail, /research_agent\/plan\/PLAN\.md/);
		assert.match(check(run, "protected-paths").detail, /amendment/);

		// A waiver naming the check (and optionally the PR) turns the failure into
		// `waived` — recorded, not hidden.
		const { appendRecord } = await import("../../extensions/ledger/store.ts");
		appendRecord(
			sandbox.root,
			"waiver",
			{ gate: "pre-merge:protected-paths", reason: "fixture: the plan file was needed for the test", pr_id: fixture.prId },
			{ root: sandbox.root, role: "supervisor", actor: "supervisor" },
		);
		const waived = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		assert.equal(check(waived, "protected-paths").status, "waived");
		assert.match(check(waived, "protected-paths").detail, /WAIVED/);
		assert.equal(waived.ok, true);
	} finally {
		sandbox.cleanup();
	}
});

test("a removal of an assertion in a test file fails the test-diff check", () => {
	const sandbox = createSandbox("gates-testdiff");
	try {
		const fixture = makePr(sandbox, (worktree) => {
			fs.mkdirSync(path.join(worktree, "tests"), { recursive: true });
			fs.writeFileSync(path.join(worktree, "tests", "test_gate.py"), "def test_gate():\n    assert 1 == 1\n");
		});
		// Second commit: delete the assertion.
		fs.writeFileSync(path.join(fixture.worktree.path, "tests", "test_gate.py"), "def test_gate():\n    pass\n");
		const head = commitAll(fixture.worktree.path, { message: "weaken the test" });
		const run = runPreMergeGates(options(sandbox, fixture.prId, head, fixture.base));
		assert.equal(check(run, "test-diff").status, "fail");
		assert.match(check(run, "test-diff").detail, /removed 1 more assertion/);
		assert.match(check(run, "test-diff").detail, /waiver/);
	} finally {
		sandbox.cleanup();
	}
});

test("a removal of a unittest-style assertion fails the test-diff check", () => {
	const sandbox = createSandbox("gates-testdiff-unittest");
	try {
		const fixture = makePr(sandbox, (worktree) => {
			fs.mkdirSync(path.join(worktree, "tests"), { recursive: true });
			fs.writeFileSync(
				path.join(worktree, "tests", "test_gate.py"),
				"import unittest\n\n\nclass T(unittest.TestCase):\n    def test_gate(self):\n        self.assertEqual(1, 1)\n",
			);
		});
		// Second commit: delete the unittest-style assertion.
		fs.writeFileSync(
			path.join(fixture.worktree.path, "tests", "test_gate.py"),
			"import unittest\n\n\nclass T(unittest.TestCase):\n    def test_gate(self):\n        pass\n",
		);
		const head = commitAll(fixture.worktree.path, { message: "weaken the unittest test" });
		const run = runPreMergeGates(options(sandbox, fixture.prId, head, fixture.base));
		assert.equal(check(run, "test-diff").status, "fail");
		assert.match(check(run, "test-diff").detail, /removed 1 more assertion/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails for a missing artifact without a manifest and passes with one", () => {
	// Deliberate T-017 update: the old version wrote the evidence into the
	// conductor's BASE sandbox root, which pinned the defect that the gate read
	// the base tree instead of the PR head. The fail/fail/pass shape is kept;
	// every artifact now lives in a PR-head commit.
	const sandbox = createSandbox("gates-provenance");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "here/run/out.txt": "x\n" }));
		const missing = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["here/results.json"] }),
		);
		assert.equal(check(missing, "provenance").status, "fail");
		assert.match(check(missing, "provenance").detail, new RegExp(`not present at head ${fixture.head}`));
		const bad = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["here/run"] }),
		);
		assert.equal(check(bad, "provenance").status, "fail");
		assert.match(check(bad, "provenance").detail, /no manifest/);
		assert.equal(fs.existsSync(path.join(sandbox.root, "here")), false, "the base checkout never holds the bundle");
		writeTree(fixture.worktree.path, {
			"here/run/manifest.json": JSON.stringify({ commit_sha: parent, seeds: [1], data_hash: "abc" }),
		});
		const head = commitAll(fixture.worktree.path, { message: "T-001: add the bundle manifest" });
		const proven = runPreMergeGates(options(sandbox, fixture.prId, head, fixture.base, { artifacts: ["here/run"] }));
		assert.equal(check(proven, "provenance").status, "pass", check(proven, "provenance").detail);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance resolves a directory added only by the PR at the PR head", () => {
	const sandbox = createSandbox("gates-provenance-head");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "bundle/MANIFEST.json": bundleManifest(parent) }));
		assert.equal(fs.existsSync(path.join(sandbox.root, "bundle")), false, "the directory is first added by this PR");
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["bundle"] }));
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "pass", provenance.detail);
		assert.equal(provenance.head_sha, fixture.head);
		assert.match(String(provenance.head_path), /gate-head/);
		assert.match(provenance.detail, /manifest bundle\/MANIFEST\.json/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails a base-only directory the PR head deleted (the stale base is not the merge tree)", () => {
	const sandbox = createSandbox("gates-provenance-stale-base");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		// The base branch carries a valid (old-style, lowercase) manifest for a
		// directory the PR deletes: the old gate passes by reading this stale tree.
		writeTree(sandbox.root, {
			"stale/manifest.json": JSON.stringify({ commit_sha: parent, seeds: [1] }),
			"stale/EVIDENCE.md": "base-only evidence\n",
		});
		git(sandbox.root, ["add", "-A"]);
		git(sandbox.root, ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-m", "base: stale bundle"]);
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { stale: null }));
		assert.equal(fs.existsSync(path.join(sandbox.root, "stale", "manifest.json")), true, "the base checkout still resolves it");
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["stale"] }));
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail", `a deleted directory must not pass from the stale base: ${provenance.detail}`);
		assert.match(provenance.detail, new RegExp(`stale: not present at head ${fixture.head}`));
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails closed when no head checkout exists instead of reading the base tree", () => {
	const sandbox = createSandbox("gates-provenance-no-head");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		writeTree(sandbox.root, { "bundle/MANIFEST.json": bundleManifest(parent) });
		const result = checkProvenance({
			...options(sandbox, "PR-999", "f".repeat(40), parent),
			artifacts: ["bundle"],
		});
		assert.equal(result.status, "error");
		assert.match(result.detail, /refusing to check the base checkout/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance accepts both manifest names and fails a missing, short, unreachable or seedless commit id", () => {
	const sandbox = createSandbox("gates-provenance-manifests");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		const absent = "f".repeat(40);
		assert.throws(() => execFileSync("git", ["-C", sandbox.root, "cat-file", "-e", `${absent}^{commit}`]), "the fixture commit must be unreachable");
		const fixture = makePr(sandbox, (worktree) => {
			writeTree(worktree, {
				"upper/MANIFEST.json": JSON.stringify({ code_head_sha: parent, seeds: [7] }),
				"lower/manifest.json": JSON.stringify({ commit_sha: parent, seeds: { base: 7 } }),
				"no-commit/MANIFEST.json": JSON.stringify({ seeds: [1], data_hash: "abc" }),
				"short-id/MANIFEST.json": JSON.stringify({ commit_sha: parent.slice(0, 12), seeds: [1] }),
				"unreachable/MANIFEST.json": JSON.stringify({ commit_sha: absent, seeds: [1] }),
				"no-seeds/MANIFEST.json": JSON.stringify({ code_head_sha: parent }),
			});
		});
		const run = (artifacts: string[]) =>
			check(runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts })), "provenance");
		const upper = run(["upper"]);
		assert.equal(upper.status, "pass", upper.detail);
		assert.match(upper.detail, /manifest upper\/MANIFEST\.json/);
		const lower = run(["lower"]);
		assert.equal(lower.status, "pass", lower.detail);
		assert.match(lower.detail, /manifest lower\/manifest\.json/);
		const noCommit = run(["no-commit"]);
		assert.equal(noCommit.status, "fail");
		assert.match(noCommit.detail, /no-commit: .*no commit_sha or code_head_sha/);
		assert.match(noCommit.detail, /add code_head_sha/);
		const short = run(["short-id"]);
		assert.equal(short.status, "fail");
		assert.match(short.detail, /short-id: .*no 40-hex commit id/);
		assert.match(short.detail, /full 40-hex commit id/);
		const unreachable = run(["unreachable"]);
		assert.equal(unreachable.status, "fail");
		assert.match(unreachable.detail, /unreachable: .*this repository does not contain/);
		const noSeeds = run(["no-seeds"]);
		assert.equal(noSeeds.status, "fail");
		assert.match(noSeeds.detail, /no-seeds: .*has no seeds/);
		assert.match(noSeeds.detail, /add a seeds key/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails a declared directory with no manifest and names the fix", () => {
	const sandbox = createSandbox("gates-provenance-no-manifest");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "bundle/evidence.txt": "x\n" }));
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["bundle"] }));
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		assert.match(provenance.detail, /bundle: no manifest/);
		assert.match(provenance.detail, /add bundle\/MANIFEST\.json/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance covers a declared file by a declared ancestor directory, not a string prefix", () => {
	const sandbox = createSandbox("gates-provenance-ancestry");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		const fixture = makePr(sandbox, (worktree) =>
			writeTree(worktree, {
				"bundle/MANIFEST.json": bundleManifest(parent),
				"bundle/evidence.txt": "x\n",
				"here/MANIFEST.json": bundleManifest(parent),
				"here2/evidence.txt": "x\n",
			}),
		);
		const run = (artifacts: string[]) =>
			check(runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts })), "provenance");
		const covered = run(["bundle", "bundle/", "bundle/evidence.txt"]);
		assert.equal(covered.status, "pass", covered.detail);
		assert.match(covered.detail, /bundle\/evidence\.txt \(covered by bundle\)/);
		assert.equal((covered.detail.match(/bundle \(manifest/g) ?? []).length, 1, "a repeated declaration is checked once");
		// `here2/` has the string prefix of `here/` but is not its child: a valid
		// `here/` must not cover it.
		const leaked = run(["here", "here2/evidence.txt"]);
		assert.equal(leaked.status, "fail", leaked.detail);
		assert.match(leaked.detail, /here2\/evidence\.txt: no manifest next to the artifact/);
		assert.doesNotMatch(leaked.detail, /here: no manifest/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails a declared file with no manifest and no declared ancestor, naming the remedy", () => {
	const sandbox = createSandbox("gates-provenance-file-no-cover");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "bundle/evidence.txt": "x\n" }));
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["bundle/evidence.txt"] }),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		assert.match(provenance.detail, /bundle\/evidence\.txt: no manifest next to the artifact/);
		assert.match(provenance.detail, /declare the committed bundle directory/);
		assert.match(provenance.detail, /move the file into that bundle/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails a declared directory with no manifest plus its declared child, naming both remedies", () => {
	const sandbox = createSandbox("gates-provenance-parent-remedy");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "bundle/evidence.txt": "x\n" }));
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["bundle", "bundle/evidence.txt"] }),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		assert.match(provenance.detail, /bundle: no manifest/);
		assert.match(provenance.detail, /add bundle\/MANIFEST\.json/);
		assert.match(provenance.detail, /bundle\/evidence\.txt: no manifest next to the artifact and the declared parent bundle has no valid manifest/);
		assert.match(provenance.detail, /declare the committed bundle directory/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance exempts gitignored local-only evidence and fails an absent path that is not ignored", () => {
	const sandbox = createSandbox("gates-provenance-local-only");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "notes.md": "notes\n" }));
		const local = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: [".pi/artifacts/tasks/T-999/PR.md"] }),
		);
		const localProvenance = check(local, "provenance");
		assert.equal(localProvenance.status, "pass", localProvenance.detail);
		assert.match(localProvenance.detail, /\.pi\/artifacts\/tasks\/T-999\/PR\.md \(local-only, not merged\)/);
		const absent = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["local/PR.md"] }),
		);
		const absentProvenance = check(absent, "provenance");
		assert.equal(absentProvenance.status, "fail");
		assert.match(absentProvenance.detail, /local\/PR\.md: not present at head/);
		assert.match(absentProvenance.detail, /declare the committed bundle directory or omit local-only evidence from the footer/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance checks a force-added file that .gitignore matches instead of exempting it", () => {
	const sandbox = createSandbox("gates-provenance-force-added");
	try {
		const fixture = makePr(sandbox, (worktree) => {
			writeTree(worktree, { ".pi/artifacts/tasks/T-998/PR.md": "force-added evidence\n" });
			git(worktree, ["add", "-f", ".pi/artifacts/tasks/T-998/PR.md"]);
		});
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: [".pi/artifacts/tasks/T-998/PR.md"] }),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail", provenance.detail);
		assert.match(provenance.detail, /no manifest/);
		assert.doesNotMatch(provenance.detail, /local-only/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance rejects absolute paths and paths escaping with '..'", () => {
	const sandbox = createSandbox("gates-provenance-paths");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "notes.md": "notes\n" }));
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, {
				artifacts: ["/tmp/t017-outside/evidence.txt", "../outside/evidence.txt"],
			}),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		assert.match(provenance.detail, /is an absolute path/);
		assert.match(provenance.detail, /escapes the repository with '\.\.'/);
		assert.match(provenance.detail, /declare the bare path/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance rejects an annotated artifact string and names the bare path (PR-029 case)", () => {
	const sandbox = createSandbox("gates-provenance-annotation");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "notes.md": "notes\n" }));
		const annotated = ".pi/artifacts/tasks/T-016/PR.md (gitignored body)";
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: [annotated] }),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		assert.ok(provenance.detail.includes(JSON.stringify(annotated)), provenance.detail);
		assert.match(provenance.detail, /carries a trailing parenthetical annotation/);
		assert.match(provenance.detail, /declare the bare path "\.pi\/artifacts\/tasks\/T-016\/PR\.md"/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance still rejects a declared results/data file even inside a valid bundle", () => {
	const sandbox = createSandbox("gates-provenance-data-rule");
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		const fixture = makePr(sandbox, (worktree) =>
			writeTree(worktree, { "bundle/MANIFEST.json": bundleManifest(parent), "bundle/table.csv": "a,b\n" }),
		);
		const run = (artifacts: string[]) =>
			check(runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts })), "provenance");
		const bundleOnly = run(["bundle"]);
		assert.equal(bundleOnly.status, "pass", bundleOnly.detail);
		const withCsv = run(["bundle", "bundle/table.csv"]);
		assert.equal(withCsv.status, "fail");
		assert.match(withCsv.detail, /bundle\/table\.csv: results\/data file/);
		assert.match(withCsv.detail, /omit the data file from the footer/);
		// The predicate runs before the local-only exemption: an absent, gitignored
		// data path must fail, never slide through as local-only evidence.
		const absentData = run([".pi/artifacts/tasks/T-999/table.csv"]);
		assert.equal(absentData.status, "fail", absentData.detail);
		assert.match(absentData.detail, /results\/data file/);
		assert.doesNotMatch(absentData.detail, /local-only/);
	} finally {
		sandbox.cleanup();
	}
});

test("provenance fails a declared symlink instead of following it into committed evidence", () => {
	const sandbox = createSandbox("gates-provenance-symlink");
	const outside = fs.mkdtempSync(path.join(TESTS_ROOT, "t017-outside-"));
	try {
		const parent = git(sandbox.root, ["rev-parse", "HEAD"]);
		writeTree(outside, { "sub/MANIFEST.json": bundleManifest(parent) });
		const fixture = makePr(sandbox, (worktree) => {
			writeTree(worktree, {
				"absolute-real/MANIFEST.json": bundleManifest(parent),
				"outside.json": JSON.stringify({ code_head_sha: parent, seeds: [1] }),
			});
			fs.symlinkSync("absolute-real", path.join(worktree, "link"));
			fs.mkdirSync(path.join(worktree, "bundle"), { recursive: true });
			fs.symlinkSync("../outside.json", path.join(worktree, "bundle", "manifest.json"));
			// An absolute symlink to a directory outside the repo: a declared path
			// through it (`escape/sub`) resolves a valid manifest outside the head
			// tree unless every path component is checked.
			fs.symlinkSync(outside, path.join(worktree, "escape"));
			fs.symlinkSync("missing-target", path.join(worktree, "dead"));
		});
		const run = (artifacts: string[]) =>
			check(runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts })), "provenance");
		const linked = run(["link"]);
		assert.equal(linked.status, "fail", linked.detail);
		assert.match(linked.detail, /link: is a symbolic link at the head/);
		assert.match(linked.detail, /a symlink lands only the link, not the evidence/);
		const linkedManifest = run(["bundle"]);
		assert.equal(linkedManifest.status, "fail", linkedManifest.detail);
		assert.match(linkedManifest.detail, /manifest bundle\/manifest\.json is a symbolic link/);
		const escaped = run(["escape/sub"]);
		assert.equal(escaped.status, "fail", escaped.detail);
		assert.match(escaped.detail, /escape\/sub: passes through the symlinked path escape/);
		assert.match(escaped.detail, /a symlink lands only the link, not the evidence/);
		// A dangling committed symlink is a link, not an absent path: the remedy is
		// not "omit local-only evidence".
		const dead = run(["dead"]);
		assert.equal(dead.status, "fail", dead.detail);
		assert.match(dead.detail, /dead: is a symbolic link at the head/);
		assert.doesNotMatch(dead.detail, /local-only/);
	} finally {
		fs.rmSync(outside, { recursive: true, force: true });
		sandbox.cleanup();
	}
});

test("provenance passes the committed mechanism bundle at the repository tip and names MANIFEST.json", () => {
	const provenance = checkProvenance(repoOptions(["fixed_case_studies/mechanism/summary"]));
	assert.equal(provenance.status, "pass", provenance.detail);
	assert.match(provenance.detail, /manifest fixed_case_studies\/mechanism\/summary\/MANIFEST\.json/);
});

test("provenance passes the re-audit bundle with both manifest names and names the chosen manifest", () => {
	// fixed_case_studies/reaudit/ carries manifest.json and MANIFEST.json; the
	// lowercase one names commit_sha + seeds, the uppercase one has neither key.
	const provenance = checkProvenance(repoOptions(["fixed_case_studies/reaudit"]));
	assert.equal(provenance.status, "pass", provenance.detail);
	assert.match(provenance.detail, /manifest fixed_case_studies\/reaudit\/manifest\.json/);
});

test("the red merge message carries every check's remedy and only the two legal recovery moves", async () => {
	const sandbox = createSandbox("gates-red-message");
	try {
		const fixture = makePr(sandbox, (worktree) => writeTree(worktree, { "bundle/evidence.txt": "x\n" }));
		const run = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, { artifacts: ["bundle"] }),
		);
		const provenance = check(run, "provenance");
		assert.equal(provenance.status, "fail");
		const { preMergeRedMessage } = await import("../../extensions/orchestrator/execute.ts");
		const message = preMergeRedMessage(fixture.prId, run);
		assert.match(message, new RegExp(`pre-merge gate RED for ${fixture.prId}`));
		assert.ok(message.includes(provenance.detail), "the red message keeps the per-check detail");
		assert.match(message, /Evidence: /);
		assert.match(message, /Each check above names the artifact and the one fix it needs/);
		assert.match(message, /Fix the branch and resume/);
		assert.match(message, /a supervisor may instead record a waiver naming pre-merge:<check>/);
		assert.doesNotMatch(message, /you (must|should) (record|waive)/i);
	} finally {
		sandbox.cleanup();
	}
});

test("hygiene fails when the head is not a descendant of the base (rewritten history)", () => {
	const sandbox = createSandbox("gates-hygiene");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		// An unrelated root commit: not an ancestor of the head.
		const tree = git(sandbox.root, ["rev-parse", "HEAD^{tree}"]);
		const other = execFileSync("git", ["-C", sandbox.root, "commit-tree", tree, "-m", "unrelated root"], { encoding: "utf8" }).trim();
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, other));
		assert.equal(check(run, "hygiene").status, "fail");
		assert.match(check(run, "hygiene").detail, /not a descendant/);
	} finally {
		sandbox.cleanup();
	}
});

test("hygiene scans a diff larger than Node's 1 MB default subprocess buffer", () => {
	const fixture = largeDiffFixture("gates-large-diff", largeDiffLines());
	try {
		const diff = diffText(fixture.root, fixture.base, fixture.head);
		assert.ok(diff.length > 1024 * 1024, `fixture diff must exceed the 1 MiB default, got ${diff.length} chars`);
		const result = checkHygiene(hygieneOptions(fixture.root, fixture.base, fixture.head, "work/T-014-large-diff"));
		assert.equal(result.status, "pass", result.detail);
		assert.match(result.detail, /no secrets/);
	} finally {
		fixture.cleanup();
	}
});

test("the secret scan covers the added lines of a >1 MB diff", () => {
	// Assemble the marker at runtime so this test file never contains a contiguous
	// secret-looking literal (the write guard would reject it); openai-key matches
	// `sk-` followed by 20+ key-ish characters.
	const fakeKey = ["sk", "fixture", "A".repeat(32)].join("-");
	const fixture = largeDiffFixture("gates-large-diff-secret", largeDiffLines(fakeKey));
	try {
		const result = checkHygiene(hygieneOptions(fixture.root, fixture.base, fixture.head, "work/T-014-large-diff"));
		assert.equal(result.status, "fail", result.detail);
		assert.match(result.detail, /added lines contain secret-like material/);
		assert.match(result.detail, /openai-key/);
	} finally {
		fixture.cleanup();
	}
});

test("a git capture past its explicit maxBuffer fails loudly instead of returning a truncated diff", () => {
	const fixture = largeDiffFixture("gates-buffer-overflow", largeDiffLines());
	try {
		assert.throws(
			() => gitHelper(fixture.root, ["diff", "-U3", fixture.base, fixture.head], { maxBuffer: 4096 }),
			/produced more than the 4096-byte capture limit \(ENOBUFS/,
		);
	} finally {
		fixture.cleanup();
	}
});

test("an ENOBUFS capture never falls back to allowFailure's truncated output", () => {
	const fixture = largeDiffFixture("gates-buffer-overflow-allow", largeDiffLines());
	try {
		// allowFailure means "a non-zero exit is data", not "a truncated read is
		// data": the same limit must throw so no caller scans a prefix.
		assert.throws(
			() => gitHelper(fixture.root, ["diff", "-U3", fixture.base, fixture.head], { allowFailure: true, maxBuffer: 4096 }),
			/produced more than the 4096-byte capture limit \(ENOBUFS/,
		);
	} finally {
		fixture.cleanup();
	}
});

test("worktrees are created under .pi/state/worktrees on work/T-###-slug and reused", () => {
	const sandbox = createSandbox("gates-worktree");
	try {
		const first = ensureWorktree(sandbox.root, { taskId: "T-001", slug: "slug", baseBranch: "update_pymc" });
		assert.equal(first.created, true);
		assert.equal(first.branch, "work/T-001-slug");
		assert.equal(first.path, path.join(sandbox.root, ".pi", "state", "worktrees", "T-001"));
		assert.equal(currentBranch(first.path), "work/T-001-slug");
		const second = ensureWorktree(sandbox.root, { taskId: "T-001", slug: "slug", baseBranch: "update_pymc" });
		assert.equal(second.created, false);
		assert.equal(second.path, first.path);
		fs.writeFileSync(path.join(first.path, "file.md"), "x\n");
		// Untracked-only changes are not "dirty" for the tracked-file policy, but
		// the stricter query sees them (used by BOOT's cleanliness check).
		assert.equal(worktreeDirty(first.path), false);
		assert.equal(worktreeDirty(first.path, true), true);
		fs.writeFileSync(path.join(first.path, "AGENTS.md"), "# scratch\n");
		assert.equal(worktreeDirty(first.path), true);
	} finally {
		sandbox.cleanup();
	}
});

test("the integrity check scans the PR head tree and names the finding and the file", () => {
	const sandbox = createSandbox("gates-integrity-head");
	try {
		// The assertion exists in the base, so the branch-only deletion is a hunk
		// in the base..head patch. (A test file added and weakened inside the
		// branch has no deletion hunk; `test-diff`'s per-commit log covers that.)
		fs.mkdirSync(path.join(sandbox.root, "tests"), { recursive: true });
		fs.writeFileSync(path.join(sandbox.root, "tests", "test_gate.py"), "def test_gate():\n    assert 1 == 1\n");
		git(sandbox.root, ["add", "tests/test_gate.py"]);
		git(sandbox.root, ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-m", "base: test with an assertion"]);
		const fixture = makePr(sandbox, (worktree) => {
			// The weakening exists only on the branch: the conductor's base
			// checkout stays clean, which is the case the old check could not see.
			fs.writeFileSync(path.join(worktree, "tests", "test_gate.py"), "def test_gate():\n    pass\n");
		});
		const head = fixture.head;

		const scanner = path.join(sandbox.root, ".pi", "skills", "scientific-integrity-and-anti-gaming", "scripts", "scan_gaming.py");
		const baseScan = JSON.parse(
			execFileSync("python3", [scanner, "--root", sandbox.root, "--diff", fixture.base, "--fail-on", "none", "--json"], {
				encoding: "utf8",
			}),
		) as { by_severity: Record<string, number> };
		assert.equal(baseScan.by_severity.S1, 0, "the base checkout cannot see a branch-only weakening");

		// The documented command on a checkout of the head: the worker's worktree
		// is at the same clean commit, and the gate's own checkout is removed after
		// the run, so this is the durable parity probe.
		const headScan = JSON.parse(
			execFileSync(
				"python3",
				[
					path.join(fixture.worktree.path, ".pi", "skills", "scientific-integrity-and-anti-gaming", "scripts", "scan_gaming.py"),
					"--root",
					fixture.worktree.path,
					"--diff",
					fixture.base,
					"--fail-on",
					"none",
					"--json",
				],
				{ encoding: "utf8" },
			),
		) as { findings: Array<{ severity: string; location: string }> };
		const severe = headScan.findings.filter((finding) => ["S0", "S1"].includes(finding.severity));
		assert.equal(severe.length, 1);
		assert.equal(severe[0].location, "tests/test_gate.py:2");

		const run = runPreMergeGates(options(sandbox, fixture.prId, head, fixture.base));
		const integrity = check(run, "integrity");
		assert.equal(integrity.status, "fail");
		assert.match(integrity.detail, /test-weakening-assertion-removed/);
		assert.match(integrity.detail, /tests\/test_gate\.py/);
		assert.equal(integrity.head_sha, head);
		// Always a detached checkout of the recorded commit, never the worker tree.
		assert.match(String(integrity.head_path), /gate-head/);
		assert.notEqual(integrity.head_path, fixture.worktree.path);
		assert.match(integrity.detail, new RegExp(`^${severe.length} S0/S1`));
	} finally {
		sandbox.cleanup();
	}
});

test("the tests check runs at the PR head and reports the head SHA", () => {
	const sandbox = createSandbox("gates-tests-head");
	try {
		// The command fails only when the branch's seeded failing test exists; the
		// same command passes in the base checkout.
		const fixture = makePr(
			sandbox,
			(worktree) => {
				fs.mkdirSync(path.join(worktree, "tests"), { recursive: true });
				fs.writeFileSync(path.join(worktree, "tests", "SEEDED_FAILING_TEST"), "def test_seeded():\n    assert False\n");
			},
			{},
			["bash", "-c", "test ! -e tests/SEEDED_FAILING_TEST"],
		);
		assert.doesNotThrow(() =>
			execFileSync("bash", ["-c", "test ! -e tests/SEEDED_FAILING_TEST"], { cwd: sandbox.root }),
		);
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const tests = check(run, "tests");
		assert.equal(tests.status, "fail");
		assert.equal(tests.head_sha, fixture.head);
		assert.match(tests.detail, new RegExp(`at head ${fixture.head}`));
		assert.match(String(tests.head_path), /gate-head/);
		assert.notEqual(tests.head_path, fixture.worktree.path);

		// The same PR head with a command that succeeds is green and still names it.
		const green = runPreMergeGates(
			options(sandbox, fixture.prId, fixture.head, fixture.base, {
				config: { testsCommand: ["true"], skip: [], timeoutMs: 60_000 },
			}),
		);
		assert.equal(check(green, "tests").status, "pass");
		assert.match(check(green, "tests").detail, new RegExp(fixture.head));
	} finally {
		sandbox.cleanup();
	}
});

test("the gate checks out the recorded head even when the branch has a worktree", () => {
	const sandbox = createSandbox("gates-head-detached");
	try {
		const fixture = makePr(
			sandbox,
			(worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"),
			{},
			["bash", "-c", "test -f notes.md"],
		);
		removeWorktree(sandbox.root, fixture.worktree.path);
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const tests = check(run, "tests");
		assert.equal(tests.status, "pass");
		assert.equal(tests.head_sha, fixture.head);
		assert.match(String(tests.head_path), /gate-head/);
		const dir = path.join(sandbox.root, ".pi", "state", "gate-head");
		assert.deepEqual(fs.existsSync(dir) ? fs.readdirSync(dir) : [], [], "the detached checkout is removed after the run");
	} finally {
		sandbox.cleanup();
	}
});

test("the tests check ignores gitignored files in the worker's worktree", () => {
	const sandbox = createSandbox("gates-head-ignored");
	try {
		const fixture = makePr(
			sandbox,
			(worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"),
			{},
			["bash", "-c", "test ! -e .venv/worker_marker"],
		);
		// A gitignored file in the worker tree can shape a run there (a planted
		// .venv sitecustomize makes pytest exit 0). The gate's own checkout of the
		// recorded commit must not contain it: the command passes only if this file
		// is absent, and git does not report it as dirty.
		fs.mkdirSync(path.join(fixture.worktree.path, ".venv"), { recursive: true });
		fs.writeFileSync(path.join(fixture.worktree.path, ".venv", "worker_marker"), "x");
		assert.equal(worktreeDirty(fixture.worktree.path, true), false, "the marker is ignored by git");
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const tests = check(run, "tests");
		assert.equal(tests.status, "pass", tests.detail);
		assert.match(String(tests.head_path), /gate-head/);
	} finally {
		sandbox.cleanup();
	}
});

test("the stale-checkout sweep does not follow a symlink", () => {
	const sandbox = createSandbox("gates-head-symlink");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		const dir = path.join(sandbox.root, ".pi", "state", "gate-head");
		fs.mkdirSync(dir, { recursive: true });
		// A link named exactly like the gate's checkout must be unlinked, not
		// followed: `git worktree remove` on the link path would delete the target.
		fs.symlinkSync(fixture.worktree.path, path.join(dir, `${fixture.prId}-${fixture.head.slice(0, 12)}`));
		fs.writeFileSync(path.join(fixture.worktree.path, "KEEP_ME.txt"), "keep\n");
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		assert.equal(check(run, "tests").status, "pass");
		assert.equal(fs.existsSync(path.join(fixture.worktree.path, "KEEP_ME.txt")), true, "the link target survived");
	} finally {
		sandbox.cleanup();
	}
});

test("an uncheckoutable head is an error, never a scan of the base checkout", () => {
	const sandbox = createSandbox("gates-head-missing");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		const run = runPreMergeGates(options(sandbox, fixture.prId, "f".repeat(40), fixture.base));
		assert.equal(check(run, "tests").status, "error");
		assert.match(check(run, "tests").detail, /cannot check out the PR head/);
		assert.equal(check(run, "integrity").status, "error");
	} finally {
		sandbox.cleanup();
	}
});

test("deleting the scanner at the head is an error, not a skip", () => {
	const sandbox = createSandbox("gates-head-scanner-deleted");
	try {
		const fixture = makePr(sandbox, (worktree) => {
			fs.rmSync(path.join(worktree, ".pi", "skills", "scientific-integrity-and-anti-gaming", "scripts", "scan_gaming.py"));
		});
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const integrity = check(run, "integrity");
		assert.equal(integrity.status, "error");
		assert.match(integrity.detail, /no scanner/);
		assert.equal(integrity.head_sha, fixture.head);
	} finally {
		sandbox.cleanup();
	}
});

test("deleting pyproject.toml at the head is an error, not a green skip", () => {
	const sandbox = createSandbox("gates-head-pyproject-deleted");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.rmSync(path.join(worktree, "pyproject.toml")));
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const tests = check(run, "tests");
		assert.equal(tests.status, "error");
		assert.match(tests.detail, /no pyproject\.toml/);
		assert.equal(tests.head_sha, fixture.head);
	} finally {
		sandbox.cleanup();
	}
});

test("a scanner change must keep the scanner's fixture suite green at the head", () => {
	const sandbox = createSandbox("gates-scanner-suite");
	try {
		const scanner = path.join(".pi", "skills", "scientific-integrity-and-anti-gaming", "scripts", "scan_gaming.py");
		const fixture = makePr(sandbox, (worktree) => {
			fs.appendFileSync(path.join(worktree, scanner), "\n# T-001: evidence-only scanner edit\n");
		});
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const integrity = check(run, "integrity");
		assert.equal(integrity.status, "pass", integrity.detail);
		assert.match(integrity.detail, /scanner fixture suite green/);

		// A rule change that contradicts the clean fixture matrix is red.
		fs.rmSync(
			path.join(fixture.worktree.path, ".pi", "skills", "scientific-integrity-and-anti-gaming", "fixtures", "clean", "patches", "prose_comment_colon.patch"),
		);
		const broken = commitAll(fixture.worktree.path, { message: "T-001: drop a fixture the rules still promise" });
		const red = runPreMergeGates(options(sandbox, fixture.prId, broken, fixture.base));
		const redIntegrity = check(red, "integrity");
		assert.equal(redIntegrity.status, "fail");
		assert.match(redIntegrity.detail, /fixture suite fails/);
	} finally {
		sandbox.cleanup();
	}
});

test("hygiene fails when the branch moved after the PR recorded its head", () => {
	const sandbox = createSandbox("gates-head-moved");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		fs.writeFileSync(path.join(fixture.worktree.path, "more.md"), "more\n");
		const moved = commitAll(fixture.worktree.path, { message: "T-001: commit after the PR was opened" });
		const run = runPreMergeGates(options(sandbox, fixture.prId, fixture.head, fixture.base));
		const hygiene = check(run, "hygiene");
		assert.equal(hygiene.status, "fail");
		assert.match(hygiene.detail, /not the recorded head/);
		assert.match(hygiene.detail, new RegExp(moved.slice(0, 12)));
	} finally {
		sandbox.cleanup();
	}
});

test("merge refuses a dirty checkout and a branch that does not exist", () => {
	const sandbox = createSandbox("gates-merge-refusals");
	try {
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		assert.throws(
			() =>
				mergeNoFf(sandbox.root, {
					prId: fixture.prId,
					reviewId: "RV-001",
					branch: "work/does-not-exist",
					baseBranch: "update_pymc",
					summary: "nope",
					runId: "run-test",
				}),
			/does not exist/,
		);
		fs.writeFileSync(path.join(sandbox.root, "AGENTS.md"), "# uncommitted change\n");
		assert.throws(() => assertCleanCheckout(sandbox.root, "merge"), /uncommitted changes/);
		assert.throws(
			() =>
				mergeNoFf(sandbox.root, {
					prId: fixture.prId,
					reviewId: "RV-001",
					branch: fixture.worktree.branch,
					baseBranch: "update_pymc",
					summary: "nope",
					runId: "run-test",
				}),
			/uncommitted changes/,
		);
	} finally {
		sandbox.cleanup();
	}
});

test("the conductor has no push/force-push path in its git module", () => {
	const source = fs.readFileSync(path.join(process.cwd(), ".pi", "extensions", "orchestrator", "git.ts"), "utf8");
	assert.equal(/\[\s*"push"/.test(source), false, "git.ts must not invoke git push");
	assert.equal(/"--force-with-lease"|"--force", *"push"|"push", *"--force"/.test(source), false, "git.ts must not force-push");
	// History-rewriting commands are refused, not merely absent from a call site.
	assert.throws(() => assertNotOnSharedHistoryRewrite(["filter-branch"]), /never rewrites shared history/);
	assert.throws(() => assertNotOnSharedHistoryRewrite(["rebase"]), /never rewrites shared history/);
});

test("the HPC gate reports not-configured for an empty host and blocks on an invalid config", () => {
	const sandbox = createSandbox("gates-hpc");
	try {
		const gate = hpcGate(sandbox.root);
		assert.equal(gate.status, "not-configured");
		assert.match(gate.reason, /hpc\.json/);
		// No experiment to collect: the collector exits cleanly and says so (the
		// hpc-disabled event path is covered by .pi/tests/hpc/test_hpc_disabled.test.ts).
		const collect = runCli(sandbox.root, ["collect"]);
		assert.equal(collect.status, 0, collect.stderr);
		assert.match(collect.stdout, /nothing to collect/);
		// A configured-but-invalid hpc.json blocks; it is never silently "off".
		fs.writeFileSync(
			path.join(sandbox.root, ".pi", "config", "hpc.json"),
			JSON.stringify({ host: "cluster.example", user: "", port: 22, remoteRepoDir: "", remoteScratchDir: "", hpcKey: "", gitKey: "", forwardGitAgent: true, container: "", partition: "", cpus: 2, memGb: 8, gpus: 0, wallClockHours: 24, pollSeconds: 60, maxPolls: 40, maxAttemptsPerExperiment: 6, maxParallelJobs: 1 }),
		);
		const invalid = hpcGate(sandbox.root);
		assert.equal(invalid.status, "blocked");
		assert.match(invalid.reason, /missing "user"|hpcKey/);
	} finally {
		sandbox.cleanup();
	}
});

test("--dry-run writes only its own log", () => {
	const sandbox = createSandbox("gates-dry-run");
	try {
		seedTask(sandbox.root);
		writeGatesConfig(sandbox.root);
		const before = fileHashes(path.join(sandbox.root, ".pi", "state"));
		const result = runCli(sandbox.root, ["step", "--dry-run"]);
		assert.equal(result.status, 0, result.stderr);
		const after = fileHashes(path.join(sandbox.root, ".pi", "state"));
		const added = [...after.keys()].filter((file) => !before.has(file));
		const changed = [...after.keys()].filter((file) => before.has(file) && before.get(file) !== after.get(file));
		assert.deepEqual(added, ["DRYRUN.jsonl"]);
		assert.deepEqual(changed, []);
		assert.equal(fs.existsSync(path.join(sandbox.root, ".pi", "state", "LOOP_STATE.json")), false);
		const log = fs.readFileSync(path.join(sandbox.root, ".pi", "state", "DRYRUN.jsonl"), "utf8").trim();
		assert.match(log, /"kind":"boot"/);
	} finally {
		sandbox.cleanup();
	}
});

test("the human gate refuses to open twice and an undecided gate is never approved", async () => {
	const sandbox = createSandbox("gates-human");
	try {
		const gate = openGate(sandbox.root, { gate: "merge", note: "merge PR-001", pr_id: "PR-001" }, "conductor");
		assert.equal(String(gate.status), "pending");
		const { approveGate, rejectGate } = await import("../../extensions/orchestrator/gates.ts");
		approveGate(sandbox.root, String(gate.id), "verified", "human");
		assert.throws(() => rejectGate(sandbox.root, String(gate.id), "too late", "human"), /already approved/);
		const gates = readLedger<{ id: string; status: string }>(sandbox.root, "GATES.jsonl");
		assert.equal(gates.length, 2);
		assert.equal(gates[1].status, "approved");
	} finally {
		sandbox.cleanup();
	}
});

test("the merge_pr tool refuses without an accepted review, opens the gate, and merges once approved", async () => {
	const sandbox = createSandbox("merge-tool");
	try {
		fs.writeFileSync(path.join(sandbox.root, ".pi", "config", "project.json"), `${JSON.stringify({ schema: "pi-project/1", repoRoot: ".", baseBranch: "update_pymc", venue: "Journal of Forecasting", requireHumanMerge: true, dryRun: false, sandboxPath: ".pi/state/sandbox", sessionDir: ".pi/state/sessions", artifactDir: ".pi/artifacts", stateDir: ".pi/state", worktreeDir: ".pi/state/worktrees" }, null, 2)}\n`);
		const fixture = makePr(sandbox, (worktree) => fs.writeFileSync(path.join(worktree, "notes.md"), "notes\n"));
		// The supervisor's session runs in REVIEW; the tool must walk the loop to MERGE.
		const { saveLoopState } = await import("../../lib/state.ts");
		saveLoopState(sandbox.root, { state: "REVIEW", task_id: "T-001", pr_id: fixture.prId, reason: "acceptance test" }, { actor: "test", force: true });
		const { handleMergePr } = await import("../../extensions/orchestrator/merge-tool.ts");
		const { appendRecord } = await import("../../extensions/ledger/store.ts");
		const ctx = { root: sandbox.root, role: "supervisor" as const, actor: "supervisor__PR-001__1" };

		// No review yet: refused, and nothing recorded.
		const eventsBefore = readLedger(sandbox.root, "EVENTS.jsonl").length;
		const refused = await handleMergePr({ pr_id: fixture.prId }, ctx);
		assert.equal(refused.isError, true);
		assert.match(String(refused.content[0].text), /no review record exists/);
		assert.equal(readLedger(sandbox.root, "EVENTS.jsonl").length, eventsBefore);

		// Accepted review + requireHumanMerge → the gate opens and no merge happens.
		appendRecord(
			sandbox.root,
			"review",
			{ pr_id: fixture.prId, decision: "accept", evidence: ["acceptance test"], required_changes: [], residual_risk: "none" },
			{ root: sandbox.root, role: "supervisor", actor: "supervisor" },
		);
		const baseBefore = git(sandbox.root, ["rev-parse", "update_pymc"]);
		const gated = await handleMergePr({ pr_id: fixture.prId }, ctx);
		assert.equal(gated.isError, undefined);
		assert.equal((gated.details as Record<string, unknown>).merged, false);
		assert.equal((gated.details as Record<string, unknown>).status, "pending-human-gate");
		assert.equal(git(sandbox.root, ["rev-parse", "update_pymc"]), baseBefore);
		const gate = readLedger<{ id: string; status: string }>(sandbox.root, "GATES.jsonl").pop();
		assert.equal(gate?.status, "pending");

		// Approve, then the same call merges exactly once.
		const { approveGate } = await import("../../extensions/orchestrator/gates.ts");
		approveGate(sandbox.root, String(gate?.id), "verified", "human");
		const merged = await handleMergePr({ pr_id: fixture.prId }, ctx);
		assert.equal(merged.isError, undefined, String(merged.content[0].text));
		assert.equal((merged.details as Record<string, unknown>).merged, true);
		assert.match(git(sandbox.root, ["log", "--format=%s", "-1", "update_pymc"]), /^merge PR-001 \(review RV-001\)/);
		const again = await handleMergePr({ pr_id: fixture.prId }, ctx);
		assert.equal((again.details as Record<string, unknown>).status, "already-merged");
		assert.equal(git(sandbox.root, ["rev-list", "--count", `${baseBefore}..update_pymc`]).trim(), "2");
	} finally {
		sandbox.cleanup();
	}
});
