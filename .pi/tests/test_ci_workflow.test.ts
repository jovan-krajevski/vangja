/**
 * CI workflow contract (LOOP_BACKLOG B-10, readiness leaves tests_pass/ci_green).
 *
 * The workflow's checkout preconditions are executable shell. The `update_pymc`
 * alias step must survive every trigger it declares: a `push` checkout is
 * attached to the pushed branch, and `git branch --force update_pymc HEAD`
 * refuses to move the checked-out branch ("cannot force update the branch ...
 * used by worktree"). The step is therefore asserted by executing it verbatim
 * from the YAML in both checkout shapes:
 *   * branch-attached push shape (`HEAD` on `update_pymc`, and on another branch);
 *   * detached pull_request shape (`HEAD` detached, no or stale `update_pymc`).
 *
 * No YAML dependency: the step's `run: |` block is extracted with indentation
 * rules (the workflow is a flat job with plain block scalars).
 */

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { test } from "node:test";
import { REPO_ROOT } from "./helpers.ts";

const WORKFLOW_PATH = path.join(REPO_ROOT, ".github", "workflows", "tests.yml");
const ALIAS_STEP_NAME = "Alias the loop base branch in the checkout under test";

function workflowText(): string {
	return fs.readFileSync(WORKFLOW_PATH, "utf8");
}

/** Extract the shell body of a named step's `run:` script (block or inline). */
export function extractRunBlock(workflow: string, stepName: string): string {
	const lines = workflow.split("\n");
	const start = lines.findIndex((line) => line.trim() === `- name: ${stepName}`);
	assert.notEqual(start, -1, `workflow has no step named "${stepName}"`);
	let runAt = -1;
	for (let i = start + 1; i < lines.length; i++) {
		// The next step's name ends this one without a run block.
		if (/^\s*- name:/.test(lines[i])) break;
		const inline = /^\s*run:\s+(?!\|)(\S.*)$/.exec(lines[i]);
		if (inline) return inline[1];
		if (/^\s*run:\s*\|\s*$/.test(lines[i])) {
			runAt = i;
			break;
		}
	}
	assert.notEqual(runAt, -1, `step "${stepName}" has no 'run:' script`);
	const indent = /^(\s*)/.exec(lines[runAt])?.[1].length ?? 0;
	const body: string[] = [];
	for (let i = runAt + 1; i < lines.length; i++) {
		const line = lines[i];
		if (line.trim() === "") {
			body.push("");
			continue;
		}
		const lineIndent = /^(\s*)/.exec(line)?.[1].length ?? 0;
		if (lineIndent <= indent) break;
		body.push(line);
	}
	// Dedent by the smallest non-blank indentation (block scalar indentation).
	const nonBlank = body.filter((line) => line.trim() !== "");
	assert.ok(nonBlank.length > 0, `step "${stepName}" has an empty run block`);
	const dedent = Math.min(...nonBlank.map((line) => /^(\s*)/.exec(line)?.[1].length ?? 0));
	return body.map((line) => line.slice(dedent)).join("\n");
}

function scratch(): string {
	return fs.mkdtempSync(path.join(os.tmpdir(), "vangja-ci-workflow-"));
}

function hermeticEnv(home: string): NodeJS.ProcessEnv {
	const env: NodeJS.ProcessEnv = { ...process.env };
	// A surrounding git invocation (or the conductor's shell) must not redirect the
	// fixtures' repository; only the explicit HOME/config below may shape git.
	for (const key of ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "BASH_ENV"]) delete env[key];
	return {
		...env,
		HOME: home,
		GIT_CONFIG_GLOBAL: "/dev/null",
		GIT_CONFIG_SYSTEM: "/dev/null",
		GIT_CONFIG_NOSYSTEM: "1",
	};
}

function git(dir: string, args: string[], env: NodeJS.ProcessEnv): string {
	return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", env }).trim();
}

function initRepo(dir: string, branch: string, env: NodeJS.ProcessEnv): string {
	fs.mkdirSync(dir, { recursive: true });
	git(dir, ["init", "-q", "-b", branch], env);
	fs.writeFileSync(path.join(dir, "marker.txt"), `${branch}\n`);
	git(dir, ["add", "marker.txt"], env);
	git(dir, ["-c", "user.name=CI", "-c", "user.email=ci@example.invalid", "commit", "-q", "-m", "init"], env);
	return git(dir, ["rev-parse", "HEAD"], env);
}

/** All `run:` scripts in the workflow (block scalars and inline), joined. */
function runScripts(workflow: string): string {
	const lines = workflow.split("\n");
	const scripts: string[] = [];
	for (let i = 0; i < lines.length; i++) {
		const inline = /^\s*run:\s+(?!\|)(\S.*)$/.exec(lines[i]);
		if (inline) {
			scripts.push(inline[1]);
			continue;
		}
		const block = /^(\s*)run:\s*\|\s*$/.exec(lines[i]);
		if (!block) continue;
		const indent = block[1].length;
		for (let j = i + 1; j < lines.length; j++) {
			if (lines[j].trim() === "") {
				scripts.push("");
				continue;
			}
			const lineIndent = /^(\s*)/.exec(lines[j])?.[1].length ?? 0;
			if (lineIndent <= indent) break;
			scripts.push(lines[j]);
		}
	}
	return scripts.join("\n");
}

/** Run a workflow run-block with GitHub's default Linux shell (`bash -e {script}`). */
function runBlock(script: string, cwd: string, env: NodeJS.ProcessEnv) {
	const scriptPath = path.join(cwd, "..", `step-${path.basename(cwd)}.sh`);
	fs.writeFileSync(scriptPath, `${script}\n`);
	const result = spawnSync("bash", ["-e", scriptPath], { cwd, encoding: "utf8", env });
	return { ...result, scriptPath };
}

test("the workflow declares its triggers and the two acceptance commands", () => {
	const raw = workflowText();
	assert.match(raw, /^on:\s*$/m, "workflow must declare an `on:` block");
	assert.match(raw, /push:\s*\n\s*branches:\s*\[[^\]]*\bupdate_pymc\b/, "push must cover update_pymc (the shape the alias step must tolerate)");
	assert.match(raw, /pull_request:\s*\n\s*branches:\s*\[[^\]]*\bupdate_pymc\b/, "pull_request must cover update_pymc");
	assert.match(raw, /^\s*workflow_dispatch:\s*$/m, "workflow_dispatch must be declared");
	// Assert against the executable `run:` bodies, never free text: the workflow's
	// comment header also names these commands, so a raw-text match could stay
	// green after the real steps were deleted.
	const runs = runScripts(raw);
	assert.match(runs, /uv sync --frozen\b/, "the lock must be installed frozen by a run: step");
	assert.match(runs, /uv run pytest\b/, "the Python suite must run in a run: step");
	assert.match(runs, /make -C \.pi verify-env\b/, "the loop environment check must run in a run: step");
});

test("the alias step is idempotent on a branch-attached push checkout", (t) => {
	const script = extractRunBlock(workflowText(), ALIAS_STEP_NAME);
	const dir = scratch();
	t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
	const env = hermeticEnv(path.join(dir, "home"));
	fs.mkdirSync(env.HOME as string, { recursive: true });
	const repo = path.join(dir, "repo");
	const head = initRepo(repo, "update_pymc", env);

	// Push-event shape: a fresh checkout already sits ON update_pymc. The old
	// `git branch --force update_pymc HEAD` exits 128 here; the step must pass.
	const first = runBlock(script, repo, env);
	assert.equal(first.status, 0, `alias step failed on an attached update_pymc checkout:\n${first.stderr}`);
	assert.equal(git(repo, ["rev-parse", "update_pymc"], env), head);
	assert.equal(git(repo, ["symbolic-ref", "--quiet", "--short", "HEAD"], env), "update_pymc", "the step must not detach the checkout");

	// Re-running must stay idempotent (workflow_dispatch on the same branch).
	const second = runBlock(script, repo, env);
	assert.equal(second.status, 0, `alias step is not idempotent:\n${second.stderr}`);
	assert.equal(git(repo, ["rev-parse", "update_pymc"], env), head);
});

test("the alias step still aliases update_pymc on a detached pull_request checkout", (t) => {
	const script = extractRunBlock(workflowText(), ALIAS_STEP_NAME);
	const dir = scratch();
	t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
	const env = hermeticEnv(path.join(dir, "home"));
	fs.mkdirSync(env.HOME as string, { recursive: true });
	const repo = path.join(dir, "repo");
	const first = initRepo(repo, "main", env);
	fs.writeFileSync(path.join(repo, "marker.txt"), "second\n");
	git(repo, ["add", "marker.txt"], env);
	git(repo, ["-c", "user.name=CI", "-c", "user.email=ci@example.invalid", "commit", "-q", "-m", "second"], env);
	const head = git(repo, ["rev-parse", "HEAD"], env);
	// A stale alias one commit behind, as a developer checkout would carry; the
	// checkout under test is the detached pull_request merge commit at `head`.
	git(repo, ["branch", "update_pymc", first], env);
	git(repo, ["checkout", "-q", "--detach"], env);
	assert.notEqual(first, head, "fixture needs a stale alias that the step must move");
	assert.equal(git(repo, ["rev-parse", "update_pymc"], env), first, "the alias must start stale");

	const result = runBlock(script, repo, env);
	assert.equal(result.status, 0, `alias step failed on a detached checkout:\n${result.stderr}`);
	assert.equal(git(repo, ["rev-parse", "update_pymc"], env), head, "update_pymc must be forced to the head under test");
	assert.notEqual(spawnSync("git", ["-C", repo, "symbolic-ref", "-q", "HEAD"], { encoding: "utf8", env }).status, 0, "the step must leave the checkout detached");
});

test("the alias step creates update_pymc on a branch-attached non-update_pymc checkout", (t) => {
	const script = extractRunBlock(workflowText(), ALIAS_STEP_NAME);
	const dir = scratch();
	t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
	const env = hermeticEnv(path.join(dir, "home"));
	fs.mkdirSync(env.HOME as string, { recursive: true });
	const repo = path.join(dir, "repo");
	const head = initRepo(repo, "main", env);

	// push/dispatch on main or vangja_loop_20261018: attached elsewhere, so the
	// alias has to be created without touching the checked-out branch.
	const result = runBlock(script, repo, env);
	assert.equal(result.status, 0, `alias step failed on a branch-attached non-update_pymc checkout:\n${result.stderr}`);
	assert.equal(git(repo, ["rev-parse", "update_pymc"], env), head);
	assert.equal(git(repo, ["symbolic-ref", "--quiet", "--short", "HEAD"], env), "main", "the step must not move HEAD");
});
