/**
 * Local runner: submit → progress → fetch/manifest, and the watchdog.
 *
 * Every test runs in a scratch clone and starts a real detached process; no
 * model calls, no network, no cluster.
 */

import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as path from "node:path";
import test from "node:test";
import { createSandbox } from "../orchestrator/orchestrator_helpers.ts";
import { appendRecord, readLedger } from "../../extensions/ledger/store.ts";
import { handleExperimentQueue } from "../../extensions/ledger/handlers.ts";
import {
	handleLocalCancel,
	handleLocalFetch,
	handleLocalStatus,
	handleLocalSubmit,
} from "../../extensions/local/handlers.ts";
import { localStatus, readLocalJob } from "../../extensions/local/runner.ts";
import { verifyArtifact } from "../../extensions/verify/lib.ts";

function seedLocalExperiment(
	root: string,
	id: string,
	options: { command: string; output: string; noProgressMinutes?: number; wallClockHours?: number },
) {
	const record = {
		id,
		task_id: "T-001",
		branch: "work/T-001",
		commit_sha: "0".repeat(40),
		data_hash: "sha256:mock-data",
		command: options.command,
		resources: {
			kind: "local",
			cpus: 1,
			memGb: 1,
			gpus: 0,
			wallClockHours: options.wallClockHours ?? 1,
			noProgressMinutes: options.noProgressMinutes ?? 30,
		},
		checkpoints: {
			dir: `.pi/state/local-test/${id}`,
			progressFile: `.pi/state/local-test/${id}/progress.json`,
			resumeCommand: options.command,
			flushOnSignal: true,
		},
		expectedOutputs: [options.output],
		seeds: [42],
		idempotencyKey: `sha256:${id}`,
		resumeSmokeTest: "the fake runner skips completed units when --start-at equals the progress count",
		attempt: 1,
	};
	const result = handleExperimentQueue(
		{ record },
		{ root, role: "phd_candidate", actor: "test:seed" },
	);
	assert.equal(result.isError, undefined, result.content[0]?.text);
}

function context(root: string) {
	return { root, role: "conductor" as const, actor: "test:conductor" };
}

async function waitFor(root: string, id: string, wanted: string, timeoutMs = 15_000) {
	const deadline = Date.now() + timeoutMs;
	let status = localStatus(root, id);
	while (Date.now() < deadline) {
		status = localStatus(root, id);
		if (status.state === wanted) return status;
		await new Promise((resolve) => setTimeout(resolve, 100));
	}
	throw new Error(`timed out waiting for ${wanted}; last: ${JSON.stringify(status)}`);
}

test("a local job runs, reports progress, and is fetched into a hashed manifest", async (t) => {
	const sandbox = createSandbox("local-run");
	t.after(() => sandbox.cleanup());
	const root = sandbox.root;
	const output = `results/${path.basename(root)}/units.csv`;
	seedLocalExperiment(root, "E-0101", {
		command:
			`python3 .pi/tests/local/fake_runner.py --progress .pi/state/local-test/E-0101/progress.json ` +
			`--out ${output} --units 2 --sleep 0.1`,
		output,
	});
	const submitted = handleLocalSubmit({ experiment_id: "E-0101" }, context(root));
	assert.equal(submitted.isError, undefined, submitted.content[0]?.text);
	const job = readLocalJob(root, "E-0101");
	assert.ok(job, "job record exists");
	assert.ok(job.pid > 0);
	assert.equal(job.device, "cpu");
	assert.match(String(submitted.content[0].text), /started/);

	const finished = await waitFor(root, "E-0101", "finished");
	assert.equal(finished.exit_code, 0);
	assert.equal(finished.completed, 2);
	assert.equal(finished.total, 2);

	const fetched = handleLocalFetch({ experiment_id: "E-0101" }, context(root));
	assert.equal(fetched.isError, undefined, fetched.content[0]?.text);
	const manifestPath = path.join(root, ".pi", "artifacts", "E-0101", "manifest.json");
	assert.ok(fs.existsSync(manifestPath), "manifest written");
	const verified = verifyArtifact(root, manifestPath);
	assert.equal(verified.hash_ok, true, verified.detail);
	assert.equal(verified.files, 1);
	const experiments = readLedger(root, "experiment").filter((record) => record.id === "E-0101");
	assert.equal(String(experiments.at(-1)?.status), "collected");
});

test("a resumed job gets a fresh no-progress grace period, not the previous progress file's age", async (t) => {
	const sandbox = createSandbox("local-resume-progress");
	t.after(() => sandbox.cleanup());
	const root = sandbox.root;
	const progressFile = path.join(root, ".pi", "state", "local-test", "E-0103", "progress.json");
	fs.mkdirSync(path.dirname(progressFile), { recursive: true });
	fs.writeFileSync(
		progressFile,
		JSON.stringify({ status: "running", completed: 1, total: 5, last_unit: "unit-0" }),
	);
	const tenMinutesAgo = new Date(Date.now() - 10 * 60_000);
	fs.utimesSync(progressFile, tenMinutesAgo, tenMinutesAgo);
	seedLocalExperiment(root, "E-0103", {
		command: 'python3 -c "import time; time.sleep(2)"',
		output: "results/stale/units.csv",
		noProgressMinutes: 0.02, // 1.2 s
	});
	const submitted = handleLocalSubmit({ experiment_id: "E-0103" }, context(root));
	assert.equal(submitted.isError, undefined, submitted.content[0]?.text);

	localStatus(root, "E-0103"); // writes the first watchdog sample
	await new Promise((resolve) => setTimeout(resolve, 250));
	const status = localStatus(root, "E-0103");
	assert.notEqual(status.state, "stalled", status.reason);
	assert.ok(
		status.progress_age_minutes !== null && status.progress_age_minutes < 1,
		`progress age ${String(status.progress_age_minutes)} must be measured from the new job start`,
	);
	const finished = await waitFor(root, "E-0103", "finished", 5_000);
	assert.equal(finished.exit_code, 0);
});

test("the watchdog follows the newest stage progress file inside the checkpoint directory", async (t) => {
	const sandbox = createSandbox("local-stage-progress");
	t.after(() => sandbox.cleanup());
	const root = sandbox.root;
	const configured = path.join(root, ".pi", "state", "local-test", "E-0104", "progress.json");
	fs.mkdirSync(path.dirname(configured), { recursive: true });
	fs.writeFileSync(configured, JSON.stringify({ status: "finished", completed: 2, total: 2 }));
	const tenMinutesAgo = new Date(Date.now() - 10 * 60_000);
	fs.utimesSync(configured, tenMinutesAgo, tenMinutesAgo);
	seedLocalExperiment(root, "E-0104", {
		command:
			`python3 -c 'import pathlib,time; p=pathlib.Path(".pi/state/local-test/E-0104/other/progress.json"); ` +
			`p.parent.mkdir(parents=True,exist_ok=True); time.sleep(1); ` +
			`p.write_text("{\\"status\\":\\"running\\",\\"completed\\":1,\\"total\\":2}"); time.sleep(5)'`,
		output: "results/stage/units.csv",
		noProgressMinutes: 0.02, // 1.2 s
	});
	const submitted = handleLocalSubmit({ experiment_id: "E-0104" }, context(root));
	assert.equal(submitted.isError, undefined, submitted.content[0]?.text);

	localStatus(root, "E-0104"); // first watchdog sample
	await new Promise((resolve) => setTimeout(resolve, 1_600));
	const status = localStatus(root, "E-0104");
	assert.notEqual(status.state, "stalled", status.reason);
	assert.equal(status.completed, 1);
	assert.ok(
		status.progress_age_minutes !== null && status.progress_age_minutes < 1.2,
		`progress age ${String(status.progress_age_minutes)} must come from the newer stage file`,
	);
	const finished = await waitFor(root, "E-0104", "finished", 10_000);
	assert.equal(finished.exit_code, 0);
});

test("the watchdog distinguishes a finished job from a stalled one and cancels only on instruction", async (t) => {
	const sandbox = createSandbox("local-stall");
	t.after(() => sandbox.cleanup());
	const root = sandbox.root;
	const output = "results/stall/units.csv";
	seedLocalExperiment(root, "E-0102", {
		command:
			`python3 .pi/tests/local/fake_runner.py --progress .pi/state/local-test/E-0102/progress.json ` +
			`--out ${output} --units 5 --sleep 0.05 --stall-after 1`,
		output,
		noProgressMinutes: 0.02, // 1.2 s
	});
	const submitted = handleLocalSubmit({ experiment_id: "E-0102" }, context(root));
	assert.equal(submitted.isError, undefined, submitted.content[0]?.text);

	// One unit completes, then the fake runner sleeps without using the CPU.
	const stalled = await waitFor(root, "E-0102", "stalled", 20_000);
	assert.match(stalled.reason, /no progress|cpu/i);
	assert.equal(stalled.completed, 1);

	// No instruction → refused.
	const refused = handleLocalCancel(
		{ experiment_id: "E-0102", reason: "test" },
		context(root),
	);
	assert.equal(refused.isError, true);
	assert.match(String(refused.content[0].text), /refused/);

	appendRecord(
		root,
		"event",
		{ summary: "cancel E-0102: watchdog test", experiment_id: "E-0102", instruction: "cancel" },
		context(root),
	);
	const cancelled = handleLocalCancel(
		{ experiment_id: "E-0102", reason: "watchdog test", next_status: "interrupted_clean" },
		context(root),
	);
	assert.equal(cancelled.isError, undefined, cancelled.content[0]?.text);
	const experiments = readLedger(root, "experiment").filter((record) => record.id === "E-0102");
	assert.equal(String(experiments.at(-1)?.status), "interrupted_clean");

	// The status surface is readable after the kill.
	const status = handleLocalStatus({ experiment_id: "E-0102" }, context(root));
	assert.equal(status.isError, undefined);
	assert.match(String(status.content[0].text), /E-0102/);
});
