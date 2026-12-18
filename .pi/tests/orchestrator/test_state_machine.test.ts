/**
 * State-machine table tests: every state × condition → the expected action.
 *
 * `nextAction` is pure, so these build snapshots by hand — no filesystem, no
 * spawning, no clock. The coverage list mirrors plan/02_ARCHITECTURE.md §2.
 */

import { strict as assert } from "node:assert";
import * as fs from "node:fs";
import * as path from "node:path";
import { test } from "node:test";
import {
	nextAction,
	describeAction,
	parseBacklogItems,
	readinessCriteria,
	unclaimedBacklogItems,
	completions,
	latestPrs,
} from "../../extensions/orchestrator/state-machine.ts";
import { loadLedgerView } from "../../extensions/orchestrator/ledgers.ts";
import { appendRecord } from "../../extensions/ledger/store.ts";
import { scratchRoot } from "../helpers.ts";
import {
	budget,
	event,
	experiment,
	gate,
	loopOptions,
	loopState,
	pr,
	review,
	task,
	view,
} from "./orchestrator_helpers.ts";

test("UNINITIALIZED bootstraps and the action carries a state-changing target", () => {
	const action = nextAction(loopState({ state: "UNINITIALIZED" }), view(), loopOptions());
	assert.equal(action.kind, "boot");
	assert.equal(action.to, "SELECT_TASK");
});

test("BOOT re-runs only when BOOT did not complete", () => {
	const action = nextAction(loopState({ state: "BOOT" }), view(), loopOptions());
	assert.equal(action.kind, "boot");
	assert.equal(action.to, "SELECT_TASK");
});

test("STOP flag pauses before any other rule, with the resume command", () => {
	const action = nextAction(loopState({ state: "WORK" }), view({ stopFlag: true, tasks: [task()] }), loopOptions());
	assert.equal(action.kind, "pause");
	assert.match(action.reason ?? "", /STOP flag/);
	assert.match(action.reason ?? "", /cli\.ts resume/);
});

test("DONE is terminal and wins over the STOP flag", () => {
	const action = nextAction(loopState({ state: "DONE" }), view({ stopFlag: true }), loopOptions());
	assert.equal(action.kind, "done");
});

test("PAUSED and BLOCKED return no-action with the recorded reason", () => {
	const paused = nextAction(
		loopState({ state: "PAUSED", paused_from: "WORK", reason: "budget cap" }),
		view(),
		loopOptions(),
	);
	assert.equal(paused.kind, "none");
	assert.match(paused.summary, /PAUSED/);
	const blocked = nextAction(loopState({ state: "BLOCKED", reason: "missing data" }), view(), loopOptions());
	assert.equal(blocked.kind, "none");
	assert.match(blocked.summary, /missing data/);
});

test("budget caps pause with the cap name, the values, and the resume command", () => {
	const caps = { maxSessionsPerDay: 2 };
	const action = nextAction(
		loopState({ state: "WORK" }),
		view({ tasks: [task()], budget: budget({ sessionsToday: 2 }) }),
		loopOptions({ budgets: { ...loopOptions().budgets, ...caps } }),
	);
	assert.equal(action.kind, "pause");
	assert.match(action.reason ?? "", /maxSessionsPerDay cap reached: today's child sessions \(2 ≥ 2\)/);
	assert.match(action.reason ?? "", /resume/);
});

test("SELECT_TASK with no work and mechanical readiness green enters READINESS", () => {
	const action = nextAction(loopState({ state: "SELECT_TASK" }), view(), loopOptions());
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "READINESS");
});

test("LOOP_BACKLOG parsing takes Now/Next items, drops Done, and reports malformed headings", () => {
	const markdown = [
		"# LOOP_BACKLOG — the human's seeded priorities",
		"## Now (P0)",
		"### B-00 — Make the loop self-hosting (precedes B-01/B-03)",
		"### B-01 — Full pipeline run",
		"### not a task heading",
		"## Next (P1)",
		"### **B-10** - Package and docs",
		"## Done",
		"### B-99 — finished item",
	].join("\n");
	const parsed = parseBacklogItems(markdown);
	assert.deepEqual(parsed.items, [
		{ id: "B-00", title: "Make the loop self-hosting (precedes B-01/B-03)" },
		{ id: "B-01", title: "Full pipeline run" },
		{ id: "B-10", title: "Package and docs" },
	]);
	assert.deepEqual(parsed.issues, [
		'unparsed LOOP_BACKLOG.md item heading: "not a task heading" (expected "### B-## — title")',
	]);
});

test("heading drift fails closed instead of reading as no work", () => {
	for (const markdown of [
		"## Now (P0)\n#### B-01 — deeper heading\n",
		"## Now (P0)\n###B-01 — no space after the marks\n",
		"## Now (P0)\n   ### B-01 — indented\n",
		"## Not done yet\n### B-01 — not a Done section\n",
	]) {
		const parsed = parseBacklogItems(markdown);
		assert.deepEqual(parsed.items.map((item) => item.id), ["B-01"], markdown);
	}
	const malformed = parseBacklogItems("## Now (P0)\n### ???\n");
	assert.deepEqual(malformed.items, []);
	assert.equal(malformed.issues.length, 1);
	const action = nextAction(loopState({ state: "SELECT_TASK" }), view({ backlogIssues: malformed.issues }), loopOptions());
	assert.equal(action.kind, "spawn");
	assert.match(action.brief, /format problems/);
	const done = parseBacklogItems("## Done\n### B-99 — finished\n#### B-01 — also finished\n");
	assert.deepEqual(done.items, []);
	assert.deepEqual(done.issues, []);
});

test("a backlog item is claimed only by a live task's origin or its leading title id", () => {
	const items = [
		{ id: "B-00", title: "self-hosting" },
		{ id: "B-01", title: "pipeline" },
		{ id: "B-03", title: "re-audit" },
		{ id: "B-10", title: "docs" },
	];
	const tasks = [
		task({ id: "T-005", status: "open", origin: "PLAN:B-00", title: "B-00: self-hosting (precedes B-01/B-03)" }),
		task({ id: "T-001", status: "blocked", origin: "PLAN:B-01", title: "pipeline" }),
		task({ id: "T-002", status: "rejected", origin: "PLAN:B-03", title: "re-audit" }),
		// Claimed only by the leading title id: removing the title rule must fail this.
		task({ id: "T-003", status: "merged", origin: "GAP:no-backlog-id", title: "B-10: docs" }),
	];
	assert.deepEqual(
		unclaimedBacklogItems(items, tasks).map((item) => item.id),
		["B-01", "B-03"],
		"a merged task still claims its item; a blocked/rejected one does not, and a title claims only its leading id",
	);
});

test("SELECT_TASK with unclaimed LOOP_BACKLOG work spawns the selector instead of entering READINESS", () => {
	const action = nextAction(
		loopState({ state: "SELECT_TASK" }),
		view({ unclaimedBacklog: [{ id: "B-01", title: "Full pipeline run" }] }),
		loopOptions(),
	);
	assert.equal(action.kind, "spawn");
	assert.equal(action.agent, "phd_candidate");
	assert.equal(action.key, "select:1");
	assert.match(action.brief, /B-01 Full pipeline run/);
});

test("loadLedgerView reads LOOP_BACKLOG.md and subtracts the open tasks' claims", () => {
	const root = scratchRoot("vangja-backlog-");
	try {
		fs.writeFileSync(
			path.join(root, "LOOP_BACKLOG.md"),
			["## Now (P0)", "### B-01 — pipeline", "### B-03 — re-audit", "## Done", "### B-00 — merged"].join("\n"),
		);
		appendRecord(
			root,
			"task",
			{
				id: "T-001",
				title: "pipeline",
				origin: "PLAN:B-01",
				priority: "P0",
				objective: "run the pipeline",
				acceptance_criteria: ["a manifest exists"],
				deliverables: ["PROGRESS.md"],
				status: "open",
			},
			{ root, role: "conductor", actor: "test" },
		);
		assert.deepEqual(
			loadLedgerView(root).unclaimedBacklog.map((item) => item.id),
			["B-03"],
			"the claimed and the Done items must not count as remaining work",
		);
	} finally {
		fs.rmSync(root, { recursive: true, force: true });
	}
});

test("SELECT_TASK does not enter READINESS while a P0/P1 task or S0/S1 finding is open", () => {
	const p0 = nextAction(loopState({ state: "SELECT_TASK" }), view({ tasks: [task({ priority: "P0" })] }), loopOptions());
	assert.equal(p0.kind, "bookkeep");
	assert.equal(p0.to, "WORK");
	const s0 = nextAction(
		loopState({ state: "SELECT_TASK" }),
		view({ findings: [{ id: "F-001", severity: "S0", status: "verified" }] }),
		loopOptions(),
	);
	assert.equal(s0.kind, "spawn");
	assert.equal(s0.agent, "phd_candidate");
});

test("SELECT_TASK assigns the highest-priority open task and resets the work unit", () => {
	const action = nextAction(
		loopState({ state: "SELECT_TASK", attempt: 3 }),
		view({
			tasks: [
				task({ id: "T-002", priority: "P3" }),
				task({ id: "T-001", priority: "P1" }),
			],
		}),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "WORK");
	assert.equal(action.task_id, "T-001");
	assert.deepEqual(action.effects, [
		{ type: "set_task", task_id: "T-001", attempt: 0 },
		{ type: "reset_failures" },
	]);
});

test("WORK without a task returns to SELECT_TASK", () => {
	const action = nextAction(loopState({ state: "WORK", task_id: null }), view(), loopOptions());
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "SELECT_TASK");
});

test("WORK with a blocked task is BLOCKED with the smallest decision", () => {
	const action = nextAction(
		loopState({ state: "WORK", task_id: "T-001" }),
		view({ tasks: [task({ status: "blocked" })] }),
		loopOptions(),
	);
	assert.equal(action.kind, "block");
	assert.match(action.question ?? "", /resolve the blocker/);
});

test("WORK with an open PR or review status moves to REVIEW", () => {
	const withPr = nextAction(
		loopState({ state: "WORK", task_id: "T-001" }),
		view({ tasks: [task({ status: "in_progress" })], prs: [pr()] }),
		loopOptions(),
	);
	assert.equal(withPr.kind, "bookkeep");
	assert.equal(withPr.to, "REVIEW");
	assert.equal(withPr.pr_id, "PR-001");
	const marked = nextAction(
		loopState({ state: "WORK", task_id: "T-001" }),
		view({ tasks: [task({ status: "review" })] }),
		loopOptions(),
	);
	assert.equal(marked.to, "REVIEW");
});

test("WORK with an open PR whose latest review requested changes spawns the fix agent", () => {
	const action = nextAction(
		loopState({ state: "WORK", task_id: "T-003", pr_id: "PR-003", attempt: 999 }),
		view({
			tasks: [task({ id: "T-003", status: "in_progress" })],
			prs: [pr({ id: "PR-003", task_id: "T-003", status: "review" })],
			reviews: [review({ id: "RV-003", pr_id: "PR-003", decision: "changes_requested" })],
		}),
		loopOptions(),
	);
	assert.equal(action.kind, "spawn");
	assert.equal(action.agent, "phd_candidate");
	assert.equal(action.key, "work:T-003:1000");
	assert.equal(action.attempt, 1000);
	assert.notEqual(action.to, "REVIEW");
});

test("WORK with an open PR whose latest review accepted still moves to REVIEW", () => {
	const action = nextAction(
		loopState({ state: "WORK", task_id: "T-001" }),
		view({
			tasks: [task({ status: "in_progress" })],
			prs: [pr()],
			reviews: [review({ decision: "accept" })],
		}),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "REVIEW");
	assert.equal(action.pr_id, "PR-001");
});

test("WORK supervises the newest open PR, not the older one whose review requested changes", () => {
	const action = nextAction(
		loopState({ state: "WORK", task_id: "T-003", pr_id: "PR-003", attempt: 1001 }),
		view({
			tasks: [task({ id: "T-003", status: "in_progress" })],
			prs: [
				pr({ id: "PR-003", task_id: "T-003", status: "open", head_sha: "a".repeat(40) }),
				pr({ id: "PR-004", task_id: "T-003", status: "open", head_sha: "c".repeat(40) }),
			],
			reviews: [review({ id: "RV-003", pr_id: "PR-003", decision: "changes_requested" })],
		}),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "REVIEW");
	assert.equal(action.pr_id, "PR-004");
});

test("WORK returns to REVIEW after the fix attempt for changes_requested completes", () => {
	const base = {
		tasks: [task({ id: "T-003", status: "in_progress" })],
		prs: [pr({ id: "PR-003", task_id: "T-003", status: "review" })],
		reviews: [review({ id: "RV-003", pr_id: "PR-003", decision: "changes_requested" })],
	};
	const completed = nextAction(
		loopState({ state: "WORK", task_id: "T-003", pr_id: "PR-003", attempt: 1000 }),
		view({
			...base,
			events: [event({ action_key: "work:T-003:1000", action_phase: "complete", exit_state: "ok" })],
		}),
		loopOptions(),
	);
	assert.equal(completed.kind, "bookkeep");
	assert.equal(completed.to, "REVIEW");
	assert.equal(completed.pr_id, "PR-003");

	const failed = nextAction(
		loopState({ state: "WORK", task_id: "T-003", pr_id: "PR-003", attempt: 1000 }),
		view({
			...base,
			events: [event({ action_key: "work:T-003:1000", action_phase: "complete", exit_state: "failed" })],
		}),
		loopOptions(),
	);
	assert.equal(failed.kind, "spawn");
	assert.equal(failed.key, "work:T-003:1001");
});

test("REVIEW changes_requested returns to WORK with a bumped attempt, and WORK then spawns", () => {
	const prs = [pr({ id: "PR-003", task_id: "T-003", status: "review" })];
	const reviews = [review({ id: "RV-003", pr_id: "PR-003", decision: "changes_requested" })];
	const changes = nextAction(
		loopState({ state: "REVIEW", task_id: "T-003", pr_id: "PR-003", attempt: 999 }),
		view({ tasks: [task({ id: "T-003", status: "review" })], prs, reviews }),
		loopOptions(),
	);
	assert.equal(changes.kind, "bookkeep");
	assert.equal(changes.to, "WORK");
	assert.ok(changes.effects.some((effect) => effect.type === "bump_attempt"));

	const afterBounce = nextAction(
		loopState({ state: "WORK", task_id: "T-003", pr_id: "PR-003", attempt: 1000 }),
		view({ tasks: [task({ id: "T-003", status: "in_progress" })], prs, reviews }),
		loopOptions(),
	);
	assert.equal(afterBounce.kind, "spawn");
	assert.equal(afterBounce.key, "work:T-003:1001");
});

test("WORK with an active experiment waits for the collector", () => {
	const action = nextAction(
		loopState({ state: "WORK", task_id: "T-001" }),
		view({ tasks: [task({ status: "in_progress" })], experiments: [experiment()] }),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "WAITING_HPC");
	assert.deepEqual(action.effects, [{ type: "set_experiment", experiment_id: "E-0001", attempt: 1 }]);
});

test("entering and leaving an experiment never moves the loop attempt backwards", () => {
	const enter = nextAction(
		loopState({ state: "WORK", task_id: "T-001", attempt: 5 }),
		view({ tasks: [task({ status: "in_progress" })], experiments: [experiment({ status: "running", attempt: 1 })] }),
		loopOptions(),
	);
	assert.deepEqual(
		enter.effects.find((effect) => effect.type === "set_experiment"),
		{ type: "set_experiment", experiment_id: "E-0001", attempt: 5 },
	);

	const leave = nextAction(
		loopState({ state: "WAITING_HPC", task_id: "T-001", attempt: 5 }),
		view({ experiments: [experiment({ status: "collected", attempt: 1 })] }),
		loopOptions(),
	);
	assert.equal(leave.to, "WORK");
	assert.deepEqual(
		leave.effects.find((effect) => effect.type === "set_experiment"),
		{ type: "set_experiment", experiment_id: null, attempt: 5 },
	);
	assert.ok(leave.effects.some((effect) => effect.type === "bump_attempt"));
});

test("WORK spawns phd_candidate with a keyed, attempt-numbered action", () => {
	const before = nextAction(
		loopState({ state: "WORK", task_id: "T-001", attempt: 0 }),
		view({ tasks: [task({ status: "in_progress" })] }),
		loopOptions(),
	);
	assert.equal(before.kind, "spawn");
	assert.equal(before.agent, "phd_candidate");
	assert.equal(before.key, "work:T-001:1");
	assert.equal(before.attempt, 1);
	assert.match(before.brief, /T-001/);
	// After one completed work unit the key moves on: no replay of a finished action.
	const after = nextAction(
		loopState({ state: "WORK", task_id: "T-001", attempt: 2 }),
		view({
			tasks: [task({ status: "in_progress" })],
			events: [event({ action_key: "work:T-001:1", action_phase: "complete" })],
		}),
		loopOptions(),
	);
	assert.equal(after.key, "work:T-001:3");
	assert.equal(completions(after === null ? [] : [event({ action_key: "work:T-001:1", action_phase: "complete" })], "work:"), 1);
});

test("WAITING_HPC returns to WORK when no experiment is unfinished, else gives the collector a pass", () => {
	const back = nextAction(loopState({ state: "WAITING_HPC" }), view(), loopOptions());
	assert.equal(back.kind, "bookkeep");
	assert.equal(back.to, "WORK");
	const collect = nextAction(
		loopState({ state: "WAITING_HPC", task_id: "T-001" }),
		view({ experiments: [experiment({ status: "running", attempt: 2, job_id: "900001" })] }),
		loopOptions(),
	);
	assert.equal(collect.kind, "spawn");
	assert.equal(collect.agent, "collector");
	assert.equal(collect.key, "collect:E-0001:a2:running");
});

test("a local action keys on the experiment attempt, not the loop attempt", () => {
	const action = nextAction(
		loopState({ state: "WAITING_HPC", task_id: "T-001", experiment_id: "E-0001", attempt: 1 }),
		view({ experiments: [experiment({ status: "running", attempt: 2 })] }),
		loopOptions({ hpcEnabled: false, localJobExists: false }),
	);
	assert.equal(action.kind, "local");
	assert.equal(action.op, "submit");
	assert.equal(action.key, "local:submit:E-0001:a2");
});

test("REVIEW re-spawns the supervisor when changes_requested predates the current PR head", () => {
	const base = {
		tasks: [task({ status: "review" })],
		prs: [pr({ status: "review", head_sha: "e".repeat(40) })],
	};
	const stale = nextAction(
		loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001", attempt: 13 }),
		view({
			...base,
			reviews: [
				review({
					id: "RV-017",
					decision: "changes_requested",
					target_head_sha: "f".repeat(40),
				}),
			],
		}),
		loopOptions(),
	);
	assert.equal(stale.kind, "spawn");
	assert.equal(stale.agent, "supervisor");
	assert.equal(stale.key, "review:PR-001:14");

	const current = nextAction(
		loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001", attempt: 13 }),
		view({
			...base,
			reviews: [
				review({
					id: "RV-017",
					decision: "changes_requested",
					target_head_sha: "e".repeat(40),
				}),
			],
		}),
		loopOptions(),
	);
	assert.equal(current.kind, "bookkeep");
	assert.equal(current.to, "WORK");
	assert.ok(current.effects.some((effect) => effect.type === "bump_attempt"));
});

test("REVIEW decisions: accept → MERGE, changes → WORK, reject → SELECT_TASK, none → supervisor", () => {
	const base = { tasks: [task({ status: "review" })], prs: [pr({ status: "review" })] };
	const accept = nextAction(loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001" }), view({ ...base, reviews: [review()] }), loopOptions());
	assert.equal(accept.kind, "bookkeep");
	assert.equal(accept.to, "MERGE");
	assert.equal(accept.pr_id, "PR-001");

	const changes = nextAction(
		loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001" }),
		view({ ...base, reviews: [review({ decision: "changes_requested" })] }),
		loopOptions(),
	);
	assert.equal(changes.kind, "bookkeep");
	assert.equal(changes.to, "WORK");
	assert.ok(changes.effects.some((effect) => effect.type === "bump_attempt"));

	const reject = nextAction(
		loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001" }),
		view({ ...base, reviews: [review({ decision: "reject" })] }),
		loopOptions(),
	);
	assert.equal(reject.to, "SELECT_TASK");
	assert.ok(reject.effects.some((effect) => effect.type === "task_status" && effect.status === "rejected"));

	const noReview = nextAction(
		loopState({ state: "REVIEW", task_id: "T-001", pr_id: "PR-001" }),
		view(base),
		loopOptions(),
	);
	assert.equal(noReview.kind, "spawn");
	assert.equal(noReview.agent, "supervisor");
	assert.equal(noReview.key, "review:PR-001:1");

	const noPr = nextAction(loopState({ state: "REVIEW", task_id: "T-001" }), view({ tasks: [task({ status: "review" })] }), loopOptions());
	assert.equal(noPr.kind, "bookkeep");
	assert.equal(noPr.to, "WORK");
});

test("MERGE opens the human gate, waits on it, resumes after approval, and unblocks on rejection", () => {
	const state = loopState({ state: "MERGE", task_id: "T-001", pr_id: "PR-001" });
	const base = { tasks: [task({ status: "review" })], prs: [pr({ status: "review" })], reviews: [review()] };

	const open = nextAction(state, view(base), loopOptions({ requireHumanMerge: true }));
	assert.equal(open.kind, "gate");
	assert.equal(open.gate, "merge");
	assert.equal(open.pr_id, "PR-001");

	const pending = nextAction(state, view({ ...base, gates: [gate()] }), loopOptions({ requireHumanMerge: true }));
	assert.equal(pending.kind, "none");
	assert.match(pending.summary, /waiting for human gate G-001/);
	assert.equal(pending.waiting_on_gate, "G-001");

	const approved = nextAction(
		state,
		view({ ...base, gates: [gate({ status: "approved" })] }),
		loopOptions({ requireHumanMerge: true }),
	);
	assert.equal(approved.kind, "merge");
	assert.equal(approved.pr_id, "PR-001");
	assert.equal(approved.review_id, "RV-001");
	assert.equal(approved.to, "POST_MERGE");

	const rejected = nextAction(
		state,
		view({ ...base, gates: [gate({ status: "rejected", note: "tests were not re-run" })] }),
		loopOptions({ requireHumanMerge: true }),
	);
	assert.equal(rejected.kind, "bookkeep");
	assert.equal(rejected.to, "WORK");
	assert.match(rejected.reason, /tests were not re-run/);

	const noHumanGate = nextAction(state, view(base), loopOptions({ requireHumanMerge: false }));
	assert.equal(noHumanGate.kind, "merge");
	assert.equal(noHumanGate.to, "POST_MERGE");

	const paper = nextAction(
		state,
		view({ ...base, prs: [pr({ status: "review", kind: "paper" })] }),
		loopOptions({ requireHumanMerge: false }),
	);
	assert.equal(paper.kind, "merge");
	assert.equal(paper.to, "AUDIT");
});

test("MERGE without an accepted review returns to REVIEW", () => {
	const action = nextAction(
		loopState({ state: "MERGE", task_id: "T-001", pr_id: "PR-001" }),
		view({ tasks: [task({ status: "review" })], prs: [pr({ status: "review" })] }),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "REVIEW");
});

test("POST_MERGE closes the task and returns to SELECT_TASK", () => {
	const action = nextAction(
		loopState({ state: "POST_MERGE", task_id: "T-001", pr_id: "PR-001" }),
		view({ tasks: [task({ status: "review" })], prs: [pr({ status: "merged" })] }),
		loopOptions(),
	);
	assert.equal(action.kind, "bookkeep");
	assert.equal(action.to, "SELECT_TASK");
	assert.deepEqual(action.effects, [
		{ type: "task_status", task_id: "T-001", status: "merged", evidence: "PR-001 merged into update_pymc at " + "a".repeat(40) },
		{ type: "clear_pr" },
	]);
});

test("a READINESS.json on disk is what fires the pass/fail transition", () => {
	const root = scratchRoot("vangja-readiness-");
	try {
		const file = path.join(root, ".pi", "state", "READINESS.json");
		fs.writeFileSync(file, JSON.stringify({ pass: true, reason: "rubric met" }));
		const pass = nextAction(loopState({ state: "READINESS" }), loadLedgerView(root), loopOptions());
		assert.equal(pass.kind, "bookkeep");
		assert.equal(pass.to, "PAPER");
		fs.writeFileSync(file, JSON.stringify({ pass: false, reason: "confirmation missing" }));
		const fail = nextAction(loopState({ state: "READINESS" }), loadLedgerView(root), loopOptions());
		assert.equal(fail.kind, "bookkeep");
		assert.equal(fail.to, "PAUSED");
	} finally {
		fs.rmSync(root, { recursive: true, force: true });
	}
});

test("READINESS passes to PAPER, pauses on failure instead of looping, otherwise spawns the supervisor", () => {
	const pass = nextAction(
		loopState({ state: "READINESS" }),
		view({ readiness: { pass: true, reason: "all criteria met" } }),
		loopOptions(),
	);
	assert.equal(pass.kind, "bookkeep");
	assert.equal(pass.to, "PAPER");
	// The verdict is consumed once: a stale READINESS.json must not be re-read on
	// the next entry (that livelocks SELECT_TASK ↔ READINESS).
	assert.deepEqual(pass.kind === "bookkeep" ? pass.effects : [], [{ type: "archive_readiness" }]);
	const fail = nextAction(
		loopState({ state: "READINESS" }),
		view({ readiness: { pass: false, reason: "confirmation runs missing" } }),
		loopOptions(),
	);
	assert.equal(fail.kind, "bookkeep");
	assert.equal(fail.to, "PAUSED");
	assert.match(fail.kind === "bookkeep" ? fail.reason : "", /paused for human decision/);
	assert.deepEqual(fail.kind === "bookkeep" ? fail.effects : [], [{ type: "archive_readiness" }]);
	const spawn = nextAction(loopState({ state: "READINESS" }), view(), loopOptions());
	assert.equal(spawn.kind, "spawn");
	assert.equal(spawn.agent, "supervisor");
	assert.equal(spawn.key, "readiness:1");
});

test("PAPER spawns the writer, then supervises its PR, then merges and audits", () => {
	const write = nextAction(loopState({ state: "PAPER", attempt: 0 }), view(), loopOptions());
	assert.equal(write.kind, "spawn");
	assert.equal(write.agent, "phd_candidate");
	assert.equal(write.key, "paper:1");

	const paperPr = pr({ kind: "paper", task_id: "PAPER" });
	const supervise = nextAction(loopState({ state: "PAPER" }), view({ prs: [paperPr] }), loopOptions());
	assert.equal(supervise.kind, "bookkeep");
	assert.equal(supervise.to, "PAPER_REVIEW");
	assert.equal(supervise.pr_id, "PR-001");

	const accepted = nextAction(
		loopState({ state: "PAPER_REVIEW", pr_id: "PR-001" }),
		view({ prs: [paperPr], reviews: [review()] }),
		loopOptions(),
	);
	assert.equal(accepted.kind, "bookkeep");
	assert.equal(accepted.to, "MERGE");

	const changes = nextAction(
		loopState({ state: "PAPER_REVIEW", pr_id: "PR-001" }),
		view({ prs: [paperPr], reviews: [review({ decision: "changes_requested" })] }),
		loopOptions(),
	);
	assert.equal(changes.to, "PAPER");

	const spawn = nextAction(loopState({ state: "PAPER_REVIEW", pr_id: "PR-001" }), view({ prs: [paperPr] }), loopOptions());
	assert.equal(spawn.kind, "spawn");
	assert.equal(spawn.agent, "supervisor");
});

test("PAPER_REVIEW changes_requested returns to PAPER and revision spawns instead of looping", () => {
	const paperPr = pr({ kind: "paper", task_id: "PAPER" });
	const pendingRevision = nextAction(
		loopState({ state: "PAPER", attempt: 11 }),
		view({ prs: [paperPr], reviews: [review({ decision: "changes_requested" })] }),
		loopOptions(),
	);
	assert.equal(pendingRevision.kind, "spawn");
	assert.equal(pendingRevision.agent, "phd_candidate");
	assert.equal(pendingRevision.key, "paper:12");
	const revisionDone = nextAction(
		loopState({ state: "PAPER", attempt: 12 }),
		view({
			prs: [paperPr],
			reviews: [review({ decision: "changes_requested" })],
			events: [event({ action_key: "paper:12", action_phase: "complete", exit_state: "ok" })],
		}),
		loopOptions(),
	);
	assert.equal(revisionDone.kind, "bookkeep");
	assert.equal(revisionDone.to, "PAPER_REVIEW");
});

test("PAPER supervises the newest open paper PR over an older changes_requested duplicate", () => {
	const oldPr = pr({ id: "PR-001", kind: "paper", status: "open", head_sha: "a".repeat(40) });
	const newPr = pr({ id: "PR-002", kind: "paper", status: "open", head_sha: "b".repeat(40) });
	const oldReview = review({ id: "RV-001", pr_id: "PR-001", decision: "changes_requested" });
	const supervise = nextAction(
		loopState({ state: "PAPER", attempt: 1010 }),
		view({ prs: [oldPr, newPr], reviews: [oldReview] }),
		loopOptions(),
	);
	assert.equal(supervise.kind, "bookkeep");
	assert.equal(supervise.to, "PAPER_REVIEW");
	assert.equal(supervise.pr_id, "PR-002");
	const accepted = nextAction(
		loopState({ state: "PAPER_REVIEW", pr_id: "PR-002", attempt: 1010 }),
		view({
			prs: [oldPr, newPr],
			reviews: [oldReview, review({ id: "RV-002", pr_id: "PR-002", decision: "accept" })],
		}),
		loopOptions(),
	);
	assert.equal(accepted.kind, "bookkeep");
	assert.equal(accepted.to, "MERGE");
	assert.equal(accepted.pr_id, "PR-002");
});

test("PAPER_REVIEW ignores a stale changes_requested review and spawns a fresh supervisor", () => {
	const paperPr = pr({ id: "PR-001", kind: "paper", status: "open", head_sha: "b".repeat(40) });
	const staleReview = review({
		id: "RV-001",
		pr_id: "PR-001",
		decision: "changes_requested",
		target_head_sha: "a".repeat(40),
	});
	const action = nextAction(
		loopState({ state: "PAPER_REVIEW", pr_id: "PR-001", attempt: 12 }),
		view({ prs: [paperPr], reviews: [staleReview] }),
		loopOptions(),
	);
	assert.equal(action.kind, "spawn");
	assert.equal(action.agent, "supervisor");
	assert.equal(action.key, "paper-review:PR-001:13");
});

test("AUDIT stops at the cycle cap and spawns the agent that owns the current phase", () => {
	// The first AUDIT step (no AUDIT.json yet) is the deterministic gate phase —
	// plan/07_AUDIT_HARNESS.md §8 requires gates before any finder.
	const first = nextAction(loopState({ state: "AUDIT", attempt: 0 }), view(), loopOptions());
	assert.equal(first.kind, "spawn");
	assert.equal(first.agent, "supervisor");
	assert.equal(first.key, "audit:1:gates:1");
	assert.match((first as { brief: string }).brief, /run_gates/);

	const capped = nextAction(
		loopState({ state: "AUDIT" }),
		view({ audit: { cycle: 6, phase: "find", complete: false } }),
		loopOptions({ budgets: { ...loopOptions().budgets, maxAuditCycles: 5 } }),
	);
	assert.equal(capped.kind, "block");
	assert.match(capped.reason, /maxAuditCycles=5/);
	// S6 contract: gates → find → verify → synthesise → adjudicate, each phase
	// spawned to the agent that owns it (the S4 contract spawned the finder for
	// every phase; that was the placeholder this stage replaces).
	const phases: Array<[string, string]> = [
		["find", "audit_finder"],
		["verify", "audit_verifier"],
		["synthesise", "audit_synthesizer"],
		["adjudicate", "audit_adjudicator"],
		["gates", "supervisor"],
	];
	for (const [phase, agent] of phases) {
		const running = nextAction(
			loopState({ state: "AUDIT" }),
			view({ audit: { cycle: 2, phase, complete: false } }),
			loopOptions(),
		);
		assert.equal(running.kind, "spawn", phase);
		assert.equal(running.agent, agent, phase);
		assert.equal(running.key, `audit:2:${phase}:1`);
	}
	const complete = nextAction(
		loopState({ state: "AUDIT" }),
		view({ audit: { cycle: 2, phase: "adjudicate", complete: true } }),
		loopOptions(),
	);
	assert.equal(complete.kind, "bookkeep");
	assert.equal(complete.to, "DECIDE");
});

test("DECIDE applies the decision rule: more work, DONE sign-off, or a waiting gate", () => {
	const more = nextAction(
		loopState({ state: "DECIDE" }),
		view({ decision: { done: false, grade: "weak reject", reason: "S1 open" } }),
		loopOptions(),
	);
	assert.equal(more.kind, "bookkeep");
	assert.equal(more.to, "SELECT_TASK");
	const spawn = nextAction(loopState({ state: "DECIDE" }), view(), loopOptions());
	assert.equal(spawn.kind, "spawn");
	assert.equal(spawn.agent, "supervisor");
	assert.equal(spawn.key, "decide:1");
	const openGate = nextAction(
		loopState({ state: "DECIDE" }),
		view({ decision: { done: true, grade: "accept" } }),
		loopOptions(),
	);
	assert.equal(openGate.kind, "gate");
	assert.equal(openGate.gate, "submission");
	const waiting = nextAction(
		loopState({ state: "DECIDE" }),
		view({ decision: { done: true, grade: "accept" }, gates: [gate({ gate: "submission", pr_id: undefined })] }),
		loopOptions(),
	);
	assert.equal(waiting.kind, "none");
	assert.match(waiting.summary, /submission/);
	const done = nextAction(
		loopState({ state: "DECIDE" }),
		view({
			decision: { done: true, grade: "accept" },
			gates: [gate({ gate: "submission", status: "approved", pr_id: undefined })],
		}),
		loopOptions(),
	);
	assert.equal(done.kind, "done");
	const rejected = nextAction(
		loopState({ state: "DECIDE" }),
		view({
			decision: { done: true, grade: "accept" },
			gates: [gate({ gate: "submission", status: "rejected", note: "not ready", pr_id: undefined })],
		}),
		loopOptions(),
	);
	assert.equal(rejected.kind, "bookkeep");
	assert.equal(rejected.to, "SELECT_TASK");
});

test("readinessCriteria reports the mechanical blockers it can check", () => {
	const clean = readinessCriteria(view());
	assert.equal(clean.green, true);
	const withP1 = readinessCriteria(view({ tasks: [task({ priority: "P1", status: "open" })] }));
	assert.equal(withP1.green, false);
	assert.match(withP1.blockers.join(" "), /T-001/);
	const waived = readinessCriteria(
		view({
			findings: [{ id: "F-001", severity: "S0", status: "verified" }],
			waivers: [{ gate: "finding:F-001", reason: "superseded by a later fix" }],
		}),
	);
	assert.equal(waived.green, true);
	const refuted = readinessCriteria(view({ findings: [{ id: "F-002", severity: "S1", status: "refuted" }] }));
	assert.equal(refuted.green, true);
});

test("the ledger's own kind field does not hide the PR type (pr_kind)", () => {
	// Regression: `appendRecord` owns `kind` (always the literal "pr"), so a PR
	// written through the ledger used to lose its work/paper type and the loop
	// could never reach AUDIT.
	const root = scratchRoot("vangja-pr-kind-");
	const ctx = { root, role: "phd_candidate" as const, actor: "test" };
	const base = {
		branch: "paper/paper-update",
		head_sha: "a".repeat(40),
		base_sha: "b".repeat(40),
		summary: "paper PR",
		artifacts: [],
		tests: [],
		claims: [],
		hpc_jobs: [],
		status: "open",
	};
	const paper = appendRecord(root, "pr", { ...base, task_id: "PAPER", pr_kind: "paper" }, ctx);
	const work = appendRecord(root, "pr", { ...base, task_id: "T-001", pr_kind: "work" }, ctx);
	assert.equal(paper.kind, "pr", "the ledger keeps its discriminator");
	const loaded = loadLedgerView(root).prs;
	assert.equal(loaded.find((entry) => entry.id === paper.id)?.kind, "paper");
	assert.equal(loaded.find((entry) => entry.id === work.id)?.kind, "work");

	// The merge routes a paper PR into AUDIT and a work PR into POST_MERGE.
	const reviews = [review({ id: "RV-001", pr_id: String(paper.id) }), review({ id: "RV-002", pr_id: String(work.id) })];
	const noGate = loopOptions({ requireHumanMerge: false });
	const paperMerge = nextAction(loopState({ state: "MERGE", pr_id: String(paper.id) }), view({ prs: loaded, reviews }), noGate);
	assert.equal(paperMerge.kind, "merge");
	assert.equal(paperMerge.kind === "merge" ? paperMerge.to : null, "AUDIT");
	const workMerge = nextAction(loopState({ state: "MERGE", pr_id: String(work.id) }), view({ prs: loaded, reviews }), noGate);
	assert.equal(workMerge.kind, "merge");
	assert.equal(workMerge.kind === "merge" ? workMerge.to : null, "POST_MERGE");

	// Hand-written fixtures that still use `kind` keep working.
	const legacy = latestPrs([{ id: "PR-003", seq: 1, kind: "paper", task_id: "PAPER", status: "open", branch: "p", head_sha: "a", base_sha: "b", summary: "s" }]);
	assert.equal(legacy[0].kind, "paper");
});

test("nextAction is pure: same snapshot in, same action out, snapshot not mutated", () => {
	const snapshot = view({
		tasks: [task({ status: "in_progress" })],
		budget: budget({ sessionsToday: 1 }),
		events: [event({ action_key: "work:T-001:1", action_phase: "complete" })],
	});
	const before = JSON.stringify(snapshot);
	const first = nextAction(loopState({ state: "WORK", task_id: "T-001", attempt: 1 }), snapshot, loopOptions());
	const second = nextAction(loopState({ state: "WORK", task_id: "T-001", attempt: 1 }), snapshot, loopOptions());
	assert.deepEqual(first, second);
	assert.equal(JSON.stringify(snapshot), before);
	assert.equal(describeAction(first), `spawn state=WORK key=work:T-001:2 agent=phd_candidate attempt=2`);
});

test("every rule has a distinct id and the table ends with the fallback", async () => {
	const { RULES } = await import("../../extensions/orchestrator/state-machine.ts");
	const ids = RULES.map((rule) => rule.id);
	assert.equal(new Set(ids).size, ids.length);
	assert.equal(ids[ids.length - 1], "fallback");
	// One rule per state that can act, so a new state is a visible table change.
	for (const state of ["SELECT_TASK", "WORK", "WAITING_HPC", "REVIEW", "MERGE", "POST_MERGE", "READINESS", "PAPER", "PAPER_REVIEW", "AUDIT", "DECIDE"]) {
		assert.ok(ids.some((id) => id.startsWith(state.toLowerCase().replace(/_/g, "-")) || id.includes(state.toLowerCase())), `no rule for ${state}`);
	}
});
