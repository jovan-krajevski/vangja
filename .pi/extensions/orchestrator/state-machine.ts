/**
 * The loop state machine (plan/02_ARCHITECTURE.md §2).
 *
 * `nextAction(state, ledgers, options)` is a **pure function**: it reads a
 * snapshot and returns the single next `Action`. No I/O, no clocks, no spawning —
 * so the whole transition table is testable with hand-built snapshots, and the
 * headless CLI, the TUI commands, and the tests cannot diverge.
 *
 * Contract (plan/05_EXTENSIONS_AND_TOOLS.md §2):
 * - one action per step; the action is keyed by `(state, task_id, attempt)` plus
 *   the entity it belongs to;
 * - the executor records a completion event for a key; a replayed key is a no-op;
 * - actions never "look ahead": a spawn leaves the state unchanged, the *next*
 *   step re-reads the ledgers (which the child just wrote) and transitions.
 *
 * Coverage: BOOT, SELECT_TASK, WORK, WAITING_HPC, REVIEW, MERGE, POST_MERGE,
 * READINESS, PAPER, PAPER_REVIEW, AUDIT, DECIDE, PAUSED, BLOCKED, DONE, budget
 * stops, human gates, and the WAITING_HPC sub-state of WORK.
 */

import { ACTIVE_EXPERIMENT_STATUSES, projectLatest } from "../../lib/records.ts";
import type { BudgetConfig } from "../../lib/config.ts";
import type { LoopState, LoopStateName } from "../../lib/state.ts";
import { decideRetry, isTerminalExperimentStatus, type RetryDecision } from "../hpc/retry.ts";
import type { LocalStatus } from "../local/runner.ts";
import { budgetViolationReason, budgetViolations, resumeCommand, type BudgetSnapshot } from "./budget.ts";
import { auditAgentForPhase } from "./audit.ts";

// ---------------------------------------------------------------------------
// Snapshot types (the read-only input to the pure function)
// ---------------------------------------------------------------------------

export interface TaskView {
	id: string;
	title: string;
	priority: string;
	status: string;
	origin: string;
}

/** One `### B-### — title` item in the human's LOOP_BACKLOG.md. */
export interface BacklogItemView {
	id: string;
	title: string;
}

export interface PrView {
	id: string;
	task_id: string;
	status: string;
	branch: string;
	head_sha: string;
	base_sha: string;
	/** "work" (default) or "paper": decides whether MERGE goes to POST_MERGE or AUDIT. */
	kind: string;
	summary: string;
}

export interface ReviewView {
	id: string;
	pr_id: string;
	decision: string;
	actor: string;
	/** Head SHA the review actually examined; absent on legacy records. */
	target_head_sha?: string;
}

export interface ExperimentView {
	id: string;
	status: string;
	attempt: number;
	task_id: string;
	/** Current SLURM job id, or null before submission. */
	job_id?: string | null;
	/** Per-attempt checkpoint progress snapshots appended by the collector. */
	progressHistory?: Array<{ attempt: number; completed: number }>;
	memoryDoubled?: boolean;
	memoryGb?: number | null;
	/** `resources.partitionMemGbLimit`; null means unknown (never guessed). */
	partitionMemGbLimit?: number | null;
	/** Last classified sacct state. */
	lastState?: string | null;
	exitCode?: number | null;
	stderrTail?: string | null;
	missingOutputs?: string[];
	checkpointsFetched?: boolean;
	resourcesKind?: string | null;
}

export interface GateView {
	id: string;
	gate: string;
	status: string;
	note: string;
	pr_id?: string;
	task_id?: string;
}

export interface EventView {
	seq: number;
	ts: string;
	actor: string;
	summary: string;
	action_key?: string;
	action_phase?: "start" | "complete" | string;
	exit_state?: string;
	from?: string;
	to?: string;
	experiment_id?: string;
	heartbeat?: boolean;
	hpc_disabled?: boolean;
	hpc_op?: string;
	hpc_ok?: boolean;
	hpc_missing?: string[];
}

export interface FindingView {
	id: string;
	severity: string;
	status: string;
}

export interface WaiverView {
	id?: string;
	gate: string;
	reason: string;
}

export interface ReadinessView {
	pass: boolean;
	reason: string;
}

export interface DecisionView {
	done: boolean;
	grade?: string;
	reason?: string;
}

export interface AuditView {
	/** 1-based cycle currently being run. */
	cycle: number;
	/** True when the S6 pipeline has finished all four phases for this cycle. */
	complete: boolean;
	/** Current phase when incomplete: find | verify | synthesise | adjudicate. */
	phase: string;
}

export interface LedgerView {
	tasks: TaskView[];
	prs: PrView[];
	reviews: ReviewView[];
	experiments: ExperimentView[];
	gates: GateView[];
	events: EventView[];
	findings: FindingView[];
	waivers: WaiverView[];
	/** LOOP_BACKLOG.md items no live task claims (see parseBacklogItems). */
	unclaimedBacklog: BacklogItemView[];
	/** Malformed LOOP_BACKLOG.md headings: a blocker, never silently ignored. */
	backlogIssues: string[];
	budget: BudgetSnapshot;
	readiness: ReadinessView | null;
	decision: DecisionView | null;
	audit: AuditView | null;
	stopFlag: boolean;
	/** Set during BOOT: the recorded base SHA and whether the checkout is clean. */
	baseSha: string | null;
	repoClean: boolean;
}

export interface LoopOptions {
	requireHumanMerge: boolean;
	/** Branch the run merges into (resolved at BOOT or from before the field existed). */
	baseBranch?: string;
	budgets: BudgetConfig;
	sandbox?: string;
	/** False when `.pi/config/hpc.json` has an empty host: the experiment runs locally from WAITING_HPC. */
	hpcEnabled?: boolean;
	/** Set when the HPC config is present but invalid; the loop blocks instead of guessing. */
	hpcError?: string | null;
	/** Collector poll budget (`.pi/config/hpc.json` maxPolls). */
	maxPolls?: number;
	/** Requeue cap (`.pi/config/hpc.json` maxAttemptsPerExperiment). */
	maxAttempts?: number;
	/** Snapshot of the local job for the active experiment (HPC-disabled mode). */
	localStatus?: LocalStatus | null;
	/** True when a local job record exists (even if the process already ended). */
	localJobExists?: boolean;
	/** Local watchdog settings from project.json → compute. */
	compute?: { pollSeconds: number; noProgressMinutes: number; wallClockHours: number; device: string };
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

export type ActionKind =
	| "boot"
	| "spawn"
	| "bookkeep"
	| "gate"
	| "merge"
	| "pause"
	| "block"
	| "hpc"
	| "local"
	| "none"
	| "done";

export type HumanGateKind = "merge" | "confirmation" | "audit" | "submission" | "enqueue";

export type BookkeepEffect =
	| { type: "task_status"; task_id: string; status: string; evidence: string }
	| { type: "set_task"; task_id: string | null; attempt: number }
	| { type: "set_experiment"; experiment_id: string | null; attempt: number }
	| { type: "bump_attempt" }
	| { type: "reset_failures" }
	| { type: "clear_pr" }
	| { type: "archive_readiness" }
	| { type: "hpc_disabled"; experiment_id: string; reason: string }
	| { type: "local_fallback"; experiment_id: string; reason: string }
	| { type: "experiment_status"; experiment_id: string; status: string; evidence: string }
	| { type: "enqueue_task"; task: Record<string, unknown> };

export interface ActionBase {
	kind: ActionKind;
	/** The state this action runs in. */
	state: LoopStateName;
	/** Idempotency key; recorded in the completion event. */
	key: string;
	summary: string;
	task_id?: string | null;
	pr_id?: string | null;
	experiment_id?: string | null;
	attempt?: number;
}

export interface BootAction extends ActionBase {
	kind: "boot";
	to: LoopStateName;
}

export interface SpawnAction extends ActionBase {
	kind: "spawn";
	/** Primary agent (or audit agent) from `.pi/config/agents.json`. */
	agent: string;
	/** The brief the child receives as its user message. */
	brief: string;
	/** Files the brief names, echoed into the event for traceability. */
	evidence: string[];
}

export interface BookkeepAction extends ActionBase {
	kind: "bookkeep";
	to: LoopStateName;
	effects: BookkeepEffect[];
	reason: string;
}

export interface GateAction extends ActionBase {
	kind: "gate";
	gate: HumanGateKind;
	note: string;
}

export interface MergeAction extends ActionBase {
	kind: "merge";
	pr_id: string;
	review_id: string;
	/** Where the loop goes after a successful merge. */
	to: LoopStateName;
}

export interface PauseAction extends ActionBase {
	kind: "pause";
	reason: string;
}

export interface BlockAction extends ActionBase {
	kind: "block";
	reason: string;
	/** The smallest decision the human must make. */
	question: string;
	/** Effects applied before the loop enters BLOCKED (e.g. failed-final, task). */
	effects?: BookkeepEffect[];
}

/** One HPC side effect performed by the conductor (never by an LLM). */
export interface HpcAction extends ActionBase {
	kind: "hpc";
	op: "submit" | "requeue";
	experiment_id: string;
	reason: string;
	/** Set for the OOM retry (doubled job memory). */
	memoryGb?: number;
}

export interface LocalAction extends ActionBase {
	kind: "local";
	op: "submit" | "fetch" | "cancel" | "resume";
	experiment_id: string;
	reason: string;
	/** Status the experiment takes after a cancel (watchdog: interrupted_clean/timed_out). */
	next_status?: string;
}

export interface NoneAction extends ActionBase {
	kind: "none";
	reason: string;
	/** True when the loop is waiting on a human gate. */
	waiting_on_gate?: string;
	/** Keep `--forever` alive by sleeping this long before the next step. */
	wait_seconds?: number;
}

export interface DoneAction extends ActionBase {
	kind: "done";
	reason: string;
}

export type Action =
	| BootAction
	| SpawnAction
	| BookkeepAction
	| GateAction
	| MergeAction
	| PauseAction
	| BlockAction
	| HpcAction
	| LocalAction
	| NoneAction
	| DoneAction;

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

export function latestTasks(tasks: Array<Record<string, unknown>>): TaskView[] {
	return projectLatest(tasks as Array<{ id?: string; seq: number }>).map((task) => ({
		id: String(task.id ?? ""),
		title: String(task.title ?? ""),
		priority: String(task.priority ?? "P3"),
		status: String(task.status ?? "open"),
		origin: String(task.origin ?? ""),
	}));
}

export function latestPrs(prs: Array<Record<string, unknown>>): PrView[] {
	return projectLatest(prs as Array<{ id?: string; seq: number }>).map((pr) => ({
		id: String(pr.id ?? ""),
		task_id: String(pr.task_id ?? ""),
		status: String(pr.status ?? "open"),
		branch: String(pr.branch ?? ""),
		head_sha: String(pr.head_sha ?? ""),
		base_sha: String(pr.base_sha ?? ""),
		// The ledger's own `kind` is always "pr"; the PR type is `pr_kind`.
		// Legacy records that put "paper" in `kind` (hand-written fixtures) are
		// still honoured, everything else is a work PR.
		kind: pr.pr_kind === "paper" || pr.kind === "paper" ? "paper" : "work",
		summary: String(pr.summary ?? ""),
	}));
}

export function latestReviews(reviews: Array<Record<string, unknown>>): ReviewView[] {
	return projectLatest(reviews as Array<{ id?: string; seq: number }>).map((review) => ({
		id: String(review.id ?? ""),
		pr_id: String(review.pr_id ?? ""),
		decision: String(review.decision ?? ""),
		actor: String(review.actor ?? ""),
		target_head_sha: String((review.target as Record<string, unknown> | undefined)?.head_sha ?? ""),
	}));
}

export function latestExperiments(experiments: Array<Record<string, unknown>>): ExperimentView[] {
	return projectLatest(experiments as Array<{ id?: string; seq: number }>).map((experiment) => {
		const resources = (experiment.resources ?? {}) as Record<string, unknown>;
		const history = Array.isArray(experiment.progressHistory)
			? (experiment.progressHistory as Array<Record<string, unknown>>).map((entry) => ({
					attempt: Number(entry.attempt ?? 0),
					completed: Number(entry.completed ?? 0),
				}))
			: [];
		return {
			id: String(experiment.id ?? ""),
			status: String(experiment.status ?? "draft"),
			attempt: Number(experiment.attempt ?? 0),
			task_id: String(experiment.task_id ?? ""),
			job_id: typeof experiment.job_id === "string" && experiment.job_id !== "" ? experiment.job_id : null,
			progressHistory: history,
			memoryDoubled: experiment.memoryDoubled === true,
			memoryGb: Number.isFinite(Number(resources.memGb)) ? Number(resources.memGb) : null,
			partitionMemGbLimit: Number.isFinite(Number(resources.partitionMemGbLimit))
				? Number(resources.partitionMemGbLimit)
				: null,
			lastState: typeof experiment.lastState === "string" ? experiment.lastState : null,
			exitCode: typeof experiment.exitCode === "number" ? experiment.exitCode : null,
			stderrTail: typeof experiment.stderrTail === "string" ? experiment.stderrTail : null,
			missingOutputs: Array.isArray(experiment.missingOutputs) ? (experiment.missingOutputs as string[]) : [],
			checkpointsFetched: experiment.checkpointsFetched === true,
			resourcesKind: typeof resources.kind === "string" ? resources.kind : null,
		};
	});
}

/** An experiment the loop still owes an outcome: not collected/failed-final/cancelled. */
export function findUnfinishedExperiment(experiments: ExperimentView[]): ExperimentView | null {
	return experiments.find((experiment) => !isTerminalExperimentStatus(experiment.status)) ?? null;
}

/** Heartbeat events recorded for one experiment (collector stuck-poll budget). */
export function heartbeatCount(events: EventView[], experimentId: string): number {
	return events.filter((event) => event.experiment_id === experimentId && event.heartbeat === true).length;
}

/** True when the conductor already recorded the `hpc-disabled` event for this experiment. */
export function hpcDisabledRecorded(events: EventView[], experimentId: string): boolean {
	return events.some((event) => event.experiment_id === experimentId && event.hpc_disabled === true);
}

/** Build the `decideRetry` input from the experiment view + options. */
export function retryDecisionFor(experiment: ExperimentView, events: EventView[], options: LoopOptions): RetryDecision {
	return decideRetry({
		status: experiment.status,
		attempt: experiment.attempt,
		maxAttempts: options.maxAttempts ?? 6,
		progressHistory: experiment.progressHistory ?? [],
		memoryDoubled: experiment.memoryDoubled === true,
		memoryGb: experiment.memoryGb ?? 0,
		partitionMemGbLimit: experiment.partitionMemGbLimit ?? null,
		sacctState: experiment.lastState ?? null,
		exitCode: experiment.exitCode ?? null,
		stderrTail: experiment.stderrTail ?? null,
		heartbeatCount: heartbeatCount(events, experiment.id),
		maxPolls: options.maxPolls ?? 40,
		missingOutputs: experiment.missingOutputs ?? [],
		taskId: experiment.task_id,
		jobId: experiment.job_id ?? null,
	});
}

export function latestGates(gates: Array<Record<string, unknown>>): GateView[] {
	return projectLatest(gates as Array<{ id?: string; seq: number }>).map((gate) => ({
		id: String(gate.id ?? ""),
		gate: String(gate.gate ?? ""),
		status: String(gate.status ?? "pending"),
		note: String(gate.note ?? ""),
		pr_id: typeof gate.pr_id === "string" ? gate.pr_id : undefined,
		task_id: typeof gate.task_id === "string" ? gate.task_id : undefined,
	}));
}

export function findActiveExperiment(experiments: ExperimentView[]): ExperimentView | null {
	return (
		experiments.find((experiment) =>
			(ACTIVE_EXPERIMENT_STATUSES as readonly string[]).includes(experiment.status),
		) ?? null
	);
}

export function openTasks(tasks: TaskView[]): TaskView[] {
	return tasks.filter((task) => ["open", "in_progress", "blocked"].includes(task.status));
}

export function selectableTasks(tasks: TaskView[]): TaskView[] {
	const rank: Record<string, number> = { P0: 0, P1: 1, P2: 2, P3: 3 };
	return tasks
		.filter((task) => task.status === "open" || task.status === "in_progress")
		.sort((a, b) => (rank[a.priority] ?? 9) - (rank[b.priority] ?? 9) || a.id.localeCompare(b.id));
}

export function prForTask(prs: PrView[], taskId: string | null | undefined): PrView | null {
	if (!taskId) return null;
	// A fix attempt opens a new PR id; the old PR stays open with
	// changes_requested. The newest open PR is the current attempt, so return
	// the last match rather than the first.
	for (let i = prs.length - 1; i >= 0; i--) {
		const pr = prs[i];
		if (pr.task_id === taskId && ["open", "review"].includes(pr.status)) return pr;
	}
	return null;
}

export function latestReviewForPr(reviews: ReviewView[], prId: string | null | undefined): ReviewView | null {
	if (!prId) return null;
	const matching = reviews.filter((review) => review.pr_id === prId);
	return matching.length > 0 ? matching[matching.length - 1] : null;
}

export function latestPaperPr(
	prs: PrView[],
	statuses: string[] = ["open", "review"],
): PrView | null {
	for (let i = prs.length - 1; i >= 0; i--) {
		const pr = prs[i];
		if (pr.kind === "paper" && statuses.includes(pr.status)) return pr;
	}
	return null;
}

/** Number of completed executions of an action-key prefix (used for counters). */
export function completions(events: EventView[], prefix: string): number {
	return events.filter((event) => event.action_phase === "complete" && (event.action_key ?? "").startsWith(prefix))
		.length;
}

export function pendingGate(gates: GateView[], gate: string, prId?: string | null): GateView | null {
	return (
		gates.find(
			(record) =>
				record.gate === gate &&
				record.status === "pending" &&
				(prId === undefined || prId === null || record.pr_id === prId || record.pr_id === undefined),
		) ?? null
	);
}

export function decidedGate(gates: GateView[], gate: string, prId?: string | null): GateView | null {
	const matching = gates.filter(
		(record) =>
			record.gate === gate &&
			record.status !== "pending" &&
			(prId === undefined || prId === null || record.pr_id === prId || record.pr_id === undefined),
	);
	return matching.length > 0 ? matching[matching.length - 1] : null;
}

const BACKLOG_ITEM_ID = /^([A-Z][A-Z0-9]*-\d+)\b/;

/**
 * Parse LOOP_BACKLOG.md: every `### <ID> — <title>` under a level-2 section
 * other than "Done" is an item. Headings are normalised for the usual markdown
 * emphasis/bracket forms. Fail closed: a heading under an active section that
 * still has no id is returned in `issues`, so a format drift blocks READINESS
 * instead of silently reading as "no work left" (the conductor has no model to
 * notice, so the parser must not guess).
 */
export function parseBacklogItems(markdown: string): { items: BacklogItemView[]; issues: string[] } {
	const items: BacklogItemView[] = [];
	const issues: string[] = [];
	const seen = new Set<string>();
	// A section is exactly a level-2 heading; anything deeper is an item. The
	// patterns are deliberately lenient (indentation, no space after the marks,
	// extra levels): the backlog is a human file, and a heading that looks like an
	// item must become work or an issue, never "no work left".
	const sectionPattern = /^\s*##\s+(.+?)\s*$/;
	const itemPattern = /^\s*#{3,}\s*(.+?)\s*$/;
	let section = "";
	for (const line of markdown.split(/\r?\n/)) {
		const heading = sectionPattern.exec(line);
		if (heading) {
			section = heading[1];
			continue;
		}
		const item = itemPattern.exec(line);
		if (!item) continue;
		// Before the first level-2 heading the file is still "active": only a
		// section whose name *starts* with Done is excluded ("Not done yet" is not).
		if (/^done\b/i.test(section.trim())) continue;
		const normalized = item[1].replace(/[*_`]/g, "").replace(/^\[([^\]]+)\]/, "$1").trim();
		const match = BACKLOG_ITEM_ID.exec(normalized);
		if (!match) {
			issues.push(`unparsed LOOP_BACKLOG.md item heading: "${item[1]}" (expected \"### B-## — title\")`);
			continue;
		}
		if (seen.has(match[1])) continue;
		seen.add(match[1]);
		items.push({ id: match[1], title: normalized.replace(BACKLOG_ITEM_ID, "").replace(/^\s*[—–-]+\s*/, "").trim() });
	}
	return { items, issues };
}

/**
 * Items no live task claims. A task claims an item through its `origin`
 * (`PLAN:B-01`) or a heading-style title (`B-01: …`); only the first id of a
 * title counts, so "B-00 … precedes B-01/B-03" does not claim B-01/B-03.
 * A merged/closed task still claims its item (the work is done; the human moves
 * the file entry to Done), while a blocked/rejected task does not, so a deferred
 * item is re-created when it is unblocked.
 */
export function unclaimedBacklogItems(items: BacklogItemView[], tasks: TaskView[]): BacklogItemView[] {
	const claimed = new Set<string>();
	for (const task of tasks) {
		if (task.status === "blocked" || task.status === "rejected") continue;
		for (const match of task.origin.matchAll(/\b([A-Z][A-Z0-9]*-\d+)\b/g)) claimed.add(match[1]);
		const titleId = BACKLOG_ITEM_ID.exec(task.title);
		if (titleId) claimed.add(titleId[1]);
	}
	return items.filter((item) => !claimed.has(item.id));
}

/**
 * The mechanical subset of the readiness rubric (plan/02_ARCHITECTURE.md §5.3)
 * the conductor can check without a model: no open P0/P1 task, no open S0/S1
 * finding (a waiver naming `finding:<id>` closes one), and no unclaimed
 * LOOP_BACKLOG.md item. The full rubric is the supervisor's job in READINESS;
 * this decides whether to *enter* it.
 */
export function readinessCriteria(ledgers: LedgerView): { green: boolean; blockers: string[] } {
	const blockers: string[] = [];
	for (const task of selectableTasks(ledgers.tasks)) {
		if (task.priority === "P0" || task.priority === "P1") blockers.push(`${task.id} (${task.priority} ${task.status})`);
	}
	for (const item of ledgers.unclaimedBacklog ?? []) {
		blockers.push(`${item.id} (unclaimed in LOOP_BACKLOG.md)`);
	}
	for (const issue of ledgers.backlogIssues ?? []) blockers.push(issue);
	const waived = new Set(
		ledgers.waivers
			.map((waiver) => waiver.gate)
			.filter((gate) => gate.startsWith("finding:"))
			.map((gate) => gate.slice("finding:".length)),
	);
	for (const finding of ledgers.findings) {
		if (!["S0", "S1"].includes(finding.severity)) continue;
		if (finding.status === "refuted") continue;
		if (waived.has(finding.id)) continue;
		blockers.push(`${finding.id} (${finding.severity} ${finding.status})`);
	}
	return { green: blockers.length === 0, blockers };
}

function baseAction(state: LoopState, kind: ActionKind, key: string, summary: string): ActionBase {
	return {
		kind,
		state: state.state,
		key,
		summary,
		task_id: state.task_id,
		pr_id: state.pr_id,
		experiment_id: state.experiment_id,
		attempt: state.attempt,
	};
}

function spawn(
	state: LoopState,
	key: string,
	agent: string,
	summary: string,
	brief: string,
	evidence: string[] = [],
): SpawnAction {
	return {
		...baseAction(state, "spawn", key, summary),
		kind: "spawn",
		agent,
		brief,
		evidence,
		attempt: state.attempt + 1,
	};
}

function bookkeep(
	state: LoopState,
	to: LoopStateName,
	effects: BookkeepEffect[],
	reason: string,
	suffix = "",
	overrides: { task_id?: string | null; pr_id?: string | null; experiment_id?: string | null } = {},
): BookkeepAction {
	return {
		...baseAction(state, "bookkeep", `book:${state.state}->${to}:${suffix || state.task_id || "loop"}:a${state.attempt}`, `bookkeeping: ${reason}`),
		kind: "bookkeep",
		to,
		effects,
		reason,
		task_id: overrides.task_id !== undefined ? overrides.task_id : state.task_id,
		pr_id: overrides.pr_id !== undefined ? overrides.pr_id : state.pr_id,
		experiment_id: overrides.experiment_id !== undefined ? overrides.experiment_id : state.experiment_id,
	};
}

function none(state: LoopState, reason: string, waitingOnGate?: string, waitSeconds?: number): NoneAction {
	return {
		...baseAction(state, "none", `none:${state.state}:${waitingOnGate ?? reason.slice(0, 40)}`, reason),
		kind: "none",
		reason,
		waiting_on_gate: waitingOnGate,
		wait_seconds: waitSeconds,
	};
}

function pause(state: LoopState, reason: string): PauseAction {
	return { ...baseAction(state, "pause", `pause:${state.state}:${reason.slice(0, 60)}`, reason), kind: "pause", reason };
}

function block(state: LoopState, reason: string, question: string, effects: BookkeepEffect[] = []): BlockAction {
	return {
		...baseAction(state, "block", `block:${state.state}:${reason.slice(0, 60)}`, reason),
		kind: "block",
		reason,
		question,
		effects,
	};
}

function hpc(
	state: LoopState,
	op: "submit" | "requeue",
	experimentId: string,
	reason: string,
	memoryGb?: number,
): HpcAction {
	return {
		...baseAction(state, "hpc", `hpc:${op}:${experimentId}:a${state.attempt}`, `${op} ${experimentId}: ${reason}`),
		kind: "hpc",
		op,
		experiment_id: experimentId,
		reason,
		memoryGb,
	};
}

function local(
	state: LoopState,
	op: "submit" | "fetch" | "cancel" | "resume",
	experimentId: string,
	reason: string,
	experimentAttempt: number,
	nextStatus?: string,
): LocalAction {
	return {
		// Key on the experiment attempt: a local resume queues attempt+1, and
		// the following submit/fetch must not replay the previous attempt's key.
		...baseAction(state, "local", `local:${op}:${experimentId}:a${experimentAttempt}`, `local ${op} ${experimentId}: ${reason}`),
		kind: "local",
		op,
		experiment_id: experimentId,
		reason,
		next_status: nextStatus,
	};
}

/**
 * The HPC-disabled branch of WAITING_HPC: the conductor drives a detached local
 * process. The watchdog verdict comes from `options.localStatus` (computed from
 * the progress file and CPU time), so a stuck sampler is detected without an
 * LLM session. No new state: WAITING_HPC means "an experiment is active".
 */
function localNext(
	state: LoopState,
	experiment: ExperimentView,
	_ledgers: LedgerView,
	options: LoopOptions,
): Action {
	const poll = options.compute?.pollSeconds ?? 120;
	const maxAttempts = options.maxAttempts ?? 6;
	const status = options.localStatus ?? null;

	// A stopped attempt is resumed (or given up on) before any new process.
	if (["interrupted_clean", "timed_out", "failed", "collection-failed", "requeue_requested"].includes(experiment.status)) {
		if (experiment.attempt >= maxAttempts) {
			return block(
				state,
				`experiment ${experiment.id} stopped (${experiment.status}) and used ${experiment.attempt}/${maxAttempts} attempts`,
				"decide whether to fix the runner, raise maxAttempts, or abandon the experiment",
			);
		}
		return local(state, "resume", experiment.id, `previous attempt ended ${experiment.status}; resume from the checkpoint`, experiment.attempt);
	}

	if (!options.localJobExists) {
		return local(state, "submit", experiment.id, "no local process exists for this attempt yet", experiment.attempt);
	}
	if (status === null) {
		return block(
			state,
			`local job record for ${experiment.id} exists but its status is unreadable`,
			"inspect .pi/state/local/" + experiment.id + " and fix the job record or cancel the experiment",
		);
	}

	switch (status.state) {
		case "running":
			return none(
				state,
				`local ${experiment.id} running (pid ${status.pid}, ${status.completed ?? 0}/${status.total ?? "?"} units, ` +
					`last progress ${status.progress_age_minutes?.toFixed(1) ?? "?"} min ago)`,
				undefined,
				poll,
			);
		case "finished":
			if (status.exit_code === 0 || status.exit_code === null) {
				return local(state, "fetch", experiment.id, "the process exited successfully; verify and hash the outputs", experiment.attempt);
			}
			return bookkeep(
				state,
				"WAITING_HPC",
				[
					{
						type: "experiment_status",
						experiment_id: experiment.id,
						status: "failed",
						evidence: `local process exited with code ${status.exit_code}`,
					},
				],
				`local ${experiment.id} failed with exit code ${status.exit_code}; the next step decides the retry`,
				experiment.id,
			);
		case "stalled": {
			if (experiment.attempt >= maxAttempts) {
				return block(
					state,
					`experiment ${experiment.id} stalled (${status.reason}) and used ${experiment.attempt}/${maxAttempts} attempts`,
					"decide whether to fix the runner or abandon the experiment; the process is still alive",
				);
			}
			const timedOut = /wall-clock/.test(status.reason);
			return local(
				state,
				"cancel",
				experiment.id,
				`watchdog: ${status.reason}`,
				timedOut ? "timed_out" : "interrupted_clean",
			);
		}
		case "failed":
		default: {
			// A dead process is not a resume until the experiment record says so:
			// running → failed is the legal transition the resume handler requires.
			if (experiment.status === "running" || experiment.status === "queued") {
				return bookkeep(
					state,
					"WAITING_HPC",
					[
						{
							type: "experiment_status",
							experiment_id: experiment.id,
							status: "failed",
							evidence: `local process ended without a successful exit: ${status.reason}`,
						},
					],
					`local ${experiment.id} died (${status.reason}); record the failure before the retry`,
					experiment.id,
				);
			}
			if (experiment.attempt >= maxAttempts) {
				return block(
					state,
					`experiment ${experiment.id} failed (${status.reason}) and used ${experiment.attempt}/${maxAttempts} attempts`,
					"inspect the log and decide whether to fix the runner or abandon the experiment",
				);
			}
			return local(state, "resume", experiment.id, `local process ended: ${status.reason}`, experiment.attempt);
		}
	}
}

// ---------------------------------------------------------------------------
// Briefs (deterministic text; the executor writes the brief into the event)
// ---------------------------------------------------------------------------

export function selectBrief(ledgers: LedgerView): string {
	const open = selectableTasks(ledgers.tasks).map((task) => `${task.id} ${task.priority} ${task.title}`);
	const backlog = (ledgers.unclaimedBacklog ?? []).map((item) => `${item.id} ${item.title}`);
	const backlogIssues = ledgers.backlogIssues ?? [];
	return [
		"## SELECT_TASK",
		"",
		"Objective: choose (or write) exactly one task brief for the next work unit and enqueue it with",
		"`task_enqueue`. Prefer, in order: open S0/S1 findings, unclaimed LOOP_BACKLOG.md items, REVIEW/PLAN.md",
		"P0/P1 items, protocol gaps, paper-evidence gaps. Do not start work in this session.",
		"",
		`Open tasks already in the ledger: ${open.length > 0 ? open.join("; ") : "none"}.`,
		`Unclaimed LOOP_BACKLOG.md items: ${backlog.length > 0 ? backlog.join("; ") : "none"}.`,
		...(backlogIssues.length > 0
			? [`LOOP_BACKLOG.md format problems (block READINESS): ${backlogIssues.join("; ")}.`]
			: []),
		`Read: LOOP_BACKLOG.md (the human's seeded priorities), .pi/state/CONTEXT.md, .pi/state/TASKS.md,`,
		".pi/state/FINDINGS.jsonl, Vangja-project/REVIEW/PLAN.md, fixed_case_studies/DEVICE_BENCHMARK.md.",
		"Turn the highest-priority unclaimed LOOP_BACKLOG.md item into a task; a deferred item is unclaimed",
		"again once its old task is blocked or merged, so re-create it from the file instead of leaving it lost.",
		"",
		"Acceptance: one `task` record with acceptance_criteria and deliverables (or BLOCKED with the smallest decision needed).",
	].join("\n");
}

export function workBrief(state: LoopState, task: TaskView | null): string {
	return [
		`## WORK · ${task?.id ?? state.task_id ?? "unknown"}`,
		"",
		`Objective: complete ${task?.id ?? "the task"} (${task?.title ?? "see .pi/state/tasks/"}) to its acceptance criteria.`,
		`Origin: ${task?.origin ?? "see the task record"}. Attempt: ${state.attempt + 1}.`,
		"",
		`Rules: work in the worktree at .pi/state/worktrees/<task_id>/ on branch work/<task>-<slug> branched from ${state.base_branch ?? "the run's base branch"};`,
		"read the brief in .pi/state/tasks/<id>.md; run the narrowest test first, then the full suite;",
		"commit atomically; then call `pr_open` with the machine-readable footer (task_id, head_sha, base_sha,",
		"branch, summary, artifacts, tests, claims, hpc_jobs). If compute is needed, write the experiment",
		"record with checkpoint + --resume + local resume smoke test and call `experiment_queue` — one job max.",
		"",
		"Acceptance: a PR record at the committed head SHA, or BLOCKED with the smallest decision needed.",
	].join("\n");
}

export function reviewBrief(pr: PrView | null, attempt: number): string {
	return [
		`## REVIEW · ${pr?.id ?? "unknown PR"}`,
		"",
		`Objective: verify ${pr?.id ?? "the PR"} at head ${pr?.head_sha ?? "?"} against its task's acceptance criteria.`,
		`Read .pi/state/prs/${pr?.id ?? "PR-###"}.md and the diff; run the acceptance commands yourself;`,
		"check the pre-merge gates (tests, protected paths, test diff, integrity, provenance, hygiene, claims).",
		`Attempt: ${attempt}.`,
		"",
		"Record the review with `review_write` (decision, rubric_scores, evidence — the commands you actually",
		"ran plus their observed output — required_changes, residual_risk); `.pi/state/REVIEWS.md` is rendered",
		"from the ledger. Prefer changes_requested over accepting ambiguity; never accept without running the",
		"commands.",
		"",
		"Acceptance: one review record with a decision and evidence, or BLOCKED.",
	].join("\n");
}

export function collectorBrief(experiment: ExperimentView | null, decision?: RetryDecision): string {
	if (!experiment) {
		return [
			"## WAITING_HPC · no active experiment",
			"",
			"No experiment is unfinished. Append one `hpc-disabled` event only if `.pi/config/hpc.json` has no host; otherwise stop.",
		].join("\n");
	}
	return [
		`## WAITING_HPC · ${experiment.id} (${experiment.status}, attempt ${experiment.attempt})`,
		"",
		`Objective: perform ONE collector pass for ${experiment.id}${experiment.job_id ? ` (job ${experiment.job_id})` : ""}.`,
		`Conductor decision: ${decision?.action ?? "collect"} — ${decision?.reason ?? "poll the job and record evidence"}.`,
		"",
		"Procedure (plan/06_HPC_AND_COLLECTOR.md §6):",
		`1. \`hpc_status\` for ${experiment.id} — the raw squeue/sacct output is the evidence. Append at most one`,
		"   `experiment_update` per transition, with that raw evidence in the `evidence` argument.",
		"2. Still queued/running and nothing changed → append ONE `heartbeat` event (ledger_append kind=event,",
		"   `{experiment_id, heartbeat: true, poll: n, evidence}`) and stop. Never invent a transition.",
		"3. Exit 0 and all declared outputs present → transition running→collecting, then `hpc_fetch` (outputs +",
		"   checkpoints), then collecting→collected with the manifest path + SHA-256. The manifest must carry the",
		"   sacct accounting fields and a SHA-256 per fetched file.",
		"4. A declared output is missing after fetch → collecting→collection-failed with the missing list; do not",
		"   repair, interpolate, or fabricate. The conductor opens the task.",
		"5. TIMEOUT / TIME_LIMIT / PREEMPTED / NODE_FAIL / OOM / exit 99 → run `hpc_fetch` with",
		"   `checkpointsOnly: true` FIRST; record the progress delta via `fields: {progressHistory: [...],",
		"   progress: {...}, lastState, exitCode, stderrTail}`; then transition to timed_out/interrupted_clean/",
		"   failed with the raw state, then append requeue_requested. Never resubmit yourself — the conductor",
		"   decides from your evidence.",
		"",
		"Prohibitions: no code/config edits, no resubmission, no cancellation without an instruction record, no",
		"metric interpretation, no second job. Never touch the run's base branch.",
		"",
		"Acceptance: one collector pass whose ledger records carry raw evidence (or one explicit heartbeat), or",
		"BLOCKED with the smallest decision needed.",
	].join("\n");
}

export function localFallbackBrief(experiment: ExperimentView, task: TaskView | null): string {
	return [
		`## WORK (local fallback) · ${experiment.id}`,
		"",
		`Objective: run the queued experiment ${experiment.id} locally because .pi/config/hpc.json has no host`,
		"(plan/06_HPC_AND_COLLECTOR.md §7). The task is " +
			`${task?.id ?? "?"} (${task?.title ?? "see the task record"}).`,
		"",
		"Rules:",
		"- Use the record's `command` and `checkpoints.resumeCommand` verbatim; the same checkpoint directory,",
		"  `progress.json` after every completed unit, and the same declared `expectedOutputs` apply.",
		"- Write results under `.pi/artifacts/<experiment_id>/` and a manifest with a SHA-256 per file and the exit",
		"  state; the audit must not be able to tell a local run from an HPC one except through the record.",
		"- Record `resources.kind = \"local\"` and the observed progress in the experiment evidence; do not invent",
		"  job ids or sacct fields.",
		"- A failed fit or a missing output is reported, never worked around.",
		"",
		`Acceptance: the experiment's outputs exist with hashes and a manifest, or BLOCKED with the failure and the`,
		"smallest decision needed.",
	].join("\n");
}

export function readinessBrief(blockers: string[]): string {
	return [
		"## READINESS",
		"",
		"Evaluate the pre-paper readiness rubric (.pi/rubrics/readiness.json) and write `.pi/state/READINESS.json`",
		'as {"pass": true|false, "reason": "...", "evidence": ["<command/output>", ...]}.',
		"",
		"This is a PRE-PAPER evidence gate, not a final-paper audit. Do NOT require the manuscript to be finished:",
		"paper/CLAIMS.json application, `make verify`, limits of a paper build, manuscript limitations text,",
		"removal of DRAFT banners, and final results prose are PAPER-phase acceptance criteria and MUST NOT",
		"block readiness. Read the recorded human scoping decisions in `.pi/state/DECISIONS.jsonl`",
		"(notably D-060: P0-6/P0-15/P0-17/P1-4/P1-11 and PROTOCOL §11 partial/absent items are accepted as",
		"explicitly disclosed limitations; calibration scope is accepted as descriptive on the stored ADVI panel).",
		"Readiness must not depend on unrun audit-cycle auto gates: verify the underlying committed artifacts,",
		"hashes, checks, decisions and scope directly and record the evidence you checked.",
		"",
		`Mechanical blockers currently visible to the conductor: ${blockers.length > 0 ? blockers.join("; ") : "none"}.`,
		"Pass when the evidence and scoping decisions are sufficient to begin PAPER writing, with every",
		"limitation/negative finding documented in committed disclosure artifacts ready to carry into the paper",
		"and no genuine scientific blocker to writing. Fail only for a genuine blocker that cannot be resolved",
		"in the PAPER phase, and state the smallest human decision needed.",
		"",
		"Acceptance: READINESS.json exists with a boolean `pass` and evidence; never pass with an open unresolved",
		"scientific blocker.",
	].join("\n");
}

export function paperBrief(state: LoopState, pr: PrView | null): string {
	return [
		"## PAPER",
		"",
		pr
			? `Objective: revise paper/** for the accepted review work and open a paper PR (currently ${pr.id} at ${pr.head_sha}).`
			: "Objective: revise paper/** from the artifacts and open a paper PR.",
		"If `.pi/artifacts/tasks/T-039/AUDIT_TRIAGE_BRIEF.md` exists, read it and follow it; it is a human-ordered",
		"scope override for the aborted-audit triage/fix pass and supersedes the default paper-only scope for this attempt.",
		"Every number must come from `paper/generated/**` through `paper_build`; update paper/CLAIMS.json;",
		"keep the limitations, AI-use and reproducibility statements current.",
		`Attempt: ${state.attempt + 1}.`,
		"",
		"Acceptance: a PR record with kind=paper, head SHA, artifacts and claims, or BLOCKED.",
	].join("\n");
}

export function auditBrief(cycle: number, phase: string): string {
	const dir = `.pi/audit/cycle-${cycle}`;
	const common = [
		`## AUDIT · cycle ${cycle} · phase ${phase}`,
		"",
		"Phase order (plan/07_AUDIT_HARNESS.md §8): gates → find (parallel ≤8) → verify → synthesise +",
		"meta_review → adjudicate. Phases use fresh contexts and communicate only through files. Never read",
		"`Vangja-project/audit/**` for findings; it is the calibration scorer's reference.",
		"",
	];
	if (phase === "gates") {
		return [
			...common,
			`Objective: freeze the snapshot and write ${dir}/SCOPE.md, then run the 13 deterministic gates.`,
			"This step is deterministic: `run_gates(cycle, snapshot)` writes gates.json. Do not spawn a finder first.",
			"",
			`Acceptance: ${dir}/SCOPE.md records the snapshot SHA, paper SHA, artifact index, protocol hashes and`,
			`environment; ${dir}/gates.json exists with all 13 gates reporting pass/fail/skip/error.`,
		].join("\n");
	}
	if (phase === "find" || phase.startsWith("find:")) {
		const ws = phase.includes(":") ? phase.split(":")[1] : null;
		if (ws) {
			return [
				...common,
				`Objective: run the WS-${ws} finder at the frozen snapshot. Read \`${dir}/${ws}/BRIEF.md\`, write only`,
				`\`${dir}/${ws}/FINDINGS.md\` + \`findings.json\` via finding_register(cycle=${cycle}, workstream="${ws}")`,
				"and stop. Do not read another workstream's register or VERIFY.md. A failed gate is a finding when it",
				"belongs to this boundary; otherwise record a cross-ref. Keep the cap at 25 findings.",
				"",
				"Parallelism: dispatch up to 4 independent evidence-area sessions with `dispatch_parallel` when they",
				"read different trees and write disjoint scratch files; you merge their evidence into your one register.",
				"Never let two workers write the same register or the same file.",
				"",
				`Acceptance: the WS-${ws} register validates and its FINDINGS.md exists; the conductor advances to the`,
				"next missing workstream automatically (then verify, synthesise, adjudicate).",
			].join("\n");
		}
		return [
			...common,
			`Objective: run each finder on its own workstream brief (${dir}/<ws>/BRIEF.md) at the frozen snapshot,`,
			"one idempotent step per workstream. A finder may read only SCOPE.md, _PROTOCOL.md, its own brief,",
			"gates.json, and the snapshot.",
			`A failed gate is a finding assigned to the owning workstream. Keep the cap at 25 findings per WS.`,
			"",
			`Acceptance: ${dir}/<ws>/FINDINGS.md and findings.json for all ten workstreams (M/S/P/D/I/R/H/E/C/L);`,
			"`finding_register` rejects any record without a reproducing command.",
		].join("\n");
	}
	if (phase === "verify") {
		return [
			...common,
			`Objective: the verifier reopens every S0/S1/S2 finding at the snapshot SHA, re-runs its command, and`,
			`tries to refute it. Write ${dir}/VERIFY.md and ${dir}/verify/VERIFY_<ws>.md. Append verdicts; never edit`,
			"a phase-1 finding body.",
			"",
			`Acceptance: every S0/S1/S2 finding has confirmed/weakened/refuted/unresolved with the raw output;`,
			"unresolved findings carry a [blocking]/[non-blocking] question.",
		].join("\n");
	}
	if (phase === "synthesise") {
		return [
			...common,
			`Objective: score the rubric with an evidence pointer per leaf (rubric_score), compute the grade with`,
			`audit_grade, and assemble ${dir}/FINAL_REPORT.md. Dispatch meta_review for the coverage matrix and fold`,
			`its gaps into ${dir}/META_COVERAGE.md. Synthesis may cite verified ids only; it adds no primary findings.`,
			"",
			`Acceptance: ${dir}/rubric.json, GRADE.md (rule trace naming failing gates) and FINAL_REPORT.md;`,
			"`audit_report_assemble` rejects a synthesizer record with no verified id.",
		].join("\n");
	}
	if (phase === "adjudicate") {
		return [
			...common,
			`Objective: resolve disputes, spot-check the strongest and weakest claims, and write`,
			`${dir}/ADJUDICATED_REPORT.md + ${dir}/ROOT_ISSUE_REGISTER.csv. Map every root issue to an owner`,
			"(code|paper|protocol|docs|env) and a fix, dependency-ordered protocol → code → reruns → paper.",
			"",
			`Acceptance: every dispute resolved with evidence or escalated; the register is complete; the grade`,
			"recomputation matches GRADE.md or the disagreement is escalated as [blocking].",
		].join("\n");
	}
	return [
		...common,
		`Objective: complete phase ${phase} and set .pi/state/AUDIT.json to {cycle, phase, complete:true} only`,
		"when the phase's artifacts exist and validate.",
	].join("\n");
}

export function decideBrief(): string {
	return [
		"## DECIDE",
		"",
		"Apply `rubrics/decision.json` to the completed audit cycle. This is a rule application, not a judgement:",
		"read the cycle's GRADE.md + findings.json + gates.json + rubric.json and call the decision rule",
		"(`node .pi/extensions/orchestrator/cli.ts audit-decide --cycle <n>`, which writes `.pi/state/DECISION.json`).",
		"",
		"Rules: strong reject/reject → reopen P0 tasks; weak reject/borderline → fix all S0/S1 + blocking S2;",
		"weak accept → fix the feasible list (re-audit unless purely editorial); accept/strong accept → DONE only",
		"with no blocking fixes; uncalibrated or more than 5 cycles → BLOCKED for human direction.",
		"",
		"Acceptance: DECISION.json with the grade, the rule trace, the action, the re-audit flag, and the",
		"blocking-fix list (empty only for done). Never raise a grade above the computed one.",
	].join("\n");
}

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

interface Rule {
	id: string;
	when: (state: LoopState, ledgers: LedgerView, options: LoopOptions) => boolean;
	action: (state: LoopState, ledgers: LedgerView, options: LoopOptions) => Action;
}

function budgetRule(): Rule {
	return {
		id: "budget",
		when: (_state, ledgers, options) => budgetViolations(ledgers.budget, options.budgets, options.sandbox).length > 0,
		action: (state, ledgers, options) => {
			const violation = budgetViolations(ledgers.budget, options.budgets, options.sandbox)[0];
			return pause(state, budgetViolationReason(violation, options.sandbox));
		},
	};
}

function taskOf(state: LoopState, ledgers: LedgerView): TaskView | null {
	if (state.task_id) return ledgers.tasks.find((task) => task.id === state.task_id) ?? null;
	return selectableTasks(ledgers.tasks)[0] ?? null;
}

export const RULES: Rule[] = [
	{
		id: "stop-flag",
		when: (state, ledgers) => ledgers.stopFlag && state.state !== "DONE",
		action: (state, ledgers, options) =>
			pause(
				state,
				`STOP flag is set (.pi/state/STOP); no further step runs. Remove it and resume with: ` +
					`${resumeCommand(options.sandbox)}`,
			),
	},
	{
		id: "done",
		when: (state) => state.state === "DONE",
		action: (state) => ({ ...baseAction(state, "done", "done", "the run is DONE (human sign-off recorded)"), kind: "done", reason: "the run is DONE (human sign-off recorded)" }),
	},
	{
		id: "paused",
		when: (state) => state.state === "PAUSED",
		action: (state) =>
			none(
				state,
				`loop is PAUSED (${state.reason ?? "no reason recorded"}); resume with the recorded state ` +
					`${state.paused_from ?? "?"} and never repeat completed steps`,
			),
	},
	{
		id: "blocked",
		when: (state) => state.state === "BLOCKED",
		action: (state) => none(state, `loop is BLOCKED: ${state.reason ?? "no reason recorded"}`),
	},
	budgetRule(),
	{
		id: "uninitialized",
		when: (state) => state.state === "UNINITIALIZED",
		action: (state) => ({
			...baseAction(state, "boot", "boot", "verify the environment, create the run id, snapshot the base SHA"),
			kind: "boot",
			to: "SELECT_TASK",
		}),
	},
	{
		id: "boot",
		when: (state) => state.state === "BOOT",
		action: (state) => ({
			...baseAction(state, "boot", "boot", "BOOT did not complete; re-run the environment check and continue"),
			kind: "boot",
			to: "SELECT_TASK",
		}),
	},
	{
		id: "select-task-to-readiness",
		when: (state, ledgers) =>
			state.state === "SELECT_TASK" && selectableTasks(ledgers.tasks).length === 0 && readinessCriteria(ledgers).green,
		action: (state) => bookkeep(state, "READINESS", [], "no work left and the mechanical readiness criteria are green", "loop"),
	},
	{
		id: "select-task-assign",
		when: (state, ledgers) => state.state === "SELECT_TASK" && selectableTasks(ledgers.tasks).length > 0,
		action: (state, ledgers) => {
			const task = selectableTasks(ledgers.tasks)[0];
			return bookkeep(
				state,
				"WORK",
				[
					{ type: "set_task", task_id: task.id, attempt: 0 },
					{ type: "reset_failures" },
				],
				`selected ${task.id} (${task.priority}): ${task.title}`,
				task.id,
				{ task_id: task.id, pr_id: null },
			);
		},
	},
	{
		id: "select-task",
		when: (state) => state.state === "SELECT_TASK",
		action: (state, ledgers) =>
			spawn(
				state,
				`select:${completions(ledgers.events, "select:") + 1}`,
				"phd_candidate",
				"select the next task",
				selectBrief(ledgers),
				[".pi/state/TASKS.md", ".pi/state/CONTEXT.md"],
			),
	},
	{
		id: "work-any",
		when: (state) => state.state === "WORK",
		action: (state, ledgers, options) => {
			const task = taskOf(state, ledgers);
			if (!task) {
				return bookkeep(state, "SELECT_TASK", [], "no task is assigned; return to task selection");
			}
			if (task.status === "blocked") {
				return block(
					state,
					`${task.id} is blocked: ${task.title}`,
					"resolve the blocker named in the task record, then resume the loop",
				);
			}
			const pr = prForTask(ledgers.prs, task.id);
			const latestReview = pr ? latestReviewForPr(ledgers.reviews, pr.id) : null;
			// A changes_requested review asks for one WORK attempt. Once that
			// attempt has completed successfully on the same PR, the next step is a
			// fresh REVIEW; otherwise a same-PR fix would spawn WORK forever because
			// the old review remains the latest.
			const fixAttemptDone = ledgers.events.some(
				(event) =>
					event.action_phase === "complete" &&
					event.action_key === `work:${task.id}:${state.attempt}` &&
					event.exit_state === "ok",
			);
			const awaitingFix = latestReview?.decision === "changes_requested" && !fixAttemptDone;
			if ((task.status === "review" || pr) && !awaitingFix) {
				return bookkeep(
					state,
					"REVIEW",
					pr ? [] : [{ type: "task_status", task_id: task.id, status: "review", evidence: "task status set to review by the conductor" }],
					`${task.id} has a PR${pr ? ` (${pr.id})` : " and is marked review"}; supervise it`,
					pr?.id ?? task.id,
					{ pr_id: pr?.id ?? null },
				);
			}
			const experiment = findUnfinishedExperiment(ledgers.experiments);
			if (experiment) {
				if (options.hpcError) {
					return block(
						state,
						`.pi/config/hpc.json is invalid: ${options.hpcError}`,
						"fix the HPC config (or set host to \"\" to disable HPC deliberately), then resume",
					);
				}
				if (options.hpcEnabled !== false) {
					return bookkeep(
						state,
						"WAITING_HPC",
						[{ type: "set_experiment", experiment_id: experiment.id, attempt: Math.max(state.attempt, experiment.attempt) }],
						`experiment ${experiment.id} (${experiment.status}, attempt ${experiment.attempt}) is unfinished; one job at a time`,
						experiment.id,
					);
				}
				// HPC disabled: the conductor starts the same command as a detached
				// local process with the same checkpoint contract (plan/06 §7). The
				// local watchdog, not an LLM session, owns the polling.
				const firstLocal = !hpcDisabledRecorded(ledgers.events, experiment.id);
				return bookkeep(
					state,
					"WAITING_HPC",
					[
						...(firstLocal
							? [
									{ type: "hpc_disabled" as const, experiment_id: experiment.id, reason: "host is empty; the HPC path is disabled" },
									{ type: "local_fallback" as const, experiment_id: experiment.id, reason: "no HPC host" },
								]
							: []),
						// The loop attempt is a work-unit counter; never move it backwards when
						// entering or leaving an experiment, or a later WORK spawn reuses a
						// completed action key.
						{ type: "set_experiment", experiment_id: experiment.id, attempt: Math.max(state.attempt, experiment.attempt) },
					],
					firstLocal
						? `HPC is disabled; experiment ${experiment.id} starts locally under the conductor's watchdog`
						: `experiment ${experiment.id} is unfinished; check the local job`,
					experiment.id,
					{ experiment_id: experiment.id },
				);
			}
			return spawn(
				state,
				`work:${task.id}:${state.attempt + 1}`,
				"phd_candidate",
				`work ${task.id} (attempt ${state.attempt + 1})`,
				workBrief(state, task),
				[`.pi/state/tasks/${task.id}.md`],
			);
		},
	},
	{
		id: "waiting-hpc",
		when: (state) => state.state === "WAITING_HPC",
		action: (state, ledgers, options) => {
			const experiment = findUnfinishedExperiment(ledgers.experiments);
			if (!experiment) {
				// The experiment consumed this work attempt: bump it so the next
				// WORK spawn gets a fresh idempotency key and the agent can open the
				// PR instead of being skipped as a completed action.
				return bookkeep(
					state,
					"WORK",
					[
						{ type: "set_experiment", experiment_id: null, attempt: state.attempt },
						{ type: "bump_attempt" },
					],
					"no experiment is unfinished; return to WORK and resume the task",
					state.task_id ?? "loop",
				);
			}
			if (options.hpcError) {
				return block(
					state,
					`.pi/config/hpc.json is invalid: ${options.hpcError}`,
					"fix the HPC config (or set host to \"\" to disable HPC deliberately), then resume",
				);
			}
			if (options.hpcEnabled === false) {
				return localNext(state, experiment, ledgers, options);
			}
			// First submission of a queued record: the conductor submits (the collector
			// only polls). hpc_submit is gate-checked and idempotent by attempt.
			if (experiment.status === "queued" && (experiment.job_id ?? null) === null) {
				return hpc(state, "submit", experiment.id, `queued attempt ${experiment.attempt} has no job id yet`);
			}
			const decision = retryDecisionFor(experiment, ledgers.events, options);
			switch (decision.action) {
				case "wait":
					return none(state, decision.reason);
				case "collect":
					return spawn(
						state,
						`collect:${experiment.id}:a${experiment.attempt}:${experiment.status}`,
						"collector",
						`collect ${experiment.id} (${experiment.status}, attempt ${experiment.attempt})`,
						collectorBrief(experiment, decision),
						[".pi/state/EXPERIMENTS.md"],
					);
				case "requeue":
					return hpc(state, "requeue", experiment.id, decision.reason, decision.memoryGb);
				case "failed-final":
					return block(state, `experiment ${experiment.id}: ${decision.reason}`, decision.question ?? "resolve the failure", [
						{
							type: "experiment_status",
							experiment_id: experiment.id,
							status: "failed-final",
							evidence: `conductor retry decision: ${decision.reason}`,
						},
					]);
				case "open-task": {
					const origin = `REVIEW:${experiment.id}`;
					const already = ledgers.tasks.some(
						(task) => task.origin === origin && !["merged", "closed", "rejected"].includes(task.status),
					);
					if (already) {
						return block(state, `experiment ${experiment.id}: ${decision.reason}`, decision.question ?? "resolve the missing outputs", []);
					}
					return block(state, `experiment ${experiment.id}: ${decision.reason}`, decision.question ?? "resolve the missing outputs", [
						{
							type: "enqueue_task",
							task: {
								origin,
								priority: "P1",
								title: decision.title ?? `repair experiment ${experiment.id}`,
								objective: decision.reason,
								acceptance_criteria: [
									"the missing outputs are either produced by a fixed runner or the experiment record is corrected",
									"the repair is verified by `hpc_fetch`/`verify_artifact` producing a manifest with no missing entries",
								],
								deliverables: [`.pi/state/EXPERIMENTS.jsonl`],
								status: "open",
								effort: "small",
							},
						},
					]);
				}
				case "blocked":
				default:
					return block(state, `experiment ${experiment.id}: ${decision.reason}`, decision.question ?? "resolve the blocker", []);
			}
		},
	},
	{
		id: "review-to-merge-changes-reject",
		when: (state, ledgers) => {
			if (state.state !== "REVIEW") return false;
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) ?? prForTask(ledgers.prs, state.task_id) : prForTask(ledgers.prs, state.task_id);
			const review = latestReviewForPr(ledgers.reviews, pr?.id);
			// A changes_requested review against an older head is stale: WORK has
			// since updated the PR. REVIEW must spawn a fresh supervisor for the new
			// head instead of bouncing the same review back to WORK forever.
			const stale = Boolean(review?.target_head_sha && pr?.head_sha && review.target_head_sha !== pr.head_sha);
			return pr !== null && review !== null && review.decision !== "accept" && !stale;
		},
		action: (state, ledgers) => {
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) ?? prForTask(ledgers.prs, state.task_id) : prForTask(ledgers.prs, state.task_id);
			const review = latestReviewForPr(ledgers.reviews, pr?.id);
			if (review?.decision === "reject") {
				return bookkeep(
					state,
					"SELECT_TASK",
					[
						...(state.task_id ? [{ type: "task_status" as const, task_id: state.task_id, status: "rejected", evidence: `review ${review.id} rejected` }] : []),
						{ type: "clear_pr" },
					],
					`review ${review?.id} rejected ${pr?.id}; close the task and select the next one`,
					pr?.id ?? "loop",
					{ pr_id: null },
				);
			}
			return bookkeep(
				state,
				"WORK",
				[
					...(state.task_id ? [{ type: "task_status" as const, task_id: state.task_id, status: "in_progress", evidence: `review ${review?.id} requested changes` }] : []),
					{ type: "bump_attempt" },
				],
				`review ${review?.id} requested changes on ${pr?.id}; send it back for another attempt`,
				pr?.id ?? "loop",
				{ pr_id: pr?.id ?? null },
			);
		},
	},
	{
		id: "review-accept",
		when: (state, ledgers) => {
			if (state.state !== "REVIEW") return false;
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) ?? prForTask(ledgers.prs, state.task_id) : prForTask(ledgers.prs, state.task_id);
			const review = latestReviewForPr(ledgers.reviews, pr?.id);
			return pr !== null && review?.decision === "accept";
		},
		action: (state, ledgers) => {
			const pr = (state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) : undefined) ?? prForTask(ledgers.prs, state.task_id);
			return bookkeep(state, "MERGE", [], `${pr?.id} accepted; run the pre-merge gate and merge`, pr?.id ?? "loop", { pr_id: pr?.id ?? null });
		},
	},
	{
		id: "review-no-pr",
		when: (state, ledgers) => state.state === "REVIEW" && !prForTask(ledgers.prs, state.task_id),
		action: (state) => bookkeep(state, "WORK", [{ type: "bump_attempt" }], "no PR exists for the current task; return to WORK"),
	},
	{
		id: "review-spawn",
		when: (state) => state.state === "REVIEW",
		action: (state, ledgers) => {
			const pr = prForTask(ledgers.prs, state.task_id);
			return spawn(
				state,
				`review:${pr?.id ?? state.task_id ?? "loop"}:${state.attempt + 1}`,
				"supervisor",
				`review ${pr?.id ?? "PR"} (attempt ${state.attempt + 1})`,
				reviewBrief(pr, state.attempt + 1),
				[`.pi/state/prs/${pr?.id ?? "PR-###"}.md`],
			);
		},
	},
	{
		id: "merge-no-review",
		when: (state, ledgers) => {
			if (state.state !== "MERGE") return false;
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) : prForTask(ledgers.prs, state.task_id);
			return latestReviewForPr(ledgers.reviews, pr?.id)?.decision !== "accept";
		},
		action: (state) =>
			bookkeep(state, "REVIEW", [], "no accepted review exists for the PR; return to REVIEW", state.pr_id ?? "loop", {
				pr_id: state.pr_id ?? null,
			}),
	},
	{
		id: "merge-waiting-on-gate",
		when: (state, ledgers) =>
			state.state === "MERGE" && pendingGate(ledgers.gates, "merge", state.pr_id) !== null,
		action: (state, ledgers) => {
			const gate = pendingGate(ledgers.gates, "merge", state.pr_id);
			return none(state, `waiting for human gate ${gate?.id} (merge): ${gate?.note ?? ""}`, gate?.id);
		},
	},
	{
		id: "merge-gate-rejected",
		when: (state, ledgers) =>
			state.state === "MERGE" && decidedGate(ledgers.gates, "merge", state.pr_id)?.status === "rejected",
		action: (state, ledgers) => {
			const gate = decidedGate(ledgers.gates, "merge", state.pr_id);
			return bookkeep(
				state,
				"WORK",
				[{ type: "bump_attempt" }],
				`human gate ${gate?.id} rejected the merge: ${gate?.note ?? "no reason recorded"}`,
				state.pr_id ?? "loop",
			);
		},
	},
	{
		id: "merge-open-gate",
		when: (state, ledgers, options) =>
			state.state === "MERGE" && options.requireHumanMerge && decidedGate(ledgers.gates, "merge", state.pr_id) === null,
		action: (state, ledgers, options) => {
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) : null;
			return {
				...baseAction(state, "gate", `gate:merge:${state.pr_id ?? "loop"}`, `open the merge gate for ${state.pr_id ?? "the PR"}`),
				kind: "gate",
				gate: "merge" as HumanGateKind,
				note: `merge ${state.pr_id ?? "the PR"}${pr ? ` (${pr.branch} → ${options.baseBranch ?? "the base branch"})` : ""}: approve to let the conductor merge`,
			};
		},
	},
	{
		id: "merge-execute",
		when: (state, ledgers) => {
			if (state.state !== "MERGE") return false;
			const accepted = ["accept"].includes(
				latestReviewForPr(
					ledgers.reviews,
					(state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id)?.id : undefined) ?? prForTask(ledgers.prs, state.task_id)?.id,
				)?.decision ?? "",
			);
			return accepted;
		},
		action: (state, ledgers) => {
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) : null;
			const review = latestReviewForPr(ledgers.reviews, pr?.id);
			return {
				...baseAction(state, "merge", `merge:${pr?.id ?? "loop"}:${review?.id ?? "review"}`, `merge ${pr?.id} (review ${review?.id})`),
				kind: "merge",
				pr_id: pr?.id ?? state.pr_id ?? "",
				review_id: review?.id ?? "",
				to: pr?.kind === "paper" ? "AUDIT" : "POST_MERGE",
			};
		},
	},
	{
		id: "post-merge",
		when: (state) => state.state === "POST_MERGE",
		action: (state, ledgers, options) => {
			const pr = state.pr_id ? ledgers.prs.find((p) => p.id === state.pr_id) : null;
			const task = state.task_id ? ledgers.tasks.find((t) => t.id === state.task_id) : null;
			const effects: BookkeepEffect[] = [];
			if (task && task.status !== "merged") {
				effects.push({
					type: "task_status",
					task_id: task.id,
					status: "merged",
					evidence: `${pr?.id ?? "PR"} merged into ${options.baseBranch ?? "the base branch"}${pr?.head_sha ? ` at ${pr.head_sha}` : ""}`,
				});
			}
			effects.push({ type: "clear_pr" });
			return bookkeep(state, "SELECT_TASK", effects, "post-merge bookkeeping: close the task, then pick the next one", "loop");
		},
	},
	{
		id: "readiness-pass",
		when: (state, ledgers) => state.state === "READINESS" && ledgers.readiness?.pass === true,
		action: (state, ledgers) =>
			bookkeep(
				state,
				"PAPER",
				[{ type: "archive_readiness" }],
				`readiness rubric passed: ${ledgers.readiness?.reason ?? ""}`,
				"loop",
			),
	},
	{
		id: "readiness-fail",
		when: (state, ledgers) => state.state === "READINESS" && ledgers.readiness?.pass === false,
		action: (state, ledgers) =>
			bookkeep(
				state,
				"PAUSED",
				[{ type: "archive_readiness" }],
				`readiness rubric failed: ${ledgers.readiness?.reason ?? "no reason"}; paused for human decision (fix or record scoping/waivers, then resume READINESS)`, 
				"loop",
			),
	},
	{
		id: "readiness-spawn",
		when: (state) => state.state === "READINESS",
		action: (state, ledgers) =>
			spawn(
				state,
				`readiness:${completions(ledgers.events, "readiness:") + 1}`,
				"supervisor",
				"evaluate the readiness rubric",
				readinessBrief(readinessCriteria(ledgers).blockers),
				[".pi/state/READINESS.json"],
			),
	},
	{
		id: "paper-review",
		when: (state, ledgers) => {
			if (state.state !== "PAPER") return false;
			const pr = latestPaperPr(ledgers.prs);
			if (!pr) return false;
			const review = latestReviewForPr(ledgers.reviews, pr.id);
			if (!review || review.decision === "accept") return true;
			const revisionDone = ledgers.events.some(
				(event) =>
					event.action_phase === "complete" &&
					event.action_key === `paper:${state.attempt}` &&
					event.exit_state === "ok",
			);
			const stale = Boolean(review.target_head_sha && pr.head_sha && review.target_head_sha !== pr.head_sha);
			return revisionDone || stale;
		},
		action: (state, ledgers) => {
			const pr = latestPaperPr(ledgers.prs);
			return bookkeep(state, "PAPER_REVIEW", [], `paper PR ${pr?.id} is open; supervise it`, pr?.id ?? "loop", { pr_id: pr?.id ?? null });
		},
	},
	{
		id: "paper-spawn",
		when: (state) => state.state === "PAPER",
		action: (state, ledgers) => {
			const pr = latestPaperPr(ledgers.prs, ["open", "review", "merged", "closed"]);
			return spawn(state, `paper:${state.attempt + 1}`, "phd_candidate", `write/revise the paper (attempt ${state.attempt + 1})`, paperBrief(state, pr), ["paper/CLAIMS.json"]);
		},
	},
	{
		id: "paper-review-no-pr",
		when: (state, ledgers) => state.state === "PAPER_REVIEW" && latestPaperPr(ledgers.prs) === null,
		action: (state) => bookkeep(state, "PAPER", [], "no paper PR exists; return to PAPER"),
	},
	{
		id: "paper-review-decision",
		when: (state, ledgers) => {
			if (state.state !== "PAPER_REVIEW") return false;
			const pr = (state.pr_id ? ledgers.prs.find((candidate) => candidate.id === state.pr_id && candidate.kind === "paper") : null) ?? latestPaperPr(ledgers.prs, ["open", "review", "merged"]);
			if (pr === null) return false;
			const review = latestReviewForPr(ledgers.reviews, pr.id);
			if (review === null) return false;
			// A review against an older PR head is stale: fall through to
			// paper-review-spawn so the new head gets a fresh supervisor instead
			// of bouncing PAPER_REVIEW→PAPER on the old changes_requested verdict.
			const stale = Boolean(review.target_head_sha && pr.head_sha && review.target_head_sha !== pr.head_sha);
			return !stale;
		},
		action: (state, ledgers) => {
			const pr = (state.pr_id ? ledgers.prs.find((candidate) => candidate.id === state.pr_id && candidate.kind === "paper") : null) ?? latestPaperPr(ledgers.prs, ["open", "review", "merged"]);
			const review = latestReviewForPr(ledgers.reviews, pr?.id);
			if (review?.decision === "accept") {
				return bookkeep(state, "MERGE", [], `paper review ${review.id} accepted; merge the paper PR`, pr?.id ?? "loop", { pr_id: pr?.id ?? null });
			}
			return bookkeep(state, "PAPER", [{ type: "bump_attempt" }], `paper review ${review?.id} wants changes; revise`, pr?.id ?? "loop", { pr_id: pr?.id ?? null });
		},
	},
	{
		id: "paper-review-spawn",
		when: (state) => state.state === "PAPER_REVIEW",
		action: (state, ledgers) => {
			const pr = (state.pr_id ? ledgers.prs.find((candidate) => candidate.id === state.pr_id && candidate.kind === "paper") : null) ?? latestPaperPr(ledgers.prs, ["open", "review"]);
			return spawn(
				state,
				`paper-review:${pr?.id ?? "loop"}:${state.attempt + 1}`,
				"supervisor",
				`review the paper (attempt ${state.attempt + 1})`,
				reviewBrief(pr, state.attempt + 1),
				[".pi/state/prs/" + (pr?.id ?? "PR-###") + ".md"],
			);
		},
	},
	{
		id: "audit-over-cap",
		when: (_state, ledgers, options) => (ledgers.audit?.cycle ?? 1) > options.budgets.maxAuditCycles,
		action: (state, ledgers, options) =>
			block(
				state,
				`audit cycle ${ledgers.audit?.cycle} exceeds maxAuditCycles=${options.budgets.maxAuditCycles} (plan/02_ARCHITECTURE.md §5.4: max 5 cycles, then human direction)`,
				"decide how to proceed after the audit-cycle cap (accept the current grade, narrow the audit, or stop the run)",
			),
	},
	{
		id: "audit-complete",
		when: (state, ledgers) => state.state === "AUDIT" && ledgers.audit?.complete === true,
		action: (state) => bookkeep(state, "DECIDE", [], "audit cycle complete; apply the decision rule", "loop"),
	},
	{
		id: "audit-spawn",
		when: (state) => state.state === "AUDIT",
		action: (state, ledgers) => {
			// plan/07_AUDIT_HARNESS.md §8: the deterministic gates run before any
			// finder. With no AUDIT.json yet, the first phase is the gate step.
			const audit = ledgers.audit ?? { cycle: ledgers.budget.auditCycles + 1, phase: "gates", complete: false };
			return spawn(
				state,
				`audit:${audit.cycle}:${audit.phase}:${state.attempt + 1}`,
				auditAgentForPhase(audit.phase),
				`audit cycle ${audit.cycle}, phase ${audit.phase}`,
				auditBrief(audit.cycle, audit.phase),
				[".pi/state/AUDIT.json"],
			);
		},
	},
	{
		id: "decide-done-waiting",
		when: (state, ledgers) =>
			state.state === "DECIDE" && ledgers.decision?.done === true && pendingGate(ledgers.gates, "submission") !== null,
		action: (state, ledgers) => {
			const gate = pendingGate(ledgers.gates, "submission");
			return none(state, `waiting for human gate ${gate?.id} (submission): ${gate?.note ?? ""}`, gate?.id);
		},
	},
	{
		id: "decide-done-approved",
		when: (state, ledgers) =>
			state.state === "DECIDE" && ledgers.decision?.done === true && decidedGate(ledgers.gates, "submission")?.status === "approved",
		action: (state) => ({
			...baseAction(state, "done", "done:submission-approved", "human sign-off recorded; the run is DONE"),
			kind: "done",
			reason: "the submission gate was approved; the run is DONE",
		}),
	},
	{
		id: "decide-done-rejected",
		when: (state, ledgers) =>
			state.state === "DECIDE" && ledgers.decision?.done === true && decidedGate(ledgers.gates, "submission")?.status === "rejected",
		action: (state, ledgers) => {
			const gate = decidedGate(ledgers.gates, "submission");
			return bookkeep(state, "SELECT_TASK", [], `human gate ${gate?.id} rejected the submission: ${gate?.note ?? ""}`, "loop");
		},
	},
	{
		id: "decide-open-gate",
		when: (state, ledgers) =>
			state.state === "DECIDE" && ledgers.decision?.done === true && decidedGate(ledgers.gates, "submission") === null,
		action: (state, ledgers) => ({
			...baseAction(state, "gate", "gate:submission", "open the DONE sign-off gate"),
			kind: "gate",
			gate: "submission" as HumanGateKind,
			note: `the audit decision rule says DONE (${ledgers.decision?.grade ?? "grade unknown"}); approve to finish the run`,
		}),
	},
	{
		id: "decide-more-work",
		when: (state, ledgers) => state.state === "DECIDE" && ledgers.decision?.done === false,
		action: (state, ledgers) =>
			bookkeep(state, "SELECT_TASK", [], `decision rule requires more work (${ledgers.decision?.grade ?? "grade unknown"}): ${ledgers.decision?.reason ?? ""}`, "loop"),
	},
	{
		id: "decide-spawn",
		when: (state) => state.state === "DECIDE",
		action: (state, ledgers) =>
			spawn(
				state,
				`decide:${completions(ledgers.events, "decide:") + 1}`,
				"supervisor",
				"apply the audit decision rule",
				decideBrief(),
				[".pi/state/DECISION.json"],
			),
	},
	{
		id: "fallback",
		when: () => true,
		action: (state) => none(state, `no rule matched state ${state.state}; this is a bug in the state machine — report it with the current LOOP_STATE.json`),
	},
];

/** The pure transition function. First matching rule wins. */
export function nextAction(state: LoopState, ledgers: LedgerView, options: LoopOptions): Action {
	for (const rule of RULES) {
		if (rule.when(state, ledgers, options)) return rule.action(state, ledgers, options);
	}
	/* istanbul ignore next — the fallback rule matches unconditionally. */
	throw new Error("state machine has no fallback rule (see RULES)");
}

/** Stable one-line rendering used by `status`, `--json`, and the event summary. */
export function describeAction(action: Action): string {
	const parts = [`${action.kind}`, `state=${action.state}`, `key=${action.key}`];
	if (action.kind === "spawn") parts.push(`agent=${action.agent}`, `attempt=${action.attempt ?? 1}`);
	if (action.kind === "bookkeep") parts.push(`to=${action.to}`);
	if (action.kind === "merge") parts.push(`pr=${action.pr_id}`);
	if (action.kind === "gate") parts.push(`gate=${action.gate}`);
	if (action.kind === "hpc") parts.push(`op=${action.op}`, `experiment=${action.experiment_id}`);
	return parts.join(" ");
}

export function resumeHint(action: Action): string {
	return `next: ${describeAction(action)} — ${action.summary}`;
}
