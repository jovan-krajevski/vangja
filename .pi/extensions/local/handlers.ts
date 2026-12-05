/**
 * Local compute handlers: the same evidence discipline as the HPC tools, with a
 * detached process instead of sbatch.
 *
 * Prohibitions mirror plan/06: one job at a time, no cancellation without an
 * instruction, no invented results, and a manifest with a SHA-256 per file.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { loadProjectConfig } from "../../lib/config.ts";
import { requireString, checkCapability, ok, fail, readLedger, type LedgerContext, type ToolTextResult } from "../ledger/store.ts";
import { handleExperimentUpdate } from "../ledger/handlers.ts";
import { appendRecord } from "../ledger/store.ts";
import { resetLocalJob } from "./runner.ts";
import { hasCancelInstruction } from "../hpc/handlers.ts";
import { projectLatest } from "../../lib/records.ts";
import {
	activeLocalJobs,
	cancelLocalJob,
	fetchLocalArtifacts,
	localStatus,
	readLocalJob,
	submitLocalJob,
	tailLocalLog,
	type LocalStatus,
} from "./runner.ts";

export interface LocalContext extends LedgerContext {
	root: string;
}

function latestExperiment(root: string, experimentId: string): Record<string, unknown> | null {
	const experiments = readLedger(root, "experiment");
	return (
		(projectLatest(experiments as Array<{ id?: string; seq: number }>).find(
			(record) => record.id === experimentId,
		) as Record<string, unknown> | undefined) ?? null
	);
}

function computeDefaults(root: string): { wallClockHours: number; noProgressMinutes: number; pollSeconds: number; device: string } {
	try {
		const project = loadProjectConfig(root) as unknown as Record<string, unknown>;
		const compute = (project.compute ?? {}) as Record<string, unknown>;
		return {
			wallClockHours: Number(compute.wallClockHours ?? 24),
			noProgressMinutes: Number(compute.noProgressMinutes ?? 30),
			pollSeconds: Number(compute.pollSeconds ?? 120),
			device: String(compute.device ?? "cpu"),
		};
	} catch {
		return { wallClockHours: 24, noProgressMinutes: 30, pollSeconds: 120, device: "cpu" };
	}
}

export function handleLocalSubmit(args: { experiment_id: string }, ctx: LocalContext): ToolTextResult {
	try {
		checkCapability(ctx, "local_submit");
		const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
		const record = latestExperiment(ctx.root, experimentId);
		if (!record) return fail(`unknown experiment ${experimentId}`);
		const status = String(record.status ?? "");
		if (status !== "running" && status !== "queued") {
			return fail(`experiment ${experimentId} is ${status}; only a queued/running record can start locally`);
		}
		const already = readLocalJob(ctx.root, experimentId);
		if (already) {
			const current = localStatus(ctx.root, experimentId);
			if (current.alive) return fail(`experiment ${experimentId} is already running (pid ${current.pid})`);
			return fail(
				`experiment ${experimentId} already has a local job record from attempt ${already.attempt} ` +
					`(state ${current.state}); records are append-only, use local_resume for a new attempt`,
			);
		}
		const command = String(record.command ?? "");
		const checkpoints = (record.checkpoints ?? {}) as Record<string, unknown>;
		const progressRelative = String(checkpoints.progressFile ?? "");
		if (command.trim() === "") return fail(`experiment ${experimentId} has no command`);
		if (progressRelative.trim() === "") {
			return fail(`experiment ${experimentId} has no checkpoints.progressFile; the watchdog cannot run without a progress marker`);
		}
		const checkpointDir = String(checkpoints.dir ?? "");
		if (checkpointDir.trim() === "") return fail(`experiment ${experimentId} has no checkpoints.dir`);
		const expectedOutputs = Array.isArray(record.expectedOutputs) ? (record.expectedOutputs as string[]) : [];
		if (expectedOutputs.length === 0) return fail(`experiment ${experimentId} declares no expectedOutputs`);
		const active = activeLocalJobs(ctx.root).filter((job) => job.experiment_id !== experimentId);
		if (active.length > 0) {
			return fail(
				`refused: ${active.map((job) => `${job.experiment_id}(pid ${job.pid})`).join(", ")} is active. ` +
					"One local job at a time (single-slot rule).",
				{ active: active.map((job) => job.experiment_id) },
			);
		}
		const defaults = computeDefaults(ctx.root);
		const resources = (record.resources ?? {}) as Record<string, unknown>;
		fs.mkdirSync(path.resolve(ctx.root, checkpointDir), { recursive: true });
		const result = submitLocalJob({
			experimentId,
			attempt: Number(record.attempt ?? 1),
			command,
			root: ctx.root,
			wallClockMinutes: Number(resources.wallClockHours ?? defaults.wallClockHours) * 60,
			noProgressMinutes: Number(resources.noProgressMinutes ?? defaults.noProgressMinutes),
			expectedOutputs,
			seeds: Array.isArray(record.seeds) ? (record.seeds as number[]) : [],
			dataHash: String(record.data_hash ?? "unknown"),
			checkpointDir,
			// HPC convention: a bare progressFile is relative to the checkpoint
			// directory; a repo-relative path (starts with .pi/ or /) is accepted
			// for records written by the study scripts and older fixtures.
			progressFile: path.isAbsolute(progressRelative)
				? progressRelative
				: progressRelative.startsWith(".pi/") || progressRelative.startsWith("./")
					? path.resolve(ctx.root, progressRelative)
					: path.resolve(ctx.root, checkpointDir, progressRelative),
			device: (String(resources.device ?? defaults.device) === "gpu" ? "gpu" : "cpu") as "cpu" | "gpu",
		});
		if (!result.ok || !result.job) return fail(`local submit failed: ${result.reason}`);
		const update = handleExperimentUpdate(
			{
				experiment_id: experimentId,
				status: status === "queued" ? "running" : undefined,
				evidence: `local run started: pid ${result.job.pid}, log ${path.relative(ctx.root, result.job.log_file)}`,
				fields: {
					job_id: `local:${result.job.pid}`,
					submit: {
						pid: result.job.pid,
						pgid: result.job.pgid,
						started_at: result.job.started_at,
						device: result.job.device,
						log: path.relative(ctx.root, result.job.log_file),
					},
				},
			},
			ctx,
		);
		if (update.isError) {
			// The process is already running; surface the ledger problem loudly.
			return fail(`local job started (pid ${result.job.pid}) but the ledger update failed: ${update.content[0]?.text}`);
		}
		return ok(
			`local job ${experimentId} started: pid ${result.job.pid}, device ${result.job.device}, ` +
				`wall ${(result.job.wall_clock_minutes / 60).toFixed(1)}h, no-progress ${result.job.no_progress_minutes} min`,
			{ job: result.job, update: update.details },
		);
	} catch (error) {
		return fail((error as Error).message);
	}
}

export function handleLocalStatus(args: { experiment_id: string }, ctx: LocalContext): ToolTextResult {
	const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
	const status = localStatus(ctx.root, experimentId);
	return ok(formatStatus(status), { status });
}

export function formatStatus(status: LocalStatus): string {
	const parts = [
		`${status.experiment_id}: ${status.state}`,
		status.pid === null ? null : `pid ${status.pid}`,
		status.elapsed_minutes === null ? null : `elapsed ${status.elapsed_minutes.toFixed(1)} min`,
		status.completed === null ? null : `progress ${status.completed}/${status.total ?? "?"}`,
		status.progress_age_minutes === null ? null : `last progress ${status.progress_age_minutes.toFixed(1)} min ago`,
		status.units_per_hour === null ? null : `${status.units_per_hour.toFixed(1)} units/h`,
		status.eta_minutes === null ? null : `ETA ${status.eta_minutes.toFixed(0)} min`,
		status.cpu_seconds === null ? null : `cpu ${status.cpu_seconds.toFixed(0)} s`,
		status.exit_code === null ? null : `exit ${status.exit_code}`,
	].filter((part): part is string => part !== null);
	return `${parts.join("; ")} — ${status.reason}`;
}

export function handleLocalTail(args: { experiment_id: string; lines?: number }, ctx: LocalContext): ToolTextResult {
	const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
	return ok(tailLocalLog(ctx.root, experimentId, args.lines ?? 50), { experiment_id: experimentId });
}

export function handleLocalCancel(
	args: { experiment_id: string; reason: string; next_status?: string },
	ctx: LocalContext,
): ToolTextResult {
	try {
		checkCapability(ctx, "local_cancel");
		const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
		const reason = requireString(args as unknown as Record<string, unknown>, "reason", "the instruction being executed");
		if (!hasCancelInstruction(ctx.root, experimentId)) {
			return fail(
				`refused: no cancellation instruction names ${experimentId}. Record a decision or an event with ` +
					`instruction="cancel" first; a local job is not killed silently.`,
			);
		}
		const record = latestExperiment(ctx.root, experimentId);
		if (!record) return fail(`unknown experiment ${experimentId}`);
		const result = cancelLocalJob(ctx.root, experimentId, "SIGTERM");
		if (!result.ok) return fail(result.reason);
		const current = String(record.status ?? "");
		const next = args.next_status ?? "cancelled";
		const legal = current === next ? undefined : next;
		const update = handleExperimentUpdate(
			{
				experiment_id: experimentId,
				status: legal,
				evidence: `local cancel: ${result.reason}; ${reason}`,
				fields: { lastState: "CANCELLED", stderrTail: result.reason },
			},
			ctx,
		);
		if (update.isError) return fail(`cancelled the process but the ledger update failed: ${update.content[0]?.text}`);
		return ok(`cancelled ${experimentId}: ${result.reason}`, { experiment_id: experimentId });
	} catch (error) {
		return fail((error as Error).message);
	}
}

export function handleLocalFetch(args: { experiment_id: string }, ctx: LocalContext): ToolTextResult {
	try {
		checkCapability(ctx, "local_read");
		const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
		const record = latestExperiment(ctx.root, experimentId);
		if (!record) return fail(`unknown experiment ${experimentId}`);
		const current = String(record.status ?? "");
		if (current === "running") {
			const collecting = handleExperimentUpdate(
				{
					experiment_id: experimentId,
					status: "collecting",
					evidence: "local job ended; verifying declared outputs and hashing them",
				},
				ctx,
			);
			if (collecting.isError) return collecting;
		}
		const result = fetchLocalArtifacts(ctx.root, experimentId);
		if (!result.ok) {
			handleExperimentUpdate(
				{
					experiment_id: experimentId,
					status: "collection-failed",
					evidence: result.reason,
					fields: { missingOutputs: result.missing },
				},
				ctx,
			);
			return fail(`collection failed: ${result.reason}`, { missing: result.missing });
		}
		const status = localStatus(ctx.root, experimentId);
		const update = handleExperimentUpdate(
			{
				experiment_id: experimentId,
				status: "collected",
				evidence: result.reason,
				fields: {
					collection: { manifest: result.manifestPath, files: result.files },
					progress: {
						completed: status.completed,
						total: status.total,
						elapsed_minutes: status.elapsed_minutes,
						units_per_hour: status.units_per_hour,
						exit_code: status.exit_code,
					},
					progressHistory: [
						...(Array.isArray(record.progressHistory) ? (record.progressHistory as unknown[]) : []),
						{ attempt: Number(record.attempt ?? 1), completed: status.completed ?? 0 },
					],
				},
			},
			ctx,
		);
		if (update.isError) return update;
		return ok(`collected ${experimentId}: ${result.reason}`, { manifest: result.manifestPath });
	} catch (error) {
		return fail((error as Error).message);
	}
}

export function handleLocalResume(
	args: { experiment_id: string; reason: string },
	ctx: LocalContext,
): ToolTextResult {
	try {
		checkCapability(ctx, "local_requeue");
		const experimentId = requireString(args as unknown as Record<string, unknown>, "experiment_id", "e.g. E-0007");
		const reason = requireString(args as unknown as Record<string, unknown>, "reason", "the decision being executed");
		const record = latestExperiment(ctx.root, experimentId);
		if (!record) return fail(`unknown experiment ${experimentId}`);
		const status = String(record.status ?? "");
		if (!["timed_out", "interrupted_clean", "failed", "collection-failed", "requeue_requested"].includes(status)) {
			return fail(`experiment ${experimentId} is ${status}; only a stopped attempt can be resumed`);
		}
		if (status !== "requeue_requested") {
			const requested = handleExperimentUpdate(
				{
					experiment_id: experimentId,
					status: "requeue_requested",
					evidence: `requeue requested: ${reason}`,
				},
				ctx,
			);
			if (requested.isError) return requested;
		}
		const attempt = Number(record.attempt ?? 1) + 1;
		// The runner re-runs the same command; the study scripts skip completed
		// cells, so this is a true resume, not a restart. The previous attempt's
		// job record is archived so submit can write the new one.
		resetLocalJob(ctx.root, experimentId);
		appendRecord(
			ctx.root,
			"experiment",
			{
				...record,
				id: experimentId,
				status: "queued",
				attempt,
				job_id: undefined,
				requeue: { attempt, reason, at: new Date().toISOString() },
				evidence: [
					...(Array.isArray(record.evidence) ? record.evidence : []),
					`attempt ${attempt} queued: ${reason}`,
				],
			},
			ctx,
		);
		return ok(`experiment ${experimentId} queued for attempt ${attempt}: ${reason}`, { attempt });
	} catch (error) {
		return fail((error as Error).message);
	}
}
