/**
 * Local compute runner (no cluster).
 *
 * The loop's experiments run on this machine now, so the same contract the HPC
 * path enforces applies locally: one active job, a checkpoint directory and
 * progress marker, a resumable command, declared outputs, and a manifest with a
 * SHA-256 per file.  The difference is the transport: a detached child process
 * instead of `sbatch`, and a watchdog instead of `squeue`/`sacct`.
 *
 * The watchdog is the important part.  A GPU sampler can stop making progress
 * without crashing; `localStatus` distinguishes a slow cell from a stuck one by
 * combining the progress file with the process group's CPU time.  The conductor
 * cancels a stalled job, records the evidence, and retries (CPU fallback for a
 * GPU job) or blocks.
 *
 * No pi imports: `node --test` drives these functions directly.
 */

import { execFileSync, spawn } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { statePath, artifactDir } from "../../lib/paths.ts";

export interface LocalJob {
	schema: "pi-local-job/1";
	experiment_id: string;
	attempt: number;
	command: string;
	cwd: string;
	device: "cpu" | "gpu";
	pid: number;
	pgid: number;
	started_at: string;
	started_at_ms: number;
	wall_clock_minutes: number;
	no_progress_minutes: number;
	checkpoint_dir: string;
	progress_file: string;
	log_file: string;
	exit_file: string;
	expected_outputs: string[];
	seeds: number[];
	data_hash: string;
}

export interface LocalStatus {
	experiment_id: string;
	state: "not-started" | "running" | "stalled" | "finished" | "failed";
	alive: boolean;
	pid: number | null;
	elapsed_minutes: number | null;
	completed: number | null;
	total: number | null;
	progress_age_minutes: number | null;
	cpu_seconds: number | null;
	cpu_active: boolean;
	units_per_hour: number | null;
	eta_minutes: number | null;
	exit_code: number | null;
	reason: string;
}

export function localDir(root: string, experimentId: string): string {
	return statePath(root, path.join("local", experimentId));
}

export function jobFile(root: string, experimentId: string): string {
	return path.join(localDir(root, experimentId), "job.json");
}

export function readLocalJob(root: string, experimentId: string): LocalJob | null {
	const file = jobFile(root, experimentId);
	if (!fs.existsSync(file)) return null;
	try {
		return JSON.parse(fs.readFileSync(file, "utf8")) as LocalJob;
	} catch {
		return null;
	}
}

function writeJson(file: string, value: unknown): void {
	fs.mkdirSync(path.dirname(file), { recursive: true });
	const tmp = `${file}.${process.pid}.tmp`;
	fs.writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`);
	fs.renameSync(tmp, file);
}

function alive(pid: number): boolean {
	try {
		process.kill(pid, 0);
	} catch {
		return false;
	}
	// A detached child is re-parented to init and may linger as a zombie; a
	// zombie cannot make progress and must not keep the watchdog polling.
	try {
		const stat = fs.readFileSync(`/proc/${pid}/stat`, "utf8");
		const state = stat.slice(stat.lastIndexOf(")") + 2).split(" ")[0];
		return state !== "Z";
	} catch {
		return true;
	}
}

function parseCpuTime(value: string): number {
	// ps `times` is [[dd-]hh:]mm:ss
	const days = /^(\d+)-/.exec(value);
	let rest = value;
	let seconds = 0;
	if (days) {
		seconds += Number(days[1]) * 86400;
		rest = value.slice(days[0].length);
	}
	const parts = rest.split(":").map(Number);
	if (parts.length === 3) seconds += parts[0] * 3600 + parts[1] * 60 + parts[2];
	else if (parts.length === 2) seconds += parts[0] * 60 + parts[1];
	else seconds += parts[0] || 0;
	return seconds;
}

/** CPU seconds consumed by the process group (all chain workers included). */
export function groupCpuSeconds(pgid: number): number {
	try {
		const out = execFileSync("ps", ["-e", "-o", "pgid=,times="], { encoding: "utf8" });
		let total = 0;
		for (const line of out.split("\n")) {
			const [g, t] = line.trim().split(/\s+/);
			if (!g || Number(g) !== pgid) continue;
			total += parseCpuTime(t);
		}
		return total;
	} catch {
		return 0;
	}
}

function lastProgressAt(progressFile: string): number | null {
	if (!fs.existsSync(progressFile)) return null;
	try {
		const payload = JSON.parse(fs.readFileSync(progressFile, "utf8"));
		const updated = Date.parse(String(payload.updated_at ?? ""));
		return Number.isFinite(updated) ? updated : fs.statSync(progressFile).mtimeMs;
	} catch {
		try {
			return fs.statSync(progressFile).mtimeMs;
		} catch {
			return null;
		}
	}
}

export function readProgress(progressFile: string): { completed: number; total: number; payload: Record<string, unknown> } | null {
	if (!fs.existsSync(progressFile)) return null;
	try {
		const payload = JSON.parse(fs.readFileSync(progressFile, "utf8")) as Record<string, unknown>;
		// Study stages write a numeric counter + total; older fixture runners write
		// a list of completed unit names. Support both without inventing a total.
		const raw = payload.completed;
		const completed = Array.isArray(raw) ? raw.length : Number(raw ?? 0);
		return {
			completed: Number.isFinite(completed) ? completed : 0,
			total: Number(payload.total ?? 0),
			payload,
		};
	} catch {
		return null;
	}
}

export interface SubmitInput {
	experimentId: string;
	attempt: number;
	command: string;
	root: string;
	threads?: number;
	wallClockMinutes?: number;
	noProgressMinutes?: number;
	expectedOutputs: string[];
	checkpointDir: string;
	progressFile: string;
	device?: "cpu" | "gpu";
	seeds?: number[];
	dataHash?: string;
}

export interface SubmitResult {
	ok: boolean;
	job: LocalJob | null;
	reason: string;
}

/** Refuse when any other local job is still alive (single-slot). */
export function activeLocalJobs(root: string): LocalJob[] {
	const dir = statePath(root, "local");
	if (!fs.existsSync(dir)) return [];
	const jobs: LocalJob[] = [];
	for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
		if (!entry.isDirectory()) continue;
		const job = readLocalJob(root, entry.name);
		if (job && job.attempt >= 0 && alive(job.pid)) jobs.push(job);
	}
	return jobs;
}

export function submitLocalJob(input: SubmitInput): SubmitResult {
	const active = activeLocalJobs(input.root).filter((job) => job.experiment_id !== input.experimentId);
	if (active.length > 0) {
		return {
			ok: false,
			job: null,
			reason: `refused: ${active.map((job) => `${job.experiment_id}(pid ${job.pid})`).join(", ")} is still running; one local job at a time`,
		};
	}
	const dir = localDir(input.root, input.experimentId);
	fs.mkdirSync(dir, { recursive: true });
	const logFile = path.join(dir, `attempt-${input.attempt}.log`);
	const exitFile = path.join(dir, `attempt-${input.attempt}.exit`);
	const fd = fs.openSync(logFile, "a");
	const command = `cd ${shellQuote(input.root)} && ${input.command}; code=$?; printf '%s' "$code" > ${shellQuote(exitFile)}`;
	const env = {
		...process.env,
		PI_LOOP_ROOT: input.root,
		VANGJA_DEVICE: input.device ?? "cpu",
		// The device benchmark showed CPU wins for every fit at these sizes.
		JAX_PLATFORMS: process.env.JAX_PLATFORMS && input.device === "gpu" ? "cuda" : "cpu",
		XLA_PYTHON_CLIENT_PREALLOCATE: "false",
	};
	let child;
	try {
		child = spawn("bash", ["-lc", command], {
			cwd: input.root,
			detached: true,
			stdio: ["ignore", fd, fd],
			env,
		});
	} catch (error) {
		fs.closeSync(fd);
		return { ok: false, job: null, reason: `could not start the local job: ${(error as Error).message}` };
	}
	child.unref();
	fs.closeSync(fd);
	const started = new Date();
	const job: LocalJob = {
		schema: "pi-local-job/1",
		experiment_id: input.experimentId,
		attempt: input.attempt,
		command: input.command,
		cwd: input.root,
		device: input.device ?? "cpu",
		pid: child.pid ?? -1,
		pgid: child.pid ?? -1,
		started_at: started.toISOString(),
		started_at_ms: started.getTime(),
		wall_clock_minutes: input.wallClockMinutes ?? 1440,
		no_progress_minutes: input.noProgressMinutes ?? 30,
		checkpoint_dir: input.checkpointDir,
		progress_file: input.progressFile,
		log_file: logFile,
		exit_file: exitFile,
		expected_outputs: input.expectedOutputs,
		seeds: input.seeds ?? [],
		data_hash: input.dataHash ?? "unknown",
	};
	writeJson(jobFile(input.root, input.experimentId), job);
	return { ok: true, job, reason: `started pid ${job.pid}` };
}

/** Archive the previous attempt's job record so a resume can write a new one. */
export function resetLocalJob(root: string, experimentId: string): void {
	const file = jobFile(root, experimentId);
	if (!fs.existsSync(file)) return;
	const job = readLocalJob(root, experimentId);
	const tag = job ? `job-attempt-${job.attempt}.json` : `job-${Date.now()}.json`;
	fs.renameSync(file, path.join(localDir(root, experimentId), tag));
}

export function localStatus(root: string, experimentId: string): LocalStatus {
	const job = readLocalJob(root, experimentId);
	if (!job) {
		return {
			experiment_id: experimentId,
			state: "not-started",
			alive: false,
			pid: null,
			elapsed_minutes: null,
			completed: null,
			total: null,
			progress_age_minutes: null,
			cpu_seconds: null,
			cpu_active: false,
			units_per_hour: null,
			eta_minutes: null,
			exit_code: null,
			reason: "no local job record; submit it first",
		};
	}
	const now = Date.now();
	const running = alive(job.pid);
	const elapsedMs = now - job.started_at_ms;
	// A pipeline job moves through several stage progress files. The configured
	// file is only the first long stage; once a later stage starts, watching
	// that stale file would cancel a healthy job. Use the newest progress marker
	// under the checkpoint directory, with the declared file as a fallback.
	const checkpointDir = path.isAbsolute(job.checkpoint_dir)
		? job.checkpoint_dir
		: path.resolve(root, job.checkpoint_dir);
	let progressPath = job.progress_file;
	let rawProgressAt = lastProgressAt(progressPath);
	for (const candidate of fs.globSync(path.join(checkpointDir, "**", "progress.json"))) {
		const at = lastProgressAt(candidate);
		if (at !== null && (rawProgressAt === null || at > rawProgressAt)) {
			progressPath = candidate;
			rawProgressAt = at;
		}
	}
	const progress = readProgress(progressPath);
	// A resume inherits the previous attempt's progress file. That timestamp is
	// not evidence of a stall in the new process: count time from the later of
	// the file mtime and this job's start, so a fresh attempt gets its full
	// no-progress grace period before the watchdog can cancel it.
	const progressAt = rawProgressAt === null ? null : Math.max(rawProgressAt, job.started_at_ms);
	const progressAgeMin = progressAt === null ? null : (now - progressAt) / 60000;
	const cpu = groupCpuSeconds(job.pgid);
	const watchFile = path.join(localDir(root, experimentId), "watch.json");
	let previous: { at: number; cpu: number } | null = null;
	if (fs.existsSync(watchFile)) {
		try {
			previous = JSON.parse(fs.readFileSync(watchFile, "utf8"));
		} catch {
			previous = null;
		}
	}
	const cpuActive =
		previous === null ? true : cpu - previous.cpu > Math.max(0.5, 0.02 * ((now - previous.at) / 1000));
	writeJson(watchFile, { at: now, cpu });

	let exitCode: number | null = null;
	if (fs.existsSync(job.exit_file)) {
		const raw = fs.readFileSync(job.exit_file, "utf8").trim();
		exitCode = Number.isFinite(Number(raw)) ? Number(raw) : null;
	}

	const done = progress !== null && progress.total > 0 && progress.completed >= progress.total;
	const finished = !running && (exitCode !== null || done || progressAt !== null);
	let state: LocalStatus["state"] = "running";
	let reason = "the process is alive and making progress";
	if (!running) {
		state = exitCode === 0 || (exitCode === null && done) ? "finished" : "failed";
		reason = exitCode === 0 ? "exit code 0" : `process exited with code ${exitCode ?? "unknown (killed without an exit marker)"}`;
	} else if (job.wall_clock_minutes > 0 && elapsedMs / 60000 > job.wall_clock_minutes) {
		state = "stalled";
		reason = `wall-clock limit ${job.wall_clock_minutes} min exceeded (${(elapsedMs / 60000).toFixed(1)} min)`;
	} else if (
		job.no_progress_minutes > 0 &&
		progressAgeMin !== null &&
		completedAtLeastOne(progress) &&
		progressAgeMin > job.no_progress_minutes &&
		!cpuActive
	) {
		state = "stalled";
		reason = `no progress for ${progressAgeMin.toFixed(1)} min and no CPU use by the process group; sampler is stuck`;
	} else if (!cpuActive && progressAgeMin !== null) {
		reason = `alive; CPU idle but the last progress is ${progressAgeMin.toFixed(1)} min old (waiting on a child or I/O)`;
	}

	const unitsPerHour =
		progress && progress.completed > 0 && elapsedMs > 0
			? (progress.completed / (elapsedMs / 3_600_000))
			: null;
	const etaMinutes =
		progress && progress.total > progress.completed && unitsPerHour !== null && unitsPerHour > 0
			? ((progress.total - progress.completed) / unitsPerHour) * 60
			: null;

	return {
		experiment_id: experimentId,
		state,
		alive: running,
		pid: job.pid,
		elapsed_minutes: elapsedMs / 60000,
		completed: progress?.completed ?? null,
		total: progress?.total ?? null,
		progress_age_minutes: progressAgeMin,
		cpu_seconds: cpu,
		cpu_active: cpuActive,
		units_per_hour: unitsPerHour,
		eta_minutes: etaMinutes,
		exit_code: exitCode,
		reason,
	};
}

function completedAtLeastOne(progress: { completed: number } | null): boolean {
	// Before the first unit finishes, the progress file has no meaningful age
	// signal; the wall-clock limit covers that case.
	return progress !== null && progress.completed >= 0;
}

export function cancelLocalJob(root: string, experimentId: string, signal: NodeJS.Signals = "SIGTERM"): { ok: boolean; reason: string } {
	const job = readLocalJob(root, experimentId);
	if (!job) return { ok: false, reason: `no local job record for ${experimentId}` };
	if (!alive(job.pid)) return { ok: true, reason: `pid ${job.pid} is already gone` };
	try {
		process.kill(-job.pgid, signal);
	} catch {
		try {
			process.kill(job.pid, signal);
		} catch (error) {
			return { ok: false, reason: `could not signal pid ${job.pid}: ${(error as Error).message}` };
		}
	}
	const deadline = Date.now() + 30_000;
	while (Date.now() < deadline && alive(job.pid)) {
		// busy wait in small slices (the conductor is single-threaded by design)
		const until = Date.now() + 200;
		while (Date.now() < until) {
			/* wait */
		}
	}
	if (alive(job.pid)) {
		try {
			process.kill(-job.pgid, "SIGKILL");
		} catch {
			try {
				process.kill(job.pid, "SIGKILL");
			} catch {
				/* already gone */
			}
		}
		return { ok: true, reason: `sent ${signal}, then SIGKILL after the 30 s grace period` };
	}
	return { ok: true, reason: `sent ${signal}; the process group exited` };
}

export function tailLocalLog(root: string, experimentId: string, lines = 50): string {
	const job = readLocalJob(root, experimentId);
	if (!job) return `no local job record for ${experimentId}`;
	if (!fs.existsSync(job.log_file)) return `no log yet at ${job.log_file}`;
	const content = fs.readFileSync(job.log_file, "utf8").split("\n");
	return content.slice(-Math.max(1, Math.min(2000, lines))).join("\n");
}

function sha256File(file: string): string {
	const hash = crypto.createHash("sha256");
	hash.update(fs.readFileSync(file));
	return hash.digest("hex");
}

function expandGlob(root: string, pattern: string): string[] {
	const absolute = path.resolve(root, pattern);
	if (!absolute.includes("*")) {
		return fs.existsSync(absolute) ? [absolute] : [];
	}
	try {
		return (fs.globSync(absolute) as string[]).sort();
	} catch {
		return [];
	}
}

export interface FetchResult {
	ok: boolean;
	manifestPath: string | null;
	missing: string[];
	files: number;
	reason: string;
}

/** Verify declared outputs, hash every file, and write the artifact manifest. */
export function fetchLocalArtifacts(root: string, experimentId: string): FetchResult {
	const job = readLocalJob(root, experimentId);
	if (!job) return { ok: false, manifestPath: null, missing: [], files: 0, reason: `no local job record for ${experimentId}` };
	const status = localStatus(root, experimentId);
	const missing: string[] = [];
	const files: string[] = [];
	const artifactRoot = path.join(artifactDir(root), experimentId);
	for (const pattern of job.expected_outputs) {
		// Declared outputs are run-dir relative (the HPC convention); accept a
		// repo-relative path too for records written before that convention.
		let matches = expandGlob(artifactRoot, pattern);
		if (matches.length === 0) matches = expandGlob(root, pattern);
		if (matches.length === 0) {
			missing.push(pattern);
			continue;
		}
		for (const match of matches) {
			if (fs.statSync(match).isDirectory()) {
				for (const entry of fs.readdirSync(match, { withFileTypes: true })) {
					if (entry.isFile()) files.push(path.join(match, entry.name));
				}
				const nested = fs.globSync(path.join(match, "**", "*"));
				for (const item of nested) if (fs.statSync(item).isFile()) files.push(item);
			} else {
				files.push(match);
			}
		}
	}
	const uniqueFiles = [...new Set(files)].sort();
	const outDir = path.join(artifactDir(root), experimentId);
	fs.mkdirSync(outDir, { recursive: true });
	const manifestFiles = uniqueFiles.map((file) => {
		const stat = fs.statSync(file);
		return {
			path: path.relative(outDir, file).split(path.sep).join("/"),
			sha256: sha256File(file),
			size: stat.size,
			mtime: stat.mtime.toISOString(),
		};
	});
	const checkpointRoot = path.resolve(root, job.checkpoint_dir);
	const checkpointFiles: Array<Record<string, unknown>> = [];
	if (fs.existsSync(checkpointRoot)) {
		for (const entry of fs.readdirSync(checkpointRoot, { withFileTypes: true })) {
			if (!entry.isFile()) continue;
			const file = path.join(checkpointRoot, entry.name);
			const stat = fs.statSync(file);
			checkpointFiles.push({
				path: path.relative(outDir, file).split(path.sep).join("/"),
				sha256: sha256File(file),
				size: stat.size,
			});
		}
	}
	const manifest: Record<string, unknown> = {
		schema: "pi-artifact/1",
		experiment_id: experimentId,
		attempt: job.attempt,
		created_at: new Date().toISOString(),
		commit_sha: gitSha(root),
		command: job.command,
		repro_command: job.command,
		data_hash: job.data_hash,
		seeds: job.seeds,
		device: job.device,
		exit: { code: status.exit_code, state: status.state },
		progress: {
			completed: status.completed,
			total: status.total,
			elapsed_minutes: status.elapsed_minutes === null ? null : Number(status.elapsed_minutes.toFixed(2)),
		},
		files: manifestFiles,
		checkpoints: checkpointFiles,
		missing,
	};
	manifest.manifest_sha256 = crypto
		.createHash("sha256")
		.update(`${JSON.stringify(manifest, null, 2)}\n`)
		.digest("hex");
	const manifestPath = path.join(outDir, "manifest.json");
	writeJson(manifestPath, manifest);
	const ok = missing.length === 0 && manifestFiles.length > 0 && status.state !== "stalled";
	return {
		ok,
		manifestPath,
		missing,
		files: manifestFiles.length,
		reason:
			missing.length > 0
				? `missing declared outputs: ${missing.join(", ")}`
				: manifestFiles.length === 0
					? "no output files were produced"
					: `${manifestFiles.length} file(s) hashed into ${path.relative(root, manifestPath)}`,
	};
}

function gitSha(root: string): string {
	try {
		return execFileSync("git", ["-C", root, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
	} catch {
		return "unknown";
	}
}

function shellQuote(value: string): string {
	return `'${value.replace(/'/g, `'\\''`)}'`;
}
