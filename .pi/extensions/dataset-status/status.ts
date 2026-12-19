/**
 * Pure helpers for the next_loop dataset status bar line.
 *
 * Reads next_loop/STATUS.json written by the lightweight Python loop. Kept
 * free of pi imports so node --test can exercise the formatting directly.
 */

import * as fs from "node:fs";
import * as path from "node:path";

export interface DatasetStatus {
	schema: string;
	total: number;
	done: number;
	rejected: number;
	left: number;
	vangja_wins: number;
	active: string | null;
	datasets: Array<{
		id?: string;
		dataset_id?: string;
		slug?: string;
		status?: string;
		win?: boolean | null;
	}>;
	updated_at?: string;
}

export const DATASET_STATUS_REL = path.join("next_loop", "STATUS.json");

function finiteCount(value: unknown, fallback = 0): number {
	return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function parseDatasetStatus(raw: unknown): DatasetStatus | null {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
	const obj = raw as Record<string, unknown>;
	const total = finiteCount(obj.total);
	const done = finiteCount(obj.done);
	const rejected = finiteCount(obj.rejected);
	const left = obj.left === undefined ? Math.max(0, total - done - rejected) : finiteCount(obj.left);
	const wins = finiteCount(obj.vangja_wins);
	const datasets = Array.isArray(obj.datasets) ? (obj.datasets as DatasetStatus["datasets"]) : [];
	return {
		schema: typeof obj.schema === "string" ? obj.schema : "vangja-next-status/1",
		total,
		done,
		rejected,
		left,
		vangja_wins: wins,
		active: typeof obj.active === "string" ? obj.active : null,
		datasets,
		updated_at: typeof obj.updated_at === "string" ? obj.updated_at : undefined,
	};
}

export function readDatasetStatus(root: string): DatasetStatus | null {
	try {
		const file = path.join(root, DATASET_STATUS_REL);
		if (!fs.existsSync(file)) return null;
		return parseDatasetStatus(JSON.parse(fs.readFileSync(file, "utf8")));
	} catch {
		return null;
	}
}

export function formatDatasetStatus(status: DatasetStatus | null): string {
	if (!status) return "DATASETS pending";
	return `DATASETS done=${status.done}/${status.total} · wins=${status.vangja_wins} · rejected=${status.rejected} · left=${status.left}`;
}

export function formatDatasetWidget(status: DatasetStatus | null): string[] {
	if (!status) return ["next_loop: waiting for next_loop/STATUS.json"];
	const lines = [formatDatasetStatus(status)];
	if (status.active) lines.push(`active task: ${status.active}`);
	const parts = status.datasets.map((row) => {
		const label = row.dataset_id ?? row.slug ?? row.id ?? "dataset";
		let state = row.status ?? "?";
		if (state === "done") state = row.win === true ? "done:WIN" : "done:no-win";
		return `${label}=${state}`;
	});
	if (parts.length > 0) lines.push(parts.join(" · "));
	if (status.updated_at) lines.push(`updated ${status.updated_at}`);
	return lines;
}
