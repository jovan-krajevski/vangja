import { strict as assert } from "node:assert";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { test } from "node:test";
import {
	formatDatasetStatus,
	formatDatasetWidget,
	parseDatasetStatus,
	readDatasetStatus,
} from "../../extensions/dataset-status/status.ts";

test("formatDatasetStatus matches the required compact status line", () => {
	const status = {
		schema: "vangja-next-status/1",
		total: 8,
		done: 3,
		rejected: 1,
		left: 4,
		vangja_wins: 2,
		active: "T04_eurostat_mortality",
		datasets: [
			{ id: "T01_opsd_load", dataset_id: "A2_opsd", status: "done", win: true },
			{ id: "T03_epa_ozone", dataset_id: "A5_ozone", status: "done", win: false },
			{ id: "T08_camels_streamflow", dataset_id: "A6_camels", status: "rejected" },
			{ id: "T04_eurostat_mortality", dataset_id: "A4_mortality", status: "active" },
		],
		updated_at: "2026-12-18T00:00:00Z",
	};
	assert.equal(
		formatDatasetStatus(status),
		"DATASETS done=3/8 · wins=2 · rejected=1 · left=4",
	);
	const widget = formatDatasetWidget(status);
	assert.equal(widget[0], "DATASETS done=3/8 · wins=2 · rejected=1 · left=4");
	assert.match(widget.join("\n"), /active task: T04_eurostat_mortality/);
	assert.match(widget.join("\n"), /A2_opsd=done:WIN/);
	assert.match(widget.join("\n"), /A5_ozone=done:no-win/);
});

test("parseDatasetStatus derives missing left and tolerates malformed input", () => {
	assert.equal(parseDatasetStatus(null), null);
	assert.equal(parseDatasetStatus([]), null);
	assert.equal(formatDatasetStatus(null), "DATASETS pending");
	const parsed = parseDatasetStatus({ schema: "vangja-next-status/1", total: 8, done: 2, rejected: 1, vangja_wins: 1 });
	assert.ok(parsed);
	assert.equal(parsed.left, 5);
	assert.equal(
		formatDatasetStatus(parsed),
		"DATASETS done=2/8 · wins=1 · rejected=1 · left=5",
	);
});

test("readDatasetStatus reads next_loop/STATUS.json atomically-written content", () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "next-loop-status-"));
	try {
		fs.mkdirSync(path.join(root, "next_loop"), { recursive: true });
		fs.writeFileSync(
			path.join(root, "next_loop", "STATUS.json"),
			JSON.stringify({
				schema: "vangja-next-status/1",
				total: 8,
				done: 0,
				rejected: 0,
				left: 8,
				vangja_wins: 0,
				active: null,
				datasets: [],
				updated_at: "2026-12-18T00:00:00Z",
			}),
		);
		const parsed = readDatasetStatus(root);
		assert.ok(parsed);
		assert.equal(formatDatasetStatus(parsed), "DATASETS done=0/8 · wins=0 · rejected=0 · left=8");
		fs.writeFileSync(path.join(root, "next_loop", "STATUS.json"), "{not json");
		assert.equal(readDatasetStatus(root), null);
	} finally {
		fs.rmSync(root, { recursive: true, force: true });
	}
});
