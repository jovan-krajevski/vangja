/**
 * Legacy dataset-status extension — footer display deliberately disabled.
 *
 * The human requested cleanup of the pi footer/info area: the old
 * `DATASETS done=...` status line and queued-dataset widget must not be shown.
 * The pure formatting helpers in ./status.ts remain for historical tests;
 * this entry point registers nothing and paints no status or widget.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function disabledDatasetStatusExtension(_pi: ExtensionAPI): void {
	// Intentionally empty: no status, widget, polling timer or notifications.
}
