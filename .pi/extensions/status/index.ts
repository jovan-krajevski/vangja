/**
 * Legacy old-loop status widget — TUI footer registration disabled.
 *
 * The finished old loop is DONE and the human requested a clean pi footer:
 * no `LOOP ...` status/widget should be painted from `.pi/state`.  Pure helper
 * modules `./status.ts` remain for historical CLI/tests, but this active entry
 * point registers nothing and paints no footer/status/widget.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function disabledLegacyStatusExtension(_pi: ExtensionAPI): void {
	// Intentionally empty: no status, widget, ledger tool renderer or polling.
}
