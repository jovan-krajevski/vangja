"""Filesystem layout helpers for the Vangja challenge loop.

The challenge loop is intentionally self-contained under
``loop/dev/challenge/``.  Nothing in this module writes outside that tree
except read-only inspection of the repository.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def find_repo_root(start: Path | str | None = None) -> Path:
    """Return the repository root containing ``src/vangja`` and ``.git``."""
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists() and (candidate / "src" / "vangja").is_dir():
            return candidate
    # Fallback: the challenge directory lives at <root>/loop/dev/challenge.
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "vangja").is_dir():
            return candidate
    return current


ROOT = find_repo_root()
LOOP = ROOT / "loop"
BEHAVIOR_CHANGE_LEDGER = LOOP / "BEHAVIOR_CHANGE_LEDGER.md"
BEHAVIOR_CHANGE_LEDGER_REL = "loop/BEHAVIOR_CHANGE_LEDGER.md"
DATASET_TESTING_GUIDE = LOOP / "01-vangja-dataset-testing-guide.md"
CHALLENGE_LOOP_GUIDE = LOOP / "02-challenge-loop-guide.md"
CHALLENGE = LOOP / "dev" / "challenge"
SPECS = CHALLENGE / "specs"
PROBES = CHALLENGE / "probes"
FIXTURES = CHALLENGE / "fixtures"
RUNS = CHALLENGE / "runs"
CAMPAIGNS = CHALLENGE / "campaigns"
REPORTS = CHALLENGE / "reports"
CACHE = CHALLENGE / "cache"
TRANSCRIPTS = CHALLENGE / "transcripts"
INDEX_MD = CHALLENGE / "INDEX.md"
STATE_JSON = CHALLENGE / "state.json"
ORCHESTRATOR_INSTRUCTIONS = CHALLENGE / "orchestrator_instructions.md"

LEGACY_TRANSCRIPTS = {
    "pymcon": TRANSCRIPTS
    / "pymcon_2020_hierarchical_time_series_with_prophet_and_pymc.md",
    "pydata": TRANSCRIPTS
    / "pydata_jeddah_bayesian_hierarchical_time_series_with_prophet_and_pymc3.md",
}

SPEC_STATUSES = {
    "draft",
    "active",
    "verified",
    "change-proposed",
    "known-deviation",
    "reverted",
    "blocked",
}

CAMPAIGN_TERMINAL_STATUSES = {
    "completed",
    "completed_with_blocked",
    "failed_preflight",
}
CAMPAIGN_PAUSED_STATUSES = {"paused_budget", "paused_checkpoint"}
CAMPAIGN_ACTIVE_STATUSES = {"running"}
DEFAULT_CAMPAIGN_HOURS = 48.0
IMPROVEMENT_MARGIN = 0.01

SPEC_AREA_ORDER = (
    "matrices",
    "core",
    "components",
    "datasets",
    "models",
)


def ensure_directories() -> None:
    for directory in (
        SPECS,
        PROBES,
        FIXTURES,
        RUNS,
        CAMPAIGNS,
        REPORTS,
        CACHE,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", str(value)).strip("-").lower()
    return value or "item"


def short_hash(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def relative_to_root(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
