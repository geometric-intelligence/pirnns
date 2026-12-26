"""Checkout locations and explicitly configured execution storage."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = next((p for p in PACKAGE_ROOT.parents if (p / "pyproject.toml").is_file()), Path.cwd())

def require_runs_root():
    """Require configured storage or the server data-disk symlink before writing."""
    configured = os.environ.get("LEARNING_DYNAMICS_RUNS")
    link = PROJECT_ROOT / "runs"
    if configured:
        candidate = Path(configured).expanduser()
    elif link.is_symlink():
        candidate = link.resolve()
    else:
        raise RuntimeError("Execution storage is not configured. Link runs to the server data disk or set LEARNING_DYNAMICS_RUNS; local run directories are never created automatically.")
    if not candidate.is_dir():
        raise RuntimeError(f"Execution storage must already exist: {candidate}")
    return candidate.resolve()
