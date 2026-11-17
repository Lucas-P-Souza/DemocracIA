import subprocess
from datetime import datetime

from democracia.settings import PROJECT_ROOT


def git_revision() -> str:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!eval/reports"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{revision}-dirty" if dirty else revision


def format_run_metadata(entries: dict[str, object]) -> str:
    header = {"Date": datetime.now().isoformat(timespec="seconds"), "Commit": git_revision()}
    lines = [f"- **{key}:** `{value}`" for key, value in {**header, **entries}.items()]
    return "\n".join(lines) + "\n"
