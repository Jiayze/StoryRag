import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PORTABLE_MARKER = "portable.flag"


def application_data_root() -> Path:
    # Source and wheel installs can reopen an existing library together with its .env.
    override = os.getenv("STORYRAG_DATA_DIR")
    if override:
        root = Path(override).expanduser()
        if not root.is_absolute() or not root.is_dir():
            raise ValueError("STORYRAG_DATA_DIR 必须是已存在的数据目录的绝对路径。")
        return root.resolve()
    if getattr(sys, "frozen", False):
        install_dir = Path(sys.executable).resolve().parent
        if (install_dir / PORTABLE_MARKER).is_file():
            return install_dir / "data"
    elif PROJECT_ROOT.name.lower() not in {"site-packages", "dist-packages"}:
        return PROJECT_ROOT
    # A wheel's site-packages directory is neither a workspace nor a safe home for credentials.
    local_app_data = os.getenv("LOCALAPPDATA")
    return (Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local") / "StoryRAG"


def read_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values.setdefault(key, value)
    return values


def load_project_env(filename: str = ".env", *, base_dir: Path | None = None) -> None:
    """Explicit compatibility entry point for standalone evaluation scripts."""
    for key, value in read_env_file((base_dir or application_data_root()) / filename).items():
        os.environ.setdefault(key, value)


def resolve_project_path(value: str | Path | None, default: str | Path) -> Path:
    raw_value = default if value is None or str(value).strip() == "" else value
    path = Path(raw_value)
    if not path.is_absolute():
        path = application_data_root() / path
    return path.resolve()
