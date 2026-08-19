"""用户输入路径规范化。"""

from __future__ import annotations

from pathlib import Path


def normalize_user_path(raw: str | Path, *, base_dir: Path | None = None) -> Path:
    """规范化用户在 UI 中填写的路径。

    支持相对路径、绝对路径，以及 Windows「复制为路径」带来的引号包裹形式，
    例如 ``"C:\\Users\\...\\GBOC-main"``。
    """
    text = str(raw).strip()
    if not text:
        return Path(".")

    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()

    path = Path(text).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path

    try:
        return path.resolve()
    except OSError:
        return path
