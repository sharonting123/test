#!/usr/bin/env python3
"""Print a readable directory tree for the current folder or a target path."""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_EXCLUDES = {
    ".git",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
}


def iter_children(path: Path, show_hidden: bool, excludes: set[str]) -> list[Path]:
    children = []
    for child in path.iterdir():
        if child.name in excludes:
            continue
        if not show_hidden and child.name.startswith("."):
            continue
        children.append(child)
    return sorted(children, key=lambda item: (not item.is_dir(), item.name.lower()))


def render_tree(
    path: Path,
    *,
    prefix: str = "",
    max_depth: int | None = None,
    show_hidden: bool = False,
    excludes: set[str],
) -> list[str]:
    if max_depth is not None and max_depth < 0:
        return []

    lines: list[str] = []
    children = iter_children(path, show_hidden, excludes)

    for index, child in enumerate(children):
        is_last = index == len(children) - 1
        branch = "└── " if is_last else "├── "
        suffix = "\\" if child.is_dir() else ""
        lines.append(f"{prefix}{branch}{child.name}{suffix}")

        if child.is_dir():
            next_prefix = f"{prefix}{'    ' if is_last else '│   '}"
            next_depth = None if max_depth is None else max_depth - 1
            lines.extend(
                render_tree(
                    child,
                    prefix=next_prefix,
                    max_depth=next_depth,
                    show_hidden=show_hidden,
                    excludes=excludes,
                )
            )

    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a directory tree for the current folder or a target path."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Directory to inspect (defaults to current working directory).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum directory depth to print. Use a negative value for unlimited depth.",
    )
    parser.add_argument(
        "--show-hidden",
        action="store_true",
        help="Include hidden files and directories.",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="NAME",
        help="Keep an excluded directory name in the output. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.path).resolve()
    if not root.exists():
        raise SystemExit(f"Path does not exist: {root}")
    if not root.is_dir():
        raise SystemExit(f"Path is not a directory: {root}")

    excludes = set(DEFAULT_EXCLUDES)
    excludes.difference_update(args.include)
    max_depth = None if args.max_depth < 0 else args.max_depth

    print(f"{root}\\")
    for line in render_tree(
        root,
        max_depth=max_depth,
        show_hidden=args.show_hidden,
        excludes=excludes,
    ):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
