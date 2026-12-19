"""Validate release intent against changed files and calculate one version bump."""

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import NotRequired, TypedDict

RELEASE_FILES = {".python-version", "pyproject.toml", "uv.lock"}
RELEASE_DIRS = ("assets/", "scripts/", "src/")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
PREFIX = re.compile(r"(patch|minor|major): \S[^\r\n]*")
RESERVED = re.compile(r"\s*(patch|minor|major)\s*[:\uff1a]", re.IGNORECASE)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.rstrip("\r\n")


def changed_paths(base: str, head: str) -> list[str]:
    return list(
        filter(
            None,
            git("diff", "--no-renames", "--name-only", "-z", base, head).split("\0"),
        )
    )


def release_paths(paths: list[str]) -> list[str]:
    return [
        path for path in paths if path in RELEASE_FILES or path.startswith(RELEASE_DIRS)
    ]


def release_kind(title: str, paths: list[str]) -> str | None:
    match = PREFIX.fullmatch(title)
    released = release_paths(paths)
    if match is None and RESERVED.match(title) is not None:
        raise ValueError(
            "Use exactly patch: , minor: , or major: followed by a description"
        )
    if len(released) > 0 and match is None:
        raise ValueError("Release changes require a patch: , minor: , or major: title")
    if len(released) == 0 and match is not None:
        raise ValueError("A non-release PR must not use a release prefix")
    return match[1] if match is not None else None


def next_version(previous: str, kind: str) -> str:
    match = VERSION.fullmatch(previous)
    if match is None:
        raise ValueError(f"Invalid release version: {previous}")
    major, minor, patch = map(int, match.groups())
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Invalid release kind: {kind}")


class _ProjectMetadata(TypedDict):
    name: str
    dynamic: NotRequired[list[str]]
    version: NotRequired[str]


class _LockedPackage(TypedDict):
    name: str
    source: dict[str, str]
    version: NotRequired[str]


class _CommitRef(TypedDict):
    sha: str


class _PullRequest(TypedDict):
    head: _CommitRef
    base: _CommitRef
    title: str


def check_packaging(head: str) -> None:
    project: _ProjectMetadata = tomllib.loads(git("show", f"{head}:pyproject.toml"))[
        "project"
    ]
    if (
        project["name"] != "free-claude-code"
        or "version" in project
        or "version" not in project.get("dynamic", [])
    ):
        raise ValueError("FCC must declare a dynamic version without project.version")
    packages: list[_LockedPackage] = tomllib.loads(git("show", f"{head}:uv.lock"))[
        "package"
    ]
    roots = [
        p
        for p in packages
        if p["name"] == "free-claude-code" and p.get("source") == {"editable": "."}
    ]
    if len(roots) != 1 or "version" in roots[0]:
        raise ValueError("uv.lock must have one editable FCC package without a version")


def check(base: str, head: str, title: str) -> None:
    base = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
    head = git("rev-parse", "--verify", "--end-of-options", f"{head}^{{commit}}")
    paths = changed_paths(git("merge-base", base, head), head)
    changes = release_paths(paths)
    print("Release changes: " + (", ".join(changes) if len(changes) > 0 else "none"))
    kind = release_kind(title, paths)
    check_packaging(head)
    print(
        f"Version policy passed: {(kind if kind not in (None, '') else 'no release')}"
    )


class _Arguments(argparse.Namespace):
    base: str | None
    head: str
    title: str | None
    pr_json: Path | None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--base")
    _ = parser.add_argument("--head", required=True)
    _ = parser.add_argument("--title")
    _ = parser.add_argument("--pr-json", type=Path)
    args = parser.parse_args(namespace=_Arguments())
    try:
        if args.pr_json is not None:
            pr: _PullRequest = json.loads(args.pr_json.read_text(encoding="utf-8"))
            if pr["head"]["sha"] != git(
                "rev-parse", "--verify", "--end-of-options", f"{args.head}^{{commit}}"
            ):
                raise ValueError("PR head changed; use the current policy run")
            base, title = pr["base"]["sha"], pr["title"]
        else:
            base, title = args.base, args.title
        if base in (None, "") or title is None:
            raise ValueError("Provide --pr-json or both --base and --title")
        check(base, args.head, title)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Version policy failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
