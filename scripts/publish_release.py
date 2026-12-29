"""Publish one main commit, resuming its tag and staged distribution files."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, cast, overload

from .check_version_policy import (
    VERSION,
    changed_paths,
    git,
    next_version,
    release_kind,
    release_paths,
)


class _ReleaseAsset(TypedDict):
    name: str
    state: str
    size: int
    digest: NotRequired[str | None]


class _Release(TypedDict):
    id: int
    tag_name: str
    prerelease: bool
    draft: bool
    assets: list[_ReleaseAsset]


class _ReleaseNotes(TypedDict):
    name: str
    body: str


# Reserve the version of the unpublished Windows signing draft.
WITHDRAWN_RELEASE = ("v6.19.38", "fda456aea40f7d3297003fafc710460afbb27cea")


def command(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(
        args, cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def distribution_names(version: str) -> tuple[str, str]:
    stem = f"free_claude_code-{version}"
    return f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"


class Publisher:
    def __init__(self, repository: str) -> None:
        if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) is None:
            raise ValueError("Expected owner/repository")
        self.repository = repository

    def gh(self, *args: str) -> str:
        return command(["gh", "release", *args, "--repo", self.repository])

    @overload
    def release_api(
        self, suffix: Literal["/generate-notes"], *args: str
    ) -> _ReleaseNotes: ...

    @overload
    def release_api(self, suffix: int | Literal[""], *args: str) -> _Release: ...

    def release_api(
        self, suffix: int | Literal["", "/generate-notes"], *args: str
    ) -> _Release | _ReleaseNotes:
        path = f"/{suffix}" if isinstance(suffix, int) else suffix
        release: _Release | _ReleaseNotes = json.loads(
            command(["gh", "api", f"repos/{self.repository}/releases{path}", *args])
        )
        return release

    def releases(self) -> dict[str, _Release]:
        pages: list[list[_Release]] = json.loads(
            command(
                [
                    "gh",
                    "api",
                    "--paginate",
                    "--slurp",
                    f"repos/{self.repository}/releases?per_page=100",
                ]
            )
        )
        return {release["tag_name"]: release for page in pages for release in page}

    def publish(self, target: str) -> None:
        if re.fullmatch(r"[0-9a-f]{40}", target) is None:
            raise ValueError("Release target must be a full commit SHA")
        _ = command(["git", "fetch", "--tags", "origin", "main"])
        history = git("rev-list", "--first-parent", "origin/main").splitlines()
        if target not in history:
            raise ValueError("Release target is not on main's first-parent history")
        withdrawn_tag, withdrawn_commit = WITHDRAWN_RELEASE
        if target == withdrawn_commit:
            raise ValueError(f"Release {withdrawn_tag} was withdrawn")
        title = git("show", "-s", "--format=%s", target)
        kind = release_kind(title, changed_paths(f"{target}^", target))
        if kind is None:
            print(f"No release for {target}")
            return

        tags = {}
        # Peeled annotated-tag entries follow their unpeeled entries.
        for line in git("show-ref", "--tags", "--dereference").splitlines():
            sha, ref = line.split()
            name = ref.removeprefix("refs/tags/").removesuffix("^{}")
            if name.startswith("v") and VERSION.fullmatch(name[1:]) is not None:
                tags[name] = sha
        previous = None
        for sha in history[history.index(target) + 1 :]:
            names = [name for name, commit in tags.items() if commit == sha]
            if len(names) > 0:
                if len(names) != 1:
                    raise ValueError(f"Ambiguous release tags at {sha}")
                previous = names[0]
                break
            if len(release_paths(changed_paths(f"{sha}^", sha))) > 0:
                raise ValueError(
                    f"Earlier release {sha} is unfinished; retry its post-merge run"
                )
        if previous is None:
            raise ValueError("No baseline release tag found")
        releases = self.releases()
        predecessor = releases.get(previous)
        withdrawn_predecessor = (previous, tags[previous]) == WITHDRAWN_RELEASE
        if (
            predecessor is None
            or predecessor["prerelease"]
            or (predecessor["draft"] and not withdrawn_predecessor)
        ):
            raise ValueError(
                f"Earlier release {previous} is unfinished; retry its post-merge run"
            )
        version = next_version(previous[1:], kind)
        tag = f"v{version}"
        if any(sha == target and name != tag for name, sha in tags.items()):
            raise ValueError("Target already has another version")
        if tag in tags and tags[tag] != target:
            raise ValueError(f"Tag {tag} belongs to a different commit")
        release = releases.get(tag)
        if release is not None and tag not in tags:
            raise ValueError(f"Release {tag} has no matching remote tag")
        if release is not None and release["prerelease"]:
            raise ValueError(f"Release {tag} unexpectedly is a prerelease")
        if release is not None and not release["draft"]:
            print(f"{tag} already published")
            return
        if tag not in tags:
            _ = command(["git", "tag", tag, target])
            _ = command(["git", "push", "origin", f"refs/tags/{tag}"])
        if release is None:
            notes = self.release_api(
                "/generate-notes",
                "-f",
                f"tag_name={tag}",
                "-f",
                f"previous_tag_name={previous}",
            )
            release = self.release_api(
                "",
                "-f",
                f"tag_name={tag}",
                "-f",
                f"name={tag}",
                "-f",
                f"body={notes['body']}",
                "-F",
                "draft=true",
            )
        print(f"Publishing {tag} from {target}")
        with tempfile.TemporaryDirectory(prefix="fcc-release-") as temporary:
            root = Path(temporary).resolve()
            source, dist = root / "source", root / "dist"
            dist.mkdir()
            _ = command(["git", "worktree", "add", "--detach", str(source), target])
            try:
                if command(["git", "status", "--porcelain"], cwd=source).strip() != "":
                    raise ValueError("Release source must be clean")
                self.stage(tag, release["id"], version, source, dist)
                _ = command(
                    [
                        "uv",
                        "publish",
                        "--trusted-publishing",
                        "always",
                        *(str(dist / name) for name in distribution_names(version)),
                    ]
                )
                _ = self.gh("edit", tag, "--draft=false", "--latest", "--verify-tag")
            finally:
                if not source.is_relative_to(root):
                    raise ValueError("Release worktree escaped its temporary directory")
                _ = command(["git", "worktree", "remove", "--force", str(source)])

    def validate(self, source: Path, dist: Path, version: str) -> None:
        _ = command(
            [
                sys.executable,
                str(source / "scripts/validate_release.py"),
                str(dist),
                "--version",
                version,
            ],
            cwd=source,
        )

    def stage(
        self, tag: str, release_id: int, version: str, source: Path, dist: Path
    ) -> None:
        names = set(distribution_names(version))
        assets = self.release_api(release_id)["assets"]
        if any(asset["name"] not in names for asset in assets):
            raise ValueError(f"Unexpected assets on {tag}")
        complete = (
            {asset["name"] for asset in assets} == names
            and len(assets) == 2
            and all(asset["state"] == "uploaded" for asset in assets)
        )
        if complete:
            _ = self.gh("download", tag, "--dir", str(dist))
        else:
            # Publication never begins until both uploaded assets are verified.
            for asset in assets:
                _ = self.gh("delete-asset", tag, asset["name"], "--yes")
            builder = source / "scripts/build_macos_launcher.py"
            # Historical releases predate the native templates and retain their format.
            if builder.is_file():
                _ = command([sys.executable, str(builder)], cwd=source)
            _ = command(
                ["uv", "build", "--no-sources", "--out-dir", str(dist)], cwd=source
            )
            self.validate(source, dist, version)
            _ = self.gh("upload", tag, *(str(dist / name) for name in sorted(names)))
            assets = self.release_api(release_id)["assets"]
        if {asset["name"] for asset in assets} != names or len(assets) != 2:
            raise ValueError(f"Incomplete staged distributions for {tag}")
        for asset in assets:
            data = (dist / asset["name"]).read_bytes()
            digest = "sha256:" + hashlib.sha256(data).hexdigest()
            if (
                asset["state"] != "uploaded"
                or asset["size"] != len(data)
                or asset.get("digest") != digest
            ):
                raise ValueError(f"Staged asset failed verification: {asset['name']}")
        self.validate(source, dist, version)


class _TextProcessFailure(Protocol):
    stderr: str | None


class _Arguments(argparse.Namespace):
    repository: str
    commit: str


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--repository", required=True)
    _ = parser.add_argument("--commit", required=True)
    args = parser.parse_args(namespace=_Arguments())
    try:
        Publisher(args.repository).publish(args.commit)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        print(f"Release failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(cast(_TextProcessFailure, error).stderr, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
