#!/usr/bin/env python3
"""Resolve the latest stable ROCm/jax release to its upstream JAX version."""

import json
import re
import sys
import urllib.request


def release_version(release: dict) -> str:
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("reference must be a published stable release")
    tag = release.get("tag_name", "")
    match = re.fullmatch(r"rocm-jax(?:lib)?-v(\d+\.\d+\.\d+)", tag)
    if not match:
        raise ValueError(f"unrecognized ROCm/jax release tag: {tag!r}")
    return match[1]


def main() -> None:
    request = urllib.request.Request(
        "https://api.github.com/repos/ROCm/jax/releases/latest",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "jax-lab"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    version = release_version(release)
    print(f"Reference release: {release['tag_name']}", file=sys.stderr)
    print(version)


if __name__ == "__main__":
    main()
