"""Select the release allowed to deploy the shared GitHub Pages site."""

import argparse
import re
import subprocess
from pathlib import Path

TAG_REF = re.compile(r"refs/tags/v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def latest_release_tag(remote_refs: str) -> str:
    """Return the highest stable tag in `git ls-remote --refs --tags` output.

    `remote_refs` contains one object ID and ref name per line. Non-release refs
    and prerelease or postrelease tags are ignored. Raise ValueError when there
    are no stable release tags so deployment fails closed.

    >>> latest_release_tag("001\\trefs/tags/v1.9.0\\n002\\trefs/tags/v1.10.0")
    'v1.10.0'
    """
    versions = []
    for line in remote_refs.splitlines():
        _, _, ref = line.partition("\t")
        if match := TAG_REF.fullmatch(ref):
            versions.append(tuple(map(int, match.groups())))
    if not versions:
        raise ValueError("No stable release tags found")
    return "v{}.{}.{}".format(*max(versions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Candidate release tag, e.g. v0.4.0")
    parser.add_argument("remote", help="Git remote URL or repository path")
    parser.add_argument("output", type=Path, help="GitHub Actions output file")
    args = parser.parse_args()
    if not TAG_REF.fullmatch(f"refs/tags/{args.tag}"):
        parser.error("expected a vX.Y.Z release tag")
    refs = subprocess.check_output(
        ["git", "ls-remote", "--refs", "--tags", "--", args.remote],
        text=True,
        timeout=60,
    )
    latest = latest_release_tag(refs)
    allowed = args.tag == latest
    with args.output.open("a", encoding="utf-8") as output:
        print(f"eligible={str(allowed).lower()}", file=output)
    if not allowed:
        print(f"Skipping Pages for {args.tag}; latest stable tag is {latest}.")
