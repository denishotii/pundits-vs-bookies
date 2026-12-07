"""Build the ZIP files we hand in.

    python tools/make_submission.py

writes two files to the folder submission/ (git ignores it):

- pundits-vs-bookies.zip: the main project. Scraper, parser, matching, text features,
  the tests and their results. This is what the professor should open.
- pundits-vs-bookies_appendix.zip: the whole repository, with the richer text models
  of pvb/advanced/ and their results.

Only files that git knows are packed, so scraped text and other private data stay out.
In the main ZIP, links to files that are only in the appendix lead to GitHub.
"""

import posixpath
import re
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission"
NAME = "pundits-vs-bookies"
GITHUB = f"https://github.com/denishotii/{NAME}/blob/main/"
NOT_HANDED_IN = re.compile(r"AGENTS\.md$|\.git|tools/")  # only for working on the repository
APPENDIX = re.compile(
    r"pvb/advanced/|results/advanced/|data/final_integrity/|notebooks/|docs/advanced_|tests/test_advanced_"
    r"|tests/conftest\.py$|audit_\w+\.py$|constraints-research\.txt$|requirements-(contextual|nonlinear)\.txt$")
NOTE = """> This ZIP holds the main project. The appendix on richer text models (`pvb/advanced/`) is in
> `pundits-vs-bookies_appendix.zip` and on [GitHub](https://github.com/denishotii/pundits-vs-bookies).

"""
LINK = re.compile(r"(\]\()(?!https?:|mailto:|#)([^)\s#]+)(#[^)\s]*)?(\))")


def tracked_files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    return [f for f in listed.split("\0") if f and not NOT_HANDED_IN.match(f)]


def links_to_github(text: str, path: str, packed: set[str]) -> str:
    """Point relative links whose target is not in the ZIP to the same file on GitHub."""
    folders = {str(folder) for f in packed for folder in PurePosixPath(f).parents}

    def replace(match):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), match[2]))
        if target in packed or target in folders:
            return match[0]
        return f"{match[1]}{GITHUB}{target}{match[3] or ''}{match[4]}"

    return LINK.sub(replace, text)


def write_zip(path: Path, files: list[str], main: bool) -> None:
    packed = set(files)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            data = (ROOT / name).read_bytes()
            if main and name.endswith(".md"):
                text = links_to_github(data.decode("utf-8").replace("\r\n", "\n"), name, packed)
                if name == "README.md":
                    title, rest = text.split("\n\n", 1)
                    text = f"{title}\n\n{NOTE}{rest}"
                data = text.encode("utf-8")
            archive.writestr(f"{NAME}/{name}", data)
    print(f"{path.relative_to(ROOT)}: {len(files)} files, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if changed:
        print("Careful: these changes are not committed yet:\n" + changed, file=sys.stderr)
    files = tracked_files()
    OUT.mkdir(exist_ok=True)
    write_zip(OUT / f"{NAME}.zip", [f for f in files if not APPENDIX.match(f)], main=True)
    write_zip(OUT / f"{NAME}_appendix.zip", files, main=False)


if __name__ == "__main__":
    main()
