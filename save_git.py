"""Save the current project to GitHub in one command.

Usage, from this folder:
    python save_git.py "update the filter"
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def git(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def main():
    if len(sys.argv) < 2 or not " ".join(sys.argv[1:]).strip():
        raise SystemExit(
            'Write a short message, for example: python save_git.py "update the filter"'
        )
    message = " ".join(sys.argv[1:]).strip()
    if not git("status", "--porcelain"):
        print("Nothing to save.")
        return
    git("add", "-A")
    git("commit", "-m", message)
    git("push", "origin", "HEAD")
    print(git("status", "-sb"))


if __name__ == "__main__":
    main()
