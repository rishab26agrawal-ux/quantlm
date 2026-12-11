import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIR = os.path.join(ROOT, "runs", "intraday")
MD = os.path.join(DIR, "log.md")
PDF = os.path.join(DIR, "intraday_log.pdf")
BIN = os.path.expanduser("~/.claude/skills/gstack/make-pdf/dist/pdf")
HEAD = "# Intraday model: work log\n\nEvery step, with the time it was logged and what came out of it. Newest at the bottom.\n"


def log(title, did, outcome, table=None):
    os.makedirs(DIR, exist_ok=True)
    if not os.path.exists(MD):
        with open(MD, "w") as f:
            f.write(HEAD)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = [f"\n## {stamp}: {title}\n", f"**What was done.** {did}\n", f"**Outcome.** {outcome}\n"]
    if table is not None:
        parts.append("\n" + table + "\n")
    with open(MD, "a") as f:
        f.write("\n".join(parts))


def pdf():
    r = subprocess.run([BIN, "generate", "--style", "plain", "--no-confidential", "--no-chapter-breaks", "--quiet", MD, PDF], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr)
    return PDF


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pdf":
        print(pdf())
    elif len(sys.argv) > 3:
        log(sys.argv[1], sys.argv[2], sys.argv[3])
