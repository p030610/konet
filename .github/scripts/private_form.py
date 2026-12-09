"""Reads the private-test submission form from the issue event and prints checked values as step outputs.
Anything that does not match the expected shape stops the job (nothing from the form reaches a shell unchecked)."""
import json
import re
import sys

event = json.load(open(sys.argv[1], encoding="utf-8"))
body = event["issue"]["body"] or ""
fields, key = {}, None
for line in body.splitlines():
    head = re.match(r"^### (.+)$", line.strip())
    if head:
        key = head.group(1).strip(); fields[key] = []
    elif key is not None:
        fields[key].append(line)
value = {k: "\n".join(v).strip() for k, v in fields.items()}
def pick(prefix):
    for k, v in value.items():
        if k.startswith(prefix):
            return "" if v == "_No response_" else v
    return ""
name, repo, commit, subdir = pick("리더보드에 표시할 이름"), pick("공개 GitHub 저장소 주소"), pick("커밋 해시"), pick("저장소 안의 폴더")
repo = repo.removesuffix("/")
checks = [(re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(\.git)?", repo), "repository address"),
          (re.fullmatch(r"[0-9a-f]{40}", commit), "40-character commit hash"),
          (subdir == "" or (re.fullmatch(r"[A-Za-z0-9_./-]+", subdir) and ".." not in subdir), "folder"),
          (re.fullmatch(r"[^\n\"'`$\\]{1,80}", name), "display name (no quotes, $, backslash; at most 80 characters)")]
bad = [what for ok, what in checks if not ok]
if bad:
    sys.exit("submission form problem: " + ", ".join(bad))
print(f"name={name}\nrepo={repo}\ncommit={commit}\nsubdir={subdir}")
