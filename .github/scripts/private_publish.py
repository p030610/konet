"""Publishes one private-test result: keeps the per-clip entry on the grader (/srv/private/entries), rebuilds the private
leaderboard from all private entries, and commits only leaderboard/leaderboard-private.json (aggregate rows, no clip names).
Comments the aggregate scores on the submission issue."""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

issue, repo, token = os.environ["ISSUE"], os.environ["REPOSITORY"], os.environ["GH_TOKEN"]
res = Path(f"/srv/grader/results/{issue}.json")
event = json.load(open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8"))
author = event["issue"]["user"]["login"]

def comment(text: str) -> None:
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/issues/{issue}/comments", method="POST",
                                 data=json.dumps({"body": text}).encode(), headers={"Authorization": f"Bearer {token}",
                                 "Accept": "application/vnd.github+json"})
    urllib.request.urlopen(req, timeout=30).read()

if not res.is_file():
    comment("비공개 Test 채점에 실패했습니다: 영상을 만들지 못했거나 채점 결과가 없습니다. 주최 측이 확인한 뒤 알려 드립니다.")
    raise SystemExit("no result")
run = json.loads(res.read_text("utf-8"))
ss_path = res.with_name(f"{issue}.ss.json")
if ss_path.is_file():
    ss = json.loads(ss_path.read_text("utf-8"))["clips"]
    for slug, clip in run["clips"].items():
        if slug in ss:
            clip.update(ss0=ss[slug]["ss0"], ss_acc=ss[slug]["ss_acc"], ss_at0=float(ss[slug]["ss_offset"] == 0))
meta = dict(id=f"sub-{issue}", name=run.get("name", f"submission {issue}"), kind="participant", input="사진 1장 + 음성",
            verified=True, date=time.strftime("%Y-%m-%d"), notes=f"참가 제출 #{issue} ({author}), 주최 측 채점기에서 실행")
if len(run["clips"]) < 60:  # a model that skips clips would otherwise be averaged over the easy ones only
    meta["unranked"] = f"60편 중 {len(run['clips'])}편만 만들어져 순위에서 뺌"
for extra, key in ((res.with_name(f"{issue}.quality.json"), ("fid", "fvd")), (res.with_name(f"{issue}.identity.json"), ("csim",))):
    if extra.is_file():  # score_quality.py / score_identity.py write one entry, named after the video folder
        values = next(iter(json.loads(extra.read_text("utf-8")).values()), {})
        meta.update({k: values[k] for k in key if values.get(k) is not None})
entries = Path("/srv/private/entries"); entries.mkdir(parents=True, exist_ok=True)
(entries / f"sub-{issue}.json").write_text(json.dumps({"meta": meta, "judge": run["judge"], "set": "private", "clips": run["clips"]},
                                                      ensure_ascii=False), "utf-8")
subprocess.run(["/opt/konet-score/bin/python", "evaluation/build_leaderboard.py", "--set", "private", "--entries", str(entries)], check=True)
board = json.loads(Path("leaderboard/leaderboard-private.json").read_text("utf-8"))
row = next(r for r in board["entries"] if r["id"] == meta["id"])
subprocess.run(["git", "config", "user.name", "konet-grader"], check=True)
subprocess.run(["git", "config", "user.email", "konet-grader@users.noreply.github.com"], check=True)
subprocess.run(["git", "add", "leaderboard/leaderboard-private.json"], check=True)
subprocess.run(["git", "commit", "-m", f"private test: submission #{issue} scored"], check=True)
for attempt in range(3):  # main may have moved meanwhile
    subprocess.run(["git", "pull", "--rebase", "origin", "main"], check=True)
    if subprocess.run(["git", "push", "origin", "HEAD:main"]).returncode == 0:
        break
    time.sleep(5)
fmt = lambda k, n=2: "–" if row.get(k) is None else f"{row[k]:.{n}f}"
comment(f"비공개 Test 채점이 끝났습니다 ({row['clips']}편).\n\n| 순위 | Sync-C ↑ | Sync-D ↓ | Sync-C@0 ↑ | Sync-D@0 ↓ | SS@0 ↑ | FID ↓ | FVD ↓ | CSIM ↑ |\n|---|---|---|---|---|---|---|---|---|\n"
        f"| {row.get('rank', '참고')} | {fmt('c_min')} | {fmt('d_min')} | {fmt('c0')} | {fmt('d0')} | {fmt('ss0', 3)} | {fmt('fid', 1)} | {fmt('fvd', 1)} | {fmt('csim', 3)} |\n\n"
        "리더보드의 '비공개 Test' 표에 올렸습니다. 편별 결과와 영상은 공개하지 않습니다.")
print("published", meta["id"])
