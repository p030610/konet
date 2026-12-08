"""Downloads the judge of the KoNet challenge, the classic SyncNet weights (syncnet_v2.model), from the authors' site
(https://github.com/joonson/syncnet_python) to evaluation/judge/ and checks the file.
Usage: python evaluation/download_judge.py"""
import hashlib
import urllib.request
from pathlib import Path

URL = "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
MD5 = "18ca560806e2e6c964bdce5a6b947428"
TARGET = Path(__file__).resolve().parent / "judge" / "syncnet_v2.model"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.is_file():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, TARGET)
    digest = hashlib.md5(TARGET.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"{TARGET} has md5 {digest}, expected {MD5}; delete it and download again")
    print("judge ready:", TARGET)


if __name__ == "__main__":
    main()
