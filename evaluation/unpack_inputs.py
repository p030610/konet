"""Unpacks the Korean evaluation inputs (one photo and one 10-second audio file per clip) to dataset/korean60/inputs/.
Usage: python evaluation/unpack_inputs.py"""
import hashlib
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "dataset" / "korean60"
MD5 = "67b04c568a9849f3a0c411fe2f1eac08"


def main() -> None:
    archive = DATA / "korean60-inputs.zip"
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"{archive} has md5 {digest}, expected {MD5}")
    with zipfile.ZipFile(archive) as pack:
        pack.extractall(DATA)
    count = len(list((DATA / "inputs").glob("*/source.png")))
    print(f"{count} clips in {DATA / 'inputs'}  (each: source.png = the photo, audio.wav = 16 kHz mono speech, 10 s)")


if __name__ == "__main__":
    main()
