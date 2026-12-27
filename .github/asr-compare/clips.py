"""clips.py OUT: the recordings that testers play, 20 short ones and two made of many, with their references"""

import io
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

CORPUS = "https://huggingface.co/datasets/XXXXRT/qwen3-asr-test-corpus/resolve/f9feac766b68130358bc889d97d61cfb58fa3702"
SHORT = """0262_zh_short 0147_zh_numbers j14_en_mid_joined 0327_mixed 0014_en_short szh2 0288_mixed 0070_en_mid 0095_en_mid 0236_zh_mid
0140_zh_numbers 0181_zh_short 0120_en_mid 0361_zh_long 0161_zh_short smixed1 0209_zh_mid 0039_en_short 0315_mixed 0304_mixed""".split()
LONG = {"long_2_minutes": (120, 0), "long_5_minutes": (300, 48)}
KINDS = ("mixed", "zh_mid", "en_mid")


def fetch(path: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{CORPUS}/{path}", timeout=60) as response:
                return response.read()
        except OSError as error:
            print(path, error, "- again")
            time.sleep(2**attempt)
    raise SystemExit(f"cannot download {path}")


def rows(subset: str) -> dict[str, dict[str, object]]:
    lines = fetch(f"{subset}/metadata.jsonl").decode().splitlines()
    return {
        row["id"]: row | {"path": f"{subset}/{row['file_name']}"}
        for row in map(json.loads, lines)
    }


def samples(path: str) -> bytes:
    with wave.open(io.BytesIO(fetch(path))) as recording:
        assert recording.getparams()[:3] == (1, 2, 16000), path
        return recording.readframes(recording.getnframes())


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
corpus = rows("corpus")
known = corpus | rows("joined")
pool = [row for row in corpus.values() if row["stratum"] in KINDS]
listed = []


def write(name: str, pcm: bytes, reference: str, language: str) -> None:
    with wave.open(str(out / f"{name}.wav"), "wb") as recording:
        recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        recording.writeframes(pcm)
    listed.append(
        {
            "file_name": f"{name}.wav",
            "duration": len(pcm) / 32000,
            "reference": reference,
            "language": language,
        }
    )


for name in SHORT:
    row = known[name]
    write(name, samples(row["path"]), row["reference"], row["lang"])
for name, (seconds, index) in LONG.items():
    pcm, references = b"", []
    while len(pcm) < seconds * 32000:
        # 7 has no common divisor with the pool's size, so every clip comes once and the languages take turns
        row = pool[index % len(pool)]
        index += 7
        pcm += samples(row["path"]) + bytes(16000)
        references.append(row["reference"])
    write(name, pcm, " ".join(references), "mixed")
(out / "clips.jsonl").write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in listed),
    encoding="utf-8",
)
(out / "README.txt").write_text(
    "From https://huggingface.co/datasets/XXXXRT/qwen3-asr-test-corpus (CC BY-SA 4.0), which names the source and licence of each recording.\n"
)
print(len(listed), "recordings,", round(sum(row["duration"] for row in listed)), "s")
