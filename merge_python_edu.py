import json
import shutil
import filecmp
import sys
from pathlib import Path

BASE = Path("data/pretrain-12b")
PYTHON = Path("data/python-edu-150m")
OUT = Path("data/pretrain-12b-plus-python-edu")
TMP = Path("data/.pretrain-12b-plus-python-edu.tmp")

if not BASE.is_dir() or not PYTHON.is_dir():
    sys.exit("ERROR: een van de twee bronmappen ontbreekt.")

if OUT.exists() or TMP.exists():
    sys.exit("ERROR: doelmap of tijdelijke map bestaat al. Niets overschreven.")

base_meta = json.loads((BASE / "meta.json").read_text())
py_meta = json.loads((PYTHON / "meta.json").read_text())

if base_meta["vocab_size"] != py_meta["vocab_size"]:
    sys.exit("ERROR: vocab_size verschilt.")

if base_meta.get("masked") or py_meta.get("masked"):
    sys.exit("ERROR: deze merge is bedoeld voor unmasked datasets.")

for name in ("tok.model", "tok.vocab"):
    if not filecmp.cmp(BASE / name, PYTHON / name, shallow=False):
        sys.exit(f"ERROR: tokenizerbestand verschilt: {name}")

files = ("train_ids.bin", "val_ids.bin")

for name in files:
    expected_base = base_meta["train_tokens" if name.startswith("train") else "val_tokens"]
    expected_py = py_meta["train_tokens" if name.startswith("train") else "val_tokens"]

    for folder, expected in ((BASE, expected_base), (PYTHON, expected_py)):
        path = folder / name
        if not path.is_file() or path.stat().st_size != expected * 4:
            sys.exit(f"ERROR: bestandsgrootte klopt niet: {path}")

required = sum(
    (BASE / name).stat().st_size + (PYTHON / name).stat().st_size
    for name in files
) + 10_000_000

free = shutil.disk_usage(".").free
if free < required:
    sys.exit(f"ERROR: onvoldoende vrije schijfruimte. Nodig: {required:,} bytes.")

TMP.mkdir()

def merge_file(name):
    destination = TMP / name
    print(f"Merging {name}...", flush=True)

    with destination.open("wb") as out:
        for folder in (BASE, PYTHON):
            with (folder / name).open("rb") as src:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)

    print(f"  Result: {destination.stat().st_size:,} bytes")

for name in files:
    merge_file(name)

shutil.copy2(BASE / "tok.model", TMP / "tok.model")
shutil.copy2(BASE / "tok.vocab", TMP / "tok.vocab")

merged_sources = dict(base_meta.get("sources", {}))
merged_sources.update(py_meta.get("sources", {}))

train_tokens = base_meta["train_tokens"] + py_meta["train_tokens"]
val_tokens = base_meta["val_tokens"] + py_meta["val_tokens"]

meta = dict(base_meta)
meta.update({
    "vocab_size": base_meta["vocab_size"],
    "train_tokens": train_tokens,
    "val_tokens": val_tokens,
    "masked": False,
    "sources": merged_sources,
    "combined_from": [
        str(BASE),
        str(PYTHON),
    ],
})

(TMP / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

# Controleer de nieuwe bestanden en metadata.
for name, expected in (
    ("train_ids.bin", train_tokens),
    ("val_ids.bin", val_tokens),
):
    actual = (TMP / name).stat().st_size // 4
    if actual != expected:
        sys.exit(f"ERROR: controle mislukt voor {name}")

TMP.rename(OUT)

print("\n===== MERGE COMPLETE =====")
print(f"Training tokens:   {train_tokens:,}")
print(f"Validation tokens: {val_tokens:,}")
print(f"Total tokens:      {train_tokens + val_tokens:,}")
print(f"Output:            {OUT}")
print("Original datasets: untouched")
