"""Extrait proprement AIR_125.zip / AIR_400.zip (filtre __MACOSX, ._*, vis_output, png, ...).

Exemples :
  python scripts/extract_air_datasets.py --out data/air_sample --max-per-subject 1 --include-unpaired
  python scripts/extract_air_datasets.py --out data/air_raw --max-per-subject 0
Les donnees restent locales (aucun envoi reseau).
"""
import argparse
import os
import zipfile
from pathlib import Path

IGNORE_DIRS = {"__MACOSX", "original_videos", "split_videos", "vis_output"}
KEEP_EXT = {".mp4", ".hdf5", ".h5"}


def nat(s):
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def clean_entries(z):
    for n in z.namelist():
        parts = n.split("/")
        if n.endswith("/") or any(p in IGNORE_DIRS or p.startswith(".") or p.startswith("._") for p in parts):
            continue
        if os.path.splitext(n)[1].lower() in KEEP_EXT:
            yield n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", default=[r"C:\Users\aicha\Documents\01_Studies\Datasets\AIR_125.zip",
                                                  r"C:\Users\aicha\Documents\01_Studies\Datasets\AIR_400.zip"])
    ap.add_argument("--out", default="data/air_raw")
    ap.add_argument("--max-per-subject", type=int, default=0, help="0 = tout extraire")
    ap.add_argument("--include-unpaired", action="store_true",
                    help="extrait aussi 1 element non apparie (MP4 sans HDF5 ou inverse) par sujet")
    a = ap.parse_args()
    out = Path(a.out)
    total = 0
    for zp in a.zips:
        with zipfile.ZipFile(zp) as z:
            groups = {}  # (dossier_sujet) -> stem -> {ext: nom}
            for n in clean_entries(z):
                parts = n.split("/")
                sub = "/".join(parts[:2])
                stem, ext = os.path.splitext(parts[-1])
                groups.setdefault(sub, {}).setdefault(stem, {})[ext.lower()] = n
            for sub, stems in sorted(groups.items()):
                paired = sorted([s for s, d in stems.items() if ".mp4" in d and (".hdf5" in d or ".h5" in d)], key=nat)
                unpaired = sorted([s for s in stems if s not in paired], key=nat)
                chosen = paired if a.max_per_subject <= 0 else paired[:a.max_per_subject]
                if a.include_unpaired and unpaired:
                    chosen = chosen + unpaired[:1]
                for s in chosen:
                    for n in stems[s].values():
                        dest = out / n
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(n) as src, open(dest, "wb") as dst:
                            dst.write(src.read())
                        total += 1
                print(f"{sub}: {len(paired)} apparies, {len(unpaired)} non apparies -> extraits {len(chosen)}")
    print(f"{total} fichiers extraits dans {out.resolve()}")


if __name__ == "__main__":
    main()
