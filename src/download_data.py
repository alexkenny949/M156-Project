"""Download the two Geometry of Truth datasets this project uses.

Source: Marks and Tegmark, "The Geometry of Truth" (COLM 2024),
https://github.com/saprmarks/geometry-of-truth (no license file in that repo, so the
CSVs are not copied here). The files are pinned to one commit and checked by SHA-256,
so the row order matches the cached embeddings in data/embeddings/.

Run from the project root:  python src/download_data.py
Writes data/raw/geometry-of-truth/datasets/{cities,neg_cities}.csv (gitignored).
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "geometry-of-truth" / "datasets"
COMMIT = "5d1c630c44f7e50bda7ad86d601ccadf9abc5ddb"
URL = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/{commit}/datasets/{name}.csv"
SHA256 = {
    "cities": "f2560a0c1758c69935b50125111b574b71896bb75930dd87b1d8c973c1fa086e",
    "neg_cities": "66c5c84de98ca15570138c205ab0e3907b57750083fac72a4eacafc3d9ebcea7",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = OUT / f"{name}.csv"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"{name}: already downloaded")
            continue
        with urllib.request.urlopen(URL.format(commit=COMMIT, name=name), timeout=60) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            sys.exit(f"{name}: checksum mismatch ({got}); not saved")
        path.write_bytes(data)
        print(f"{name}: saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
