"""Fetch the published challenge dataset or supply a copy of the official zip."""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797832421911-twiggy_genie_v1.zip"
SHA = "c05d33d4d9099778d618b759b38c6c995690047e83b50cb12ba56ad35ce5c68f"
if __name__ == "__main__":
    raw = (
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urllib.request.urlopen(URL, timeout=45).read()
    )
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit("Unexpected archive checksum")
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for f in ["restaurants.json", "dishes.json", "intents.json", "README.md"]:
            (out / f).write_bytes(archive.read("twiggy_genie_v1/" + f))
