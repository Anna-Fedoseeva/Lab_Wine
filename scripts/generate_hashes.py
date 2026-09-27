import hashlib
import json
from pathlib import Path

DATA_DIR = Path("data/raw")

manifest = {}

for file in DATA_DIR.glob("*"):
    if file.is_file():
        with open(file, "rb") as f:
            content = f.read()

        manifest[str(file)] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": file.stat().st_size,
        }

with open("hash_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=4)

print("hash_manifest.json создан")
print(manifest)
