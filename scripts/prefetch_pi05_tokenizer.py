#!/usr/bin/env python3
"""Cache the official immutable PaliGemma tokenizer, independently of GPU jobs."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request


GENERATION = "1711547605575873"
SIZE = 4264023
MD5 = "FCCtyYVnIKVZ6KhyhLGV4g=="
URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=" + GENERATION


def validate(data: bytes) -> str:
    if len(data) != SIZE or base64.b64encode(hashlib.md5(data).digest()).decode() != MD5:
        raise RuntimeError("Official tokenizer size/MD5 verification failed")
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    path = args.cache / "big_vision/paligemma_tokenizer.model"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        digest = validate(path.read_bytes())
    else:
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read(SIZE + 1)
        digest = validate(data)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    receipt = {
        "source": "official_gcs", "url": URL, "generation": GENERATION,
        "bytes": SIZE, "md5_base64": MD5, "sha256": digest,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "relative": "cache/openpi/big_vision/paligemma_tokenizer.model",
    }
    temporary = path.with_suffix(".provenance.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path.with_suffix(".provenance.json"))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
