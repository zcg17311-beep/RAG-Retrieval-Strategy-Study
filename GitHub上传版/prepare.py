"""Download public inputs. Run from the repository root."""
from pathlib import Path
import hashlib
import os
import requests

REV = "7999e1d3359715c523056ef9478215996d62a620"
DATA = "https://raw.githubusercontent.com/ymcui/cmrc2018/master/data/cmrc2018_dev.json"

def fetch(url, dest, digest=None):
    path = Path(dest)
    path.parent.mkdir(exist_ok=True)
    if path.exists() and (not digest or hashlib.sha256(path.read_bytes()).hexdigest()==digest):
        return
    print("Downloading", dest, flush=True)
    temp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=90) as r:
        if not r.ok:
            raise RuntimeError(f"{dest}: HTTP {r.status_code}")
        with temp.open("wb") as f:
            for block in r.iter_content(1024*256):
                f.write(block)
    if digest and hashlib.sha256(temp.read_bytes()).hexdigest()!=digest:
        raise ValueError("checksum mismatch")
    temp.replace(path)

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-only",action="store_true")
    args=parser.parse_args()
    fetch(DATA,"data/dev.json","5cfe4414c28a8ecbb51670f78c0dc7d1049f286c2d5769b52f1f94bcc0752cf1")
    if args.data_only:
        raise SystemExit(0)
    host = os.getenv("HF_ENDPOINT","https://huggingface.co")
    for name in ["config.json","vocab.txt","tokenizer.json","tokenizer_config.json","special_tokens_map.json","model.safetensors"]:
        digest = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026" if name=="model.safetensors" else None
        fetch(f"{host}/BAAI/bge-small-zh-v1.5/resolve/{REV}/{name}", "model/"+name,digest)
