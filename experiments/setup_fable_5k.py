from __future__ import annotations

import json
import urllib.request
from pathlib import Path

OUT_DIR = Path("data_qwen4/private_datasets/fable_5.1_max_5k")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPO = "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x"
API_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main/5k"


def main() -> None:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "living-mind/3.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    files = [x for x in items if x.get("type") == "file"]
    tot_mb = sum(x.get("size", 0) for x in files) / (1024 * 1024)
    print(f"Found {len(files)} file(s) in {REPO}/5k (total {tot_mb:.2f} MB):", flush=True)
    for x in files:
        print(f"  - {x['path']} ({x.get('size', 0)/(1024*1024):.2f} MB)", flush=True)

    downloaded = []
    for x in files:
        rel_path = x["path"]
        dst = OUT_DIR / Path(rel_path).name
        if dst.exists() and dst.stat().st_size == x.get("size", -1):
            print(f"  [CACHED] {dst.name} ({dst.stat().st_size/(1024*1024):.2f} MB)", flush=True)
            downloaded.append(dst)
            continue
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{rel_path}"
        print(f"  [DOWNLOADING] {url} -> {dst}", flush=True)
        dreq = urllib.request.Request(url, headers={"User-Agent": "living-mind/3.0"})
        with urllib.request.urlopen(dreq, timeout=180) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        print(f"  [DONE] {dst.name} ({dst.stat().st_size/(1024*1024):.2f} MB)", flush=True)
        downloaded.append(dst)

    # Inspect schema & build a clean Qwen4-ready <=3,500-token filtered JSONL slice!
    manifest = {"repo": REPO, "subdir": "5k", "files": [str(p) for p in downloaded], "rows_inspected": 0, "qwen4_ready_rows": 0}
    ready_path = OUT_DIR / "fable_5k_qwen4_ready.jsonl"

    # Try parquet or jsonl/json transparently
    rows_all = []
    for p in downloaded:
        suf = p.suffix.lower()
        if suf == ".jsonl":
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    try:
                        rows_all.append(json.loads(ln))
                    except Exception:
                        pass
        elif suf == ".json":
            try:
                d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(d, list):
                    rows_all.extend(d)
            except Exception:
                pass
        elif suf == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore
                tbl = pq.read_table(p)
                rows_all.extend(tbl.to_pylist())
            except Exception as e:
                print(f"  [INFO] Parquet file {p.name} saved cleanly (install pyarrow to inspect rows: {e})", flush=True)

    if rows_all:
        manifest["rows_inspected"] = len(rows_all)
        manifest["sample_keys"] = sorted(rows_all[0].keys()) if isinstance(rows_all[0], dict) else []
        ready = []
        for r in rows_all:
            txt = json.dumps(r, ensure_ascii=False)
            # ~3.5 chars/token -> <= 12,000 chars keeps full trace + EOS comfortably inside 3,500 tokens!
            if 200 <= len(txt) <= 12000:
                ready.append(r)
        with open(ready_path, "w", encoding="utf-8") as f:
            for r in ready:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["qwen4_ready_rows"] = len(ready)
        manifest["qwen4_ready_path"] = str(ready_path)
        print(f"Inspected {len(rows_all)} rows (keys={manifest['sample_keys']}); saved {len(ready)} Qwen4-ready <=3.5k-tok traces -> {ready_path}", flush=True)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("SETUP COMPLETE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
