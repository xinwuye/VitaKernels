#!/usr/bin/env python3
"""Fetch immutable native source snapshots and verify their checked-in hashes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vitakernels.community.catalog import (
    DEPENDENCIES, ENFORMER_WHEEL_SHA256, ENFORMER_WHEEL_URL,
    FAMILIES, ROOT, SOURCE_URLS, selected_tasks,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "VitaKernels-community-reference/1"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def materialize(*, initialize_lock=False):
    lock_path = ROOT / "sources.lock.json"
    previous = json.loads(lock_path.read_text()) if lock_path.exists() else None
    if previous is None and not initialize_lock:
        raise ValueError("Source lock is missing; explicit --initialize-lock is required")
    records = []
    payloads = {name: (url, None) for name, url in SOURCE_URLS.items()}
    if not previous or not (ROOT / "upstream/enformer/modeling_enformer.py").exists():
        wheel = download(ENFORMER_WHEEL_URL)
        if digest(wheel) != ENFORMER_WHEEL_SHA256:
            raise ValueError("Enformer release wheel digest mismatch")
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            for name in ("modeling_enformer.py", "config_enformer.py"):
                member = "enformer_pytorch/" + name
                payloads["enformer/" + name] = (ENFORMER_WHEEL_URL + "#" + member, archive.read(member))
            for member in archive.namelist():
                if member.endswith("/LICENSE"):
                    payloads["enformer/LICENSE"] = (ENFORMER_WHEEL_URL + "#" + member, archive.read(member))
    else:
        for record in previous["sources"]:
            if record["path"].startswith("enformer/"):
                payloads[record["path"]] = (record["url"], None)
    expected = {r["path"]: r for r in previous["sources"]} if previous else {}
    for name, (url, data) in payloads.items():
        path = ROOT / "upstream" / name
        if data is None:
            data = path.read_bytes() if path.is_file() else download(url)
        if name.endswith(".py"):
            ast.parse(data.decode("utf-8"), filename=name)
        sha = digest(data)
        if previous and (name not in expected or expected[name]["sha256"] != sha or expected[name]["url"] != url):
            raise ValueError(f"Pinned source mismatch: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite modified native source: {path}")
        records.append({"path": name, "url": url, "sha256": sha, "bytes": len(data)})
    if previous and set(expected) != set(payloads):
        raise ValueError("Native source inventory changed")
    task_records = []
    for task_id, path in selected_tasks().items():
        family = task_id[:3]
        tree = ast.parse(path.read_text())
        initializer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_init_inputs")
        entry = (
            '"""Pinned native reference for ' + task_id + '."""\n\n'
            'import torch\n\n'
            'from vitakernels.community.models import model_class\n\n'
            'TASK_ID = ' + repr(task_id) + '\n'
            'Model = model_class(' + repr(family) + ')\n\n\n'
            + ast.get_source_segment(path.read_text(), initializer) + '\n'
        )
        entry_path = ROOT / (task_id + ".py")
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        if not entry_path.exists():
            entry_path.write_text(entry)
        elif entry_path.read_text() != entry:
            raise ValueError(f"Community entry was modified: {entry_path}")
        task_records.append({
            "task_id": task_id, "module": FAMILIES[family][0],
            "source_model": FAMILIES[family][1],
            "canonical_source": path.relative_to(REPO).as_posix(),
            "canonical_source_sha256": digest(path.read_bytes()),
            "community_source": task_id + ".py",
        })
    payload = {
        "schema_version": 1, "scope": "Computation exposure and self-contained adaptation",
        "task_count": 17, "family_count": 10, "sources": records,
        "enformer_wheel_sha256": ENFORMER_WHEEL_SHA256,
        "runtime_dependencies": DEPENDENCIES, "tasks": task_records,
        "excluded_families": ["052", "053"],
    }
    if initialize_lock:
        if lock_path.exists():
            raise ValueError("Refusing to overwrite an existing source lock")
        lock_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    elif payload != previous:
        raise ValueError("Canonical task or source metadata no longer matches the frozen source lock")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize-lock", action="store_true")
    args = parser.parse_args()
    result = materialize(initialize_lock=args.initialize_lock)
    print(json.dumps({"source_count": len(result["sources"]), "task_count": result["task_count"], "verified": True}))


if __name__ == "__main__":
    main()
