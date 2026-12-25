"""2차 로드맵 6단계 준비: 전향적 검증에 쓸 모델을 학습·저장하고 파일 해시를 남긴다.

라벨이 있는 모든 행(2015-01 ~ 2026-12-03)으로 학습한다(2단계 권고: 전체 기간).
H4용 S-llm·R-same-n은 LLM 감성 라벨이 붙은 Train 공시 전체로 학습한다.
미세조정 모델은 5단계에서 고른 체크포인트를 그대로 고정하고 해시만 적는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_main import (
    DEFAULT_DATASET,
    DEFAULT_FINBERT,
    LABEL_BASIS,
    LinearModel,
    _relative,
    load_rows,
)
from scripts.earnings_features import NumericModel, earnings_features
from scripts.sentiment_llm import OUT_DIR as LLM_DIR
from scripts.sentiment_llm_eval import fit_pair, key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LINEAR = {
    "R-type": "type+meta",
    "R-title": "title+type+meta",
    "R-full": "full+type+meta",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if path.is_dir():
            digest.update(str(file.relative_to(path)).encode())
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument(
        "--bert-checkpoints", default="", help="5단계에서 고른 체크포인트(쉼표로 구분)"
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models/roadmap2-frozen")
    parser.add_argument(
        "--manifest", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step6/freeze.json"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.dataset_dir, drop_test=False)
    for row in rows:
        row["earnings_features"] = earnings_features(row)
    labels = [row["label"] for row in rows]
    log(f"labeled rows {len(rows)}")

    models: dict[str, Any] = {name: LinearModel(kind) for name, kind in LINEAR.items()}
    for name, model in models.items():
        model.fit(rows, labels)
        log(f"{name} fitted")
    models["R-full+num"] = NumericModel("full+type+meta").fit(rows, labels)
    llm = {
        row["custom_id"]: row["sentiment"]
        for row in load_jsonl_payloads(LLM_DIR / "labels.jsonl")
        if row.get("sentiment")
    }
    sample = {
        row["custom_id"]: row["split"] for row in load_jsonl_payloads(LLM_DIR / "sample.jsonl")
    }
    pool = [row for row in rows if sample.get(key(row)) == "TRAIN" and key(row) in llm]
    models["S-llm"], models["R-same-n"] = fit_pair(pool, llm)
    log(f"all linear models fitted, sentiment pool {len(pool)}")

    files: dict[str, Any] = {}
    for name, model in models.items():
        path = args.output_dir / f"{name}.pkl"
        with path.open("wb") as handle:
            pickle.dump(model, handle)
        files[name] = {"path": _relative(path), "sha256": sha256(path)}
    files["S-finbert"] = {"path": _relative(args.finbert_dir), "sha256": sha256(args.finbert_dir)}
    for index, checkpoint in enumerate(filter(None, args.bert_checkpoints.split(",")), start=1):
        path = Path(checkpoint).resolve()
        files[f"R-bert*-{index}"] = {"path": _relative(path), "sha256": sha256(path)}

    commit = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    ).stdout.strip()
    dates = sorted(row["effective_trade_date"] for row in rows)
    manifest = {
        "schema_version": "k-dira-roadmap2-freeze/v1",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "git_commit": commit,
        "label_basis": LABEL_BASIS,
        "training_rows": len(rows),
        "sentiment_pool_rows": len(pool),
        "training_dates": [dates[0], dates[-1]],
        "label_counts": {label: labels.count(label) for label in sorted(set(labels))},
        "dataset_files": {
            path.name: sha256(path) for path in sorted(args.dataset_dir.glob("*.parquet"))
        },
        "models": files,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", "utf-8")
    log("frozen")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
