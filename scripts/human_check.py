"""3차 로드맵 4단계: 감성 라벨(AI gold, 규칙 silver)을 사람이 다시 판정해 일치도를 잰다.

build: 표본을 고정 시드로 뽑아 판정 페이지(form.html)와 정답 키(key.jsonl)를 만든다.
  - AI gold(confirmatory) 중 Test와 겹치는 공시에서 100건
  - 규칙 silver 2,700건에서 100건
  - 두 묶음을 섞어 보여 주고, 페이지에는 제목·서식명·대상 종목만 넣는다(AI와 같은 입력).
score: 판정 페이지에서 내려받은 JSON을 키와 합쳐 Cohen's kappa와 반응 라벨 일치율을 낸다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_feasibility import LABELS
from scripts.dira_main import _RCEPT_NO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data/annotation/human_check"
GOLD = PROJECT_ROOT / "data/labels/disclosure_sentiment_gold_confirmatory.jsonl"
SILVER = PROJECT_ROOT / "data/labels/disclosure_sentiment_silver.jsonl"
EVENTS = PROJECT_ROOT / "data/release/k-dira-v3/benchmark/dira_events.parquet"
SEED = 20261210
PER_SOURCE = 100
BOOTSTRAP = 1000
EXCLUDE = "EXCLUDE"
FORM_TEMPLATE = Path(__file__).with_name("human_check_form.html")


def item_key(row: dict[str, Any]) -> tuple[str, str] | None:
    match = _RCEPT_NO.search(str(row.get("source_url") or row.get("canonical_url") or ""))
    return (match.group(1), str(row["stock_code"])) if match else None


def build(args: argparse.Namespace) -> None:
    events = pq.read_table(EVENTS, columns=["rcept_no", "stock_code", "split", "label"])
    reaction = {(r["rcept_no"], r["stock_code"]): r for r in events.to_pylist()}
    rng = random.Random(SEED)  # noqa: S311  # 표본 추출용 고정 시드

    gold = [
        r
        for r in load_jsonl_payloads(GOLD)
        if reaction.get(item_key(r) or ("", ""), {}).get("split") == "TEST"
    ]
    silver = [r for r in load_jsonl_payloads(SILVER) if item_key(r)]
    picked = [("gold", r) for r in rng.sample(gold, PER_SOURCE)]
    picked += [("silver", r) for r in rng.sample(silver, PER_SOURCE)]
    rng.shuffle(picked)

    key_rows, form_items = [], []
    for position, (source, row) in enumerate(picked, start=1):
        rcept_no, stock_code = item_key(row) or ("", "")
        event = reaction.get((rcept_no, stock_code))
        item_id = f"H{position:03d}"
        key_rows.append(
            {
                "item_id": item_id,
                "source": source,
                "rcept_no": rcept_no,
                "stock_code": stock_code,
                "label_sentiment": row["sentiment"],
                "reaction_split": event["split"] if event else None,
                "reaction_label": event["label"] if event else None,
            }
        )
        form_items.append(
            {
                "id": item_id,
                "stock": row.get("stock_name") or stock_code,
                "title": row.get("title") or "",
                "form": row.get("snippet") or "",
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    key_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in key_rows)
    (args.out_dir / "key.jsonl").write_text(key_text, encoding="utf-8")
    items_json = json.dumps(form_items, ensure_ascii=False)
    form_id = hashlib.sha256(items_json.encode()).hexdigest()[:12]
    template = FORM_TEMPLATE.read_text(encoding="utf-8")
    html = template.replace("__ITEMS__", items_json).replace("__FORM_ID__", form_id)
    (args.out_dir / "form.html").write_text(html, encoding="utf-8")
    manifest = {
        "seed": SEED,
        "per_source": PER_SOURCE,
        "gold_pool": len(gold),
        "silver_pool": len(silver),
        "form_id": form_id,
        "key_sha256": hashlib.sha256(key_text.encode()).hexdigest(),
        "sentiment_counts": {
            s: dict(Counter(r["label_sentiment"] for r in key_rows if r["source"] == s))
            for s in ("gold", "silver")
        },
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in LABELS) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement_block(pairs: list[tuple[str, str]], seed: int) -> dict[str, Any]:
    """(사람, 비교 라벨) 쌍의 일치율과 kappa, 항목 붓스트랩 95% 구간."""
    human, other = (list(x) for x in zip(*pairs, strict=True))
    rng = np.random.default_rng(seed)
    n = len(pairs)
    boot_k, boot_a = [], []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        h = [human[i] for i in idx]
        o = [other[i] for i in idx]
        boot_k.append(kappa(h, o))
        boot_a.append(float(np.mean([x == y for x, y in zip(h, o, strict=True)])))
    return {
        "n": n,
        "agreement": round(float(np.mean([x == y for x, y in pairs])), 4),
        "agreement_ci95": [round(float(v), 4) for v in np.percentile(boot_a, [2.5, 97.5])],
        "kappa": round(kappa(human, other), 4),
        "kappa_ci95": [round(float(v), 4) for v in np.percentile(boot_k, [2.5, 97.5])],
        "crosstab_human_to_other": {
            h: dict(Counter(o for x, o in pairs if x == h)) for h in LABELS
        },
    }


def score(args: argparse.Namespace) -> None:
    key = {r["item_id"]: r for r in load_jsonl_payloads(args.out_dir / "key.jsonl")}
    manifest = json.loads((args.out_dir / "manifest.json").read_text(encoding="utf-8"))
    submitted = json.loads(args.labels.read_text(encoding="utf-8"))
    if submitted.get("form_id") != manifest["form_id"]:
        raise SystemExit("판정 파일의 form_id가 현재 양식과 다릅니다.")
    human = {r["id"]: r["label"] for r in submitted["labels"] if r.get("label")}
    missing = sorted(set(key) - set(human))
    if missing:
        raise SystemExit(f"판정하지 않은 항목 {len(missing)}건: {missing[:10]}")

    report: dict[str, Any] = {
        "labels_file_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "form_id": manifest["form_id"],
        "key_sha256": manifest["key_sha256"],
        "human_counts": dict(Counter(human.values())),
    }
    for source in ("gold", "silver"):
        rows = [r for r in key.values() if r["source"] == source]
        kept = [r for r in rows if human[r["item_id"]] != EXCLUDE]
        block = agreement_block(
            [(human[r["item_id"]], r["label_sentiment"]) for r in kept], seed=SEED
        )
        block["excluded"] = len(rows) - len(kept)
        report[f"human_vs_{source}"] = block

    # 부차: Test 반응 라벨과의 일치율. 같은 공시에서 AI gold와 나란히 본다.
    test = [
        r
        for r in key.values()
        if r["source"] == "gold"
        and r["reaction_split"] == "TEST"
        and human[r["item_id"]] != EXCLUDE
    ]
    report["reaction_test"] = {
        "human": agreement_block(
            [(human[r["item_id"]], r["reaction_label"]) for r in test], seed=SEED
        ),
        "ai_gold": agreement_block(
            [(r["label_sentiment"], r["reaction_label"]) for r in test], seed=SEED
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "score"])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--labels", type=Path, help="score: 판정 페이지에서 내려받은 JSON")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step4/report.json"
    )
    args = parser.parse_args()
    if args.stage == "build":
        build(args)
    else:
        if args.labels is None:
            raise SystemExit("--labels 파일을 지정하세요.")
        score(args)


if __name__ == "__main__":
    main()
