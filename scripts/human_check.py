"""3차 로드맵 4단계: 본문 기준 LLM 감성 라벨을 사람이 판정해 확인한다.

build: LLM 라벨링 표본의 TEST 600건에서 100건을 고정 시드로 뽑아 판정 페이지(form.html)와
  정답 키(key.jsonl)를 만든다. 페이지에는 LLM과 같은 입력(공시 유형, 제목·서식명, 본문 앞 4,000자)만
  넣고, LLM 라벨과 주가 반응은 넣지 않는다.
score: 판정 페이지에서 내려받은 JSON을 LLM 라벨·반응 라벨과 맞춰 Cohen's kappa와 일치율을 낸다.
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

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_feasibility import LABELS
from scripts.dira_main import DEFAULT_DATASET, LABEL_BASIS, load_rows
from scripts.sentiment_llm import BODY_CHARS, load_events
from scripts.sentiment_llm import OUT_DIR as LLM_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data/annotation/human_check_body"
SEED = 20261214
COUNT = 100
BOOTSTRAP = 1000
EXCLUDE = "EXCLUDE"
FORM_TEMPLATE = Path(__file__).with_name("human_check_form.html")


def build(args: argparse.Namespace) -> None:
    events = load_events()
    test = [r for r in load_jsonl_payloads(LLM_DIR / "sample.jsonl") if r["split"] == "TEST"]
    rng = random.Random(SEED)  # noqa: S311  # 표본 추출용 고정 시드
    picked = rng.sample(test, COUNT)

    key_rows, form_items = [], []
    for position, row in enumerate(picked, start=1):
        event = events[row["custom_id"]]
        item_id = f"B{position:03d}"
        key_rows.append(
            {
                "item_id": item_id,
                "custom_id": row["custom_id"],
                "reaction_label": event["label"],
            }
        )
        form_items.append(
            {
                "id": item_id,
                "type": event["report_type"],
                "title": event["heading"],
                "body": str(event["body"] or "")[:BODY_CHARS],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    key_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in key_rows)
    (args.out_dir / "key.jsonl").write_text(key_text, encoding="utf-8")
    items_json = json.dumps(form_items, ensure_ascii=False).replace("</", "<\\/")
    form_id = hashlib.sha256(items_json.encode()).hexdigest()[:12]
    template = FORM_TEMPLATE.read_text(encoding="utf-8")
    html = template.replace("__ITEMS__", items_json).replace("__FORM_ID__", form_id)
    (args.out_dir / "form.html").write_text(html, encoding="utf-8")
    manifest = {
        "seed": SEED,
        "count": COUNT,
        "form_id": form_id,
        "key_sha256": hashlib.sha256(key_text.encode()).hexdigest(),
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
    llm = {r["custom_id"]: r["sentiment"] for r in load_jsonl_payloads(LLM_DIR / "labels.jsonl")}

    kept = [r for r in key.values() if human[r["item_id"]] != EXCLUDE and llm.get(r["custom_id"])]
    report: dict[str, Any] = {
        "labels_file_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "form_id": manifest["form_id"],
        "key_sha256": manifest["key_sha256"],
        "human_counts": dict(Counter(human.values())),
        "excluded": len(key) - len(kept),
        "human_vs_llm": agreement_block(
            [(human[r["item_id"]], llm[r["custom_id"]]) for r in kept], seed=SEED
        ),
    }
    # 정답 키의 반응 라벨은 접수일 기준이다. 주 결과는 사건일 기준(보정) 라벨로 낸다.
    reaction = {
        f"{row['rcept_no']}-{row['stock_code']}": row["label"]
        for row in load_rows(DEFAULT_DATASET, drop_test=False)
        if row["split"] == "TEST"
    }
    with_reaction = [r for r in kept if r["custom_id"] in reaction]
    report |= {
        "reaction_label_basis": LABEL_BASIS,
        "without_reaction_label": len(kept) - len(with_reaction),
        "human_vs_reaction": agreement_block(
            [(human[r["item_id"]], reaction[r["custom_id"]]) for r in with_reaction], seed=SEED
        ),
        "llm_vs_reaction": agreement_block(
            [(llm[r["custom_id"]], reaction[r["custom_id"]]) for r in with_reaction], seed=SEED
        ),
        "filing_date_labels": {
            "human_vs_reaction": agreement_block(
                [(human[r["item_id"]], r["reaction_label"]) for r in kept], seed=SEED
            ),
            "llm_vs_reaction": agreement_block(
                [(llm[r["custom_id"]], r["reaction_label"]) for r in kept], seed=SEED
            ),
        },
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
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step4/human_check.json"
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
