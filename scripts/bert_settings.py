"""2차 로드맵 5단계: 미세조정 KR-FinBERT 설정(입력·학습률·시드)을 바꿔 보고 TF-IDF와 비교한다.

- train: 설정 하나를 1에폭 학습해 Validation·Test 확률을 저장한다(Test는 report에서만 연다).
- report: 설정별 Validation 결과, 고른 설정의 시드 평균·결합 모델, Test(보조 근거) 비교를 낸다.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_feasibility import LABELS, evaluate
from scripts.dira_main import (
    DEFAULT_DATASET,
    DEFAULT_FINBERT,
    LinearModel,
    _device,
    _relative,
    bert_text,
    in_window,
    load_rows,
    paired_bootstrap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = PROJECT_ROOT / "reports/roadmap2/step5"
DEFAULT_MODELS = PROJECT_ROOT / "models/roadmap2-bert"
WINDOW = "2023-01"
INPUTS = ("head", "headtail", "table")
SEEDS = {1: 20261208, 2: 20261209, 3: 20261210}
BATCH_SIZE = 16
WARMUP_RATIO = 0.06
MAX_TOKENS = 512
HALF = (MAX_TOKENS - 2) // 2


def table_first(row: dict[str, Any]) -> str:
    lines = row["body"].splitlines()
    tables = [line for line in lines if "|" in line]
    others = [line for line in lines if "|" not in line]
    return "\n".join([row["heading"], *tables, *others])


def encode(tokenizer: Any, rows: list[dict[str, Any]], mode: str) -> list[list[int]]:
    if mode == "head":
        return list(
            tokenizer([bert_text(r) for r in rows], truncation=True, max_length=MAX_TOKENS)[
                "input_ids"
            ]
        )
    if mode == "table":
        return list(
            tokenizer([table_first(r) for r in rows], truncation=True, max_length=MAX_TOKENS)[
                "input_ids"
            ]
        )
    if mode != "headtail":
        raise ValueError(mode)
    output = []
    for start in range(0, len(rows), 1000):
        chunk = [bert_text(r) for r in rows[start : start + 1000]]
        for ids in tokenizer(chunk, add_special_tokens=False)["input_ids"]:
            core = ids if len(ids) <= 2 * HALF else ids[:HALF] + ids[-HALF:]
            output.append([tokenizer.cls_token_id, *core, tokenizer.sep_token_id])
    return output


def predict_ids(model: Any, tokenizer: Any, encoded: list[list[int]]) -> np.ndarray:
    import torch

    device = _device()
    model.to(device).eval()
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    output = np.zeros((len(encoded), len(LABELS)), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(order), 64):
            picked = order[start : start + 64]
            batch = tokenizer.pad(
                {"input_ids": [encoded[i] for i in picked]}, return_tensors="pt"
            ).to(device)
            output[picked] = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
    return output


def train(args: argparse.Namespace) -> None:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    name = f"{args.input}-lr{args.lr:g}-seed{args.seed}"
    rows = load_rows(args.dataset_dir, drop_test=False)
    train_rows = [r for r in rows if r["split"] == "TRAIN" and in_window(r, WINDOW)]
    validation = [r for r in rows if r["split"] == "VALIDATION"]
    test = [r for r in rows if r["split"] == "TEST"]
    seed = SEEDS[args.seed]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(args.finbert_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.finbert_dir, local_files_only=True
    )
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = {label: index for index, label in enumerate(LABELS)}
    model.classifier.weight.data.normal_(mean=0.0, std=model.config.initializer_range)
    model.classifier.bias.data.zero_()
    model.to(device)

    input_ids = encode(tokenizer, train_rows, args.input)
    labels = [LABELS.index(r["label"]) for r in train_rows]
    counts = Counter(labels)
    weights = torch.tensor(
        [len(labels) / (len(LABELS) * counts[i]) for i in range(len(LABELS))],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    steps = (len(train_rows) + BATCH_SIZE - 1) // BATCH_SIZE
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(  # type: ignore[no-untyped-call]
        optimizer, num_warmup_steps=int(steps * WARMUP_RATIO), num_training_steps=steps
    )
    order = list(range(len(train_rows)))
    random.Random(seed).shuffle(order)  # noqa: S311  # 재현용 고정 순서
    model.train()
    started, running = time.time(), 0.0
    log(f"{name}: train {len(train_rows)} steps {steps}")
    for step in range(steps):
        picked = order[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
        batch = tokenizer.pad(
            {"input_ids": [input_ids[i] for i in picked]}, return_tensors="pt"
        ).to(device)
        target = torch.tensor([labels[i] for i in picked], device=device)
        loss = loss_fn(model(**batch).logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running += float(loss.detach())
        if (step + 1) % 400 == 0:
            log(
                f"{name}: step {step + 1}/{steps} loss {running / 400:.4f} "
                f"elapsed {(time.time() - started) / 60:.1f}m"
            )
            running = 0.0
    checkpoint = args.models_dir / name
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    validation_p = predict_ids(model, tokenizer, encode(tokenizer, validation, args.input))
    test_p = predict_ids(model, tokenizer, encode(tokenizer, test, args.input))
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.runs_dir / f"{name}.npz", validation=validation_p, test=test_p)
    metrics = evaluate(validation, validation_p)
    (args.runs_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "name": name,
                "input": args.input,
                "learning_rate": args.lr,
                "seed": seed,
                "train_count": len(train_rows),
                "checkpoint": _relative(checkpoint),
                "minutes": round((time.time() - started) / 60, 1),
                "validation": metrics,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        "utf-8",
    )
    log(f"{name}: validation macro_f1 {metrics['macro_f1']}")


def report(args: argparse.Namespace) -> None:
    rows = load_rows(args.dataset_dir, drop_test=False)
    train_rows = [r for r in rows if r["split"] == "TRAIN" and in_window(r, WINDOW)]
    validation = [r for r in rows if r["split"] == "VALIDATION"]
    test = [r for r in rows if r["split"] == "TEST"]
    runs = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.runs_dir.glob("*.json"))
        if path.stem != "report"
    }
    chosen = args.chosen.split(",")
    linear = {
        name: LinearModel(kind).fit(train_rows, [r["label"] for r in train_rows])
        for name, kind in (("R-type", "type+meta"), ("R-full", "full+type+meta"))
    }
    output: dict[str, Any] = {
        "schema_version": "k-dira-roadmap2-step5/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "runs_validation": {
            name: {k: run["validation"][k] for k in ("macro_f1", "spearman_score_vs_scar")}
            | {"minutes": run["minutes"]}
            for name, run in runs.items()
        },
        "chosen": chosen,
    }
    for split, split_rows in (("validation", validation), ("test", test)):
        probabilities = {name: linear[name].predict(split_rows) for name in linear}
        stacked = [np.load(args.runs_dir / f"{name}.npz")[split] for name in chosen]
        bert = np.mean(stacked, axis=0)
        probabilities |= {
            "R-bert*": bert,
            "R-bert*+type": (bert + probabilities["R-type"]) / 2,
            "R-bert*+full": (bert + probabilities["R-full"]) / 2,
        }
        entry: dict[str, Any] = {
            "seeds_macro_f1": [evaluate(split_rows, p)["macro_f1"] for p in stacked],
            "models": {
                name: {
                    k: evaluate(split_rows, p)[k]
                    for k in (
                        "macro_f1",
                        "spearman_score_vs_scar",
                        "direction_accuracy_on_directional",
                    )
                }
                for name, p in probabilities.items()
            },
        }
        if split == "test":
            entry["vs_R-full"] = {
                name: paired_bootstrap(split_rows, probabilities["R-full"], probabilities[name])
                for name in ("R-bert*", "R-bert*+type", "R-bert*+full")
            }
        output[split] = entry
    (args.runs_dir / "report.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    log("report done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "report"))
    parser.add_argument("--input", choices=INPUTS, default="head")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, choices=tuple(SEEDS), default=1)
    parser.add_argument("--chosen", default="", help="report: 쉼표로 나눈 실행 이름(시드 3개)")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    args = parser.parse_args()
    if args.stage == "train":
        train(args)
    else:
        report(args)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
