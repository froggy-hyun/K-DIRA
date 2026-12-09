"""3차 로드맵 4단계: 본문까지 읽은 LLM으로 공시 감성 라벨을 만든다.

sample  : TRAIN 연도별 600건 + TEST 600건을 고정 시드로 뽑는다.
pilot   : 앞에서부터 N건을 일반 API로 판정해 한 건 비용을 잰다(결과는 라벨로 그대로 쓴다).
submit  : 아직 라벨이 없는 공시를 Message Batches API로 보낸다.
collect : 배치가 끝날 때까지 기다렸다가 결과를 라벨 파일에 더한다.
cost    : 지금까지 쓴 토큰과 비용을 집계한다.

입력은 TF-IDF 모델과 같은 범위(제목·서식명 + 본문 앞 4,000자)와 공시 유형이다.
주가·날짜·반응 라벨은 넣지 않는다.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from kdira.jsonl import load_jsonl_payloads
from kdira.stock_universe import load_env_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVENTS = PROJECT_ROOT / "data/release/k-dira-v3/benchmark/dira_events.parquet"
OUT_DIR = PROJECT_ROOT / "data/sentiment_llm"
ENV_FILE = PROJECT_ROOT / "secrets.local.env"
SEED = 20261213
PER_YEAR = 600
TEST_COUNT = 600
YEARS = range(2015, 2026)
BODY_CHARS = 4_000
MODEL = "claude-opus-5-5"
EFFORT = "low"
MAX_TOKENS = 4_000
LABELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")
# 달러 / 100만 토큰 (Claude Opus 5.5 표준가). 배치는 절반.
PRICE = {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.2}

SYSTEM_PROMPT = (
    Path(__file__).with_name("sentiment_llm_prompt.txt").read_text(encoding="utf-8").strip()
)

OUTPUT_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "evidence": {"type": "string"},
            "sentiment": {"type": "string", "enum": list(LABELS)},
        },
        "required": ["evidence", "sentiment"],
        "additionalProperties": False,
    },
}


def custom_id(row: dict[str, Any]) -> str:
    return f"{row['rcept_no']}-{row['stock_code']}"


def user_text(event: dict[str, Any]) -> str:
    body = str(event["body"] or "")[:BODY_CHARS]
    return f"공시 유형: {event['report_type']}\n제목: {event['heading']}\n\n본문:\n{body}"


def request_params(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "output_config": {"effort": EFFORT, "format": OUTPUT_FORMAT},
        "messages": [{"role": "user", "content": user_text(event)}],
    }


def load_events() -> dict[str, dict[str, Any]]:
    columns = [
        "rcept_no",
        "stock_code",
        "effective_trade_date",
        "split",
        "report_type",
        "heading",
        "body",
        "label",
    ]
    rows = pq.read_table(EVENTS, columns=columns).to_pylist()
    return {custom_id(row): row for row in rows}


def sample(args: argparse.Namespace) -> None:
    events = load_events()
    rng = random.Random(SEED)  # noqa: S311  # 표본 추출용 고정 시드
    by_year: dict[int, list[str]] = defaultdict(list)
    test: list[str] = []
    for key in sorted(events):
        row = events[key]
        if row["split"] == "TRAIN":
            by_year[int(row["effective_trade_date"][:4])].append(key)
        elif row["split"] == "TEST":
            test.append(key)
    picked = [(key, "TRAIN") for year in YEARS for key in rng.sample(by_year[year], PER_YEAR)]
    picked += [(key, "TEST") for key in rng.sample(test, TEST_COUNT)]
    rng.shuffle(picked)  # 시범 N건이 연도·분할에 고르게 걸리도록 섞는다.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "sample.jsonl").open("w", encoding="utf-8") as handle:
        for key, split in picked:
            row = events[key]
            handle.write(
                json.dumps(
                    {
                        "custom_id": key,
                        "rcept_no": row["rcept_no"],
                        "stock_code": row["stock_code"],
                        "effective_trade_date": row["effective_trade_date"],
                        "split": split,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(json.dumps({"count": len(picked), "by_split": Counter(s for _, s in picked)}))


def labeled(out_dir: Path) -> dict[str, dict[str, Any]]:
    path = out_dir / "labels.jsonl"
    return {row["custom_id"]: row for row in load_jsonl_payloads(path)} if path.exists() else {}


def usage_dict(usage: Any) -> dict[str, int]:
    return {
        "input": int(usage.input_tokens or 0),
        "output": int(usage.output_tokens or 0),
        "cache_write": int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        "cache_read": int(getattr(usage, "cache_read_input_tokens", 0) or 0),
    }


def parse_message(message: Any) -> tuple[str | None, str, str]:
    """(라벨, 근거, stop_reason). 거절이나 형식 오류면 라벨은 None."""
    if message.stop_reason != "end_turn":
        return None, "", str(message.stop_reason)
    text = next((block.text for block in message.content if block.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None, text[:200], "invalid_json"
    sentiment = data.get("sentiment")
    if sentiment not in LABELS:
        return None, text[:200], "invalid_label"
    return str(sentiment), str(data.get("evidence", "")), "end_turn"


def append_label(out_dir: Path, row: dict[str, Any]) -> None:
    with (out_dir / "labels.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def client() -> Any:
    load_env_file(ENV_FILE)
    import anthropic

    return anthropic.Anthropic()


def pilot(args: argparse.Namespace) -> None:
    events = load_events()
    done = labeled(args.out_dir)
    todo = [
        r for r in load_jsonl_payloads(args.out_dir / "sample.jsonl") if r["custom_id"] not in done
    ]
    api = client()
    for row in todo[: args.n]:
        message = api.messages.create(**request_params(events[row["custom_id"]]))
        sentiment, evidence, stop = parse_message(message)
        append_label(
            args.out_dir,
            {
                "custom_id": row["custom_id"],
                "sentiment": sentiment,
                "evidence": evidence,
                "stop_reason": stop,
                "mode": "sync",
                "model": message.model,
                "usage": usage_dict(message.usage),
            },
        )
        print(row["custom_id"], sentiment, stop, usage_dict(message.usage))
    cost(args)


def submit(args: argparse.Namespace) -> None:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    events = load_events()
    done = {key for key, row in labeled(args.out_dir).items() if row["sentiment"]}
    todo = [
        r for r in load_jsonl_payloads(args.out_dir / "sample.jsonl") if r["custom_id"] not in done
    ]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        print("보낼 공시가 없습니다.")
        return
    requests = [
        Request(
            custom_id=row["custom_id"],
            params=MessageCreateParamsNonStreaming(**request_params(events[row["custom_id"]])),  # type: ignore[typeddict-item]
        )
        for row in todo
    ]
    batch = client().messages.batches.create(requests=requests)
    record = {"batch_id": batch.id, "count": len(requests), "created_at": time.time()}
    with (args.out_dir / "batches.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record))


def collect(args: argparse.Namespace) -> None:
    """배치가 끝날 때까지 기다렸다가 결과를 받는다. 네트워크 오류는 기다렸다가 다시 시도한다."""
    import anthropic

    api = client()
    batches = load_jsonl_payloads(args.out_dir / "batches.jsonl")
    collected = {row.get("batch_id") for row in labeled_all(args.out_dir)}
    for record in batches:
        batch_id = record["batch_id"]
        if batch_id in collected:
            continue
        while True:
            try:
                batch = api.messages.batches.retrieve(batch_id)
            except (anthropic.APIConnectionError, anthropic.InternalServerError) as error:
                print(f"연결 오류, {args.poll}초 뒤 다시 시도: {type(error).__name__}", flush=True)
                time.sleep(args.poll)
                continue
            if batch.processing_status == "ended":
                break
            counts = batch.request_counts
            print(
                f"{batch_id} 진행 중: 처리 {counts.processing}, 성공 {counts.succeeded}", flush=True
            )
            time.sleep(args.poll)
        while True:
            # 결과를 모두 받은 뒤에만 파일에 쓴다. 중간에 끊기면 처음부터 다시 받는다.
            try:
                rows = [
                    result_row(result, batch_id)
                    for result in api.messages.batches.results(batch_id)
                ]
                break
            except (anthropic.APIConnectionError, anthropic.InternalServerError) as error:
                print(f"결과 받기 실패, {args.poll}초 뒤 다시: {type(error).__name__}", flush=True)
                time.sleep(args.poll)
        for row in rows:
            append_label(args.out_dir, row)
        print(batch_id, dict(Counter(row["stop_reason"] for row in rows)))
    cost(args)


def result_row(result: Any, batch_id: str) -> dict[str, Any]:
    row: dict[str, Any] = {"custom_id": result.custom_id, "mode": "batch", "batch_id": batch_id}
    if result.result.type == "succeeded":
        message = result.result.message
        sentiment, evidence, stop = parse_message(message)
        return row | {
            "sentiment": sentiment,
            "evidence": evidence,
            "stop_reason": stop,
            "model": message.model,
            "usage": usage_dict(message.usage),
        }
    return row | {"sentiment": None, "stop_reason": result.result.type, "usage": {}}


def cost(args: argparse.Namespace) -> None:
    rows = labeled_all(args.out_dir)
    total: dict[str, dict[str, int]] = {"sync": Counter(), "batch": Counter()}
    for row in rows:
        for key, value in (row.get("usage") or {}).items():
            total[row["mode"]][key] += value
    dollars = {
        mode: sum(tokens[k] * PRICE[k] for k in PRICE) / 1e6 * (0.5 if mode == "batch" else 1.0)
        for mode, tokens in total.items()
    }
    ok = [row for row in rows if row.get("sentiment")]
    sample_size = sum(1 for _ in load_jsonl_payloads(args.out_dir / "sample.jsonl"))
    per_item_batch = None
    if ok:
        avg = {k: sum((r.get("usage") or {}).get(k, 0) for r in ok) / len(ok) for k in PRICE}
        per_item_batch = sum(avg[k] * PRICE[k] for k in PRICE) / 1e6 * 0.5
    report = {
        "requests": len(rows),
        "labeled": len(ok),
        "sample_size": sample_size,
        "label_counts": dict(Counter(row["sentiment"] for row in ok)),
        "stop_reasons": dict(Counter(row["stop_reason"] for row in rows)),
        "tokens": {mode: dict(tokens) for mode, tokens in total.items()},
        "spent_usd": {mode: round(value, 2) for mode, value in dollars.items()},
        "per_item_batch_usd": round(per_item_batch, 5) if per_item_batch else None,
        "projected_total_batch_usd": round(per_item_batch * sample_size, 2)
        if per_item_batch
        else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def labeled_all(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "labels.jsonl"
    return load_jsonl_payloads(path) if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sample", "pilot", "submit", "collect", "cost"])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n", type=int, default=50, help="pilot 건수")
    parser.add_argument("--limit", type=int, default=0, help="submit 최대 건수(0이면 전부)")
    parser.add_argument("--poll", type=int, default=60, help="collect 확인 간격(초)")
    args = parser.parse_args()
    {"sample": sample, "pilot": pilot, "submit": submit, "collect": collect, "cost": cost}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()
