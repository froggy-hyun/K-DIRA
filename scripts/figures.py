"""논문용 그림(2차 로드맵 7단계). 2차 보고서 JSON에서 그린다.

- walk_forward_macro_f1.png: 2018 ~ 2025 연도별 macro-F1(학습 기간 3년)
- ranking_by_type.png: 공시 유형별 R-title → R-full 분류 점수의 Spearman(4단계)
- tradable_by_decile.png: R-full 점수 10분위별 진입 전·거래 가능·지연 구간 수익(4차 1단계)
- tradable_portfolio.png: 매수 − 매도 달력 시간 포트폴리오의 비용별 누적 수익(4차 1단계)
- alert_quality.png: 경보별 진입 뒤 5거래일 평균 손실과 큰 하락 비율(4차 2단계)
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports/roadmap2"
TRADABLE = PROJECT_ROOT / "reports/roadmap4/step1"
ALERTS = PROJECT_ROOT / "reports/roadmap4/step2"
SERIES = (  # 이름, 표시, 색(고정 순서)
    ("R-full", "R-full (반응, 원문)", "#257de0"),
    ("R-title", "R-title (반응, 제목)", "#f47230"),
    ("R-type", "R-type (반응, 유형만)", "#00b894"),
    ("S-finbert", "S-finbert (감성)", "#6a4ce2"),
)
TYPES = (
    ("[유상증자 전체]", "유상증자"),
    ("[실적 공시 전체]", "실적"),
    ("단일판매ㆍ공급계약체결", "공급계약"),
    ("현금ㆍ현물배당결정", "현금배당"),
)
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
WINDOW_SERIES = (  # 구간, 표시, 색
    ("w0", "진입 전(직전 종가 → 진입 가격)", "#f47230"),
    ("w1", "거래 가능(진입 가격 → t+1 종가)", "#257de0"),
    ("w2", "지연(t+1 종가 → t+5 종가)", "#00b894"),
)
ALERT_SERIES = (  # 보고서 키, 표시, 색(모델별 고정 색, 기준은 회색)
    ("base", "전체 공시(기준)", "#999999"),
    ("sentiment_negative", "감성 부정 표시(S-finbert)", "#6a4ce2"),
    ("type_rule", "유형 규칙(R-type 악재 예측)", "#00b894"),
    ("alert", "경보(R-full 악재 예측)", "#257de0"),
    ("strong_alert", "강한 경보(R-full 하위 10%)", "#257de0"),
)
COST_SERIES = (  # 왕복 비용 키, 표시, 색
    ("0.0000", "비용 없음", "#257de0"),
    ("0.0030", "왕복 0.30%", "#f47230"),
    ("0.0060", "왕복 0.60%", "#00b894"),
)


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "AppleGothic",
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def walk_forward(output: Path) -> None:
    report = json.loads((REPORTS / "step2/report.json").read_text(encoding="utf-8"))
    years = sorted(report["years"])
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    for name, label, color in SERIES:
        values = [report["years"][y]["spans"]["3y"]["models"][name]["macro_f1"] for y in years]
        ax.plot(years, values, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.annotate(
            name,
            (years[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_ylabel("macro-F1")
    ax.set_xlabel("평가 연도(그 전 해 12-24까지 3년치로 학습)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=4)
    ax.set_title("연도별 순차 평가: 반응 라벨 모델과 감성 모델", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "walk_forward_macro_f1.png")
    plt.close(fig)


def ranking_by_type(output: Path) -> None:
    report = json.loads((REPORTS / "step4/report.json").read_text(encoding="utf-8"))
    groups = report["walk_forward"]["by_report_type"]
    names = [short for key, short in TYPES if key in groups]
    title = [groups[key]["C-title"] for key, _ in TYPES if key in groups]
    full = [groups[key]["C-full"] for key, _ in TYPES if key in groups]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    width = 0.36
    positions = range(len(names))
    for offset, values, label, color in (
        (-width / 2 - 0.01, title, "R-title (제목)", "#f47230"),
        (width / 2 + 0.01, full, "R-full (원문)", "#257de0"),
    ):
        bars = ax.bar([p + offset for p in positions], values, width, color=color, label=label)
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.2f}",
                (bar.get_x() + bar.get_width() / 2, max(value, 0)),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=TEXT,
                fontsize=8,
            )
    ax.set_xticks(list(positions), names)
    ax.set_ylabel("SCAR와 Spearman")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    title_text = "공시 유형별 원문의 이득(분류 점수 P(POS)-P(NEG), 2018 ~ 2025)"
    ax.set_title(title_text, color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "ranking_by_type.png")
    plt.close(fig)


def tradable_by_decile(output: Path) -> None:
    report = json.loads((TRADABLE / "report.json").read_text(encoding="utf-8"))
    rows = report["walk_forward"]["deciles"]
    positions = [row["decile"] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for (key, label, color), lift in zip(WINDOW_SERIES, (0, -6, 6), strict=True):
        values = [row[key] * 100 for row in rows]
        ax.plot(positions, values, color=color, linewidth=2, marker="o", markersize=5, label=label)
        for index in (0, -1):
            ax.annotate(
                f"{values[index]:+.2f}",
                (positions[index], values[index]),
                xytext=(-8 if index == 0 else 8, lift if index else 0),
                textcoords="offset points",
                ha="right" if index == 0 else "left",
                va="center",
                color=TEXT,
                fontsize=8,
            )
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xlim(-0.1, 11.1)
    ax.set_xlabel("R-full 점수 10분위(1 = 악재 쪽, 10 = 호재 쪽, 연도 안에서 나눔)")
    ax.set_ylabel("평균 비정상수익(%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=3)
    ax.set_title("공시 반응은 언제 가격에 들어가는가(2018 ~ 2025)", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "tradable_by_decile.png")
    plt.close(fig)


def tradable_portfolio(output: Path) -> None:
    series = json.loads((TRADABLE / "portfolio.json").read_text(encoding="utf-8"))["walk_forward"]
    dates = [date.fromisoformat(day) for day in series["dates"]]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for key, label, color in COST_SERIES:
        total = 0.0
        values = []
        for value in series[key]:
            total += value * 100
            values.append(total)
        ax.plot(dates, values, color=color, linewidth=2, label=label)  # type: ignore[arg-type]
        ax.annotate(
            f"{label} {values[-1]:+.0f}%",
            (dates[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=8,
        )
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xlim(dates[0], dates[-1] + (dates[-1] - dates[0]) * 0.2)  # type: ignore[arg-type]
    ax.set_ylabel("일별 수익의 누적 합(%, 복리 아님)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, ncol=3)
    ax.set_title(
        "매수 신호를 사고 매도 신호를 판 포트폴리오: 거래 비용별 누적 수익", color=TEXT, fontsize=11
    )
    fig.tight_layout()
    fig.savefig(output / "tradable_portfolio.png")
    plt.close(fig)


def alert_quality(output: Path) -> None:
    report = json.loads((ALERTS / "report.json").read_text(encoding="utf-8"))["walk_forward"]
    alerts = report["alerts"]
    labels, colors, loss, rate = [], [], [], []
    for key, label, color in ALERT_SERIES:
        if key == "base":
            loss.append(report["base"]["mean_loss"]["l5"])
            rate.append(alerts["alert"]["drop5"]["base_rate"])
        else:
            loss.append(alerts[key]["mean_loss"]["l5"])
            rate.append(alerts[key]["drop5"]["precision"])
        labels.append(label)
        colors.append(color)
    positions = list(range(len(labels)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=200, sharey=True)
    panels = (
        (axes[0], loss, "진입 뒤 5거래일 평균 비정상수익(%)", "{:+.2f}"),
        (axes[1], rate, "5거래일 뒤 시장보다 5% 이상 낮은 공시의 비율(%)", "{:.1f}"),
    )
    for ax, bands, title, pattern in panels:
        values = [band["value"] * 100 for band in bands]
        lows = [(band["value"] - band["ci95"][0]) * 100 for band in bands]
        highs = [(band["ci95"][1] - band["value"]) * 100 for band in bands]
        ax.barh(positions, values, height=0.62, color=colors)
        ax.errorbar(
            values, positions, xerr=[lows, highs], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2
        )
        for position, value, low, high in zip(positions, values, lows, highs, strict=True):
            edge = value - low if value < 0 else value + high
            ax.annotate(
                pattern.format(value),
                (edge, position),
                xytext=(-4 if value < 0 else 4, 0),
                textcoords="offset points",
                ha="right" if value < 0 else "left",
                va="center",
                color=TEXT,
                fontsize=8,
            )
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, color=TEXT, fontsize=9)
    axes[0].set_yticks(positions, labels, fontsize=8)
    axes[0].set_xlim(min(b["ci95"][0] for b in loss) * 100 * 1.25, 0)
    axes[1].set_xlim(0, max(b["ci95"][1] for b in rate) * 100 * 1.15)
    fig.suptitle("악재 경보 뒤의 손실(2018 ~ 2025, 막대 끝 선은 95% 구간)", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "alert_quality.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    walk_forward(args.output)
    ranking_by_type(args.output)
    if (TRADABLE / "report.json").exists():
        tradable_by_decile(args.output)
        tradable_portfolio(args.output)
    if (ALERTS / "report.json").exists():
        alert_quality(args.output)


if __name__ == "__main__":
    main()
