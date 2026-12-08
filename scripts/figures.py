"""논문용 그림(2차 로드맵 7단계). 2차 보고서 JSON에서 그린다.

- walk_forward_macro_f1.png: 2018 ~ 2025 연도별 macro-F1(학습 기간 3년)
- ranking_by_type.png: 공시 유형별 R-title → R-full 분류 점수의 Spearman(4단계)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports/roadmap2"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    walk_forward(args.output)
    ranking_by_type(args.output)


if __name__ == "__main__":
    main()
