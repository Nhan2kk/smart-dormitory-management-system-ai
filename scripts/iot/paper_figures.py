"""Vẽ hình cho bản sửa bài báo SSRC từ ``docs/bao-cao-ai/paper/results/*.json``.

Chạy sau ``paper_experiments.py``. Hình lưu ở ``docs/bao-cao-ai/paper/figures/*.png``.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = PROJECT_ROOT / "docs" / "bao-cao-ai" / "paper" / "results"
FIGURES = PROJECT_ROOT / "docs" / "bao-cao-ai" / "paper" / "figures"
GATE = 0.05

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)
BLUE, ORANGE, GREEN, GREY, RED = "#1f5aa6", "#e07b00", "#2a9d5c", "#8a8a8a", "#c0392b"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def vn(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def sensitivity_figure() -> None:
    data = load("sensitivity")
    configs = data["configs"]
    recal = data["recalibratedByDays"]
    days = [str(d) for d in data["recalibrationDays"]]
    labels = [c["label"] for c in configs]
    before = [c["before"]["overall"]["falseAlertsPerRoomDay"] for c in configs]
    after = {
        d: [recal[d][c["name"]]["overall"]["falseAlertsPerRoomDay"] for c in configs] for d in days
    }
    floor = 1e-3
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    h = 0.27
    ax.barh(y + h, np.maximum(before, floor), h, color=BLUE, label="Model v2.0.0 giữ nguyên")
    colors = [ORANGE, GREEN]
    for i, d in enumerate(days):
        ax.barh(
            y - i * h,
            np.maximum(after[d], floor),
            h,
            color=colors[i % 2],
            label=f"Hiệu chỉnh lại trên {d} ngày (không học lại)",
        )
    ax.axvline(GATE, color=RED, ls="--", lw=1)
    ax.text(GATE * 1.08, y[0] + 0.6, "cổng 0,05", color=RED, fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Báo nhầm/phòng/ngày trên bộ độc lập (thang log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.12), ncol=3, fontsize=7.5, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "hinh_do_nhay_ho_so.png")
    plt.close(fig)


def mild_figure() -> None:
    data = load("mild")
    sweep = data["thresholdSweep"]
    fa = [max(p["falseAlertsPerRoomDay"], 5e-4) for p in sweep]
    recall = [p["recall"] * 100 for p in sweep]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(fa, recall, "-o", color=BLUE, ms=3.5, lw=1.2)
    for p, x, r in zip(sweep, fa, recall, strict=True):
        if p["threshold"] in (0.45, 0.55, 0.70):
            ax.annotate(
                vn(p["threshold"]),
                (x, r),
                textcoords="offset points",
                xytext=(5, -9),
                fontsize=7.5,
            )
    ax.axvline(GATE, color=RED, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Báo nhầm/phòng/ngày (thang log)")
    ax.set_ylabel("Recall sự cố nhẹ (%)")
    fig.savefig(FIGURES / "hinh_danh_doi_su_co_nhe.png")
    plt.close(fig)


def real_profile_figure() -> None:
    data = load("real")["profileComparison"]
    n = max(data, key=lambda k: data[k]["realHours"])
    item = data[n]
    hours = np.arange(24)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, key, unit, title in (
        (axes[0], "kwh", "kWh/giờ", "Điện"),
        (axes[1], "liters", "lít/giờ", "Nước"),
    ):
        real = [v if v is not None else np.nan for v in item[key]["hourlyMean"]["real"]]
        sim = [v if v is not None else np.nan for v in item[key]["hourlyMean"]["sim"]]
        ax.plot(hours, sim, color=GREY, lw=1.4, label=f"Mô phỏng ({n} người)")
        ax.plot(hours, real, color=BLUE, lw=1.4, label=f"A101 thật ({n} người)")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Giờ trong ngày")
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "hinh_thuc_te_mo_phong.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sensitivity_figure()
    mild_figure()
    real_profile_figure()
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
