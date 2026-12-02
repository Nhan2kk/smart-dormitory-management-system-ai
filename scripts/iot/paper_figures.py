"""Vẽ hình cho bài báo SSRC từ ``docs/bao-cao-ai/paper/results/*.json``.

Chạy sau ``paper_experiments.py``. Hình lưu ở ``docs/bao-cao-ai/paper/figures/*.png``.

Mọi hình dùng Times New Roman (cùng họ chữ Times với thân bài IEEEtran) và được vẽ đúng kích thước
khi in: 3,5 inch cho hình một cột (``\\columnwidth``), 7,16 inch cho hình hai cột (``\\textwidth``).
Trong LaTeX chèn hình với đúng độ rộng đó để tỉ lệ là 1:1, nên cỡ chữ trong hình đúng bằng cỡ chữ
đặt ở đây: 10 pt như thân bài cho nhãn, tiêu đề, chú giải; 9 pt cho số trên trục.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = PROJECT_ROOT / "docs" / "bao-cao-ai" / "paper" / "results"
FIGURES = PROJECT_ROOT / "docs" / "bao-cao-ai" / "paper" / "figures"
GATE = 0.05


class PaperStyle:
    """Kiểu chung khớp thân bài IEEEtran: Times, 10 pt; kích thước in đúng cột/trang."""

    COLUMN_WIDTH = 3.5  # inch, \columnwidth của IEEEtran
    TEXT_WIDTH = 7.16  # inch, \textwidth của IEEEtran
    TEXT_PT = 10
    TICK_PT = 9
    BLUE, ORANGE, GREEN, GREY, RED = "#1f5aa6", "#e07b00", "#2a9d5c", "#8a8a8a", "#c0392b"
    LINE = "#555555"

    @classmethod
    def apply(cls) -> None:
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
                "mathtext.fontset": "stix",
                "font.size": cls.TEXT_PT,
                "axes.labelsize": cls.TEXT_PT,
                "axes.titlesize": cls.TEXT_PT,
                "legend.fontsize": cls.TEXT_PT,
                "xtick.labelsize": cls.TICK_PT,
                "ytick.labelsize": cls.TICK_PT,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.6,
                "axes.grid": True,
                "grid.color": "#e5e5e5",
                "grid.linewidth": 0.6,
                "savefig.dpi": 300,
                # Không cắt viền để ảnh giữ đúng kích thước in (tỉ lệ 1:1 trong LaTeX).
                "savefig.bbox": "standard",
            }
        )

    @staticmethod
    def vn(x: float, digits: int = 2) -> str:
        return f"{x:.{digits}f}".replace(".", ",")


class Results:
    @staticmethod
    def load(name: str) -> dict[str, Any]:
        return dict(json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")))


class ScoreDistributionFigure:
    """Phân bố điểm rủi ro ML của giờ bình thường và giờ bất thường trên bộ độc lập (1 cột)."""

    def save(self, path: Path) -> None:
        histogram = Results.load("main")["independent"]["scoreHistogram"]
        bins = histogram["bins"]
        left = np.array([b["from"] for b in bins])
        width = np.array([b["to"] - b["from"] for b in bins])
        fig, axes = plt.subplots(
            2, 1, figsize=(PaperStyle.COLUMN_WIDTH, 3.4), sharex=True, layout="constrained"
        )
        for ax, key, color, title in (
            (axes[0], "normal", PaperStyle.BLUE, "Giờ bình thường"),
            (axes[1], "anomalous", PaperStyle.ORANGE, "Giờ bất thường"),
        ):
            counts = np.array([b[key] for b in bins], dtype=float)
            ax.bar(left, counts, width, align="edge", color=color, log=True)
            ax.axvline(histogram["threshold"], color=PaperStyle.RED, ls="--", lw=1)
            ax.set_ylabel("Số giờ")
            ax.set_title(title, loc="left")
        axes[1].set_xlabel("Điểm rủi ro ML")
        axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _p: PaperStyle.vn(v, 1)))
        fig.savefig(path)
        plt.close(fig)


class SensitivityFigure:
    """Báo nhầm theo cấu hình hồ sơ, trước và sau hiệu chỉnh lại (2 cột)."""

    FLOOR = 1e-3

    def save(self, path: Path) -> None:
        data = Results.load("sensitivity")
        configs = data["configs"]
        recal = data["recalibratedByDays"]
        days = [str(d) for d in data["recalibrationDays"]]
        labels = [c["label"] for c in configs]
        before = [c["before"]["overall"]["falseAlertsPerRoomDay"] for c in configs]
        y = np.arange(len(labels))[::-1]
        h = 0.27
        fig, ax = plt.subplots(figsize=(PaperStyle.TEXT_WIDTH, 4.6), layout="constrained")
        ax.barh(
            y + h,
            np.maximum(before, self.FLOOR),
            h,
            color=PaperStyle.BLUE,
            label="Mô hình vận hành giữ nguyên",
        )
        colors = (PaperStyle.ORANGE, PaperStyle.GREEN)
        for i, (day, color) in enumerate(zip(days, colors, strict=True)):
            values = [recal[day][c["name"]]["overall"]["falseAlertsPerRoomDay"] for c in configs]
            ax.barh(
                y - i * h,
                np.maximum(values, self.FLOOR),
                h,
                color=color,
                label=f"Hiệu chỉnh lại {day} ngày",
            )
        ax.axvline(GATE, color=PaperStyle.RED, ls="--", lw=1)
        ax.text(GATE * 1.08, y[0] + 0.55, "cổng 0,05", color=PaperStyle.RED)
        ax.set_xscale("log")
        ax.set_yticks(y, labels)
        ax.set_xlabel("Báo nhầm/phòng/ngày trên bộ độc lập (thang log)")
        fig.legend(loc="outside lower center", ncol=3, frameon=False)
        ax.grid(axis="y", visible=False)
        fig.savefig(path)
        plt.close(fig)


class MildTradeoffFigure:
    """Đánh đổi recall sự cố nhẹ và báo nhầm khi thay ngưỡng (1 cột)."""

    # Ngưỡng được ghi nhãn và vị trí nhãn (điểm) so với chấm tròn.
    MARKED = {0.40: (5, -12), 0.60: (-6, 6), 0.70: (5, -12)}

    def save(self, path: Path) -> None:
        sweep = Results.load("mild")["thresholdSweep"]
        fa = [max(p["falseAlertsPerRoomDay"], 5e-4) for p in sweep]
        recall = [p["recall"] * 100 for p in sweep]
        fig, ax = plt.subplots(figsize=(PaperStyle.COLUMN_WIDTH, 2.6), layout="constrained")
        ax.plot(fa, recall, "-o", color=PaperStyle.BLUE, ms=3.5, lw=1.2)
        for p, x, r in zip(sweep, fa, recall, strict=True):
            offset = self.MARKED.get(round(p["threshold"], 2))
            if offset is not None:
                ax.annotate(
                    PaperStyle.vn(p["threshold"]),
                    (x, r),
                    textcoords="offset points",
                    xytext=offset,
                    ha="right" if offset[0] < 0 else "left",
                )
        ax.axvline(GATE, color=PaperStyle.RED, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Báo nhầm/phòng/ngày (thang log)")
        ax.set_ylabel("Recall sự cố nhẹ (%)")
        fig.savefig(path)
        plt.close(fig)


class RealProfileFigure:
    """Tiêu thụ trung bình theo giờ của A101 so với mô phỏng cùng số người (2 cột)."""

    def save(self, path: Path) -> None:
        data = Results.load("real")["profileComparison"]
        n = max(data, key=lambda k: data[k]["realHours"])
        item = data[n]
        hours = np.arange(24)
        fig, axes = plt.subplots(1, 2, figsize=(PaperStyle.TEXT_WIDTH, 2.5), layout="constrained")
        for ax, key, unit, title in (
            (axes[0], "kwh", "kWh/giờ", "Điện"),
            (axes[1], "liters", "lít/giờ", "Nước"),
        ):
            real = [v if v is not None else np.nan for v in item[key]["hourlyMean"]["real"]]
            sim = [v if v is not None else np.nan for v in item[key]["hourlyMean"]["sim"]]
            ax.plot(hours, sim, color=PaperStyle.GREY, lw=1.4, label=f"Mô phỏng ({n} người)")
            ax.plot(hours, real, color=PaperStyle.BLUE, lw=1.4, label=f"A101 thật ({n} người)")
            ax.set_xticks(range(0, 24, 3))
            ax.set_xlabel("Giờ trong ngày")
            ax.set_ylabel(unit)
            ax.set_title(title, loc="left")
        axes[0].set_yscale("log")
        axes[0].legend(frameon=False)
        fig.savefig(path)
        plt.close(fig)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    title: str
    lines: tuple[str, ...]
    highlight: bool = False
    w: float = 1.2  # inch
    h: float = 0.8

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def mid_y(self) -> float:
        return self.y + self.h / 2


class ArchitectureFigure:
    """Hình 1: kiến trúc tổng thể SDMS. Tọa độ tính bằng inch, in 1:1 ở \\textwidth."""

    HEIGHT = 2.95
    ROW = 1.75

    def __init__(self) -> None:
        r = self.ROW
        self.esp = Box(
            0.02, r, "Thiết bị ESP32", ("PZEM-004T (điện)", "YF-S201 (nước)", "hàng đợi Flash")
        )
        self.broker = Box(
            1.72, r, "Broker MQTT", ("Mosquitto", "TLS, cổng 8883", "tài khoản/thiết bị")
        )
        self.iot = Box(
            3.32,
            r,
            "Dịch vụ IoT",
            ("Spring Boot", "MongoDB (telemetry)", "luật an toàn, outbox"),
            w=1.35,
        )
        self.ai = Box(
            PaperStyle.TEXT_WIDTH - 1.22,
            r,
            "Dịch vụ AI",
            ("FastAPI, scikit-learn", "2 Isolation Forest", "+ luật nghiệp vụ"),
            True,
        )
        self.server = Box(
            3.32, 0.02, "Máy chủ SDMS", ("Spring Boot", "PostgreSQL", "vòng đời sự cố"), w=1.35
        )
        self.apps = Box(
            PaperStyle.TEXT_WIDTH - 1.22,
            0.02,
            "Web và di động",
            ("React (web)", "Expo (di động)", "thông báo tức thời"),
        )

    def save(self, path: Path) -> None:
        width = PaperStyle.TEXT_WIDTH
        fig = plt.figure(figsize=(width, self.HEIGHT))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, width)
        ax.set_ylim(0, self.HEIGHT)
        ax.axis("off")
        for box in (self.esp, self.broker, self.iot, self.ai, self.server, self.apps):
            self._box(ax, box)

        self._arrow(ax, (self.esp.right, self.esp.mid_y), (self.broker.left, self.broker.mid_y))
        self._label(ax, (self.esp.right + self.broker.left) / 2, self.esp.mid_y + 0.04, "MQTT")
        self._arrow(ax, (self.broker.right, self.broker.mid_y), (self.iot.left, self.iot.mid_y))

        gap_x = (self.iot.right + self.ai.left) / 2
        upper, lower = self.iot.mid_y + 0.14, self.iot.mid_y - 0.14
        self._arrow(ax, (self.iot.right, upper), (self.ai.left, upper))
        self._label(ax, gap_x, upper + 0.04, "số đo + 168 giờ lịch sử")
        self._arrow(ax, (self.ai.left, lower), (self.iot.right, lower))
        self._label(ax, gap_x, lower - 0.04, "điểm rủi ro + lý do", va="top")

        top = self.esp.y + self.esp.h + 0.22
        xs, xe = self.esp.x + 0.35, self.iot.x + 0.35
        ax.plot(
            [xs, xs, xe],
            [self.esp.y + self.esp.h, top, top],
            color=PaperStyle.LINE,
            linestyle=(0, (3, 2)),
            linewidth=0.8,
        )
        self._arrow(ax, (xe, top), (xe, self.iot.y + self.iot.h), dashed=True)
        self._label(ax, (xs + xe) / 2, top + 0.03, "HTTPS dự phòng")

        x = self.iot.x + self.iot.w / 2
        self._arrow(ax, (x, self.iot.y), (x, self.server.y + self.server.h))
        self._label(
            ax,
            x + 0.07,
            (self.iot.y + self.server.y + self.server.h) / 2,
            "sự cố (rủi ro ≥ 0,70) qua outbox",
            va="center",
            ha="left",
        )
        self._arrow(ax, (self.server.right, self.server.mid_y), (self.apps.left, self.apps.mid_y))
        self._label(
            ax, (self.server.right + self.apps.left) / 2, self.server.mid_y + 0.04, "WebSocket"
        )
        fig.savefig(path)
        plt.close(fig)

    @staticmethod
    def _box(ax: Any, box: Box) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (box.x, box.y),
                box.w,
                box.h,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor="#e8f0f8" if box.highlight else "white",
                edgecolor="#2f6f9f" if box.highlight else "#8a8a8a",
                linewidth=1.1 if box.highlight else 0.8,
            )
        )
        ax.text(
            box.x + 0.07,
            box.y + box.h - 0.05,
            box.title,
            ha="left",
            va="top",
            fontsize=PaperStyle.TEXT_PT,
            fontweight="bold",
        )
        ax.text(
            box.x + 0.07,
            box.y + box.h - 0.24,
            "\n".join(box.lines),
            ha="left",
            va="top",
            fontsize=PaperStyle.TICK_PT,
            linespacing=1.15,
        )

    @staticmethod
    def _arrow(
        ax: Any, start: tuple[float, float], end: tuple[float, float], dashed: bool = False
    ) -> None:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": PaperStyle.LINE,
                "lw": 0.8,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 8,
                "linestyle": (0, (3, 2)) if dashed else "-",
            },
        )

    @staticmethod
    def _label(
        ax: Any, x: float, y: float, text: str, va: str = "bottom", ha: str = "center"
    ) -> None:
        ax.text(
            x,
            y,
            text,
            ha=ha,
            va=va,
            fontsize=PaperStyle.TICK_PT,
            style="italic",
            color="#333333",
        )


class PaperFigures:
    FILES = {
        "hinh1_kien_truc.png": ArchitectureFigure,
        "hinh2_phan_bo_diem.png": ScoreDistributionFigure,
        "hinh_do_nhay_ho_so.png": SensitivityFigure,
        "hinh_danh_doi_su_co_nhe.png": MildTradeoffFigure,
        "hinh_thuc_te_mo_phong.png": RealProfileFigure,
    }

    def build(self) -> None:
        PaperStyle.apply()
        FIGURES.mkdir(parents=True, exist_ok=True)
        for name, figure in self.FILES.items():
            figure().save(FIGURES / name)
        print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    PaperFigures().build()
