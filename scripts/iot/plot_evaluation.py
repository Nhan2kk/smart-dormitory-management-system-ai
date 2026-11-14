"""Vẽ biểu đồ đánh giá model bất thường điện/nước để đưa vào báo cáo (chỉ đọc, không train).

Chấm điểm model đang đóng sẵn trên bộ đánh giá độc lập (giống ``scripts/iot/evaluate.py``: phòng
mới chưa từng thấy + kịch bản sự cố seed B), sau đó xuất:

- ``docs/bao-cao-ai/charts/*.png``: ma trận nhầm lẫn, đường PR, ROC, phân bố điểm rủi ro, đánh
  đổi theo ngưỡng, recall theo loại sự cố, độ trễ phát hiện, báo nhầm, khoảng tin cậy 95%;
- ``docs/bao-cao-ai/charts/metrics_summary.json`` và ``metrics_summary.md``: bảng số liệu.

Khoảng tin cậy 95% dùng bootstrap theo phòng (lấy mẫu lại cả chuỗi giờ của một phòng, vì các giờ
trong cùng phòng không độc lập) và khoảng Wilson cho recall theo loại sự cố.

Mặc định còn ghi ``app/modules/anomaly/models/evaluation.json`` (báo cáo + dữ liệu biểu đồ) cạnh
model đóng sẵn: trang Model AI trên web đọc file này qua ``POST /anomaly/models/evaluation`` nên
deploy xong là có biểu đồ. Commit file đó cùng model.

Chạy: ``.venv/Scripts/python.exe scripts/iot/plot_evaluation.py [--bootstrap 200] [--no-bundled]``.
Mọi số liệu là trên dữ liệu mô phỏng, không phải độ chính xác trên phòng thật.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # type: ignore  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.service import (  # noqa: E402
    ANOMALY_THRESHOLD,
    BUNDLED_MODELS_DIR,
    AnomalyDetectionService,
)
from app.modules.anomaly.training.chart_data import HourlyLabels  # noqa: E402
from app.modules.anomaly.training.evaluation_sets import (  # noqa: E402
    INDEPENDENT_SEED,
    EvaluationSetBuilder,
)
from app.modules.anomaly.training.jobs import summarize_report  # noqa: E402
from app.modules.anomaly.training.metrics import (  # noqa: E402
    build_detailed_report,
    score_evaluation_rows,
)
from app.modules.anomaly.training.registry import EVALUATION_FILE, ModelRegistry  # noqa: E402
from app.modules.anomaly.training.synthetic import generate_evaluation_anomalies  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "docs" / "bao-cao-ai" / "charts"
METHOD_LABELS = {"ml": "Chỉ ML (Isolation Forest)", "combined": "ML + luật (hệ thống thật)"}
KIND_LABELS = {
    "NIGHT_LEAK": "Rò nước ban đêm",
    "OVERLOAD": "Quá tải điện",
    "PIPE_BURST": "Vỡ ống nước",
    "RUNNING_TOILET": "Bồn cầu chảy liên tục",
    "SENSOR_STUCK": "Cảm biến bị treo",
    "UNREGISTERED_OCCUPANCY": "Ở thêm người không đăng ký",
    "VOLTAGE_DROP": "Sụt áp",
    "MILD_ELECTRICITY": "Điện tăng nhẹ (mức nhẹ)",
    "MILD_WATER": "Nước tăng nhẹ (mức nhẹ)",
}


@dataclass(frozen=True)
class ChartTheme:
    """Màu theo vai trò (bảng màu đã kiểm tra mù màu), dùng chung cho mọi biểu đồ."""

    ml: str = "#2a78d6"
    combined: str = "#eb6834"
    normal: str = "#1baf7a"
    anomaly: str = "#e34948"
    precision: str = "#1baf7a"
    recall: str = "#6250d6"
    threshold: str = "#52514e"
    text: str = "#0b0b0b"
    muted: str = "#52514e"
    grid: str = "#e4e3df"
    surface: str = "#ffffff"
    sequential: str = "Blues"

    def color(self, method: str) -> str:
        return self.ml if method == "ml" else self.combined

    def apply(self) -> None:
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 10,
                "axes.edgecolor": self.grid,
                "axes.labelcolor": self.text,
                "axes.titlesize": 12,
                "axes.titleweight": "bold",
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.color": self.grid,
                "grid.linewidth": 0.6,
                "xtick.color": self.muted,
                "ytick.color": self.muted,
                "lines.linewidth": 2,
                "legend.frameon": False,
                "figure.facecolor": self.surface,
                "savefig.dpi": 200,
                "savefig.bbox": "tight",
            }
        )


class ConfidenceInterval:
    """Khoảng tin cậy 95%: Wilson cho tỉ lệ, bootstrap theo phòng cho chỉ số tổng."""

    Z = 1.96

    @classmethod
    def wilson(cls, successes: int, total: int) -> tuple[float, float]:
        if total == 0:
            return 0.0, 0.0
        p = successes / total
        denominator = 1 + cls.Z**2 / total
        centre = (p + cls.Z**2 / (2 * total)) / denominator
        margin = cls.Z * math.sqrt(p * (1 - p) / total + cls.Z**2 / (4 * total**2)) / denominator
        return max(0.0, centre - margin), min(1.0, centre + margin)


class EvaluationCharts:
    """Vẽ từng biểu đồ ra PNG trong ``output_dir``."""

    METHODS = ("ml", "combined")

    def __init__(
        self,
        rows: list[dict[str, Any]],
        report: dict[str, Any],
        intervals: dict[str, dict[str, dict[str, float]]],
        output_dir: Path,
        theme: ChartTheme,
    ) -> None:
        self._rows = rows
        self._report = report
        self._intervals = intervals
        self._output_dir = output_dir
        self._theme = theme
        self._subtitle = f"Model {report['modelVersion']} · dữ liệu mô phỏng, phòng chưa từng thấy"

    def render_all(self) -> list[Path]:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return [
            self._confusion_matrix(),
            self._pr_curve(),
            self._roc_curve(),
            self._score_distribution(),
            self._threshold_tradeoff(),
            self._recall_by_kind(),
            self._detection_delay(),
            self._false_alerts(),
            self._metrics_with_ci(),
        ]

    def _save(self, figure: plt.Figure, name: str, title: str) -> Path:
        figure.suptitle(title, fontsize=13, fontweight="bold", x=0.01, ha="left")
        figure.text(0.01, 0.005, self._subtitle, fontsize=8, color=self._theme.muted, ha="left")
        path = self._output_dir / name
        figure.savefig(path)
        plt.close(figure)
        return path

    def _confusion_matrix(self) -> Path:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for axis, method in zip(axes, self.METHODS, strict=True):
            confusion = self._report["overall"][method]["confusion"]
            matrix = np.array(
                [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]]
            )
            normalised = matrix / matrix.sum(axis=1, keepdims=True)
            axis.imshow(normalised, cmap=self._theme.sequential, vmin=0, vmax=1)
            axis.grid(False)
            for i in range(2):
                for j in range(2):
                    dark = normalised[i, j] > 0.5
                    axis.text(
                        j,
                        i,
                        f"{matrix[i, j]:,}\n({normalised[i, j]:.1%})",
                        ha="center",
                        va="center",
                        color="white" if dark else self._theme.text,
                        fontsize=11,
                    )
            axis.set_xticks([0, 1], ["Dự đoán: bình thường", "Dự đoán: bất thường"])
            axis.set_yticks([0, 1], ["Thực tế:\nbình thường", "Thực tế:\nbất thường"])
            axis.set_title(METHOD_LABELS[method], fontsize=11)
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(figure, "01_confusion_matrix.png", "Ma trận nhầm lẫn (theo giờ)")

    def _pr_curve(self) -> Path:
        figure, axis = plt.subplots(figsize=(6.4, 5))
        for method in self.METHODS:
            labels, scores = HourlyLabels.of(self._gated, method)
            precision, recall, thresholds = precision_recall_curve(labels, scores)
            ap = average_precision_score(labels, scores)
            axis.plot(
                recall,
                precision,
                color=self._theme.color(method),
                label=f"{METHOD_LABELS[method]} · AP = {ap:.3f}",
            )
            self._mark_threshold(axis, thresholds, recall[:-1], precision[:-1], method)
        baseline = float(np.mean(HourlyLabels.of(self._gated, "ml")[0]))
        axis.axhline(
            baseline,
            color=self._theme.threshold,
            linestyle=":",
            linewidth=1,
            label=f"Đoán ngẫu nhiên ({baseline:.3f})",
        )
        axis.set_xlabel("Recall (tỉ lệ giờ bất thường bắt được)")
        axis.set_ylabel("Precision (tỉ lệ cảnh báo đúng)")
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.legend(loc="center left", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(figure, "02_pr_curve.png", "Đường Precision–Recall")

    def _roc_curve(self) -> Path:
        figure, axis = plt.subplots(figsize=(6.4, 5))
        for method in self.METHODS:
            labels, scores = HourlyLabels.of(self._gated, method)
            fpr, tpr, thresholds = roc_curve(labels, scores)
            auc = roc_auc_score(labels, scores)
            axis.plot(
                fpr,
                tpr,
                color=self._theme.color(method),
                label=f"{METHOD_LABELS[method]} · AUC = {auc:.3f}",
            )
            self._mark_threshold(axis, thresholds, fpr, tpr, method)
        axis.plot(
            [0, 1],
            [0, 1],
            color=self._theme.threshold,
            linestyle=":",
            linewidth=1,
            label="Đoán ngẫu nhiên",
        )
        axis.set_xlabel("Tỉ lệ báo nhầm (False Positive Rate)")
        axis.set_ylabel("Tỉ lệ phát hiện (True Positive Rate)")
        axis.legend(loc="lower right", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(figure, "03_roc_curve.png", "Đường ROC")

    def _mark_threshold(
        self, axis: plt.Axes, thresholds: np.ndarray, xs: np.ndarray, ys: np.ndarray, method: str
    ) -> None:
        if method != "ml" or len(thresholds) == 0:
            return
        index = int(np.argmin(np.abs(thresholds - ANOMALY_THRESHOLD)))
        axis.scatter(
            xs[index],
            ys[index],
            s=60,
            color=self._theme.color(method),
            edgecolor="white",
            linewidth=2,
            zorder=5,
        )
        axis.annotate(
            f"ngưỡng {ANOMALY_THRESHOLD:.2f}",
            (xs[index], ys[index]),
            textcoords="offset points",
            xytext=(8, -14),
            fontsize=8.5,
            color=self._theme.text,
        )

    def _score_distribution(self) -> Path:
        labels, scores = HourlyLabels.of(self._gated, "ml")
        figure, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
        bins = np.linspace(0, 1, 41)
        panels = (
            (axes[0], 0, self._theme.normal, "Giờ bình thường"),
            (axes[1], 1, self._theme.anomaly, "Giờ bất thường"),
        )
        for axis, label, color, title in panels:
            values = scores[labels == label]
            above = float(np.mean(values >= ANOMALY_THRESHOLD)) if len(values) else 0.0
            axis.hist(values, bins=bins, color=color, edgecolor="white", linewidth=0.8)
            axis.axvline(
                ANOMALY_THRESHOLD, color=self._theme.threshold, linestyle="--", linewidth=1.2
            )
            axis.set_yscale("log")
            axis.set_ylabel("Số giờ (log)")
            axis.grid(axis="x", visible=False)
            axis.set_title(
                f"{title} (n = {len(values):,}) · {above:.2%} vượt ngưỡng {ANOMALY_THRESHOLD:.2f}",
                fontsize=10,
                loc="left",
            )
        axes[1].set_xlabel("Điểm rủi ro ML (0 = rất bình thường, 1 = rất bất thường)")
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(
            figure, "04_score_distribution.png", "Phân bố điểm rủi ro: bình thường vs bất thường"
        )

    def _threshold_tradeoff(self) -> Path:
        labels, scores = HourlyLabels.of(self._gated, "ml")
        thresholds = np.linspace(0.05, 0.95, 91)
        precision, recall, f1 = [], [], []
        for threshold in thresholds:
            predicted = scores >= threshold
            tp = int((predicted & (labels == 1)).sum())
            fp = int((predicted & (labels == 0)).sum())
            fn = int((~predicted & (labels == 1)).sum())
            p = tp / (tp + fp) if tp + fp else 1.0
            r = tp / (tp + fn) if tp + fn else 0.0
            precision.append(p)
            recall.append(r)
            f1.append(2 * p * r / (p + r) if p + r else 0.0)
        figure, axis = plt.subplots(figsize=(8, 4.6))
        axis.plot(thresholds, precision, color=self._theme.precision, label="Precision")
        axis.plot(thresholds, recall, color=self._theme.recall, label="Recall")
        axis.plot(thresholds, f1, color=self._theme.text, linestyle="--", linewidth=1.5, label="F1")
        axis.axvline(ANOMALY_THRESHOLD, color=self._theme.threshold, linestyle=":", linewidth=1.2)
        axis.text(
            ANOMALY_THRESHOLD + 0.01,
            0.05,
            f"ngưỡng đang dùng = {ANOMALY_THRESHOLD:.2f}",
            fontsize=9,
            color=self._theme.text,
        )
        axis.set_xlabel("Ngưỡng điểm rủi ro ML")
        axis.set_ylabel("Giá trị (theo giờ)")
        axis.set_ylim(0, 1.05)
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(
            figure, "05_threshold_tradeoff.png", "Đánh đổi Precision / Recall theo ngưỡng (chỉ ML)"
        )

    def _kind_rows(self) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
        by_kind = self._report["byKind"]
        kinds = sorted(by_kind["combined"], key=lambda kind: by_kind["combined"][kind]["recall"])
        return kinds, by_kind

    def _recall_by_kind(self) -> Path:
        kinds, by_kind = self._kind_rows()
        figure, axis = plt.subplots(figsize=(8.6, 0.6 * len(kinds) + 1.6))
        positions = np.arange(len(kinds))
        height = 0.36
        for offset, method in ((height / 2, "ml"), (-height / 2, "combined")):
            recalls, lows, highs = [], [], []
            for kind in kinds:
                values = by_kind[method][kind]
                detected = round(values["recall"] * values["events"])
                low, high = ConfidenceInterval.wilson(detected, values["events"])
                recalls.append(values["recall"])
                lows.append(values["recall"] - low)
                highs.append(high - values["recall"])
            axis.barh(
                positions + offset,
                recalls,
                height=height - 0.04,
                color=self._theme.color(method),
                label=METHOD_LABELS[method],
            )
            axis.errorbar(
                recalls,
                positions + offset,
                xerr=[lows, highs],
                fmt="none",
                ecolor=self._theme.muted,
                elinewidth=1,
                capsize=3,
            )
        axis.set_yticks(
            positions,
            [f"{KIND_LABELS.get(k, k)}\n({by_kind['combined'][k]['events']} sự cố)" for k in kinds],
            fontsize=8.5,
        )
        axis.set_xlim(0, 1.05)
        axis.set_xlabel("Recall theo sự cố (thanh lỗi = khoảng tin cậy Wilson 95%)")
        axis.grid(axis="y", visible=False)
        axis.legend(loc="lower right", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.94))
        return self._save(figure, "06_recall_by_kind.png", "Tỉ lệ phát hiện theo loại sự cố")

    def _detection_delay(self) -> Path:
        kinds, by_kind = self._kind_rows()
        figure, axis = plt.subplots(figsize=(8.6, 0.5 * len(kinds) + 1.6))
        positions = np.arange(len(kinds))
        height = 0.36
        for offset, method in ((height / 2, "ml"), (-height / 2, "combined")):
            delays = [by_kind[method][kind]["medianDelayHours"] or 0.0 for kind in kinds]
            axis.barh(
                positions + offset,
                delays,
                height=height - 0.04,
                color=self._theme.color(method),
                label=METHOD_LABELS[method],
            )
            for y, delay in zip(positions + offset, delays, strict=True):
                axis.text(
                    delay + 0.05,
                    y,
                    f"{delay:g} giờ",
                    va="center",
                    fontsize=8,
                    color=self._theme.text,
                )
        axis.set_yticks(positions, [KIND_LABELS.get(k, k) for k in kinds], fontsize=9)
        axis.set_xlabel("Độ trễ trung vị từ lúc sự cố bắt đầu tới cảnh báo đầu tiên (giờ)")
        axis.grid(axis="y", visible=False)
        axis.legend(loc="lower right", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.94))
        return self._save(figure, "07_detection_delay.png", "Độ trễ phát hiện theo loại sự cố")

    def _false_alerts(self) -> Path:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
        groups = (
            ("falseAlertsByOccupancy", "Theo số người trong phòng", lambda key: str(key)),
            (
                "falseAlertsBySplit",
                "Phòng đã thấy khi train vs phòng mới",
                lambda key: {
                    "holdout": "Phòng mới (holdout)",
                    "test": "Phòng đã thấy (giai đoạn test)",
                }.get(key, key),
            ),
        )
        for axis, (field, title, label) in zip(axes, groups, strict=True):
            keys = sorted(self._report[field]["combined"])
            positions = np.arange(len(keys))
            width = 0.38
            for offset, method in ((-width / 2, "ml"), (width / 2, "combined")):
                values = [self._report[field][method].get(key, 0.0) for key in keys]
                axis.bar(
                    positions + offset,
                    values,
                    width=width - 0.04,
                    color=self._theme.color(method),
                    label=METHOD_LABELS[method],
                )
            axis.set_xticks(positions, [label(key) for key in keys])
            if field == "falseAlertsByOccupancy":
                axis.set_xlabel("Số người đang ở trong phòng")
            axis.set_title(title, fontsize=10.5)
            axis.grid(axis="x", visible=False)
        axes[0].set_ylabel("Số cảnh báo nhầm / phòng / ngày")
        axes[1].legend(loc="upper right", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.92))
        return self._save(figure, "08_false_alerts.png", "Cảnh báo nhầm trên giờ bình thường")

    def _metrics_with_ci(self) -> Path:
        names = [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("prAuc", "PR-AUC"),
            ("rocAuc", "ROC-AUC"),
        ]
        figure, axis = plt.subplots(figsize=(8.6, 4.4))
        positions = np.arange(len(names))
        for offset, method in ((-0.14, "ml"), (0.14, "combined")):
            point = self._intervals[method]["point"]
            ci = self._intervals[method]["ci"]
            values = [point[key] for key, _ in names]
            lows = [point[key] - ci[key]["low"] for key, _ in names]
            highs = [ci[key]["high"] - point[key] for key, _ in names]
            axis.errorbar(
                positions + offset,
                values,
                yerr=[np.clip(lows, 0, None), np.clip(highs, 0, None)],
                fmt="o",
                markersize=8,
                color=self._theme.color(method),
                ecolor=self._theme.color(method),
                elinewidth=1.5,
                capsize=4,
                label=METHOD_LABELS[method],
            )
            for x, value in zip(positions + offset, values, strict=True):
                axis.text(
                    x + 0.05,
                    value,
                    f"{value:.3f}",
                    fontsize=7.5,
                    color=self._theme.text,
                    va="center",
                )
        axis.set_xticks(positions, [label for _, label in names])
        low_bound = min(self._intervals[m]["ci"][k]["low"] for m in self.METHODS for k, _ in names)
        axis.set_ylim(max(0.0, low_bound - 0.05), 1.01)
        axis.set_ylabel("Giá trị (thanh lỗi = khoảng tin cậy 95%)")
        axis.grid(axis="x", visible=False)
        axis.legend(loc="lower left", fontsize=8.5)
        figure.tight_layout(rect=(0, 0.03, 1, 0.93))
        return self._save(
            figure,
            "09_metrics_confidence.png",
            "Chỉ số tổng và khoảng tin cậy 95% (bootstrap theo phòng)",
        )

    @property
    def _gated(self) -> list[dict[str, Any]]:
        return [row for row in self._rows if row["severity"] != "MILD"]


class SummaryWriter:
    """Ghi bảng số liệu JSON + Markdown để dán vào báo cáo."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    def write(
        self, report: dict[str, Any], intervals: dict[str, Any], dataset: dict[str, Any]
    ) -> None:
        summary = {
            "modelVersion": report["modelVersion"],
            "threshold": report["threshold"],
            "dataset": dataset,
            "summary": summarize_report(report),
            "confidence95": intervals,
            "byKind": report["byKind"],
            "falseAlertsByOccupancy": report["falseAlertsByOccupancy"],
            "falseAlertsBySplit": report["falseAlertsBySplit"],
        }
        (self._output_dir / "metrics_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (self._output_dir / "metrics_summary.md").write_text(
            self._markdown(report, intervals, dataset), encoding="utf-8"
        )

    @staticmethod
    def _markdown(
        report: dict[str, Any], intervals: dict[str, Any], dataset: dict[str, Any]
    ) -> str:
        lines = [
            f"# Kết quả đánh giá model {report['modelVersion']}",
            "",
            f"Ngưỡng cảnh báo ML: {report['threshold']}. Dữ liệu: "
            f"{dataset['normalHours']:,} giờ bình thường, "
            f"{dataset['anomalousHours']:,} giờ bất thường, {dataset['rooms']} chuỗi phòng, "
            f"{dataset['events']} sự cố mô phỏng. Khoảng tin cậy 95%: bootstrap "
            f"{dataset['bootstrap']} lần theo phòng.",
            "",
            "## Chỉ số tổng",
            "",
            "| Chỉ số | Chỉ ML | ML + luật |",
            "|---|---|---|",
        ]
        for key, label in (
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("prAuc", "PR-AUC"),
            ("rocAuc", "ROC-AUC"),
            ("falseAlertsPerRoomDay", "Báo nhầm / phòng / ngày"),
        ):
            cells = []
            for method in ("ml", "combined"):
                point = intervals[method]["point"][key]
                ci = intervals[method]["ci"][key]
                cells.append(f"{point:.4f} [{ci['low']:.4f} – {ci['high']:.4f}]")
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        lines += [
            "",
            "## Theo loại sự cố (ML + luật)",
            "",
            "| Loại | Số sự cố | Recall | Recall theo giờ | Độ trễ trung vị (giờ) |",
            "|---|---|---|---|---|",
        ]
        for kind, values in report["byKind"]["combined"].items():
            lines.append(
                f"| {KIND_LABELS.get(kind, kind)} | {values['events']} | "
                f"{values['recall']:.3f} | {values['hourRecall']:.3f} | "
                f"{values['medianDelayHours']} |"
            )
        lines += ["", "## Ma trận nhầm lẫn (theo giờ, ML + luật)", ""]
        confusion = report["overall"]["combined"]["confusion"]
        lines += [
            "| | Dự đoán bình thường | Dự đoán bất thường |",
            "|---|---|---|",
            f"| Thực tế bình thường | TN = {confusion['tn']:,} | FP = {confusion['fp']:,} |",
            f"| Thực tế bất thường | FN = {confusion['fn']:,} | TP = {confusion['tp']:,} |",
            "",
            "_Số liệu trên dữ liệu mô phỏng, không phải độ chính xác trên phòng thật._",
            "",
        ]
        return "\n".join(lines)


class BundledEvaluationWriter:
    """Ghi ``evaluation.json`` cạnh model đóng sẵn để trang Model AI có dữ liệu ngay sau deploy."""

    def __init__(self, models_dir: Path = BUNDLED_MODELS_DIR) -> None:
        self._path = models_dir / EVALUATION_FILE

    def write(self, report: dict[str, Any]) -> None:
        payload = {"summary": summarize_report(report), "report": report}
        # Kèm dấu vân tay model để trang web chỉ hiện báo cáo khi khớp đúng file model đang chạy.
        ModelRegistry.write_evaluation(self._path.parent, payload)
        print(f"Báo cáo cho trang Model AI: {self._path.relative_to(PROJECT_ROOT)}")


class EvaluationChartJob:
    """Điều phối: chấm điểm một lần → báo cáo → khoảng tin cậy → biểu đồ → bảng số liệu."""

    def __init__(self, bootstrap: int, write_bundled: bool, output_dir: Path = OUTPUT_DIR) -> None:
        self._bootstrap = max(1, bootstrap)
        self._write_bundled = write_bundled
        self._output_dir = output_dir

    def run(self) -> None:
        service = AnomalyDetectionService()
        if not service.models_verified:
            raise RuntimeError(
                "Model đóng sẵn không hợp lệ; chạy scripts/train_best_model.py trước"
            )
        print("Đang chấm điểm bộ đánh giá độc lập...")
        normal, evaluate_from = EvaluationSetBuilder().independent_normal()
        normal_rows, scenario_rows = score_evaluation_rows(
            service,
            normal,
            generate_evaluation_anomalies(seed=INDEPENDENT_SEED),
            lambda sample: bool(sample["timestamp"] >= evaluate_from),
        )
        print(f"Đang tính báo cáo + bootstrap {self._bootstrap} lần...")
        report = build_detailed_report(
            service.model_version, normal_rows, scenario_rows, self._bootstrap
        )
        rows = normal_rows + scenario_rows
        confidence = report["charts"]["confidence"]["methods"]
        intervals = {
            method: {"point": values["point"], "ci": values["interval"]}
            for method, values in confidence.items()
        }
        if self._write_bundled:
            BundledEvaluationWriter().write(report)
        dataset = {
            "normalHours": report["evaluatedHours"]["normal"],
            "anomalousHours": report["evaluatedHours"]["anomalous"],
            "rooms": len({row["series"] for row in rows}),
            "events": len({row["event_id"] for row in rows if row["role"] == "anomaly"}),
            "bootstrap": self._bootstrap,
        }
        ChartTheme().apply()
        paths = EvaluationCharts(
            rows, report, intervals, self._output_dir, ChartTheme()
        ).render_all()
        SummaryWriter(self._output_dir).write(report, intervals, dataset)
        for path in paths:
            print(f"  {path.relative_to(PROJECT_ROOT)}")
        print(
            f"Bảng số liệu: {(self._output_dir / 'metrics_summary.md').relative_to(PROJECT_ROOT)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap", type=int, default=200, help="Số lần bootstrap (mặc định 200)"
    )
    parser.add_argument(
        "--no-bundled",
        action="store_true",
        help="Không ghi evaluation.json cạnh model đóng sẵn (chỉ xuất biểu đồ PNG cho báo cáo)",
    )
    args = parser.parse_args()
    EvaluationChartJob(args.bootstrap, write_bundled=not args.no_bundled).run()
