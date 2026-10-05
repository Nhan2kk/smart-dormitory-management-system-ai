"""Các tập TEST (tập đánh giá) của model bất thường, tổ chức theo hướng đối tượng.

- ``EvaluationSetDefinition`` / ``EvaluationSetCatalog``: 4 tập test và vai trò của từng tập.
- ``EvaluationSetBuilder``: sinh nội dung các tập từ seed cố định (luôn giống hệt nhau).
- ``EvaluationSetRepository``: ghi/đọc file ``<tên>.jsonl.gz`` + ``manifest.json``; mỗi file có một
  dòng cho mỗi phòng (``{"room": ..., "hours": [...]}``) nên đọc một phòng không cần nạp cả tập.
- ``SeriesScorer``: chấm từng giờ của một phòng bằng model đang chạy để xem trên giao diện.

Sinh kịch bản mất khoảng một phút, nên các tập được xuất sẵn (``scripts/iot/export_test_data.py``)
vào ``EVALUATION_SETS_DIR`` cạnh model đóng sẵn và đi kèm image.
"""

import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.modules.anomaly.training.dataset import Sample, group_by_series, iter_requests
from app.modules.anomaly.training.evaluation import rule_alert
from app.modules.anomaly.training.metrics import POST_EVENT_HOURS
from app.modules.anomaly.training.profile import for_hour
from app.modules.anomaly.training.synthetic import (
    NORMAL_DAYS,
    NORMAL_START,
    build_sample,
    generate_evaluation_anomalies,
    generate_normal,
)
from app.modules.anomaly.training.trainer import partition, split_room

if TYPE_CHECKING:
    from app.modules.anomaly.service import AnomalyDetectionService

EVALUATION_SETS_DIR = Path(__file__).resolve().parent.parent / "test_sets"
SELECTION_SEED = 7
INDEPENDENT_SEED = 2026

ScenarioGenerator = Callable[[int], list[Sample]]
NormalGenerator = Callable[[], list[Sample]]


class EvaluationSetNotFoundError(LookupError):
    """Không có tập test / phòng được yêu cầu (chưa xuất file hoặc sai mã)."""


@dataclass(frozen=True)
class EvaluationSetDefinition:
    """Một tập test: ``kind`` NORMAL (đo báo nhầm) hoặc SCENARIOS (sự cố có nhãn); ``used_in``
    SELECTION (chọn cấu hình, nút Train lại) hoặc INDEPENDENT (đánh giá độc lập cuối cùng)."""

    name: str
    kind: str
    used_in: str
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind, "usedIn": self.used_in, "seed": self.seed}


class EvaluationSetCatalog:
    """Danh mục cố định 4 tập test, theo thứ tự hiển thị."""

    NORMAL_SPLIT = EvaluationSetDefinition("normal_test_split", "NORMAL", "SELECTION")
    SCENARIOS_A = EvaluationSetDefinition(
        f"scenarios_seedA_{SELECTION_SEED}", "SCENARIOS", "SELECTION", SELECTION_SEED
    )
    INDEPENDENT_NORMAL = EvaluationSetDefinition("independent_normal", "NORMAL", "INDEPENDENT")
    SCENARIOS_B = EvaluationSetDefinition(
        f"scenarios_seedB_{INDEPENDENT_SEED}", "SCENARIOS", "INDEPENDENT", INDEPENDENT_SEED
    )
    ALL = (NORMAL_SPLIT, SCENARIOS_A, INDEPENDENT_NORMAL, SCENARIOS_B)

    @classmethod
    def names(cls) -> list[str]:
        return [definition.name for definition in cls.ALL]

    @classmethod
    def get(cls, name: str) -> EvaluationSetDefinition:
        for definition in cls.ALL:
            if definition.name == name:
                return definition
        raise EvaluationSetNotFoundError(f"Không có tập test {name}")


class EvaluationSetBuilder:
    """Sinh nội dung 4 tập test. Bộ sinh dữ liệu được truyền vào để test nhanh với dữ liệu nhỏ."""

    INDEPENDENT_ROOMS_PER_OCCUPANCY = 2
    INDEPENDENT_DAYS = 21
    INDEPENDENT_WARMUP_DAYS = 7

    def __init__(
        self,
        scenario_generator: ScenarioGenerator | None = None,
        normal_generator: NormalGenerator = generate_normal,
    ) -> None:
        self._generate_scenarios = scenario_generator or (
            lambda seed: generate_evaluation_anomalies(seed=seed)
        )
        self._generate_normal = normal_generator

    def independent_normal(self) -> tuple[list[Sample], str]:
        """18 phòng mới tòa N (2 phòng mỗi mức 0–8 người), sau khoảng thời gian của dữ liệu train.

        ``INDEPENDENT_WARMUP_DAYS`` ngày đầu chỉ làm lịch sử; giờ từ mốc trả về trở đi mới được
        chấm.
        """
        start = NORMAL_START + timedelta(days=NORMAL_DAYS)
        samples = []
        for occupants in range(9):
            for index in range(self.INDEPENDENT_ROOMS_PER_OCCUPANCY):
                room = f"N{occupants + 1}0{index + 1}"
                for hour in range(self.INDEPENDENT_DAYS * 24):
                    end = start + timedelta(hours=hour + 1)
                    usage = for_hour(room, "N", occupants, end)
                    samples.append(
                        build_sample(room, occupants, end, usage, "INDEPENDENT", "holdout")
                    )
        evaluate_from = (start + timedelta(days=self.INDEPENDENT_WARMUP_DAYS)).isoformat()
        return samples, evaluate_from

    @staticmethod
    def normal_test_split(normal: list[Sample]) -> list[Sample]:
        """Các giờ bình thường mà chế độ ``split`` dùng để test (không vào train/hiệu chỉnh)."""
        test: list[Sample] = []
        for series in group_by_series(normal).values():
            split = split_room(series)
            test.extend(s for s in series if partition(s["timestamp"], split) == "test")
        return test

    def build(self, normal: list[Sample] | None = None) -> dict[str, list[Sample]]:
        """Sinh cả 4 tập. ``normal`` mặc định là dữ liệu sinh; có thể gộp thêm telemetry MongoDB."""
        independent, evaluate_from = self.independent_normal()
        for sample in independent:
            sample["evaluated"] = sample["timestamp"] >= evaluate_from
        catalog = EvaluationSetCatalog
        return {
            catalog.NORMAL_SPLIT.name: self.normal_test_split(
                normal if normal is not None else self._generate_normal()
            ),
            catalog.SCENARIOS_A.name: self._generate_scenarios(SELECTION_SEED),
            catalog.INDEPENDENT_NORMAL.name: independent,
            catalog.SCENARIOS_B.name: self._generate_scenarios(INDEPENDENT_SEED),
        }


class EvaluationSetRepository:
    """Ghi và đọc các tập test trong một thư mục (mặc định thư mục đóng gói kèm image)."""

    MANIFEST_FILE = "manifest.json"
    SUFFIX = ".jsonl.gz"

    def __init__(self, directory: Path = EVALUATION_SETS_DIR) -> None:
        self.directory = directory

    def export(self, sets: dict[str, list[Sample]]) -> dict[str, Any]:
        """Ghi từng tập ra ``<tên>.jsonl.gz`` + ``manifest.json``; trả về manifest."""
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {"exportedAt": datetime.now(UTC).isoformat(), "sets": {}}
        for name, records in sets.items():
            groups = group_by_series(records)
            path = self._path(name)
            with gzip.open(path, "wt", encoding="utf-8") as file:
                for series in groups.values():
                    line = {"room": series[0]["room_code"], "hours": series}
                    file.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest["sets"][name] = self._describe(name, path, records, groups)
        (self.directory / self.MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest

    def manifest(self) -> dict[str, Any] | None:
        try:
            data = json.loads((self.directory / self.MANIFEST_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def file_for(self, name: str) -> Path:
        EvaluationSetCatalog.get(name)  # chỉ cho phép tên có trong danh mục
        listed = ((self.manifest() or {}).get("sets") or {}).get(name)
        path = self._path(name)
        if not listed or not path.exists():
            raise EvaluationSetNotFoundError(f"Không có tập test {name}")
        return path

    def read_series(self, name: str, room: str) -> list[Sample]:
        """Các giờ của một phòng trong tập (đọc tuần tự, chỉ parse dòng của phòng đó)."""
        prefix = '{"room":' + json.dumps(room, ensure_ascii=False) + ","
        for line in self._lines(self.file_for(name)):
            if line.startswith(prefix):
                return list(json.loads(line)["hours"])
        raise EvaluationSetNotFoundError(f"Không có phòng {room} trong tập test {name}")

    def _path(self, name: str) -> Path:
        return self.directory / f"{name}{self.SUFFIX}"

    @staticmethod
    def _lines(path: Path) -> Iterator[str]:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            yield from file

    @classmethod
    def _describe(
        cls,
        name: str,
        path: Path,
        records: list[Sample],
        groups: dict[str, list[Sample]],
    ) -> dict[str, Any]:
        index = [cls._series_info(series) for series in groups.values()]
        events = Counter(item["anomalyType"] for item in index if item["anomalyType"])
        try:
            definition = EvaluationSetCatalog.get(name).to_dict()
        except EvaluationSetNotFoundError:
            definition = {}
        return {
            **definition,
            "file": path.name,
            "sizeBytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "hours": len(records),
            "evaluatedHours": sum(1 for r in records if r.get("evaluated", True)),
            "rooms": len(index),
            "anomalousHours": sum(1 for r in records if r.get("is_anomaly")),
            "eventsByKind": dict(sorted(events.items())),
            "hoursBySource": dict(Counter(str(r.get("source", "SYNTHETIC")) for r in records)),
            "series": index,
        }

    @staticmethod
    def _series_info(series: list[Sample]) -> dict[str, Any]:
        first = series[0]
        anomalous = [s for s in series if s.get("is_anomaly")]
        return {
            "room": first["room_code"],
            "source": first.get("source", "SYNTHETIC"),
            "occupants": first["occupantsCount"],
            "hours": len(series),
            "from": first["timestamp"],
            "to": series[-1]["timestamp"],
            "anomalyType": anomalous[0]["anomaly_type"] if anomalous else None,
            "severity": first.get("severity", "NORMAL"),
            "anomalousHours": len(anomalous),
            "eventStart": anomalous[0]["timestamp"] if anomalous else None,
        }


class SeriesScorer:
    """Chấm từng giờ của một phòng bằng model đang chạy, giống hệt lúc đánh giá (``metrics.py``)."""

    def __init__(self, service: "AnomalyDetectionService") -> None:
        self._service = service

    def score(self, series: list[Sample]) -> dict[str, Any]:
        """Từng giờ (số đo chính, nhãn, điểm, cảnh báo ML / kết hợp) và tóm tắt: sự cố có được bắt
        không, độ trễ, số giờ báo nhầm trên các giờ bình thường được chấm."""
        pairs = list(iter_requests(sorted(series, key=lambda item: item["timestamp"])))
        responses = self._service.predict_many([request for _, request in pairs])
        rows = []
        for (sample, request), response in zip(pairs, responses, strict=True):
            reading = sample["reading"]
            rows.append(
                {
                    "timestamp": sample["timestamp"],
                    "occupants": sample["occupantsCount"],
                    "consumptionKwh": reading["consumptionKwh"],
                    "peakPowerW": reading["peakPowerW"],
                    "minVoltageV": reading["minVoltageV"],
                    "consumptionLiters": reading["consumptionLiters"],
                    "avgFlowRateLpm": reading["avgFlowRateLpm"],
                    "activeMinutes": reading["activeMinutes"],
                    "isAnomaly": bool(sample.get("is_anomaly")),
                    "anomalyType": sample.get("anomaly_type"),
                    "evaluated": bool(sample.get("evaluated", True)),
                    "electricRisk": response.mlElectricRisk,
                    "waterRisk": response.mlWaterRisk,
                    "risk": response.mlRiskScore,
                    "mlAlert": bool(response.isAnomaly),
                    "combinedAlert": bool(response.isAnomaly or rule_alert(request.reading)),
                    "reasons": response.reasons,
                }
            )
        return {
            "modelVersion": self._service.model_version,
            "rows": rows,
            "summary": self._summary(rows),
        }

    @staticmethod
    def _hours_between(start: str, end: str) -> float:
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600

    @classmethod
    def _summary(cls, rows: list[dict[str, Any]]) -> dict[str, Any]:
        anomalous = [row for row in rows if row["isAnomaly"]]
        hits = [row for row in anomalous if row["combinedAlert"]]
        delay = (
            cls._hours_between(anomalous[0]["timestamp"], hits[0]["timestamp"]) if hits else None
        )
        # Giờ bình thường được chấm: không thuộc sự cố, không chỉ làm lịch sử, không nằm trong
        # POST_EVENT_HOURS giờ ngay sau sự cố (giống metrics.py).
        last_event = anomalous[-1]["timestamp"] if anomalous else None
        normal = [
            row
            for row in rows
            if not row["isAnomaly"]
            and row["evaluated"]
            and not (
                last_event
                and 0 < cls._hours_between(last_event, row["timestamp"]) <= POST_EVENT_HOURS
            )
        ]
        return {
            "hours": len(rows),
            "anomalousHours": len(anomalous),
            "detected": bool(hits) if anomalous else None,
            "detectedHours": len(hits),
            "delayHours": delay,
            "normalHours": len(normal),
            "falseAlertHours": sum(1 for row in normal if row["combinedAlert"]),
            "maxNormalRisk": max((row["risk"] for row in normal), default=None),
        }
