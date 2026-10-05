"""Đọc toàn bộ telemetry bình thường (mô phỏng và thật) từ MongoDB của IoT service để train model.

Chỉ đọc (``find``), không ghi. Lấy mọi giờ của thiết bị thật và simulator profile v2, rồi loại:

- bản ghi chưa chấm rủi ro, cảm biến lỗi, khoảng đo không đầy đủ, thiếu số người hoặc thiếu
  đại lượng tiêu thụ (dữ liệu simulator v1 cũ không có ``consumptionKwh``/``consumptionLiters``);
- giờ chạy kịch bản demo (``simulationScenarioId != NORMAL``);
- **giờ nghi sự cố**: điểm rủi ro ≥ ``INCIDENT_RISK`` và ``INCIDENT_PADDING_HOURS`` giờ trước/sau
  của cùng thiết bị, vì model chỉ được học "thế nào là bình thường";
- bản ghi trùng (cùng thiết bị, cùng giờ).

Phản hồi của nhân viên khi đóng sự cố (``feedback``) được áp dụng: khung giờ kết luận **báo nhầm**
được coi là bình thường (đưa lại vào train), khung giờ **sự cố thật** luôn bị loại (±2 giờ).

Mỗi lý do loại được đếm lại để ghi vào lịch sử train.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pymongo import MongoClient

from app.modules.anomaly.training.provenance import verified_source

VN_ZONE = ZoneInfo("Asia/Ho_Chi_Minh")
UTC = ZoneInfo("UTC")
TELEMETRY_COLLECTION = "iot_hourly_telemetry"
INCIDENT_RISK = 0.50
INCIDENT_PADDING_HOURS = 2
BAD_QUALITY_FLAGS = {"PARTIAL_INTERVAL", "LONG_INTERVAL"}
SIMULATOR_V2_PREFIX = "simulator-2."
READING_FIELDS = {
    "electricity": (
        "consumptionKwh",
        "peakPowerW",
        "avgPowerW",
        "minVoltageV",
        "avgVoltageV",
        "maxCurrentA",
    ),
    "water": (
        "consumptionM3",
        "consumptionLiters",
        "activeMinutes",
        "avgFlowRateLpm",
        "peakFlowRateLpm",
    ),
}
REQUIRED_FIELDS = ("consumptionKwh", "consumptionLiters")
DEFAULTS = {"minVoltageV": 220.0, "avgVoltageV": 220.0}

# Nhãn nguồn dùng trong toàn bộ pipeline train.
SOURCE_SYNTHETIC = "SYNTHETIC"
SOURCE_IOT_SIMULATED = "IOT_SIMULATED"
SOURCE_REAL = "REAL"


@dataclass
class TelemetryLoadResult:
    samples: list[dict[str, Any]] = field(default_factory=list)
    scanned: int = 0
    excluded: Counter[str] = field(default_factory=Counter)
    first_timestamp: str | None = None
    last_timestamp: str | None = None
    relearned_false_alarms: int = 0

    def stats(self) -> dict[str, Any]:
        by_source = Counter(sample["source"] for sample in self.samples)
        return {
            "scanned": self.scanned,
            "kept": len(self.samples),
            "keptBySource": dict(by_source),
            "excluded": dict(self.excluded),
            "rooms": len({sample["room_code"] for sample in self.samples}),
            "relearnedFalseAlarmHours": self.relearned_false_alarms,
            "firstTimestamp": self.first_timestamp,
            "lastTimestamp": self.last_timestamp,
        }


def telemetry_query() -> dict[str, Any]:
    """Lấy cả nguồn thật và mô phỏng; phần lọc chi tiết làm trong Python để đếm lý do loại."""
    return {"dataSource": {"$in": ["REAL", "SIMULATED"]}}


def _as_utc(value: Any) -> datetime:
    timestamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp


def _source(document: dict[str, Any]) -> str | None:
    device = str(document.get("deviceId") or "")
    if document.get("dataSource") == "REAL" and not device.upper().startswith("SIM_"):
        return SOURCE_REAL
    if document.get("dataSource") == "SIMULATED" and device.upper().startswith("SIM_"):
        return SOURCE_IOT_SIMULATED
    return None


def exclusion_reason(document: dict[str, Any]) -> str | None:
    """Lý do loại một bản ghi (``None`` = giữ). Chưa xét giờ nghi sự cố và trùng lặp."""
    source = _source(document)
    if source is None:
        return "UNKNOWN_SOURCE"
    if source == SOURCE_IOT_SIMULATED:
        if not str(document.get("firmwareVersion") or "").startswith(SIMULATOR_V2_PREFIX):
            return "SIMULATOR_V1_OR_UNKNOWN"
        if document.get("simulationScenarioId", "NORMAL") != "NORMAL":
            return "DEMO_SCENARIO"
    if (document.get("riskProcessing") or {}).get("status") != "PROCESSED":
        return "NOT_SCORED"
    if document.get("sensorReadOk") is False:
        return "SENSOR_ERROR"
    if BAD_QUALITY_FLAGS & set(document.get("qualityFlags") or []):
        return "PARTIAL_INTERVAL"
    if not isinstance(document.get("occupantsCount"), int):
        return "MISSING_OCCUPANTS"
    electricity = document.get("electricity") or {}
    water = document.get("water") or {}
    if electricity.get("consumptionKwh") is None or water.get("consumptionLiters") is None:
        return "MISSING_CONSUMPTION"
    return None


def to_sample(document: dict[str, Any], source: str) -> dict[str, Any]:
    """Đổi một ``HourlyTelemetryDocument`` thành mẫu train có ``reading`` như IoT gửi sang AI."""
    timestamp = _as_utc(document["timestamp"])
    local_end = timestamp.astimezone(VN_ZONE)
    reading: dict[str, Any] = {}
    for section, fields in READING_FIELDS.items():
        values = document.get(section) or {}
        for name in fields:
            value = values.get(name)
            reading[name] = float(value) if value is not None else DEFAULTS.get(name, 0.0)
    reading["activeMinutes"] = min(60.0, reading["activeMinutes"])
    reading.update(
        hourOfDay=local_end.hour,
        dayOfWeek=local_end.isoweekday(),
        isWeekend=local_end.isoweekday() >= 6,
        timestamp=timestamp.isoformat(),
    )
    return {
        "room_code": document["roomCode"],
        "deviceId": document["deviceId"],
        "dataSource": "REAL" if source == SOURCE_REAL else "SIMULATED",
        "source": source,
        "timestamp": timestamp.isoformat(),
        "occupantsCount": int(document["occupantsCount"]),
        "schemaVersion": document.get("schemaVersion", "1.0.0"),
        "is_anomaly": False,
        "reading": reading,
    }


def _windows(
    feedback: list[dict[str, Any]] | None, verdict: str
) -> dict[str, list[tuple[datetime, datetime]]]:
    windows: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    for item in feedback or []:
        if item.get("verdict") == verdict and item.get("deviceId"):
            windows[str(item["deviceId"])].append((_as_utc(item["start"]), _as_utc(item["end"])))
    return windows


def _inside(
    windows: dict[str, list[tuple[datetime, datetime]]],
    device: str,
    timestamp: datetime,
    padding: timedelta = timedelta(0),
) -> bool:
    return any(
        start - padding <= timestamp <= end + padding for start, end in windows.get(device, ())
    )


def select_normal_samples(
    documents: list[dict[str, Any]], feedback: list[dict[str, Any]] | None = None
) -> TelemetryLoadResult:
    """Áp dụng toàn bộ bộ lọc lên các document đã đọc (tách riêng để test không cần MongoDB)."""
    result = TelemetryLoadResult(scanned=len(documents))
    false_alarms = _windows(feedback, "FALSE_ALARM")
    confirmed = _windows(feedback, "TRUE_INCIDENT")
    padding = timedelta(hours=INCIDENT_PADDING_HOURS)
    candidates: list[tuple[dict[str, Any], str]] = []
    incident_hours: dict[str, list[datetime]] = defaultdict(list)
    for document in documents:
        risk = (document.get("riskProcessing") or {}).get("finalRiskScore")
        device = str(document.get("deviceId") or "")
        timestamp = _as_utc(document["timestamp"]) if document.get("timestamp") else None
        if (
            isinstance(risk, (int, float))
            and risk >= INCIDENT_RISK
            and device
            and timestamp is not None
            and not _inside(false_alarms, device, timestamp, padding)
        ):
            incident_hours[device].append(timestamp)
        reason = exclusion_reason(document)
        if reason:
            result.excluded[reason] += 1
            continue
        candidates.append((document, _source(document) or ""))

    seen: set[tuple[str, str]] = set()
    for document, source in candidates:
        device = str(document["deviceId"])
        timestamp = _as_utc(document["timestamp"])
        if _inside(confirmed, device, timestamp, padding):
            result.excluded["CONFIRMED_INCIDENT"] += 1
            continue
        if any(abs(timestamp - hour) <= padding for hour in incident_hours.get(device, ())):
            result.excluded["INCIDENT_WINDOW"] += 1
            continue
        key = (device, timestamp.astimezone(UTC).strftime("%Y%m%d%H"))
        if key in seen:
            result.excluded["DUPLICATE_HOUR"] += 1
            continue
        seen.add(key)
        if _inside(false_alarms, device, timestamp, padding):
            result.relearned_false_alarms += 1
        sample = to_sample(document, source)
        verified_source(sample, "iot_hourly_telemetry")
        result.samples.append(sample)

    result.samples.sort(key=lambda item: (item["deviceId"], item["timestamp"]))
    if result.samples:
        timestamps = sorted(sample["timestamp"] for sample in result.samples)
        result.first_timestamp, result.last_timestamp = timestamps[0], timestamps[-1]
    return result


def fetch_telemetry(
    mongodb_uri: str, database: str, feedback: list[dict[str, Any]] | None = None
) -> TelemetryLoadResult:
    """Đọc (chỉ đọc) telemetry REAL + SIMULATED từ MongoDB và lọc lấy giờ bình thường."""
    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=8000)
    try:
        collection = client[database][TELEMETRY_COLLECTION]
        documents = list(collection.find(telemetry_query()).sort("timestamp", 1))
    finally:
        client.close()
    return select_normal_samples(documents, feedback)


def fetch_telemetry_samples(mongodb_uri: str, database: str) -> list[dict[str, Any]]:
    return fetch_telemetry(mongodb_uri, database).samples
