"""Đọc dataset telemetry và dựng request có lịch sử 168 giờ, dùng chung cho train và evaluate."""

import gzip
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    HistoryItem,
    MasterContext,
    ReadingPayload,
)

HISTORY_HOURS = 168

# Một giờ telemetry dạng dict (room_code, timestamp, occupantsCount, reading, nhãn...).
Sample = dict[str, Any]


def load_records(path: Path) -> list[Sample]:
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return cast(list[Sample], json.load(file))


def write_records(path: Path, records: list[Sample]) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, separators=(",", ":"))


def series_key(sample: Sample) -> str:
    """Mỗi thiết bị đo (hoặc phòng nếu thiếu mã thiết bị) của một nguồn là một chuỗi giờ liên tục.

    Gắn kèm nguồn vì simulator của AI và của IoT dùng chung dạng mã ``SIM_<phòng>``; không tách
    thì hai chuỗi khác nhau bị trộn thành một và lịch sử 168 giờ sai.
    """
    device = str(sample.get("deviceId") or sample["room_code"])
    source = sample.get("source")
    return f"{source}|{device}" if source else device


def group_by_series(samples: list[Sample]) -> dict[str, list[Sample]]:
    """Nhóm theo thiết bị và sắp theo thời gian để lịch sử luôn là các giờ trước đó.

    Mọi nguồn được gộp làm một tập dữ liệu; lịch sử lấy theo thiết bị giống cách IoT gửi khi chấm.
    """
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[series_key(sample)].append(sample)
    for series in groups.values():
        series.sort(key=lambda item: item["timestamp"])
    return groups


def iter_requests(room_samples: list[Sample]) -> Iterator[tuple[Sample, AnomalyPredictRequest]]:
    """Sinh request cho từng giờ của một phòng.

    Lịch sử lấy từ chính chuỗi trước giờ đó, giờ mới nhất đứng trước.
    """
    history_items = [
        HistoryItem(
            timestamp=sample["timestamp"],
            consumptionKwh=sample["reading"]["consumptionKwh"],
            peakPowerW=sample["reading"]["peakPowerW"],
            consumptionLiters=sample["reading"]["consumptionLiters"],
            avgFlowRateLpm=sample["reading"]["avgFlowRateLpm"],
        )
        for sample in room_samples
    ]
    for index, sample in enumerate(room_samples):
        history = history_items[max(0, index - HISTORY_HOURS) : index][::-1]
        yield (
            sample,
            AnomalyPredictRequest(
                reading=ReadingPayload(**sample["reading"]),
                history=history,
                masterContext=MasterContext(
                    roomCode=sample["room_code"],
                    occupantsCount=sample["occupantsCount"],
                ),
            ),
        )
