"""Unified feature builder for IoT anomaly detection.

Shared identically between offline training and online serving to eliminate
training-serving skew.
"""

import math
from typing import Any

import numpy as np

from app.modules.anomaly.schemas import HistoryItem, MasterContext, ReadingPayload

ELECTRICITY_FEATURE_NAMES = [
    "consumptionKwh",
    "peakPowerW",
    "avgPowerW",
    "minVoltageV",
    "maxCurrentA",
    "rolling1h",
    "rolling24h",
    "rolling168h",
    "sameHourPreviousWeek",
    "kwhPerOccupant",
    "powerCrestFactor",
    "hourSin",
    "hourCos",
    "daySin",
    "dayCos",
    "isWeekend",
    "occupantsCount",
    "kwhVsBaseline1h",
    "kwhVsBaseline24h",
]
WATER_FEATURE_NAMES = [
    "consumptionLiters",
    "avgFlowRateLpm",
    "peakFlowRateLpm",
    "activeMinutes",
    "rolling1h",
    "rolling24h",
    "rolling168h",
    "sameHourPreviousWeek",
    "litersPerOccupant",
    "consecutiveActiveHours",
    "hourSin",
    "hourCos",
    "daySin",
    "dayCos",
    "isWeekend",
    "occupantsCount",
    "litersVsBaseline1h",
    "litersVsBaseline24h",
]

# Sai số nhỏ cộng vào tử và mẫu của tỷ lệ log để phòng trống (nền gần 0) không tạo giá trị vô hạn.
KWH_EPSILON = 0.002
LITERS_EPSILON = 0.5


class OccupancyBaseline:
    """Mức tiêu thụ trung vị mỗi giờ theo số người cư trú, học từ tập train và lưu trong manifest.

    Isolation Forest khó nhận ra bất thường *có điều kiện* (0,1 kWh/giờ là bình thường với
    phòng 2 người nhưng bất thường với phòng trống). Feature ``...VsBaseline`` =
    log(thực tế / mức nền của đúng số người) biến các trường hợp đó thành giá trị lệch rõ.
    """

    def __init__(self, kwh_per_hour: dict[int, float], liters_per_hour: dict[int, float]) -> None:
        if not kwh_per_hour or not liters_per_hour:
            raise ValueError("Baseline requires at least one occupancy group")
        self._kwh = dict(sorted(kwh_per_hour.items()))
        self._liters = dict(sorted(liters_per_hour.items()))

    @classmethod
    def from_manifest(cls, data: dict[str, dict[str, float]] | None) -> "OccupancyBaseline | None":
        if not data:
            return None
        return cls(
            {int(k): float(v) for k, v in data["kwh_per_hour"].items()},
            {int(k): float(v) for k, v in data["liters_per_hour"].items()},
        )

    def to_manifest(self) -> dict[str, dict[str, float]]:
        return {
            "kwh_per_hour": {str(k): v for k, v in self._kwh.items()},
            "liters_per_hour": {str(k): v for k, v in self._liters.items()},
        }

    @staticmethod
    def _expected(table: dict[int, float], occupants: int) -> float:
        if occupants in table:
            return table[occupants]
        known = sorted(table)
        lower = [n for n in known if n < occupants]
        upper = [n for n in known if n > occupants]
        if lower and upper:
            a, b = lower[-1], upper[0]
            return table[a] + (table[b] - table[a]) * (occupants - a) / (b - a)
        # Ngoài khoảng đã học: ngoại suy theo mức tăng mỗi người của hai nhóm gần nhất.
        if len(known) == 1:
            return table[known[0]]
        a, b = (known[-2], known[-1]) if lower else (known[0], known[1])
        slope = (table[b] - table[a]) / (b - a)
        return max(0.0, table[b if lower else a] + slope * (occupants - (b if lower else a)))

    def expected_kwh(self, occupants: int) -> float:
        return self._expected(self._kwh, occupants)

    def expected_liters(self, occupants: int) -> float:
        return self._expected(self._liters, occupants)


def _log_ratio(value: float, expected: float, epsilon: float) -> float:
    return math.log((value + epsilon) / (expected + epsilon))


def compute_cyclic_time(hour: int, day_of_week: int) -> tuple[float, float, float, float]:
    """Computes sine and cosine cyclic transformations for hour (0-23) and day (1-7)."""
    hour_rad = 2.0 * math.pi * hour / 24.0
    hour_sin = math.sin(hour_rad)
    hour_cos = math.cos(hour_rad)

    day_rad = 2.0 * math.pi * (day_of_week - 1) / 7.0
    day_sin = math.sin(day_rad)
    day_cos = math.cos(day_rad)

    return hour_sin, hour_cos, day_sin, day_cos


def build_feature_vectors(
    reading: ReadingPayload,
    history: list[HistoryItem],
    master_context: MasterContext,
    baseline: OccupancyBaseline | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Builds electricity and water feature vectors and computes analytical statistics for XAI.

    Không có ``baseline`` (chưa train) thì mức nền lấy bằng trung bình 7 ngày của chính phòng.
    """
    # Phòng trống giữ occupants=0 để model học riêng nền phòng trống; chỉ tránh chia cho 0.
    occupants = master_context.occupantsCount
    per_occupant_divisor = max(1, occupants)
    hour = reading.hourOfDay
    day = reading.dayOfWeek
    h_sin, h_cos, d_sin, d_cos = compute_cyclic_time(hour, day)
    weekend = 1.0 if reading.isWeekend else 0.0

    # Extract historical electricity and water time series (ordered from most recent to oldest)
    elec_kwh_hist = [h.consumptionKwh for h in history]
    water_l_hist = [h.consumptionLiters for h in history]
    water_flow_hist = [h.avgFlowRateLpm for h in history]

    # Calculate rolling statistics
    elec_1h = elec_kwh_hist[0] if len(elec_kwh_hist) >= 1 else reading.consumptionKwh
    elec_24h = float(np.mean(elec_kwh_hist[:24])) if elec_kwh_hist else reading.consumptionKwh
    elec_7d = float(np.mean(elec_kwh_hist[:168])) if elec_kwh_hist else elec_24h

    water_1h = water_l_hist[0] if len(water_l_hist) >= 1 else reading.consumptionLiters
    water_24h = float(np.mean(water_l_hist[:24])) if water_l_hist else reading.consumptionLiters
    water_7d = float(np.mean(water_l_hist[:168])) if water_l_hist else water_24h

    # Same hour previous week (index ~ 167 in 1-hour resolution)
    same_hour_prev_week_elec = elec_kwh_hist[167] if len(elec_kwh_hist) >= 168 else elec_7d
    same_hour_prev_week_water = water_l_hist[167] if len(water_l_hist) >= 168 else water_7d

    # Consecutive active water windows (hours)
    consecutive_water_active = 0
    if reading.activeMinutes > 0 or reading.avgFlowRateLpm > 0.05:
        consecutive_water_active = 1
        for flow in water_flow_hist:
            if flow > 0.05:
                consecutive_water_active += 1
            else:
                break

    # Per-occupant normalization
    elec_per_occupant = reading.consumptionKwh / per_occupant_divisor
    water_per_occupant = reading.consumptionLiters / per_occupant_divisor

    # Power ratio
    power_crest_factor = reading.peakPowerW / (reading.avgPowerW + 1e-3)

    # So với mức nền của đúng số người cư trú (24h tính cả giờ hiện tại).
    expected_kwh = baseline.expected_kwh(occupants) if baseline else elec_7d
    expected_liters = baseline.expected_liters(occupants) if baseline else water_7d
    elec_day = float(np.mean([reading.consumptionKwh, *elec_kwh_hist[:23]]))
    water_day = float(np.mean([reading.consumptionLiters, *water_l_hist[:23]]))
    elec_vs_baseline_1h = _log_ratio(reading.consumptionKwh, expected_kwh, KWH_EPSILON)
    elec_vs_baseline_24h = _log_ratio(elec_day, expected_kwh, KWH_EPSILON)
    water_vs_baseline_1h = _log_ratio(reading.consumptionLiters, expected_liters, LITERS_EPSILON)
    water_vs_baseline_24h = _log_ratio(water_day, expected_liters, LITERS_EPSILON)

    # Electricity feature vector
    # [consumptionKwh, peakPowerW, avgPowerW, minVoltageV, maxCurrentA,
    #  elec_1h, elec_24h, elec_7d, same_hour_prev_week_elec, elec_per_occupant,
    # power_crest_factor, h_sin, h_cos, d_sin, d_cos, weekend, occupants, vs_baseline_1h,
    # vs_baseline_24h]
    elec_features = np.array(
        [
            reading.consumptionKwh,
            reading.peakPowerW,
            reading.avgPowerW,
            reading.minVoltageV,
            reading.maxCurrentA,
            elec_1h,
            elec_24h,
            elec_7d,
            same_hour_prev_week_elec,
            elec_per_occupant,
            power_crest_factor,
            h_sin,
            h_cos,
            d_sin,
            d_cos,
            weekend,
            float(occupants),
            elec_vs_baseline_1h,
            elec_vs_baseline_24h,
        ],
        dtype=np.float32,
    )

    # Water feature vector
    # [consumptionLiters, avgFlowRateLpm, peakFlowRateLpm, activeMinutes,
    #  water_1h, water_24h, water_7d, same_hour_prev_week_water, water_per_occupant,
    # consecutive_water_active, h_sin, h_cos, d_sin, d_cos, weekend, occupants, vs_baseline_1h,
    # vs_baseline_24h]
    water_features = np.array(
        [
            reading.consumptionLiters,
            reading.avgFlowRateLpm,
            reading.peakFlowRateLpm,
            float(reading.activeMinutes),
            water_1h,
            water_24h,
            water_7d,
            same_hour_prev_week_water,
            water_per_occupant,
            float(consecutive_water_active),
            h_sin,
            h_cos,
            d_sin,
            d_cos,
            weekend,
            float(occupants),
            water_vs_baseline_1h,
            water_vs_baseline_24h,
        ],
        dtype=np.float32,
    )

    stats = {
        "elec_consumption": reading.consumptionKwh,
        "elec_24h_mean": round(elec_24h, 3),
        "elec_7d_mean": round(elec_7d, 3),
        "elec_ratio_24h": round(reading.consumptionKwh / (elec_24h + 1e-4), 2),
        "water_consumption": reading.consumptionLiters,
        "water_24h_mean": round(water_24h, 1),
        "water_7d_mean": round(water_7d, 1),
        "water_ratio_24h": round(reading.consumptionLiters / (water_24h + 1e-4), 2),
        "consecutive_water_hours": consecutive_water_active,
        "occupants": occupants,
        "elec_24h_vs_expected": round(elec_day / (expected_kwh + KWH_EPSILON), 2),
        "water_24h_vs_expected": round(water_day / (expected_liters + LITERS_EPSILON), 2),
        "expected_kwh_per_hour": round(expected_kwh, 3),
        "expected_liters_per_hour": round(expected_liters, 1),
        "elec_24h_log_ratio": elec_vs_baseline_24h,
        "elec_1h_log_ratio": elec_vs_baseline_1h,
        "water_1h_log_ratio": water_vs_baseline_1h,
        "water_24h_log_ratio": water_vs_baseline_24h,
        "history_hours": len(history),
    }

    return elec_features, water_features, stats
