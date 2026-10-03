"""Profile mô phỏng điện nước theo giờ cho phòng KTX (v2).

Bản Python của ``RoomConsumptionProfile.java`` bên IoT service: cùng tham số, cùng công thức,
khác bộ sinh số ngẫu nhiên nên khớp về phân phối chứ không khớp từng giá trị. Khi đổi tham số ở
một bên phải đổi bên kia và chạy lại test bảng kỳ vọng của cả hai repo.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

PROFILE_VERSION = "2.0.0"
NORMAL_PEAK_LIMIT_W = 1850.0
VN_ZONE = ZoneInfo("Asia/Ho_Chi_Minh")

STUDY, WEEKEND, HOLIDAY, EXAM = "STUDY", "WEEKEND", "HOLIDAY", "EXAM"
P_DAY = {STUDY: 0.93, WEEKEND: 0.72, HOLIDAY: 0.22, EXAM: 0.97}
P_HOUR_STUDY = [
    0.97,
    0.97,
    0.97,
    0.97,
    0.97,
    0.97,
    0.95,
    0.70,
    0.40,
    0.30,
    0.30,
    0.35,
    0.55,
    0.50,
    0.30,
    0.30,
    0.35,
    0.60,
    0.80,
    0.88,
    0.88,
    0.88,
    0.88,
    0.95,
]
P_HOUR_OFF = [
    0.97,
    0.97,
    0.97,
    0.97,
    0.97,
    0.97,
    0.90,
    0.85,
    0.65,
    0.65,
    0.65,
    0.65,
    0.70,
    0.70,
    0.60,
    0.60,
    0.60,
    0.65,
    0.75,
    0.80,
    0.80,
    0.80,
    0.90,
    0.95,
]

PERSONAL_DAILY_KWH = 1.3
SHARED_DAILY_MIN_KWH = 0.5
SHARED_DAILY_MAX_KWH = 0.9
BASE_MIN_W = 1.0
BASE_MAX_W = 5.0
PERSONAL_NOISE_SIGMA = 0.35
SHARED_NOISE_SIGMA = 0.20


def _normalize(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [weight / total for weight in weights]


W_PERSONAL_STUDY = _normalize(
    [
        0.045,
        0.045,
        0.045,
        0.045,
        0.045,
        0.045,
        0.030,
        0.040,
        0.025,
        0.020,
        0.020,
        0.020,
        0.035,
        0.030,
        0.020,
        0.020,
        0.020,
        0.035,
        0.050,
        0.070,
        0.080,
        0.080,
        0.085,
        0.050,
    ]
)
W_PERSONAL_OFF = _normalize(
    [weight * 1.8 if 9 <= hour <= 16 else weight for hour, weight in enumerate(W_PERSONAL_STUDY)]
)
W_SHARED = _normalize(
    [
        0.05,
        0,
        0,
        0,
        0,
        0,
        0.06,
        0.04,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.05,
        0.12,
        0.15,
        0.15,
        0.15,
        0.13,
        0.10,
    ]
)

# (lít min, lít max, lưu lượng min, lưu lượng max)
SHOWER = (35.0, 60.0, 6.0, 9.0)
TOILET = (6.0, 6.0, 6.0, 6.0)
SINK = (1.0, 4.0, 4.0, 6.0)
LAUNDRY = (15.0, 35.0, 5.0, 7.0)
CLEANING = (10.0, 25.0, 5.0, 8.0)
SHOWERS_PER_DAY = 1.0
TOILET_PER_DAY = 5.0
SINK_PER_DAY = 6.0
LAUNDRY_PER_DAY = 2.5 / 7.0
OCCUPIED_CLEANING_PER_DAY = 1.5 / 7.0
EMPTY_CLEANING_PER_WEEKDAY = 1.0 / 5.0

PUBLIC_HOLIDAYS = {(1, 1), (4, 30), (5, 1), (9, 2)}
LUNAR_NEW_YEAR = {
    2025: date(2025, 1, 29),
    2026: date(2026, 2, 17),
    2027: date(2027, 2, 6),
    2028: date(2028, 1, 26),
}


@dataclass(frozen=True)
class HourUsage:
    electricity_kwh: float
    avg_power_w: float
    peak_power_w: float
    min_voltage_v: float
    avg_voltage_v: float
    max_current_a: float
    water_liters: float
    water_active_seconds: int
    avg_flow_rate_lpm: float
    peak_flow_rate_lpm: float
    present_residents: int
    leak_active: bool

    @property
    def water_m3(self) -> float:
        return round(self.water_liters / 1000.0, 4)

    @property
    def water_active_minutes(self) -> float:
        return round(self.water_active_seconds / 60.0, 1)

    def to_reading(self, interval_end: datetime) -> dict[str, Any]:
        """Reading đúng schema ``ReadingPayload``.

        Giờ/thứ lấy theo giờ VN của mốc kết thúc, giống payload IoT gửi sang AI.
        """
        local_end = interval_end.astimezone(VN_ZONE)
        return {
            "consumptionKwh": self.electricity_kwh,
            "avgPowerW": self.avg_power_w,
            "peakPowerW": self.peak_power_w,
            "avgVoltageV": self.avg_voltage_v,
            "minVoltageV": self.min_voltage_v,
            "maxCurrentA": self.max_current_a,
            "consumptionM3": self.water_m3,
            "consumptionLiters": self.water_liters,
            "activeMinutes": self.water_active_minutes,
            "avgFlowRateLpm": self.avg_flow_rate_lpm,
            "peakFlowRateLpm": self.peak_flow_rate_lpm,
            "hourOfDay": local_end.hour,
            "dayOfWeek": local_end.isoweekday(),
            "isWeekend": local_end.isoweekday() >= 6,
            "timestamp": interval_end.isoformat(),
        }

    def with_values(self, **changes: Any) -> HourUsage:
        return replace(self, **changes)


def _rng(*parts: object) -> random.Random:
    digest = hashlib.blake2b("|".join(map(str, parts)).encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def day_type(day: date) -> str:
    tet = LUNAR_NEW_YEAR.get(day.year)
    tet_break = tet is not None and tet - timedelta(days=5) <= day <= tet + timedelta(days=5)
    summer_break = date(day.year, 7, 1) <= day <= date(day.year, 8, 20)
    if tet_break or summer_break or (day.month, day.day) in PUBLIC_HOLIDAYS:
        return HOLIDAY
    month_day = (day.month, day.day)
    if month_day >= (12, 15) or month_day <= (1, 10) or (5, 25) <= month_day <= (6, 20):
        return EXAM
    return WEEKEND if day.isoweekday() >= 6 else STUDY


def share(occupants: int) -> float:
    """Phòng đông chia quạt/đèn nên mức tiêu thụ mỗi người giảm."""
    return max(0.75, 1 - 0.04 * (occupants - 1))


def _habit(room: str, slot: int, day: date) -> float:
    semester = day.year * 2 + (1 if day.month >= 8 else 0)
    return 0.7 + 0.6 * _rng(room, slot, semester, "habit").random()


def _season(day: date) -> float:
    if 4 <= day.month <= 6:
        return 1.20
    if 7 <= day.month <= 9:
        return 1.10
    if day.month in (12, 1):
        return 0.92
    return 1.0


def _hot(day: date) -> bool:
    return 4 <= day.month <= 9


def _log_normal(rng: random.Random, sigma: float) -> float:
    return math.exp(sigma * rng.gauss(0.0, 1.0) - sigma * sigma / 2)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit = math.exp(-lam)
    product = rng.random()
    count = 0
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def _add_events(
    water: list[float], rng: random.Random, event: tuple[float, float, float, float], lam: float
) -> None:
    min_l, max_l, min_f, max_f = event
    for _ in range(_poisson(rng, lam)):
        liters = min_l + (max_l - min_l) * rng.random()
        flow = min_f + (max_f - min_f) * rng.random()
        water[0] += liters
        water[1] += liters / flow * 60.0
        water[2] = max(water[2], flow)


def _voltage(building: str, day: date, hour: int) -> tuple[float, float]:
    drift = _rng(building, day, "voltage-day").gauss(0.0, 1.0) * 1.2
    rng = _rng(building, day, hour, "voltage")
    avg = 225.0 + drift + rng.gauss(0.0, 1.0) - (4.0 if 19 <= hour <= 21 else 0.0)
    return avg - (1.0 + 3.0 * rng.random()), avg


def for_hour(
    room_code: str,
    building_code: str,
    occupants: int,
    interval_end: datetime,
    leak_scenario: bool = False,
) -> HourUsage:
    """Tiêu thụ của giờ kết thúc tại ``interval_end``; giờ sinh hoạt là giờ VN của đầu khoảng đo."""
    if occupants < 0:
        raise ValueError("occupants must be nonnegative")
    start = (interval_end - timedelta(hours=1)).astimezone(VN_ZONE)
    day = start.date()
    hour = start.hour
    kind = day_type(day)
    room = room_code.upper()
    study_like = kind in (STUDY, EXAM)

    p_hour = (P_HOUR_STUDY if study_like else P_HOUR_OFF)[hour]
    present = [
        _rng(room, slot, day, "day").random() < P_DAY[kind]
        and _rng(room, slot, day, hour, "hour").random() < p_hour
        for slot in range(occupants)
    ]
    present_count = sum(present)

    hour_rng = _rng(room, day, hour, "electricity")
    base_w = BASE_MIN_W + (BASE_MAX_W - BASE_MIN_W) * _rng(room, "base").random()
    wh = base_w * (0.8 + 0.4 * hour_rng.random())
    season = _season(day)
    if present_count:
        shared_daily = (
            SHARED_DAILY_MIN_KWH
            + (SHARED_DAILY_MAX_KWH - SHARED_DAILY_MIN_KWH) * _rng(room, day, "shared").random()
        )
        wh += (
            shared_daily
            * 1000.0
            * W_SHARED[hour]
            * season
            * _log_normal(hour_rng, SHARED_NOISE_SIGMA)
        )
    weights = W_PERSONAL_STUDY if study_like else W_PERSONAL_OFF
    for slot, is_present in enumerate(present):
        if is_present:
            wh += (
                PERSONAL_DAILY_KWH
                * 1000.0
                * _habit(room, slot, day)
                * share(occupants)
                * season
                * weights[hour]
                / p_hour
                * _log_normal(_rng(room, slot, day, hour, "personal"), PERSONAL_NOISE_SIGMA)
            )
    avg_power = wh
    peak_power = avg_power * (1.1 + 0.3 * hour_rng.random())
    if present_count and (6 <= hour <= 8 or 19 <= hour <= 22):
        for _ in range(present_count):
            if hour_rng.random() < 0.05:
                dryer = 700 + 200 * hour_rng.random()
                if avg_power * 1.25 + dryer <= NORMAL_PEAK_LIMIT_W:
                    peak_power = max(peak_power, avg_power * 1.1 + dryer)
                break
    peak_power = max(avg_power * 1.05, min(peak_power, NORMAL_PEAK_LIMIT_W))
    min_v, avg_v = _voltage((building_code or "").upper(), day, hour)

    water_rng = _rng(room, day, hour, "water")
    water = [0.0, 0.0, 0.0]
    weekend_like = not study_like
    shower_rate = SHOWERS_PER_DAY * (1.25 if _hot(day) else 1.0)
    for slot, is_present in enumerate(present):
        if not is_present:
            continue
        rng = _rng(room, slot, day, hour, "water-events")
        shower_share = 0.4 / 3 if 6 <= hour <= 8 else 0.6 / 5 if 18 <= hour <= 22 else 0.0
        _add_events(water, rng, SHOWER, shower_rate * shower_share / p_hour)
        toilet_share = 0.3 / TOILET_PER_DAY / 6 if hour <= 5 else (1 - 0.3 / TOILET_PER_DAY) / 18
        _add_events(water, rng, TOILET, TOILET_PER_DAY * toilet_share / p_hour)
        _add_events(water, rng, SINK, SINK_PER_DAY / 18 / p_hour if hour >= 6 else 0.0)
        laundry_hour = 18 <= hour <= 21 or (weekend_like and 8 <= hour <= 11)
        _add_events(
            water,
            rng,
            LAUNDRY,
            LAUNDRY_PER_DAY / (8 if weekend_like else 4) / p_hour if laundry_hour else 0.0,
        )
    cleaning_hour = 8 <= hour <= 10 or hour in (16, 17)
    if present_count and cleaning_hour:
        _add_events(water, water_rng, CLEANING, OCCUPIED_CLEANING_PER_DAY / 5)
    elif occupants == 0 and kind != WEEKEND and 8 <= hour <= 10:
        _add_events(water, water_rng, CLEANING, EMPTY_CLEANING_PER_WEEKDAY / 3)

    leak_active = leak_scenario and 1 <= hour <= 4
    if leak_active:
        rng = _rng(room, day, hour, "leak")
        minutes = 45 + 15 * rng.random()
        flow = 0.3 + 1.2 * rng.random()
        water[0] += minutes * flow
        water[1] = max(water[1], minutes * 60)
        water[2] = max(water[2], flow)
    active_seconds = int(min(3600, round(water[1])))
    liters = water[0]
    avg_flow = liters / (active_seconds / 60.0) if active_seconds else 0.0
    peak_flow = max(water[2], avg_flow)

    return HourUsage(
        electricity_kwh=round(wh / 1000.0, 3),
        avg_power_w=round(avg_power, 1),
        peak_power_w=round(peak_power, 1),
        min_voltage_v=round(min_v, 1),
        avg_voltage_v=round(avg_v, 1),
        max_current_a=round(peak_power / min_v, 2),
        water_liters=round(liters, 1),
        water_active_seconds=active_seconds,
        avg_flow_rate_lpm=round(avg_flow, 2),
        peak_flow_rate_lpm=round(peak_flow, 2),
        present_residents=present_count,
        leak_active=leak_active,
    )
