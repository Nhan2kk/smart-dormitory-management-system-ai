"""Sinh dữ liệu mô phỏng điện nước để train và đánh giá model bất thường.

Dùng cùng profile v2 với simulator của IoT service
(``profile.py`` ⇄ ``RoomConsumptionProfile.java``),
mọi mốc giờ theo giờ Việt Nam như lúc IoT gọi AI. Kết quả tái lập được theo ``RANDOM_SEED``.

- ``generate_normal``: chuỗi giờ liên tục của 27 phòng, 3 phòng cho mỗi nhóm 0..8 sinh viên.
  Phòng thứ ba của mỗi nhóm (``split=holdout``) không dùng để train, chỉ để đo khả năng áp dụng
  cho phòng mới.
- ``generate_anomalies``: chuỗi 21 ngày của các phòng kịch bản; 14 ngày đầu bình thường làm lịch sử,
  sự cố chèn vào sau đó và gắn nhãn theo từng giờ. Chỉ dùng để đánh giá, không đưa vào train.
"""

import random
from datetime import datetime, timedelta

from app.modules.anomaly.training.dataset import Sample
from app.modules.anomaly.training.profile import PROFILE_VERSION, VN_ZONE, HourUsage, for_hour

RANDOM_SEED = 42
OCCUPANCY_GROUPS = range(0, 9)
BUILDINGS = ("A", "B", "C")  # C = phòng holdout
NORMAL_START = datetime(2026, 8, 24, tzinfo=VN_ZONE)
NORMAL_DAYS = 56
ANOMALY_START = datetime(2026, 9, 21, tzinfo=VN_ZONE)
ANOMALY_WARMUP_DAYS = 14
ANOMALY_TOTAL_DAYS = 21


def build_sample(
    room_code: str,
    occupants: int,
    interval_end: datetime,
    usage: HourUsage,
    scenario_id: str,
    split: str,
) -> Sample:
    return {
        "room_code": room_code,
        "deviceId": f"SIM_{room_code}",
        "dataSource": "SIMULATED",
        "timestamp": interval_end.isoformat(),
        "occupantsCount": occupants,
        "simulationSeed": RANDOM_SEED,
        "scenarioId": scenario_id,
        "profileVersion": PROFILE_VERSION,
        "split": split,
        "reading": usage.to_reading(interval_end),
        "is_anomaly": False,
        "anomaly_type": None,
        "event_id": None,
    }


def generate_normal() -> list[Sample]:
    samples = []
    for occupants in OCCUPANCY_GROUPS:
        for index, building in enumerate(BUILDINGS):
            room_code = f"{building}{occupants + 1}0{index + 1}"
            split = "holdout" if building == "C" else "train"
            for hour in range(NORMAL_DAYS * 24):
                interval_end = NORMAL_START + timedelta(hours=hour + 1)
                usage = for_hour(room_code, building, occupants, interval_end)
                samples.append(
                    build_sample(room_code, occupants, interval_end, usage, "BASELINE_V2", split)
                )
    return samples


# Mỗi kịch bản: (loại, danh sách số người cư trú của phòng áp dụng)
SCENARIOS = [
    ("NIGHT_LEAK", [0, 1, 4, 8]),
    ("RUNNING_TOILET", [0, 2, 6]),
    ("PIPE_BURST", [0, 4, 8]),
    ("UNREGISTERED_OCCUPANCY", [0, 0, 0]),
    ("OVER_OCCUPANCY", [1, 2, 4]),
    ("OVERLOAD", [2, 4, 8]),
    ("VOLTAGE_DROP", [0, 4, 6]),
    ("SENSOR_STUCK", [2, 4, 8]),
]


def _with_extra_water(usage: HourUsage, liters: float, minutes: float, flow: float) -> HourUsage:
    total_liters = usage.water_liters + liters
    active_seconds = int(min(3600, max(usage.water_active_seconds, minutes * 60)))
    avg_flow = total_liters / (active_seconds / 60.0) if active_seconds else 0.0
    return usage.with_values(
        water_liters=round(total_liters, 1),
        water_active_seconds=active_seconds,
        avg_flow_rate_lpm=round(avg_flow, 2),
        peak_flow_rate_lpm=round(max(usage.peak_flow_rate_lpm, flow, avg_flow), 2),
    )


def _scenario_hour(
    kind: str,
    rng: random.Random,
    room: str,
    building: str,
    occupants: int,
    interval_end: datetime,
    offset_hours: int,
) -> tuple[HourUsage, bool]:
    """Trả về (usage, có thuộc sự cố không) cho giờ thứ ``offset_hours`` kể từ khi sự cố bắt đầu."""
    usage = for_hour(room, building, occupants, interval_end)
    if kind == "NIGHT_LEAK":
        # Hai đêm liên tiếp rò rỉ 01h–05h.
        if offset_hours < 48:
            leaking = for_hour(room, building, occupants, interval_end, leak_scenario=True)
            return leaking, leaking.leak_active
        return usage, False
    if kind == "RUNNING_TOILET" and offset_hours < 72:
        flow = rng.uniform(0.3, 0.6)
        return _with_extra_water(usage, flow * 60, 60, flow), True
    if kind == "PIPE_BURST" and offset_hours == 0:
        flow = rng.uniform(15.0, 25.0)
        minutes = rng.uniform(20, 60)
        return _with_extra_water(usage, flow * minutes, minutes, flow), True
    if kind == "UNREGISTERED_OCCUPANCY" and offset_hours < 96:
        # Có 1–2 người ở nhưng hồ sơ vẫn ghi phòng trống.
        squatters = 1 + sum(map(ord, room)) % 2
        return for_hour(f"{room}-X", building, squatters, interval_end), True
    if kind == "OVER_OCCUPANCY" and offset_hours < 96:
        return for_hour(room, building, occupants + 3, interval_end), True
    if kind == "OVERLOAD" and offset_hours == 0:
        peak = rng.uniform(2300.0, 3600.0)
        avg = usage.avg_power_w + rng.uniform(600.0, 1200.0)
        return usage.with_values(
            peak_power_w=round(peak, 1),
            avg_power_w=round(avg, 1),
            electricity_kwh=round(avg / 1000.0, 3),
            max_current_a=round(peak / usage.min_voltage_v, 2),
        ), True
    if kind == "VOLTAGE_DROP" and offset_hours < 3:
        min_v = rng.uniform(160.0, 188.0)
        return usage.with_values(
            min_voltage_v=round(min_v, 1), avg_voltage_v=round(min_v + rng.uniform(1.0, 5.0), 1)
        ), True
    if kind == "SENSOR_STUCK" and offset_hours < 8:
        return usage.with_values(
            electricity_kwh=0.0,
            avg_power_w=0.0,
            peak_power_w=0.0,
            max_current_a=0.0,
            water_liters=0.0,
            water_active_seconds=0,
            avg_flow_rate_lpm=0.0,
            peak_flow_rate_lpm=0.0,
        ), True
    return usage, False


# Giờ VN bắt đầu sự cố cho từng loại (sự cố rò rỉ đêm bắt đầu 00h để phủ 01h–05h).
EVENT_START_HOUR = {
    "NIGHT_LEAK": 0,
    "RUNNING_TOILET": 9,
    "PIPE_BURST": 14,
    "UNREGISTERED_OCCUPANCY": 18,
    "OVER_OCCUPANCY": 18,
    "OVERLOAD": 20,
    "VOLTAGE_DROP": 19,
    "SENSOR_STUCK": 22,
}


def generate_anomalies() -> list[Sample]:
    rng = random.Random(RANDOM_SEED)
    samples = []
    for kind_index, (kind, occupancies) in enumerate(SCENARIOS):
        for case_index, occupants in enumerate(occupancies):
            room = f"Z{kind_index}{case_index}{occupants}"
            building = "Z"
            event_id = f"{kind}-{room}"
            event_start = (ANOMALY_START + timedelta(days=ANOMALY_WARMUP_DAYS)).replace(
                hour=EVENT_START_HOUR[kind]
            )
            for hour in range(ANOMALY_TOTAL_DAYS * 24):
                interval_end = ANOMALY_START + timedelta(hours=hour + 1)
                offset = int(
                    (interval_end - timedelta(hours=1) - event_start).total_seconds() // 3600
                )
                if offset >= 0:
                    usage, anomalous = _scenario_hour(
                        kind, rng, room, building, occupants, interval_end, offset
                    )
                else:
                    usage, anomalous = for_hour(room, building, occupants, interval_end), False
                sample = build_sample(
                    room, occupants, interval_end, usage, f"SCENARIO_{kind}", "test"
                )
                if anomalous:
                    sample.update(is_anomaly=True, anomaly_type=kind, event_id=event_id)
                samples.append(sample)
    return samples
