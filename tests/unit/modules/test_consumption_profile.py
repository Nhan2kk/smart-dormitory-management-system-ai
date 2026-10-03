"""Profile Python phải cho cùng bảng kỳ vọng với RoomConsumptionProfileTest bên IoT service."""

from datetime import date, datetime, timedelta

from app.modules.anomaly.training.profile import STUDY, VN_ZONE, day_type, for_hour

# Giống RoomConsumptionProfileTest.java: {min kWh, max kWh, min L, max L} mỗi ngày học, n = 0..8.
EXPECTED = [
    (0.02, 0.15, 0, 10),
    (1.3, 2.5, 70, 140),
    (2.5, 4.0, 150, 250),
    (3.4, 5.0, 230, 360),
    (4.3, 6.0, 310, 480),
    (5.0, 7.0, 390, 600),
    (5.6, 7.7, 470, 710),
    (6.2, 8.5, 550, 830),
    (6.9, 9.4, 630, 950),
]


def hour_end(day: date, start_hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, start_hour, tzinfo=VN_ZONE) + timedelta(hours=1)


def daily_means(occupants: int) -> tuple[float, float]:
    kwh = liters = 0.0
    days = 0
    for room in range(8):
        for offset in range(28):
            day = date(2026, 9, 7) + timedelta(days=offset)
            if day_type(day) != STUDY:
                continue
            days += 1
            for hour in range(24):
                usage = for_hour(f"B{200 + room}", "B", occupants, hour_end(day, hour))
                kwh += usage.electricity_kwh
                liters += usage.water_liters
    return kwh / days, liters / days


def test_daily_usage_matches_shared_expectation_table() -> None:
    for occupants, (min_kwh, max_kwh, min_l, max_l) in enumerate(EXPECTED):
        kwh, liters = daily_means(occupants)
        assert min_kwh <= kwh <= max_kwh, (occupants, kwh)
        assert min_l <= liters <= max_l, (occupants, liters)


def test_normal_data_never_triggers_night_leak_or_overload_rules() -> None:
    for occupants in range(9):
        for offset in range(30):
            day = date(2026, 4, 1) + timedelta(days=offset)
            for hour in range(24):
                end = hour_end(day, hour)
                usage = for_hour(f"A3{occupants}", "A", occupants, end)
                night = 1 <= end.hour <= 5
                assert not (
                    night and usage.avg_flow_rate_lpm >= 0.2 and usage.water_active_minutes >= 15
                )
                assert usage.peak_power_w < 2000.0
                assert usage.peak_flow_rate_lpm < 12.0


def test_leak_scenario_labels_the_hours_that_carry_leak_water() -> None:
    day = date(2026, 10, 7)
    for hour in range(24):
        normal = for_hour("A205", "A", 0, hour_end(day, hour))
        leaking = for_hour("A205", "A", 0, hour_end(day, hour), leak_scenario=True)
        assert leaking.leak_active == (1 <= hour <= 4)
        if leaking.leak_active:
            assert leaking.water_active_minutes >= 45
            assert leaking.water_liters > normal.water_liters
        else:
            assert leaking == normal
