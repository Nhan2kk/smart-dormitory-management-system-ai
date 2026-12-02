from app.modules.chat_agent.domain.local_time import VietnamTimeLocalizer


def test_utc_timestamps_become_vietnam_time() -> None:
    localizer = VietnamTimeLocalizer()

    assert localizer.localize("2026-11-04T16:00Z") == "23:00 04/11/2026"
    assert localizer.localize("2026-12-03T17:00:00Z") == "00:00 04/12/2026"
    assert localizer.localize("2026-12-03T17:00:00+00:00") == "00:00 04/12/2026"
    assert localizer.localize("2026-12-03T17:00:00.123456789Z") == "00:00 04/12/2026"


def test_timestamp_already_in_vietnam_offset_keeps_its_clock_time() -> None:
    assert VietnamTimeLocalizer().localize("2026-11-04T23:00:00+07:00") == "23:00 04/11/2026"


def test_values_without_time_zone_are_left_unchanged() -> None:
    localizer = VietnamTimeLocalizer()

    for value in ("2026-11-04", "2026-11-04T16:00:00", "DK262549E762", "16", "", "T16:00Z"):
        assert localizer.localize(value) == value
    assert localizer.localize(20) == 20
    assert localizer.localize(None) is None


def test_nested_tool_data_is_localized_without_touching_other_fields() -> None:
    data = {
        "total": 1,
        "items": [
            {
                "code": "DK262549E762",
                "registrationStart": "2026-11-04T16:00Z",
                "registrationEnd": "2026-12-03T17:00Z",
                "quota": 30,
            }
        ],
    }

    assert VietnamTimeLocalizer().localize(data) == {
        "total": 1,
        "items": [
            {
                "code": "DK262549E762",
                "registrationStart": "23:00 04/11/2026",
                "registrationEnd": "00:00 04/12/2026",
                "quota": 30,
            }
        ],
    }
