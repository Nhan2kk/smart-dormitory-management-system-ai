"""Xuất telemetry REAL bình thường từ MongoDB của IoT service ra ``data/iot/real_normal.json``.

Dùng để train lại offline bằng ``scripts/iot/train.py``. Chức năng "Train lại" trên giao diện đọc
trực tiếp MongoDB nên không cần file này. Dùng ``MONGODB_URI``/``MONGODB_DATABASE`` của AI,
hoặc ``IOT_MONGODB_*`` nếu IoT dùng MongoDB khác. Tham số tùy chọn: mã phòng để chỉ xuất một phòng.
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.settings import get_settings  # noqa: E402
from app.modules.anomaly.training.real_data import fetch_real_samples  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "iot"
OUTPUT_FILE = DATA_DIR / "real_normal.json"


def export_clean_real_telemetry(room_code: str | None = None) -> None:
    settings = get_settings()
    uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
    database = settings.iot_mongodb_database or settings.mongodb_database
    if not uri or not database:
        raise SystemExit("Set MONGODB_URI/MONGODB_DATABASE (or IOT_MONGODB_*) first")
    samples = fetch_real_samples(uri, database, room_code)
    if not samples:
        print("No verified REAL telemetry found; existing exports were not changed.")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "exportedAt": datetime.now(UTC).isoformat(),
        "records": len(samples),
        "rooms": sorted({sample["room_code"] for sample in samples}),
        "sha256": hashlib.sha256(OUTPUT_FILE.read_bytes()).hexdigest(),
    }
    (DATA_DIR / "real_normal.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(samples)} REAL records from {len(manifest['rooms'])} rooms to {OUTPUT_FILE}")


if __name__ == "__main__":
    export_clean_real_telemetry(sys.argv[1] if len(sys.argv) > 1 else None)
