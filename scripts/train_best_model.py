# ruff: noqa: E501  (dòng log dài, giữ nguyên để dễ đọc)
"""Train model phát hiện bất thường chính thức trên TOÀN BỘ dữ liệu và chọn cấu hình tốt nhất.

Quy trình (KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md):

1. Gom dữ liệu bình thường: sinh mô phỏng (profile v2) + telemetry MongoDB (thiết bị thật và
   simulator của IoT). MongoDB chỉ được ĐỌC.
2. Vòng 1: dò lưới tham số, mỗi cấu hình train chế độ ``split`` và đo trên giờ bình thường giữ
   riêng + bộ kịch bản sự cố seed A.
3. Vòng 2: top cấu hình chạy lại với nhiều seed (model + kịch bản) để đo độ ổn định.
4. Train model dùng thật bằng cấu hình thắng trên 100% dữ liệu (chế độ ``full``).
5. Đánh giá ĐỘC LẬP một lần (phòng mới chưa từng thấy + kịch bản seed B) cho model mới và model
   đang chạy; chỉ thay model đóng sẵn khi model mới đạt cổng chất lượng và không kém hơn.
6. Lưu hồ sơ lượt train (JSON) vào lịch sử, xem trên trang Model AI của web, và (nếu đạt) đóng
   gói model vào ``app/modules/anomaly/models``.

Chạy: ``.venv/Scripts/python.exe scripts/train_best_model.py [--quick] [--no-mongo] [--dry-run]``
"""

import argparse
import itertools
import json
import logging
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.settings import get_settings  # noqa: E402
from app.modules.anomaly.service import BUNDLED_MODELS_DIR, AnomalyDetectionService  # noqa: E402
from app.modules.anomaly.training.dataset import Sample  # noqa: E402
from app.modules.anomaly.training.evaluation_sets import (  # noqa: E402
    INDEPENDENT_SEED,
    SELECTION_SEED,
    EvaluationSetBuilder,
)
from app.modules.anomaly.training.jobs import (  # noqa: E402
    environment_info,
    gate_checks,
    held_out_filter,
    quality_gate,
    summarize_report,
)
from app.modules.anomaly.training.methodology import ModelMethodology  # noqa: E402
from app.modules.anomaly.training.metrics import evaluate_detailed  # noqa: E402
from app.modules.anomaly.training.registry import EVALUATION_FILE, HISTORY_DIR  # noqa: E402
from app.modules.anomaly.training.synthetic import (  # noqa: E402
    generate_evaluation_anomalies,
    generate_normal,
)
from app.modules.anomaly.training.telemetry_data import fetch_telemetry  # noqa: E402
from app.modules.anomaly.training.trainer import TrainConfig, train_models  # noqa: E402

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

logger = logging.getLogger("train_best_model")


def now() -> str:
    return datetime.now(UTC).isoformat()


def load_normal(use_mongo: bool) -> tuple[list[Sample], dict[str, Any] | None]:
    normal = generate_normal()
    if not use_mongo:
        return normal, None
    settings = get_settings()
    uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
    database = settings.iot_mongodb_database or settings.mongodb_database
    if not uri or not database:
        raise SystemExit("Thiếu MONGODB_URI/MONGODB_DATABASE trong .env (hoặc chạy --no-mongo)")
    result = fetch_telemetry(uri, database)
    logger.info("MongoDB: %s", result.stats())
    return normal + result.samples, result.stats()


def config_key(config: TrainConfig) -> str:
    return ", ".join(f"{k}={v}" for k, v in config.to_dict().items() if k != "seed")


def measure(
    config: TrainConfig, normal: list[Sample], anomalies: list[Sample]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train ``split`` + đo; trả về (tóm tắt, báo cáo đầy đủ)."""
    with tempfile.TemporaryDirectory() as directory:
        manifest = train_models(normal, Path(directory), "measure", config, "split")
        service = AnomalyDetectionService(models_dir=Path(directory))
        report = evaluate_detailed(service, normal, anomalies, held_out_filter(manifest))
    return summarize_report(report), report


def violations(summary: dict[str, Any]) -> int:
    return sum(not check["passed"] for check in gate_checks(summary, None))


def rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
    summary = item["summary"]
    delay = summary["medianDelayHours"] if summary["medianDelayHours"] is not None else 99
    return (
        -violations(summary),
        summary["f1"],
        summary["prAuc"],
        -delay,
        summary["mildRecall"],
        -item["config"]["n_estimators"],
    )


def grid_configs(grid: dict[str, tuple[Any, ...]]) -> list[TrainConfig]:
    names = list(grid)
    return [
        TrainConfig(**dict(zip(names, values, strict=True)))
        for values in itertools.product(*grid.values())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="lưới nhỏ, 2 seed (thử nhanh)")
    parser.add_argument("--no-mongo", action="store_true", help="chỉ dùng dữ liệu sinh mô phỏng")
    parser.add_argument("--dry-run", action="store_true", help="không ghi đè model đóng sẵn")
    parser.add_argument("--version", default=None, help="tên phiên bản model mới")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("app.modules.anomaly", "sklearn"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    run_id = uuid.uuid4().hex
    started = time.monotonic()
    record: dict[str, Any] = {
        "id": run_id,
        "trigger": "SCRIPT",
        "status": "RUNNING",
        "stage": "LOADING_DATA",
        "requestedBy": "scripts/train_best_model.py",
        "startedAt": now(),
        "environment": environment_info(),
    }

    logger.info("[1/6] Gom dữ liệu bình thường ...")
    normal, telemetry = load_normal(not args.no_mongo)
    anomalies_a = generate_evaluation_anomalies(seed=SELECTION_SEED)
    logger.info(
        "  %d giờ bình thường, %d giờ kịch bản (seed A=%d)",
        len(normal),
        len(anomalies_a),
        SELECTION_SEED,
    )

    grid = ModelMethodology.QUICK_GRID if args.quick else ModelMethodology.SEARCH_GRID
    configs = grid_configs(grid)
    logger.info("[2/6] Vòng 1: dò %d cấu hình ...", len(configs))
    round1: list[dict[str, Any]] = []
    for index, config in enumerate(configs, 1):
        tick = time.monotonic()
        summary, _ = measure(config, normal, anomalies_a)
        round1.append(
            {"config": config.to_dict(), "summary": summary, "violations": violations(summary)}
        )
        logger.info(
            "  %2d/%d %s | F1=%.4f P=%.4f R=%.4f PR-AUC=%.4f FP/phòng/ngày=%.4f nhẹ=%.3f vi phạm=%d (%.0fs)",
            index,
            len(configs),
            config_key(config),
            summary["f1"],
            summary["precision"],
            summary["recall"],
            summary["prAuc"],
            summary["falseAlertsPerRoomDay"],
            summary["mildRecall"],
            round1[-1]["violations"],
            time.monotonic() - tick,
        )
    round1.sort(key=rank_key, reverse=True)

    seeds = ModelMethodology.STABILITY_SEEDS[:2] if args.quick else ModelMethodology.STABILITY_SEEDS
    logger.info(
        "[3/6] Vòng 2: %d cấu hình tốt nhất x %d seed ...",
        ModelMethodology.TOP_FOR_STABILITY,
        len(seeds),
    )
    round2: list[dict[str, Any]] = []
    for item in round1[: ModelMethodology.TOP_FOR_STABILITY]:
        runs = []
        for seed in seeds:
            config = TrainConfig.from_dict({**item["config"], "seed": seed})
            anomalies = (
                anomalies_a
                if seed == SELECTION_SEED
                else generate_evaluation_anomalies(seed=100 + seed)
            )
            summary, _ = measure(config, normal, anomalies)
            runs.append(summary)
        f1s = [run["f1"] for run in runs]
        stats: dict[str, Any] = {
            "config": item["config"],
            "runs": len(runs),
            "f1Mean": round(statistics.mean(f1s), 4),
            "f1Std": round(statistics.pstdev(f1s), 4),
            "precisionMean": round(statistics.mean(run["precision"] for run in runs), 4),
            "recallMean": round(statistics.mean(run["recall"] for run in runs), 4),
            "falseAlertsMean": round(
                statistics.mean(run["falseAlertsPerRoomDay"] for run in runs), 4
            ),
            "mildRecallMean": round(statistics.mean(run["mildRecall"] for run in runs), 4),
            "allRunsPass": all(violations(run) == 0 for run in runs),
        }
        stats["stable"] = stats["f1Std"] <= ModelMethodology.MAX_F1_STD
        round2.append(stats)
        logger.info(
            "  %s | F1 %.4f ± %.4f, đạt mọi seed=%s",
            config_key(TrainConfig.from_dict(item["config"])),
            stats["f1Mean"],
            stats["f1Std"],
            stats["allRunsPass"],
        )
    round2.sort(
        key=lambda s: (
            s["allRunsPass"] and s["stable"],
            s["f1Mean"],
            s["mildRecallMean"],
            -s["f1Std"],
        ),
        reverse=True,
    )
    best = TrainConfig.from_dict({**round2[0]["config"], "seed": 42})
    best_split_summary, best_split_report = measure(best, normal, anomalies_a)
    logger.info("  => Cấu hình thắng: %s", config_key(best))

    version = args.version or f"v3.0.0-iforest-alldata-{datetime.now(UTC):%Y%m%d}"
    logger.info("[4/6] Train model dùng thật %s trên 100%% dữ liệu ...", version)
    staging = Path(tempfile.mkdtemp(prefix="anomaly-final-"))
    manifest = train_models(normal, staging, version, best, "full")

    logger.info("[5/6] Đánh giá độc lập (phòng mới + kịch bản seed B=%d) ...", INDEPENDENT_SEED)
    fresh_normal, evaluate_from = EvaluationSetBuilder().independent_normal()
    anomalies_b = generate_evaluation_anomalies(seed=INDEPENDENT_SEED)

    def keep_fresh(sample: Sample) -> bool:
        return bool(sample["timestamp"] >= evaluate_from)

    candidate_service = AnomalyDetectionService(models_dir=staging)
    candidate_report = evaluate_detailed(candidate_service, fresh_normal, anomalies_b, keep_fresh)
    candidate = summarize_report(candidate_report)
    # Dữ liệu thật đã nằm trong model cuối; báo nhầm trên dữ liệu thật lấy từ vòng chọn cấu hình.
    candidate["realFalseAlertsPerDay"] = best_split_summary.get("realFalseAlertsPerDay")
    candidate["realEvaluatedHours"] = best_split_summary.get("realEvaluatedHours", 0)
    current_service = AnomalyDetectionService()
    current_report = evaluate_detailed(current_service, fresh_normal, anomalies_b, keep_fresh)
    current = summarize_report(current_report)
    checks = gate_checks(candidate, current)
    reasons = quality_gate(candidate, current)
    accepted = not reasons
    logger.info(
        "  Model mới:    F1=%.4f P=%.4f R=%.4f FP=%.4f",
        candidate["f1"],
        candidate["precision"],
        candidate["recall"],
        candidate["falseAlertsPerRoomDay"],
    )
    logger.info(
        "  Model hiện tại (%s): F1=%.4f P=%.4f R=%.4f FP=%.4f",
        current_service.model_version,
        current["f1"],
        current["precision"],
        current["recall"],
        current["falseAlertsPerRoomDay"],
    )
    for reason in reasons:
        logger.warning("  KHÔNG ĐẠT: %s", reason)

    logger.info(
        "[6/6] Lưu lịch sử, báo cáo%s ...",
        "" if args.dry_run or not accepted else " và đóng gói model",
    )
    evaluation = {
        "summary": candidate,
        "report": candidate_report,
        "selection": {"summary": best_split_summary, "report": best_split_report},
        "independent": {
            "normalRooms": 18,
            "evaluatedFrom": evaluate_from,
            "scenarioSeed": INDEPENDENT_SEED,
        },
    }
    record.update(
        status="ACTIVATED"
        if accepted and not args.dry_run
        else ("REJECTED" if not accepted else "DRY_RUN"),
        stage="DONE",
        finishedAt=now(),
        durationSeconds=round(time.monotonic() - started, 1),
        previousVersion=current_service.model_version,
        candidateVersion=version,
        activeVersion=version if accepted and not args.dry_run else current_service.model_version,
        message=(
            "Đã train trên toàn bộ dữ liệu và đóng gói model mới"
            if accepted and not args.dry_run
            else "Model mới không đạt yêu cầu, giữ nguyên model đang chạy"
            if not accepted
            else "Chạy thử (--dry-run), không thay model"
        ),
        gateReasons=reasons,
        gateChecks=checks,
        data={
            "samples": len(normal),
            "rooms": manifest["dataset"]["rooms"],
            "bySource": manifest["dataset"]["samples_by_source"],
            "trainHoursBySource": manifest["dataset"]["train_hours_by_source"],
            "byOccupancy": manifest["dataset"]["train_samples_by_occupancy"],
            "timeRange": manifest["dataset"]["time_range"],
            "telemetry": telemetry,
        },
        config=best.to_dict(),
        trainingMode="full",
        metrics={"candidate": candidate, "current": current, "selection": best_split_summary},
        selection={
            "grid": {name: list(values) for name, values in grid.items()},
            "configsTried": len(configs),
            "top": round1[:10],
            "stability": round2,
            "selectionSeed": SELECTION_SEED,
            "stabilitySeeds": list(seeds),
        },
        evaluation={"candidate": candidate_report, "current": current_report},
        artifacts=manifest["artifacts"],
    )

    if accepted and not args.dry_run:
        backup = ARTIFACTS_DIR / "models_backup" / current_service.model_version
        if not backup.exists():
            shutil.copytree(BUNDLED_MODELS_DIR, backup, ignore=shutil.ignore_patterns(HISTORY_DIR))
        for name in (
            "isolation_forest_electricity.joblib",
            "isolation_forest_water.joblib",
            "model_manifest.json",
        ):
            shutil.copy2(staging / name, BUNDLED_MODELS_DIR / name)
        (BUNDLED_MODELS_DIR / EVALUATION_FILE).write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    history = BUNDLED_MODELS_DIR / HISTORY_DIR
    history.mkdir(exist_ok=True)
    (history / f"{run_id}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shutil.rmtree(staging, ignore_errors=True)
    logger.info(
        "Xong sau %.0f giây. Kết quả: %s. Hồ sơ: %s (xem trên trang Model AI)",
        record["durationSeconds"],
        record["status"],
        history / f"{run_id}.json",
    )


if __name__ == "__main__":
    main()
