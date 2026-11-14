"""Lưu các phiên bản model train lại và đánh dấu phiên bản đang áp dụng.

Cấu trúc thư mục (``ANOMALY_MODEL_STORE_DIR``, trên server là một Docker volume)::

    versions/<version>/   model_manifest.json, *.joblib, evaluation.json
    active.json           {"version": ..., "activatedAt": ...}
    jobs/latest.json      trạng thái lần train lại gần nhất
    jobs/history/<id>.json  hồ sơ đầy đủ của từng lượt train (dữ liệu, cấu hình, chỉ số, kết quả)

Lượt train offline bằng ``scripts/train_best_model.py`` ghi hồ sơ vào
``app/modules/anomaly/models/history`` (đi kèm model đóng sẵn trong image).

Model đóng sẵn trong image (``app/modules/anomaly/models``) là phương án dự phòng khi chưa train lại
hoặc khi phiên bản đang áp dụng không còn khớp với code.
"""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.modules.anomaly.training.evaluation_stamp import EvaluationModelCheck, EvaluationStamp
from app.modules.anomaly.training.trainer import MANIFEST_FILE

EVALUATION_FILE = "evaluation.json"
KEEP_VERSIONS = 5
HISTORY_DIR = "history"
MAX_HISTORY = 200


def _write_json(path: Path, data: Any) -> None:
    """Ghi qua file tạm rồi đổi tên để không bao giờ để lại file JSON ghi dở."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class ModelRegistry:
    def __init__(self, store_dir: Path | None, bundled_dir: Path) -> None:
        self.store_dir = store_dir
        self.bundled_dir = bundled_dir

    @property
    def enabled(self) -> bool:
        return self.store_dir is not None

    def _require_store(self) -> Path:
        if self.store_dir is None:
            raise RuntimeError("ANOMALY_MODEL_STORE_DIR is not configured")
        return self.store_dir

    def version_dir(self, version: str) -> Path:
        return self._require_store() / "versions" / version

    def staging_dir(self, version: str) -> Path:
        path = self._require_store() / "versions" / f".staging-{version}"
        shutil.rmtree(path, ignore_errors=True)
        return path

    def commit_version(self, staging: Path, version: str, evaluation: dict[str, Any]) -> Path:
        self.write_evaluation(staging, evaluation)
        target = self.version_dir(version)
        os.replace(staging, target)
        return target

    def discard(self, staging: Path) -> None:
        shutil.rmtree(staging, ignore_errors=True)

    def active_version(self) -> str | None:
        if self.store_dir is None:
            return None
        data = _read_json(self.store_dir / "active.json")
        version = data.get("version") if isinstance(data, dict) else None
        if version and (self.version_dir(version) / MANIFEST_FILE).exists():
            return str(version)
        return None

    def active_dir(self) -> Path:
        """Thư mục model nên nạp khi khởi động: bản đã train lại nếu có, ngược lại bản đóng sẵn."""
        version = self.active_version()
        return self.version_dir(version) if version else self.bundled_dir

    def activate(self, version: str, activated_by: str | None) -> None:
        _write_json(
            self._require_store() / "active.json",
            {
                "version": version,
                "activatedAt": datetime.now(UTC).isoformat(),
                "activatedBy": activated_by,
            },
        )
        self._prune(keep=version)

    def manifest(self, models_dir: Path) -> dict[str, Any] | None:
        data = _read_json(models_dir / MANIFEST_FILE)
        return data if isinstance(data, dict) else None

    def evaluation(self, models_dir: Path) -> dict[str, Any] | None:
        data = _read_json(models_dir / EVALUATION_FILE)
        return data if isinstance(data, dict) else None

    @staticmethod
    def write_evaluation(models_dir: Path, evaluation: dict[str, Any]) -> None:
        """Ghi báo cáo đánh giá kèm dấu vân tay của model trong ``models_dir`` (cần manifest)."""
        _write_json(models_dir / EVALUATION_FILE, EvaluationStamp.stamp(evaluation, models_dir))

    def checked_evaluation(
        self, models_dir: Path
    ) -> tuple[dict[str, Any] | None, EvaluationModelCheck | None]:
        """Báo cáo của ``models_dir`` và kết quả so dấu vân tay; báo cáo lệch model thì bỏ."""
        evaluation = self.evaluation(models_dir)
        if evaluation is None:
            return None, None
        check = EvaluationStamp.check(evaluation, models_dir)
        return (None if check == EvaluationModelCheck.MISMATCH else evaluation), check

    def list_versions(self) -> list[dict[str, Any]]:
        if self.store_dir is None or not (self.store_dir / "versions").exists():
            return []
        active = self.active_version()
        versions = []
        for path in (self.store_dir / "versions").iterdir():
            manifest = _read_json(path / MANIFEST_FILE)
            if path.name.startswith(".") or not isinstance(manifest, dict):
                continue
            evaluation = self.checked_evaluation(path)[0] or {}
            versions.append(
                {
                    "version": path.name,
                    "createdAt": manifest.get("created_at"),
                    "active": path.name == active,
                    "summary": evaluation.get("summary"),
                }
            )
        return sorted(versions, key=lambda item: item["createdAt"] or "", reverse=True)

    def _prune(self, keep: str) -> None:
        """Giữ lại ``KEEP_VERSIONS`` phiên bản mới nhất (luôn giữ bản đang áp dụng)."""
        for item in self.list_versions()[KEEP_VERSIONS:]:
            if item["version"] != keep:
                shutil.rmtree(self.version_dir(item["version"]), ignore_errors=True)

    def save_job(self, job: dict[str, Any]) -> None:
        if self.store_dir is not None:
            _write_json(self.store_dir / "jobs" / "latest.json", job)
            _write_json(self.store_dir / "jobs" / HISTORY_DIR / f"{job['id']}.json", job)
            self._prune_history(self.store_dir / "jobs" / HISTORY_DIR)

    def _history_dirs(self) -> list[Path]:
        dirs = [self.bundled_dir / HISTORY_DIR]
        if self.store_dir is not None:
            dirs.append(self.store_dir / "jobs" / HISTORY_DIR)
        return [path for path in dirs if path.exists()]

    @staticmethod
    def _prune_history(directory: Path) -> None:
        files = sorted(directory.glob("*.json"), key=lambda path: path.stat().st_mtime)
        for path in files[:-MAX_HISTORY]:
            path.unlink(missing_ok=True)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Lịch sử train (mới nhất trước), gồm lượt train offline đóng gói và lượt train lại."""
        jobs = []
        for directory in self._history_dirs():
            for path in directory.glob("*.json"):
                data = _read_json(path)
                if isinstance(data, dict) and data.get("id"):
                    jobs.append(data)
        jobs.sort(key=lambda job: job.get("startedAt") or "", reverse=True)
        return jobs[:limit]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        safe = Path(job_id).name
        for directory in self._history_dirs():
            data = _read_json(directory / f"{safe}.json")
            if isinstance(data, dict):
                return data
        return None

    def load_job(self) -> dict[str, Any] | None:
        if self.store_dir is None:
            return None
        data = _read_json(self.store_dir / "jobs" / "latest.json")
        return data if isinstance(data, dict) else None
