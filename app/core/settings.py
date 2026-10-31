"""Typed application settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Secrets are never committed to source control."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["local", "test", "staging", "production"] = "local"
    app_name: str = "smart-dormitory-ai"
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/sdms/v1"
    docs_enabled: bool = True
    root_path: str = ""
    # Tắt khi Swagger công khai chỉ để xem: ẩn nút "Try it out".
    docs_try_it_out: bool = True
    allowed_origins: list[str] = Field(default_factory=list)

    service_auth_enabled: bool = False
    internal_service_token: SecretStr = SecretStr("")

    mongodb_uri: SecretStr = SecretStr("")
    mongodb_database: str = "smart_dormitory_ai"
    mongodb_gemini_vector_index: str = "rag_gemini_vector_index"

    # Train lại model bất thường từ giao diện: thư mục ghi được để lưu các phiên bản model
    # (để trống thì tắt chức năng train lại). Telemetry REAL đọc từ MongoDB của IoT service;
    # để trống IOT_MONGODB_* thì dùng chung MONGODB_URI/MONGODB_DATABASE của AI.
    anomaly_model_store_dir: str = ""
    iot_mongodb_uri: SecretStr = SecretStr("")
    iot_mongodb_database: str = ""

    gemini_api_key: SecretStr = SecretStr("")
    gemini_llm_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=1536, ge=1, le=8192)

    chunk_size: int = Field(default=350, ge=200, le=12000)
    chunk_overlap: int = Field(default=0, ge=0, le=4000)
    # Số nguồn (trọn Điều/mục) tối đa đưa cho LLM.
    retrieval_limit: int = Field(default=6, ge=1, le=20)
    # Số đoạn ứng viên lấy từ Vector Search để xếp hạng lại và gom theo Điều.
    retrieval_candidates: int = Field(default=20, ge=1, le=100)
    retrieval_num_candidates: int = Field(default=100, ge=10, le=10000)
    # Điểm Atlas (cosine) = (1 + cos) / 2. Đo trên bộ câu hỏi nghiệp vụ: câu ngoài phạm vi có điểm
    # cao nhất 0,82-0,85, câu có đáp án từ 0,85; 0,78 chỉ cắt các đoạn nhiễu rõ ràng.
    retrieval_min_score: float = Field(default=0.78, ge=0.0, le=1.0)
    # Độ dài tối đa (ký tự) của mỗi nguồn sau khi mở rộng ra trọn Điều/mục.
    retrieval_source_max_chars: int = Field(default=1800, ge=200, le=20000)
    # Xếp hạng lại bằng vector + khớp từ khóa (BM25), không tốn lượt gọi API. Tắt mặc định: trên
    # bộ đánh giá, chỉ mở rộng trọn Điều đã đưa đáp án vào ngữ cảnh 100% câu; bật thêm từ khóa
    # xếp đáp án cao hơn (MRR 0,833 -> 0,873) nhưng đẩy 1/53 câu ra khỏi 6 nguồn.
    retrieval_hybrid: bool = False
    # Trọng số phần khớp từ khóa so với vector (1 = ngang nhau).
    retrieval_lexical_weight: float = Field(default=0.5, ge=0.0, le=5.0)
    # Gọi lại Gemini khi gặp lỗi tạm thời (429 hết hạn mức theo phút, 500/503/504).
    gemini_retry_attempts: int = Field(default=4, ge=1, le=10)
    gemini_retry_max_delay: float = Field(default=30.0, ge=1.0, le=120.0)
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    llm_max_output_tokens: int = Field(default=1400, ge=50, le=8000)
    # Bước trả lời bám tài liệu: nhiệt độ thấp; ngân sách suy luận (token) chỉ áp dụng cho
    # gemini-2.5-flash, 0 là tắt suy luận.
    llm_answer_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_answer_thinking_budget: int = Field(default=512, ge=0, le=8192)
    # Trợ lý tra cứu dữ liệu (function calling): số vòng gọi công cụ, tổng số lượt gọi trong một
    # câu hỏi và thời gian giữ lượt đang chờ Spring Boot trả kết quả công cụ.
    agent_max_rounds: int = Field(default=4, ge=1, le=5)
    agent_max_tool_calls: int = Field(default=6, ge=1, le=20)
    agent_turn_ttl_seconds: int = Field(default=600, ge=30, le=3600)
    agent_result_max_chars: int = Field(default=12000, ge=1000, le=100000)
    agent_thinking_budget: int = Field(default=256, ge=0, le=8192)

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith("/"):
            value = f"/{value}"
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info: object) -> int:
        data = getattr(info, "data", {})
        chunk_size = data.get("chunk_size", 350)
        if value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP phải nhỏ hơn CHUNK_SIZE")
        return value

    def validate_runtime_secrets(self) -> list[str]:
        missing: list[str] = []
        if not self.mongodb_uri.get_secret_value():
            missing.append("MONGODB_URI")
        if not self.gemini_api_key.get_secret_value():
            missing.append("GEMINI_API_KEY")
        if self.app_env in {"staging", "production"} and not self.service_auth_enabled:
            missing.append("SERVICE_AUTH_ENABLED=true")
        if self.service_auth_enabled and not self.internal_service_token.get_secret_value():
            missing.append("INTERNAL_SERVICE_TOKEN")
        return missing


@lru_cache
def get_settings() -> Settings:
    return Settings()
