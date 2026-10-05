FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /service
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN addgroup --system app && adduser --system --ingroup app app \
    && mkdir -p /service/model-store && chown app:app /service/model-store

COPY --chown=app:app app ./app
COPY --chown=app:app scripts ./scripts
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; request=urllib.request.Request('http://localhost:8000/api/sdms/v1/health/live', method='POST'); urllib.request.urlopen(request, timeout=3)"
# Giữ kết nối keep-alive lâu hơn pool của client Java ở server (JDK đóng kết nối rảnh sau 30 giây).
# Mặc định 5 giây của uvicorn làm server đôi khi gửi vào kết nối vừa bị đóng → lỗi "connection reset".
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "75"]
