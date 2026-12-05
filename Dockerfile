FROM python:3.11-slim

# 校准 API 运行所需的最小环境；依赖见 requirements.txt（已在开发机实测版本）
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 先装依赖以利用 Docker 层缓存
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 拷贝应用与自测脚本
COPY app /app/app
COPY scripts /app/scripts

EXPOSE 8000

# 容器级健康检查（slim 镜像不带 curl，用标准库 urllib）
HEALTHCHECK --interval=10s --timeout=5s --start-period=8s --retries=6 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status==200 else 1)"

# 单 worker：校准状态保存在进程内存中，多 worker 会导致状态分裂
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
