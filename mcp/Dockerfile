FROM python:3.11-slim

# Security: run as non-root
RUN groupadd -r apex && useradd -r -g apex apex

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY pyproject.toml ./
RUN pip install --no-cache-dir ".[server]" 2>/dev/null || \
    pip install --no-cache-dir \
        fastmcp>=2.0.0 \
        fastapi>=0.115.0 \
        uvicorn[standard]>=0.32.0 \
        google-adk>=0.5.0 \
        google-cloud-aiplatform>=1.60.0 \
        google-cloud-firestore>=2.19.0 \
        google-cloud-bigquery>=3.27.0 \
        google-cloud-dlp>=3.21.0 \
        opentelemetry-sdk>=1.29.0 \
        structlog>=24.4.0 \
        arxiv>=2.1.3 \
        feedparser>=6.0.11 \
        httpx>=0.28.0 \
        beautifulsoup4>=4.12.3 \
        pydantic-settings>=2.7.0 \
        tenacity>=9.0.0 \
        tiktoken>=0.8.0

# Copy application code
COPY agents/ ./agents/
COPY memory/ ./memory/
COPY guardrails/ ./guardrails/
COPY monitoring/ ./monitoring/
COPY mcp/ ./mcp/

# Change ownership
RUN chown -R apex:apex /app
USER apex

# Cloud Run listens on PORT env var
ENV PORT=8080
ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

EXPOSE 8080

CMD ["python", "-m", "mcp.server"]
