# ShelfSense dashboard — Hugging Face Docker Space (Streamlit on port 7860).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces run as uid 1000; install/run as a non-root user.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user pyproject.toml README.md ./
COPY --chown=user src ./src
COPY --chown=user dashboard ./dashboard
COPY --chown=user artifacts ./artifacts
COPY --chown=user data ./data

RUN pip install --user --no-cache-dir --upgrade pip \
    && pip install --user --no-cache-dir ".[explain,llm]"

EXPOSE 7860
CMD ["streamlit", "run", "dashboard/app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
