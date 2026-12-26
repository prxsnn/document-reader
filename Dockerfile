FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e .

# The model is not in the repository. Train it first, or mount a folder at /app/models.
RUN useradd --create-home app && mkdir -p /state /app/models && chown app /state
USER app
ENV MODEL=/app/models/small STATE=/state PORT=8000
VOLUME /state
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "exec uvicorn document_reader.app:from_environment --factory --host 0.0.0.0 --port $PORT"]
