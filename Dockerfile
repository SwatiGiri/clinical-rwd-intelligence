FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .
COPY data/synthetic_notes ./data/synthetic_notes
ENTRYPOINT ["clinical-rwd"]
CMD ["--help"]
