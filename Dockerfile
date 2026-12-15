FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY fso ./fso
RUN pip install --no-cache-dir .
ENV PYTHONUNBUFFERED=1
CMD ["fso", "worker"]
