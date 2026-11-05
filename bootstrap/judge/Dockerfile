FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ python3 \
    && rm -rf /var/lib/apt/lists/*
COPY judge.py /opt/judge.py
