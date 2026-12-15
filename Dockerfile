FROM python:3.11-slim

# espeak-ng gives the agent a fully offline text-to-speech path. It is optional:
# the agent runs without it (TTS_ENGINE=null).
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

ENV PYTHONPATH=/app/src \
    TTS_ENGINE=local

# Default command: the scripted demo call (no audio, no API key, no network).
CMD ["python", "-m", "voiceagent", "demo", "--out", "/app/runs/docker-demo"]
