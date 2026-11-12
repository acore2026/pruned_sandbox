# Refresh a verified architecture-specific dependency image with the exact source/model snapshot.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_REVISION
ARG RELEASE_VERSION
LABEL org.opencontainers.image.title="pruned_sandbox" \
      org.opencontainers.image.version="${RELEASE_VERSION}" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.description="Offline Whisper/Qwen/sword detection sandbox"
USER root
RUN rm -rf /app/services
COPY --chown=10001:10001 services /app/services
COPY requirements.txt /app/requirements.txt
COPY services/video/vendor/clip /opt/venv/lib/python3.12/site-packages/clip
COPY services/video/vendor/ftfy /opt/venv/lib/python3.12/site-packages/ftfy
COPY services/video/vendor/wcwidth /opt/venv/lib/python3.12/site-packages/wcwidth
COPY deploy/entrypoint.sh /app/deploy/entrypoint.sh
COPY deploy/supervisord.conf /etc/supervisor/conf.d/sandbox.conf
COPY --chown=10001:10001 models /models
COPY release-meta /usr/local/share/pruned-sandbox-release
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    ASR_MODEL=/models/asr/whisper-large-v3 \
    INTENT_MODEL=/models/intent/Qwen2.5-0.5B-Instruct \
    YOLO_MODEL=/models/yolo/sword.pt YOLO_CLASSES=sword \
    VIDEO_BITRATE_BPS=0 VIDEO_WIRE_BITRATE_BPS=0 \
    VIDEO_WIDTH=640 VIDEO_HEIGHT=480 VIDEO_FPS=20 \
    VIDEO_PUBLIC_IP=127.0.0.1 \
    FREE6GC_COMPUTING_SANDBOX_MANAGEMENT_TOKEN="" \
    ASR_HOST=0.0.0.0 ASR_DISCOVERY_HOST=0.0.0.0 ASR_PORT=9004 ASR_DISCOVERY_PORT=9004 \
    ASR_RUNTIME_HOST=127.0.0.1 ASR_RUNTIME_PORT=9005 \
    ASR_INTENT_URL=http://127.0.0.1:8011/api/v1/intent \
    INTENT_HOST=127.0.0.1 INTENT_PORT=8011 \
    VIDEO_HOST=0.0.0.0 SANDBOX_USER_PORT=28502 \
    SANDBOX_MANAGEMENT_HOST=0.0.0.0 SANDBOX_MANAGEMENT_PORT=28501 \
    SANDBOX_ASR_URL=http://127.0.0.1:9005/api/v1/transcribe \
    SANDBOX_INTENT_URL=http://127.0.0.1:8011/api/v1/intent
RUN chmod 0755 /app/deploy/entrypoint.sh \
    && test -s /models/asr/whisper-large-v3/model.bin \
    && test -s /models/intent/Qwen2.5-0.5B-Instruct/model.safetensors \
    && test -s /models/yolo/sword.pt
WORKDIR /app
ENTRYPOINT ["/app/deploy/entrypoint.sh"]
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/sandbox.conf"]
