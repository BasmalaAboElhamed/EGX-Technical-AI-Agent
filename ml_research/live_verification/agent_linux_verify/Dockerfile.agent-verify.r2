# Stage R2 revision-tagged image layered cleanly on preserved `egx_agent_verify:r1b`.
# Does NOT overwrite `egx_agent_verify:r1b` and does NOT re-download nvidia-nccl-cu12.
FROM egx_agent_verify:r1b

USER root
RUN pip install --no-cache-dir --retries 5 --timeout 60 \
    fastapi==0.162.5 \
    starlette==1.7.0 \
    python-dotenv==1.2.4 \
    annotated-doc==0.0.6

COPY verify_linux_env_r2.py /opt/verify/verify_linux_env_r2.py
RUN chown appuser:appuser /opt/verify/verify_linux_env_r2.py

USER appuser
WORKDIR /workspace
