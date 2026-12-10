FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOCAL_JOURNAL_HOST=0.0.0.0 \
    VOCAL_JOURNAL_LOW_MEMORY=1 \
    VOCAL_JOURNAL_DATABASE=/data/vocal_journal.sqlite3

WORKDIR /app
COPY frontend/requirements.txt frontend/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3" \
    && pip install --no-cache-dir -r frontend/requirements.txt

COPY frontend/app.py frontend/journal.py frontend/container_start.py frontend/
COPY frontend/dist/ frontend/dist/
COPY saved_models/wav2vec2_final_model/ saved_models/wav2vec2_final_model/
COPY results/clap_results/zeroshot_metrics.json results/clap_results/
COPY results/svm_results/svm_metrics.json results/svm_results/
COPY results/wav2vec2_results/wav2vec2_metrics.json results/wav2vec2_results/

RUN mkdir /data && chown 10001:10001 /data
USER 10001:10001
EXPOSE 8765
CMD ["python", "frontend/container_start.py"]
