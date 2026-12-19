FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/bert_best_model.pt

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-api.txt

# Cache the small tokenizer and config files in the image so startup needs no network.
RUN python -c "from transformers import BertTokenizer, BertConfig; \
BertTokenizer.from_pretrained('bert-base-uncased'); \
BertConfig.from_pretrained('bert-base-uncased', num_labels=2)"

COPY src ./src

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]