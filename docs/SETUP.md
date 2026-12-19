# Setup

This project has three runnable parts: the notebooks (training and the Gradio chatbot demo), the FastAPI service for the text model, and the tests.

## 1. Notebooks

The notebooks were developed and run in Google Colab (Tesla T4 GPU). To run them:

1. Install dependencies: `pip install -r requirements.txt`
2. Download the model files listed in the README under Model Downloads.
3. The notebooks load models from Google Drive paths such as `/content/drive/MyDrive/EAI6010_Final Project/Models/bert_best_model.pt`. Edit those paths to point to where you saved the files.
4. The Fakeddit and CIFAKE datasets are not in this repository. Download them from the links in the README and update the data paths in the notebooks.

Run order for text classification: `01` to `04`, then `03_BERT_Training.ipynb` for the BERT results. The chatbot demo is `05_TruthLens_Chatbot.ipynb`.

## 2. API (text model)

Docker (recommended):

```
docker build -t truthlens-api .
docker run --rm -p 8000:8000 \
  -v "/path/to/bert_best_model.pt:/models/bert_best_model.pt:ro" \
  truthlens-api
```

Without Docker:

```
pip install -r requirements-api.txt
MODEL_PATH=/path/to/bert_best_model.pt uvicorn src.api:app --port 8000
```

Check it: `curl -s http://localhost:8000/health` should return `{"status":"ok","model_loaded":true}`.

## 3. Tests

```
pip install -r requirements-dev.txt fastapi pydantic
pytest
```

The tests use a stub classifier and need neither PyTorch nor the model weights.

## Troubleshooting

- `/health` reports `model_not_loaded`: the weights file was not found. Check the path you mounted or set in `MODEL_PATH`.
- Port 8000 already in use: stop the other process or map a different port, for example `-p 8001:8000`.
- The first Docker build is slow because it downloads PyTorch (CPU build) and the tokenizer files.
- Verified versions: the API image uses Python 3.13. The notebooks ran on Google Colab's default Python.