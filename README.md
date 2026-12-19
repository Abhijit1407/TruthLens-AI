# TruthLens AI

**Fake news detection (BERT) and AI-generated image detection (EfficientNet), built as a course project.**

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)

TruthLens AI explores two ways to flag misinformation on social media: a fine-tuned BERT model that classifies short news headlines as real or fake, and an EfficientNet-B0 model that distinguishes real photos from AI-generated ones. The text model powers an interactive Gradio chatbot demo. The image model has been trained and evaluated separately. Combining the two into one multimodal system is planned, not yet built.

---

## Results at a Glance

| Component | Model | Accuracy | Key Metric | Status |
| --- | --- | --- | --- | --- |
| Text classification | BERT-base | **84.5%** | Macro F1 84.2% | Demo (Gradio chatbot) |
| Image classification | EfficientNet-B0 | **97.66%** | ROC AUC 0.9971 | Evaluated (research) |
| Text baseline | Linear SVM | 75.7% | Macro F1 75.1% | Comparison |

**Key findings**

- BERT improves accuracy over the best classical baseline (Linear SVM) by 8.8 points (75.7% to 84.5%).
- BERT improves both classes. Recall on fake headlines rises from 80.0% to 85.4% (the miss rate falls from 20.0% to 14.6%), and recall on real headlines rises from 70.0% to 83.3%.
- Label convention: in Fakeddit, `2_way_label` 0 is fake and 1 is true. BERT test-set results by class: fake precision 86.9%, recall 85.4%; real precision 81.4%, recall 83.3%.
- The SVM and BERT matrices come from test sets of 9,090 and 9,069 posts, so the comparison uses closely matched, not identical, rows.
- EfficientNet-B0 reaches 97.66% accuracy and 0.9971 ROC AUC on a 15,000-image random hold-out from CIFAKE's training folder (see Limitations for dataset caveats).
- Headlines are short (average 8.1 words), which limits what classical bag-of-words models can learn.

---

## Project Status

| Item | Status |
| --- | --- |
| Baseline models (SVM, Naive Bayes, Logistic Regression, Random Forest) | Done |
| BERT text classifier training and evaluation | Done |
| Gradio chatbot demo (text only) | Done |
| EfficientNet-B0 image classifier training and evaluation | Done |
| FastAPI service for the text model, with tests and CI | Done |
| Multimodal fusion of text and image predictions | Planned |
| Image upload in the chatbot | Planned |
| Real-world social media validation | Planned |
| Adversarial robustness testing | Planned |


---

## Repository Structure

```
TruthLens-AI/
├── .github/workflows/
│   └── api.yml                       # CI: API tests and Docker build
├── docs/
│   ├── Final_Project_Report.pdf      # Full course report
│   └── SETUP.md                      # Installation guide
├── notebooks/
│   ├── text_classification/
│   │   ├── 01_EDA_visualizations.ipynb
│   │   ├── 02_Baseline_Models.ipynb
│   │   ├── 03_BERT_Training.ipynb
│   │   ├── 04_Fakeddit_setup.ipynb
│   │   └── 05_TruthLens_Chatbot.ipynb
│   └── image_classification/
│       └── image_classification.ipynb
├── src/
│   ├── api.py                        # FastAPI service (/health, /predict)
│   └── text_classifier.py            # BERT inference wrapper
├── tests/
│   └── test_api.py                   # API tests with a stub model
├── models/
│   └── text_models/                  # Classical baseline models
├── results/                          # Plots, metrics, confusion matrices
├── Dockerfile                        # API container (weights mounted at run time)
├── requirements.txt                  # Notebooks and Gradio demo
├── requirements-api.txt              # API runtime
├── requirements-dev.txt              # Test dependencies
├── pytest.ini
├── LICENSE
└── README.md
```

Large model files (BERT, EfficientNet, Random Forest) are hosted on Google Drive. See Model Downloads below.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Abhijit1407/TruthLens-AI.git
cd TruthLens-AI

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the model files (see Model Downloads) and place them in the models/ folders

# 5. Open the chatbot notebook
jupyter notebook notebooks/text_classification/05_TruthLens_Chatbot.ipynb
```

Running the notebook launches a Gradio interface in your browser. See `docs/SETUP.md` for troubleshooting.

---

## Models and Training

### Text classification (BERT)

- **Dataset:** Fakeddit, 45,414 Reddit post titles (train 27,248, validation 9,083, test 9,083)
- **Classes:** Fake (56.8%), Real (43.2%). In Fakeddit, `2_way_label` 0 is fake and 1 is true.
- **Model:** `bert-base-uncased` (110M parameters), max sequence length 128
- **Training:** AdamW, learning rate 2e-5, 2 epochs on a Tesla T4 (Google Colab)
- **Framework:** PyTorch and Hugging Face Transformers

| Metric | BERT | Linear SVM baseline |
| --- | --- | --- |
| Accuracy | 84.5% | 75.7% |
| Fake precision | 86.9% | 77.8% |
| Fake recall | 85.4% | 80.0% |
| Fake F1 | 86.1% | 78.9% |
| Real precision | 81.4% | 72.8% |
| Real recall | 83.3% | 70.0% |
| Real F1 | 82.4% | 71.4% |
| Macro F1 | 84.2% | 75.1% |

Confusion matrix (BERT, test set, N = 9,069):

```
                Predicted
              Fake    Real
Actual Fake   4,375    750
       Real     658   3,286
```

Notes: the matrices come from test sets of 9,069 (BERT) and 9,090 (SVM) posts, so the model comparison uses closely matched, not identical, rows. The test split holds 9,083 posts, and the 14-post difference in the BERT matrix is not yet explained.

### Image classification (EfficientNet-B0)

- **Dataset:** CIFAKE, 32x32 pixel images (real images from CIFAR-10, AI-generated images from Stable Diffusion). The 100,000 images in CIFAKE's training folder were used (50,000 per class).
- **Split:** stratified random 70/15/15 split with seed 42: 70,000 training, 15,000 validation and 15,000 test images. CIFAKE's separate official 20,000-image test folder was not used.
- **Training subset:** 30% of the training and validation splits (21,000 training and 4,500 validation images); evaluation used the full 15,000-image hold-out
- **Model:** EfficientNet-B0 (5.3M parameters), transfer learning with data augmentation
- **Training:** 9 epochs with early stopping, about 14.4 minutes on a Tesla T4

| Metric | Score |
| --- | --- |
| Test accuracy | 97.66% |
| ROC AUC | 0.9971 |
| Error rate | 2.34% (351 of 15,000) |
| Real images correctly identified | 97.31% |
| AI-generated images correctly identified | 98.01% |

Confusion matrix (test set, N = 15,000):

```
                    Predicted
              Real        AI-Generated
Actual Real   7,298       202
       Fake     149       7,351
```

---

## Chatbot Demo

The text chatbot analyzes a news headline and returns a prediction, a confidence score, and the language patterns it detected (for example sensational or emotional wording).

Illustrative example:

```
User: "BREAKING: Scientists discover miracle cure that works 100% of the time!!!"

TruthLens AI:
HIGH RISK - Likely fake news
Red flags: sensational wording (breaking), exaggerated claims (miracle, 100%), emotional punctuation (!!!)
Recommendation: Strong indicators of misinformation. Fact-check before sharing.
```

---

## Run the API

A FastAPI service wraps the fine-tuned BERT headline classifier (text only).

**1. Get the weights.** The 438 MB checkpoint is not in this repository. Download `bert_best_model.pt` from the Google Drive link in the Model Downloads section and note where you saved it.

**2. Build and run with Docker:**

```
docker build -t truthlens-api .
docker run --rm -p 8000:8000 \
  -v "/path/to/bert_best_model.pt:/models/bert_best_model.pt:ro" \
  truthlens-api
```

**3. Call it:**

```
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Senate committee schedules hearing on healthcare reform for next month"}'
```

Example response:

```
{"label": "real", "confidence": 0.9599, "probabilities": {"fake": 0.0401, "real": 0.9599}}
```

- `label` is `fake`, `real` or `uncertain` (confidence below 65%).
- Input must be 5 to 500 characters. Longer text is truncated to 128 tokens by the model.
- If the weights are missing, the service still starts: `/health` reports `model_not_loaded` and `/predict` returns 503.
- Set `MODEL_PATH` to load weights from another location.
- Interactive docs are served at `http://localhost:8000/docs`.

Without Docker: `pip install -r requirements-api.txt`, then `uvicorn src.api:app --port 8000`.

**Tests:** `pip install -r requirements-dev.txt fastapi pydantic`, then `pytest`. The tests use a stub classifier, so they need neither PyTorch nor the weights. GitHub Actions runs them and builds the Docker image on each push.

**Limits:** this is a text-only classifier trained on Reddit post titles from Fakeddit. It scores language style, not factual accuracy. Satire headlines (for example, Onion-style text) are often scored as real because they read like news. It should not be used to decide whether a claim is true.

---

## Limitations

- **This is a style classifier, not a fact-checker.** It learns patterns in how headlines are written. It does not verify claims, and it can flag true but sensational headlines or miss well-written false ones.
- **Text data:** Fakeddit labels come from Reddit communities and can be noisy. Headlines are short, so results may not carry over to long articles or other platforms.
- **Image data:** CIFAKE images are 32x32 and generated by a single model (Stable Diffusion). The 97.66% score comes from a random hold-out split of CIFAKE's training folder, not the dataset's official test folder, and does not show how the model would perform on high-resolution images or other generators.
- **Not yet tested** on real social media posts or against adversarial inputs.
- **Text and image models are separate.** Combined verdicts require the planned fusion step.
- Not intended for automated content moderation or any decision that affects people without human review.

---

## Roadmap

- [ ] Train on a high-resolution image dataset
- [ ] Implement confidence-weighted fusion of text and image predictions
- [ ] Add image upload to the chatbot
- [ ] Validate on real social media posts
- [ ] Test adversarial robustness
- [ ] Publish a hosted demo (Hugging Face Spaces)

---

## Datasets

| Dataset | Use | Size | Source |
| --- | --- | --- | --- |
| Fakeddit | Text classification | 45,414 labeled Reddit posts | https://github.com/entitize/Fakeddit |
| CIFAKE | Image classification | 120,000 images (100,000 training-folder images used) | https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images |

Datasets are not included in this repository because of their size.

---

## Model Downloads

Large models are hosted on Google Drive.

| Model | Download |
| --- | --- |
| BERT text model | https://drive.google.com/file/d/1LDCPkeOLto4YC481aaW_nw4evSsiawxq/view?usp=sharing |
| EfficientNet image model | https://drive.google.com/file/d/1zkygAG0wrWfyZoxTNdQSs4pCmTaWtqtR/view?usp=sharing |
| Random Forest baseline (optional) | https://drive.google.com/file/d/18PErcIudGhEgnme8z9a1mmqDwodphFQz/view?usp=sharing |

The Linear SVM, Naive Bayes, and Logistic Regression baselines are already included in `models/text_models/`. After downloading, place each file in its `models/` subfolder.

---

## Reproducing the Results

- **Text pipeline:** run notebooks `01` to `04` in `notebooks/text_classification/`, then `03_BERT_Training.ipynb` for the BERT results.
- **Image pipeline:** run `notebooks/image_classification/image_classification.ipynb` (about 15 minutes on a T4 GPU).
- Plots and metric files are saved under `results/`.

---

## Academic Context

- **Course:** EAI6010, Applications of AI
- **Institution:** Northeastern University, College of Professional Studies
- **Term:** Fall 2025
- **Instructor:** Prof. Sergiy Shevchenko
- **Team:** Abhijit More, Kshama Upadhyay, Qiwei Guo

---

## Citation

```bibtex
@misc{truthlens2025,
  title  = {TruthLens AI: Fake News and AI-Generated Image Detection using BERT and EfficientNet},
  author = {More, Abhijit and Upadhyay, Kshama and Guo, Qiwei},
  year   = {2025},
  note   = {Course project, Northeastern University, EAI6010},
  url    = {https://github.com/Abhijit1407/TruthLens-AI}
}
```

---

## Acknowledgments

Fakeddit (Nakamura et al.), CIFAKE (Bird and Lotfi), PyTorch, Hugging Face Transformers, Gradio, and Google Colab.

## License

MIT License. See [LICENSE](LICENSE).

## Contact

Abhijit More: more.ab@northeastern.edu | [LinkedIn](https://www.linkedin.com/in/abhijitmore1407/) | [GitHub](https://github.com/Abhijit1407)
