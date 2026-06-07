# Fake News Detection Using BERT

This project focuses on detecting fake news using BERT (Bidirectional Encoder Representations from Transformers), a state-of-the-art language model developed by Google. The model has been fine-tuned on a combined dataset of general fake news and COVID-19 misinformation to classify news articles as either real or fake.

---

## Project Structure

Fake-News-Detection-BERT-Nafees/
│
├── notebooks/
│ ├── data preparation.ipynb # Preprocessing: cleaning text, splitting data
│ ├── train.ipynb # BERT model definition, training, evaluation
│ ├── capstone_data_new.csv # Combined preprocessed dataset
│ └── data/
│ ├── long_text_preprocessed_train.csv
│ ├── long_text_preprocessed_test.csv
│ ├── short_text_preprocessed_train.csv
│ ├── short_text_preprocessed_test.csv
│ ├── newdatasetwithcoviddata.csv
│ └── saved_weights.pt # Saved model weights
│
├── src/ # (Optional) Source files, model utils
├── requirements.txt # Python dependencies
├── README.md # This file

The dataset used in this project is a merged CSV file titled `newdatasetwithcoviddata.csv`. It combines multiple sources including:
- General fake/real news (e.g., Politifact, GossipCop)
- COVID-19 misinformation

The dataset contains two columns:
- `text` – the news headline or content
- `label` – `0` for real news, `1` for fake news

---

## Model Architecture & Training

- **Base Model:** BERT (bert-base-uncased)
- **Custom Architecture:** `BERT_Arch` (includes dense layers, dropout, ReLU, and LogSoftmax)
- **Epochs:** 5
- **Optimizer:** AdamW with learning rate `1e-5`
- **Loss Function:** Weighted `NLLLoss` to address class imbalance

---

## Evaluation Results

After training, the model was evaluated on 25,336 samples. Key metrics:

- **Accuracy:** ~90%
- **Precision (Fake):** 0.62
- **Recall (Fake):** 0.92
- **F1 Score (Fake):** 0.74
- **Matthews Corr Coef:** 0.70

### Threshold Tuning

Optimal threshold: `-0.108`

After tuning:
- Precision: 0.70
- Recall: 0.70
- Accuracy: 91%

---

## Visual Outputs

- **Confusion Matrix**
- **Precision-Recall Curve**
- **Classification Report**

These are visualized in the `train.ipynb` notebook using `matplotlib`.

---

