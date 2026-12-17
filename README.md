# ContextGuard

**Bilingual Phishing and Scam Message Detection**

ContextGuard is an NLP-based application that detects potentially suspicious messages written in **English and Roman Urdu**. It classifies messages as either *Legitimate* or *Suspicious* using machine learning and deep learning techniques.

The project combines traditional text-classification models with a TextCNN architecture and provides an interactive interface built with Streamlit.

## Overview

Phishing and scam messages often use misleading language to trick people into sharing sensitive information, clicking suspicious links, or making fraudulent transactions.

Detecting these messages becomes more challenging when they contain informal expressions, spelling variations, or a mixture of English and Roman Urdu.

ContextGuard addresses this problem through text preprocessing, feature extraction, and supervised classification.

## Features

- **Bilingual Detection:** Supports English and Roman Urdu messages.
- **Text Preprocessing:** Cleans and prepares messages for classification.
- **Multiple Models:** Implements three classification approaches for performance comparison.
- **Message Classification:** Predicts whether a message is legitimate or suspicious.
- **Prediction Confidence:** Displays the model's confidence in its prediction.
- **Model Comparison:** Presents comparative evaluation results.
- **Interactive Dashboard:** Provides a user-friendly Streamlit interface.

## Models Implemented

ContextGuard implements the following classification models:

| Model | Approach |
|---|---|
| Multinomial Naive Bayes | Traditional machine learning |
| Logistic Regression | Traditional machine learning |
| TextCNN | Deep learning |

### Best-Performing Model

**TextCNN achieved the best overall performance** among the three implemented models in the project's evaluation.

The comparative ranking was:

1. TextCNN
2. Multinomial Naive Bayes
3. Logistic Regression

TextCNN uses word embeddings and convolutional filters to learn patterns in message sequences and identify potentially suspicious content.

## Methodology

The system follows this pipeline:

1. **Dataset Preparation:** Collecting and preparing labelled message data.
2. **Text Preprocessing:** Lowercasing text, removing URLs and HTML content, handling punctuation, and normalizing whitespace.
3. **Feature Extraction:** Converting text into numerical representations using TF-IDF for traditional machine learning models.
4. **Model Training:** Training Naive Bayes, Logistic Regression, and TextCNN.
5. **Model Evaluation:** Comparing model performance using standard classification metrics.
6. **Prediction:** Classifying user-provided messages through the application.

### TextCNN Configuration

The implemented TextCNN model uses:

- Word-level vocabulary.
- Sequence length of 120 tokens.
- Padding and truncation.
- Convolutional kernel sizes of 2, 3, and 4.
- Adam optimizer.
- Batch size of 64.
- 6 training epochs.

## Dataset

The project uses a combined collection of labelled messages from multiple sources, including:

- A phishing message dataset containing English and Roman Urdu examples.
- An SMS dataset containing normal, promotional, and fraudulent messages.
- The UCI SMS Spam Collection.

The final project report documents the prepared dataset and its classification setup.

**Classification labels:**

- `Legitimate`
- `Suspicious`

The suspicious class is treated as the positive class during evaluation.

## Evaluation

The models are evaluated using standard classification metrics:

| Metric | percentage% |
|---|---|
| Accuracy | 98% |
| Precision | 98% |
| Recall | 94% |
| F1-Score | 96% |

TextCNN achieved the best overall results in the implemented comparison.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Scikit-learn | Traditional machine learning and TF-IDF |
| PyTorch | TextCNN implementation |
| NLTK | Natural Language Processing utilities |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Joblib | Model serialization |
| Streamlit | Interactive application |
| Plotly | Data visualization |

## Project Structure

```text
ContextGuard/
│
├── app/                  # Streamlit application
│
├── data/                 # Dataset files
│
├── models/               # Trained model files
│
├── notebooks/            # Experiments and analysis
│
├── results/              # Evaluation results and visualizations
│
├── src/                  # Source code and NLP modules
│
├── .gitignore
│
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ContextGuard
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app/<entry-file>.py
```

Replace `<entry-file>` with the actual Streamlit application filename.

## Application Preview

Screenshots of the ContextGuard dashboard and prediction interface can be added here.

```text
screenshots/
├── dashboard.png
└── prediction.png
```

## Limitations

- Predictions depend on the quality and coverage of the training data.
- Roman Urdu spelling variations can affect classification.
- A suspicious prediction does not guarantee that a message is fraudulent.
- The system is an academic prototype and should not replace professional security tools.

## Future Improvements

- Expand the dataset with more diverse English and Roman Urdu messages.
- Improve Roman Urdu normalization.
- Explore transformer-based language models.
- Improve generalization to previously unseen scam patterns.
- Extend the application with additional security-analysis capabilities.

## Contributors

**Amna Asim**  
**Adeena Tariq**

Developed as a Natural Language Processing Lab project, Fall 2026.

---

**ContextGuard — Detect suspicious messages before they deceive you.**
