from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROCESSED = Path("data/processed")
MODELS = Path("models")
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LEN = 120
BATCH_SIZE = 64
EPOCHS = 6


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_combined_data():
    dfs = []
    for fname in ["dataset_a_processed.csv", "dataset_b_binary.csv", "dataset_c_processed.csv"]:
        path = PROCESSED / fname
        if path.exists():
            temp = pd.read_csv(path)
            text_col = "cleaned_message" if "cleaned_message" in temp.columns else "message"
            temp = temp[[text_col, "label"]].rename(columns={text_col: "text"})
            dfs.append(temp)

    master_df = pd.concat(dfs, ignore_index=True)
    master_df["text"] = master_df["text"].fillna("")
    master_df["label"] = master_df["label"].apply(
        lambda x: "legitimate" if str(x).strip().lower() == "legitimate" else "suspicious"
    )
    return master_df


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        self.sequences = [self._encode(t, vocab, max_len) for t in texts]
        self.labels = [1 if lbl == "suspicious" else 0 for lbl in labels]

    @staticmethod
    def _encode(text, vocab, max_len):
        tokens = str(text).lower().split()[:max_len]
        ids = [vocab.get(tok, vocab["<UNK>"]) for tok in tokens]
        if len(ids) < max_len:
            ids += [vocab["<PAD>"]] * (max_len - len(ids))
        return np.array(ids, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx]), torch.tensor(self.labels[idx], dtype=torch.float32)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, num_filters=100, kernel_sizes=(2, 3, 4), dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x):
        # x: (batch, seq_len) -> emb: (batch, seq_len, embed_dim) -> permute: (batch, embed_dim, seq_len)
        emb = self.embedding(x).permute(0, 2, 1)
        pooled = [torch.relu(conv(emb)).max(dim=2)[0] for conv in self.convs]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat).squeeze(1)


def build_vocab(train_texts, min_freq=2):
    counter = Counter()
    for text in train_texts:
        counter.update(str(text).lower().split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def train_textcnn(X_train_text, y_train, X_test_text, y_test, device):
    vocab = build_vocab(X_train_text, min_freq=2)
    train_ds = TextDataset(X_train_text, y_train, vocab)
    test_ds = TextDataset(X_test_text, y_test, vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TextCNN(vocab_size=len(vocab)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for _ in range(EPOCHS):
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            probs = torch.sigmoid(model(batch_x))
            preds.extend((probs.cpu().numpy() >= 0.5).astype(int))

    pred_labels = ["suspicious" if p == 1 else "legitimate" for p in preds]
    return pred_labels, model, vocab


def summarize_metrics(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label="suspicious", zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label="suspicious", zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label="suspicious", zero_division=0)
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred, labels=["legitimate", "suspicious"]))
    return {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}


def train_and_evaluate():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_combined_data()
    print(f"Loaded {len(df)} total rows.")
    print(df["label"].value_counts())

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=SEED, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # 1. Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_preds = nb_model.predict(X_test_tfidf)
    nb_summary = summarize_metrics("Naive Bayes", y_test, nb_preds)

    # 2. Logistic Regression
    lr_model = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_model.fit(X_train_tfidf, y_train)
    lr_preds = lr_model.predict(X_test_tfidf)
    lr_summary = summarize_metrics("Logistic Regression", y_test, lr_preds)

    # 3. TextCNN
    cnn_preds, cnn_model, vocab = train_textcnn(X_train_text, y_train, X_test_text, y_test, device)
    cnn_summary = summarize_metrics("TextCNN", y_test, cnn_preds)

    # Save comparison summary & best classical model + vectorizer for Streamlit
    summary_df = pd.DataFrame([nb_summary, lr_summary, cnn_summary])
    print("\n=== 3-Model Comparison Summary ===")
    print(summary_df.to_string(index=False))

    best_model = lr_model if lr_summary["Accuracy"] >= nb_summary["Accuracy"] else nb_model
    joblib.dump(best_model, MODELS / "best_model.pkl")
    joblib.dump(vectorizer, MODELS / "tfidf_vectorizer.pkl")
    torch.save({"model_state": cnn_model.state_dict(), "vocab": vocab}, MODELS / "textcnn_model.pt")
    print(f"\nSaved models and vectorizer to {MODELS}/")


if __name__ == "__main__":
    train_and_evaluate()
