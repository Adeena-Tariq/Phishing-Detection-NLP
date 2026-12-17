
from pathlib import Path
import pandas as pd
import re

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

PROCESSED.mkdir(parents=True, exist_ok=True)


def make_duplicate_key(text):
    """Create a key for detecting exact duplicates despite case/spacing."""
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_dataset(df, name):
    """Remove missing messages and handle duplicate/conflicting records."""

    initial_count = len(df)

    # Remove rows with missing messages or labels
    df = df.dropna(subset=["message", "label"]).copy()

    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    # Remove empty messages
    df = df[df["message"] != ""].copy()

    # Create duplicate detection key
    df["duplicate_key"] = df["message"].apply(make_duplicate_key)

    # Identify messages that have more than one label
    label_counts = df.groupby("duplicate_key")["label"].nunique()

    conflicting_keys = label_counts[label_counts > 1].index

    conflicting_count = df[
        df["duplicate_key"].isin(conflicting_keys)
    ].shape[0]

    # Exclude conflicting records because their correct label is unclear
    df = df[~df["duplicate_key"].isin(conflicting_keys)].copy()

    # Remove repeated messages with the same label
    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["duplicate_key"],
        keep="first"
    ).copy()

    duplicate_count = before_duplicates - len(df)

    df = df.drop(columns=["duplicate_key"])

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("Original rows:", initial_count)
    print("Conflicting-label rows excluded:", conflicting_count)
    print("Repeated rows removed:", duplicate_count)
    print("Final rows:", len(df))

    print("\nFinal label distribution:")
    print(df["label"].value_counts())

    return df


def main():

    # ------------------------------------------------
    # DATASET A: Primary phishing dataset
    # ------------------------------------------------

    path_a = RAW / "dataset_a" / "phishing_dataset_1000.xlsx"

    df_a = pd.read_excel(path_a)

    # Convert source labels to consistent strings
    df_a["Labels"] = df_a["Labels"].astype(str).str.strip()

    # Based on the supplied examples:
    # 0 = legitimate, 1 = suspicious
    mapping_a = {
        "0": "legitimate",
        "1": "suspicious"
    }

    df_a = df_a.rename(
        columns={
            "Raw_text": "message",
            "Labels": "original_label",
            "Source_Type": "source_type",
            "Normalized_text": "provided_normalized_text"
        }
    )

    df_a["label"] = df_a["original_label"].map(mapping_a)

    # Stop if unexpected labels appear
    if df_a["label"].isna().any():
        raise ValueError(
            "Unexpected labels found in Dataset A. "
            "Check the original label values."
        )

    df_a["dataset"] = "A"
    df_a["language"] = "English/Roman Urdu"

    df_a = df_a[
        [
            "message",
            "label",
            "dataset",
            "language",
            "source_type",
            "provided_normalized_text"
        ]
    ]

    df_a = prepare_dataset(df_a, "DATASET A")

    df_a.to_csv(
        PROCESSED / "dataset_a_processed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------------------
    # DATASET B: Additional comparison dataset
    # ------------------------------------------------

    path_b = RAW / "dataset_b" / "sms.csv"

    df_b = pd.read_csv(path_b)

    df_b = df_b.rename(
        columns={
            "Messages": "message",
            "Label": "original_label"
        }
    )

    df_b["original_label"] = (
        df_b["original_label"].astype(str).str.strip()
    )

    mapping_b = {
        "Normal": "legitimate",
        "fraud": "suspicious",
        "Promotional": "promotional"
    }

    df_b["label"] = df_b["original_label"].map(mapping_b)

    if df_b["label"].isna().any():
        raise ValueError(
            "Unexpected labels found in Dataset B. "
            "Check the original label values."
        )

    df_b["dataset"] = "B"
    df_b["language"] = "English/Roman Urdu or mixed"

    df_b = df_b[
        [
            "message",
            "label",
            "dataset",
            "language",
            "original_label"
        ]
    ]

    df_b = prepare_dataset(df_b, "DATASET B")

    # Save all three categories, including promotional messages
    df_b.to_csv(
        PROCESSED / "dataset_b_processed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Create a separate binary version for the phishing comparison
    df_b_binary = df_b[
        df_b["label"].isin(["legitimate", "suspicious"])
    ].copy()

    df_b_binary.to_csv(
        PROCESSED / "dataset_b_binary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset B binary version:")
    print(df_b_binary["label"].value_counts())
    print(
        "Promotional messages kept separately:",
        (df_b["label"] == "promotional").sum()
    )

    # ------------------------------------------------
    # DATASET C: English SMS spam benchmark
    # ------------------------------------------------

    path_c = RAW / "dataset_c" / "SMSSpamCollection"

    df_c = pd.read_csv(
        path_c,
        sep="\t",
        header=None,
        names=["original_label", "message"]
    )

    df_c["original_label"] = (
        df_c["original_label"].astype(str).str.strip().str.lower()
    )

    mapping_c = {
        "ham": "legitimate",
        "spam": "spam_benchmark"
    }

    df_c["label"] = df_c["original_label"].map(mapping_c)

    if df_c["label"].isna().any():
        raise ValueError(
            "Unexpected labels found in Dataset C. "
            "Check the original label values."
        )

    df_c["dataset"] = "C"
    df_c["language"] = "English"

    df_c = df_c[
        [
            "message",
            "label",
            "dataset",
            "language",
            "original_label"
        ]
    ]

    df_c = prepare_dataset(df_c, "DATASET C")

    df_c.to_csv(
        PROCESSED / "dataset_c_processed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print("\nFiles saved in:", PROCESSED.resolve())

    for file in PROCESSED.glob("*.csv"):
        print("-", file.name)


if __name__ == "__main__":
    main()
