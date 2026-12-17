
from pathlib import Path
import pandas as pd

BASE = Path("data/raw")


def show_label_info(name, df, label_col, message_col):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("\nDataset shape:", df.shape)

    print("\nLabel counts:")
    print(df[label_col].value_counts(dropna=False))

    print("\nLabel percentages:")
    print(
        (df[label_col].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
    )

    print("\nExamples from each label:")

    for label in df[label_col].dropna().unique():
        print(f"\nLabel: {label}")

        examples = df.loc[
            df[label_col] == label, message_col
        ].head(3)

        for i, message in enumerate(examples, start=1):
            print(f"{i}. {message}")


def main():

    # Dataset A: Excel file
    path_a = BASE / "dataset_a" / "phishing_dataset_1000.xlsx"
    df_a = pd.read_excel(path_a)

    show_label_info(
        "DATASET A",
        df_a,
        "Labels",
        "Raw_text"
    )

    print("\nDataset A source types:")
    print(df_a["Source_Type"].value_counts(dropna=False))

    # Compare original and normalized text
    print("\nDataset A: Raw and normalized examples")

    for _, row in df_a.head(3).iterrows():
        print("\nOriginal:", row["Raw_text"])
        print("Normalized:", row["Normalized_text"])

    # Dataset B: CSV file
    path_b = BASE / "dataset_b" / "sms.csv"
    df_b = pd.read_csv(path_b)

    show_label_info(
        "DATASET B",
        df_b,
        "Label",
        "Messages"
    )

    # Dataset C: tab-separated SMS collection
    path_c = BASE / "dataset_c" / "SMSSpamCollection"

    # Check whether the file already contains column headers
    with open(path_c, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()

    first_parts = first_line.split("\t")

    if (
        len(first_parts) >= 2
        and first_parts[0].strip().lower() == "label"
        and first_parts[1].strip().lower() == "message"
    ):
        df_c = pd.read_csv(path_c, sep="\t")
    else:
        df_c = pd.read_csv(
            path_c,
            sep="\t",
            header=None,
            names=["Label", "Message"]
        )

    show_label_info(
        "DATASET C",
        df_c,
        "Label",
        "Message"
    )


if __name__ == "__main__":
    main()
