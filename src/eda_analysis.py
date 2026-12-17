from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROCESSED = Path("data/processed")
RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)

def run_eda():
    files = list(PROCESSED.glob("*.csv"))
    
    for file_path in files:
        print("\n" + "=" * 50)
        print(f"EDA REPORT FOR: {file_path.name}")
        print("=" * 50)
        
        df = pd.read_csv(file_path)
        
        # 1. Class Distribution
        print("\nClass Distribution:")
        print(df["label"].value_counts())
        
        # 2. Message Length Analysis
        df["message_length"] = df["message"].astype(str).apply(len)
        print("\nMessage Length Stats (Characters):")
        print(df["message_length"].describe()[["mean", "std", "min", "max"]])
        
        # 3. Plotting Class Distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x="label", palette="viridis")
        plt.title(f"Class Distribution - {file_path.name}")
        plt.xlabel("Label")
        plt.ylabel("Count")
        plt.tight_layout()
        
        # Save plot
        plot_path = RESULTS / f"eda_class_distribution_{file_path.stem}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved class distribution chart to results/{plot_path.name}")

if __name__ == "__main__":
    run_eda()
