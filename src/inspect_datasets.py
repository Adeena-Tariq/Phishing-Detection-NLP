from pathlib import Path
import pandas as pd

DATA_FOLDER = Path("data/raw")

def inspect_files():
    files = [f for f in DATA_FOLDER.glob("**/*") if f.is_file()]
    
    if not files:
        print("\nNo dataset files found yet inside data/raw/ !")
        return

    for file_path in files:
        print("\n" + "=" * 60)
        print("FILE:", file_path)
        print("=" * 60)
        try:
            suffix = file_path.suffix.lower()
            if suffix == ".csv":
                df = pd.read_csv(file_path)
            elif suffix == ".tsv":
                df = pd.read_csv(file_path, sep="\t")
            elif suffix in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path)
            elif file_path.name == "SMSSpamCollection" or suffix == "":
                # UCI dataset format: tab-separated with no header
                df = pd.read_csv(file_path, sep="\t", header=None, names=["Label", "Message"])
            else:
                print("Found file, but format needs custom inspection.")
                continue
            
            print("Columns:", list(df.columns))
            print("Total Rows:", len(df))
            print("\nFirst 3 rows:")
            print(df.head(3))
        except Exception as e:
            print("Error reading file:", e)

if __name__ == "__main__":
    inspect_files()
