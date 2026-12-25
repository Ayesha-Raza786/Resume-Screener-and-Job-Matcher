"""Run once: split data/raw/Resume.csv into train, frozen test and demo batches."""
from sklearn.model_selection import train_test_split

from src.common import DATA, read_csv, text_key


def main():
    df = read_csv(DATA / "raw" / "Resume.csv").dropna()
    key = text_key(df["Resume_str"])
    df = df[(key != "") & ~key.duplicated()].copy()
    df["Category"] = df["Category"].str.strip().str.upper()

    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df["Category"])
    train, incoming = train_test_split(train, test_size=200, random_state=42,
                                       stratify=train["Category"])

    # Bad batch for the demo: real resumes with deliberately shuffled labels
    bad = train.sample(800, random_state=1).copy()
    bad["Category"] = bad["Category"].sample(frac=1, random_state=2).values
    bad["Resume_str"] += " relabelled"  # so it is not dropped as a duplicate

    for folder, name, part in [("base", "train", train), ("base", "test", test),
                               ("demo", "good_batch", incoming),
                               ("demo", "bad_batch", bad)]:
        (DATA / folder).mkdir(parents=True, exist_ok=True)
        part.to_csv(DATA / folder / f"{name}.csv", index=False)
        print(f"{folder}/{name}.csv: {len(part)} rows")


if __name__ == "__main__":
    main()