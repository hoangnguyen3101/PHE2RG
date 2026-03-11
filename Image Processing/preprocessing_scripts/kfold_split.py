import os
import pandas as pd
from sklearn.model_selection import KFold

def create_kfold_splits(csv_path, output_dir, n_splits=10, shuffle=False, random_state=None):
    """Create k-fold splits for evaluation"""
    # Load your dataset
    df = pd.read_csv(csv_path)

    # Create output folder
    os.makedirs(output_dir, exist_ok=True)

    if random_state:
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    kf = KFold(n_splits=n_splits, shuffle=shuffle)

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(df)):
        fold_dir = os.path.join(output_dir, f"fold_{fold+1}_image")
        os.makedirs(fold_dir, exist_ok=True)

        # Test set
        test_df = df.iloc[test_idx].reset_index(drop=True)

        # Train + Validation set
        train_val_df = df.iloc[train_val_idx].reset_index(drop=True)

        # Split train/val sequentially (no random split)
        val_size = int(0.2 * len(train_val_df))  # 20% for validation

        val_df = train_val_df.iloc[:val_size].reset_index(drop=True)
        train_df = train_val_df.iloc[val_size:].reset_index(drop=True)

        # Save CSVs
        train_df.to_csv(os.path.join(fold_dir, "train.csv"), index=False)
        val_df.to_csv(os.path.join(fold_dir, "val.csv"), index=False)
        test_df.to_csv(os.path.join(fold_dir, "test.csv"), index=False)

        print(f"Fold {fold+1} saved.")