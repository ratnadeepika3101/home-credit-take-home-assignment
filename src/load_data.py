import pandas as pd
import numpy as np

RANDOM_SEED = 42

def load_and_sample(data_dir='data', sample_size=100_000):
    """
    Load application_train.csv and return a stratified sample.

    Args:
        data_dir: directory where data files are
        sample_size: number of rows to sample (default 100,000)

    Returns:
        df_sample: DataFrame with 100k rows, stratified by TARGET

    Strategy (null handling):
    - We're just loading raw data here, no null handling yet.
    - That happens in feature engineering.
    """
    print(f"Loading application_train.csv from {data_dir}...")
    df = pd.read_csv(f'{data_dir}/application_train.csv')
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Check class distribution
    print(f"\nClass distribution (full data):")
    print(df['TARGET'].value_counts())
    print(f"Class ratio: {df['TARGET'].mean():.2%} defaults")

    # Stratified sample: keep same ratio of 0s and 1s
    print(f"\nStratified sampling to {sample_size:,} rows...")
    df_sample = df.groupby('TARGET', group_keys=False).apply(
        lambda x: x.sample(frac=sample_size/len(df), random_state=RANDOM_SEED)
    ).reset_index(drop=True)

    # Shuffle so it's not all 0s then all 1s
    df_sample = df_sample.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"Sample: {len(df_sample):,} rows")
    print(f"\nClass distribution (sample):")
    print(df_sample['TARGET'].value_counts())
    print(f"Class ratio: {df_sample['TARGET'].mean():.2%} defaults")

    return df_sample

if __name__ == '__main__':
    df_sample = load_and_sample()
    print(f"\nFirst few rows:")
    print(df_sample.head())
    print(f"\nData types:")
    print(df_sample.dtypes)
