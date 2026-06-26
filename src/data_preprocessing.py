import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)

    if "Id" in df.columns:
        df.drop("Id", axis=1, inplace=True)

    encoder = LabelEncoder()
    df["Species"] = encoder.fit_transform(df["Species"])

    X = df.drop("Species", axis=1)
    y = df["Species"]

    return X, y, encoder