from sklearn.preprocessing import LabelEncoder
import pandas as pd


class LabelEncoderWrapper:
    def __init__(self, column: str = 'label'):
        self.column = column
        self.le = LabelEncoder()
        self.mappings = None  # dict: label -> int

    def fit_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit the encoder on this df and encode its label column."""
        df = df.copy()
        df[self.column] = self.le.fit_transform(df[self.column])
        self.mappings = dict(zip(self.le.classes_, self.le.transform(self.le.classes_)))
        return df[['image_path', self.column]]

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode another df using the already-fitted mapping."""
        if self.mappings is None:
            raise RuntimeError("Call fit_encode() first.")
        df = df.copy()
        df[self.column] = df[self.column].map(self.mappings)
        if df[self.column].isna().any():
            unknown = df.loc[df[self.column].isna(), self.column].unique().tolist()
            raise ValueError(f"Unknown labels not in mapping: {unknown}")
        df[self.column] = df[self.column].astype(int)
        return df[['image_path', self.column]]