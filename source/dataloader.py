import pandas as pd
import os

class DataLoader():
    def __init__(self, root='datasets', dataset_name='', way=5, shot=5, query_per_class=15):
        self.root = root
        self.dataset_name = dataset_name
        self.way = way
        self.shot = shot
        self.query_per_class = query_per_class

    def load(self):
        if not os.path.exists(os.path.join(self.root, self.dataset_name)):
            raise ValueError("the specified path does not exist.")
        if not os.path.exists(os.path.join(self.root, self.dataset_name + '.csv')):
            raise ValueError("the manifest for the dataset does not exist.")
        return pd.read_csv(os.path.join(self.root, self.dataset_name + '.csv'))

    def generate_episode(self, label_col="label"):
        df = self.load()
        rng = pd.Series(df[label_col].unique()).sample(n=self.way).tolist()
        supports, queries = [], []
        for cls in rng:
            cls_df = df[df[label_col] == cls]
            if len(cls_df) < self.shot + self.query_per_class:
                raise ValueError(f"Class {cls!r} needs {self.shot+self.query_per_class}, has {len(cls_df)}")
            picked = cls_df.sample(n=self.shot + self.query_per_class)
            supports.append(picked.iloc[:self.shot])
            queries.append(picked.iloc[self.shot:])
        return pd.concat(supports, ignore_index=True), pd.concat(queries, ignore_index=True)

