from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from .corpus import DATA


@lru_cache(maxsize=1)
def train():
    frame = pd.read_csv(DATA / "tickets.csv").query("split == 'train'")
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            ),
        ]
    )
    model = make_pipeline(features, LogisticRegression(C=4, max_iter=500, random_state=17))
    return model.fit(frame.message, frame.intent)


def predict(message):
    model = train()
    scores = model.predict_proba([message])[0]
    best, second = scores.argsort()[-2:][::-1]
    return {
        "intent": str(model.classes_[best]),
        "confidence": round(float(scores[best]), 6),
        "margin": round(float(scores[best] - scores[second]), 6),
    }
