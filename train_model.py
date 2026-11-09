import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.svm import LinearSVC


reviews = pd.read_csv(
    "data/train.csv",
    usecols=[
        "id",
        "summary",
        "reviewText",
        "Score",
        "album_mbid",
        "reviewerID",
        "genres",
    ],
).set_index("id")

# Combine the review summary and full text.
text = reviews["summary"].fillna("") + " " + reviews["reviewText"].fillna("")

# Keep text and metadata features together by review ID.
features = pd.DataFrame({
    "text": text,
    "album_mbid": reviews["album_mbid"],
    "reviewerID": reviews["reviewerID"],
    "genres": reviews["genres"].fillna(""),
})

# Only reviews with known ratings can be used for training and validation.
known = reviews["Score"].notna()
X = features.loc[known]
y = reviews.loc[known, "Score"].astype(int)

# Use the same validation split as previous experiments.
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Baseline that always predicts the most common rating.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_valid)

print(
    "Baseline macro F1:",
    f1_score(y_valid, baseline_predictions, average="macro"),
)

# Transform text, genres, album IDs, and reviewer IDs into model features.
feature_builder = ColumnTransformer(
    [
        (
            "text",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=5,
                max_features=40_000,
            ),
            "text",
        ),
        (
            "album",
            TargetEncoder(
                target_type="multiclass",
                smooth=20,
                cv=5,
                shuffle=True,
                random_state=42,
            ),
            ["album_mbid"],
        ),
        (
            "reviewer",
            TargetEncoder(
                target_type="multiclass",
                smooth=20,
                cv=5,
                shuffle=True,
                random_state=42,
            ),
            ["reviewerID"],
        ),
        (
            "genres",
            TfidfVectorizer(),
            "genres",
        ),
    ],
    transformer_weights={
        "album": 0.5,
        "reviewer": 0.5,
        "genres": 0.5,
    },
)

model = make_pipeline(
    feature_builder,
    LinearSVC(
        C=0.25,
        class_weight="balanced",
        random_state=42,
    ),
)

# Train on the training portion and evaluate on held-back reviews.
model.fit(X_train, y_train)
valid_predictions = model.predict(X_valid)

print(
    "Model macro F1:",
    f1_score(y_valid, valid_predictions, average="macro"),
)
print(
    classification_report(
        y_valid,
        valid_predictions,
        zero_division=0,
    )
)

# After choosing the model, uncomment this block to create a submission.
#
# model.fit(X, y)
# submission = pd.read_csv("data/sample_submission.csv")
# submission["Score"] = model.predict(
#     features.loc[submission["id"]]
# ).astype(int)
# submission.to_csv("submission.csv", index=False)
# print(f"Saved {len(submission):,} predictions to submission.csv")