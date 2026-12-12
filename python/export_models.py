
import joblib
import emlearn
import numpy as np

from pathlib import Path

# ============================================================
# RAILGUARD AI - RANDOM FOREST MODEL EXPORT
# ESP32-S3-N16R8
#
# Models:
# 1. Abnormality RandomForestClassifier
# 2. Distance RandomForestRegressor
#
# Output:
# firmware/abnormality_model.h
# firmware/distance_model.h
# ============================================================


# ---------------- PROJECT PATHS ----------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
FIRMWARE_DIR = ROOT / "firmware"

FIRMWARE_DIR.mkdir(exist_ok=True)


# ---------------- LOAD TRAINED MODELS ----------------

print("\n============================================")
print("RAILGUARD AI - MODEL EXPORT")
print("============================================")

classifier_data = joblib.load(
    MODEL_DIR / "railguard_abnormality_model.pkl"
)

regressor_data = joblib.load(
    MODEL_DIR / "railguard_ai_model.pkl"
)

classifier = classifier_data["model"]
regressor = regressor_data["model"]

classifier_features = classifier_data["features"]
regressor_features = regressor_data["features"]

print("\nModels loaded successfully.")

print("Classifier:", type(classifier).__name__)
print("Regressor:", type(regressor).__name__)

print("Classifier features:", classifier_features)
print("Regressor features:", regressor_features)


# ---------------- VERIFY MODEL CONFIGURATION ----------------

assert classifier.n_features_in_ == 7
assert regressor.n_features_in_ == 3

assert len(classifier_features) == 7
assert len(regressor_features) == 3

print("\nModel configuration verified.")


# ---------------- CONVERT CLASSIFIER ----------------

print("\n============================================")
print("CONVERTING ABNORMALITY CLASSIFIER")
print("============================================")

classifier_c = emlearn.convert(
    classifier,
    method="inline",
    dtype="float"
)

classifier_header = FIRMWARE_DIR / "abnormality_model.h"

classifier_c.save(
    file=str(classifier_header),
    name="abnormality_model"
)

print("Classifier header generated:")
print(classifier_header)


# ---------------- CONVERT REGRESSOR ----------------

print("\n============================================")
print("CONVERTING DISTANCE REGRESSOR")
print("============================================")

regressor_c = emlearn.convert(
    regressor,
    method="inline",
    dtype="float"
)

regressor_header = FIRMWARE_DIR / "distance_model.h"

regressor_c.save(
    file=str(regressor_header),
    name="distance_model"
)

print("Regressor header generated:")
print(regressor_header)


# ---------------- TEST DATA GENERATION ----------------

print("\n============================================")
print("MODEL PREDICTION VALIDATION")
print("============================================")

rng = np.random.default_rng(42)

classifier_X = rng.uniform(
    0.0, 1.0, size=(500, 7)
).astype(np.float32)

regressor_X = rng.uniform(
    0.0, 1.0, size=(500, 3)
).astype(np.float32)


# ---------------- CLASSIFIER PREDICTIONS ----------------

print("\nCLASSIFIER TEST")

original_class = classifier.predict(classifier_X)

converted_class = classifier_c.predict(classifier_X)

print("Original classes:", classifier.classes_)

print("\nFirst 20 original predictions:")
print(original_class[:20])

print("\nFirst 20 converted predictions:")
print(converted_class[:20])

print("\nOriginal prediction distribution:")
print(np.unique(original_class, return_counts=True))

print("\nConverted prediction distribution:")
print(np.unique(converted_class, return_counts=True))


# ---------------- CLASSIFIER LABEL MAPPING ----------------

# Determine whether emlearn returns integer class indices
# corresponding to the original sklearn class order.

classifier_pass = False

if np.issubdtype(
    np.asarray(converted_class).dtype,
    np.number
):
    mapped_predictions = []

    for prediction in converted_class:

        index = int(prediction)

        if (
            float(prediction) == index
            and 0 <= index < len(classifier.classes_)
        ):
            mapped_predictions.append(
                classifier.classes_[index]
            )
        else:
            mapped_predictions = []
            break

    if len(mapped_predictions) == len(converted_class):

        mapped_predictions = np.asarray(
            mapped_predictions
        )

        matches = np.sum(
            original_class == mapped_predictions
        )

        print("\nMapped classifier predictions:")
        print(mapped_predictions[:20])

        print(
            "\nMatching predictions:",
            matches,
            "/",
            len(original_class)
        )

        classifier_pass = (
            matches == len(original_class)
        )

else:

    matches = np.sum(
        original_class == converted_class
    )

    print(
        "\nDirect matching predictions:",
        matches,
        "/",
        len(original_class)
    )

    classifier_pass = (
        matches == len(original_class)
    )


# ---------------- REGRESSOR PREDICTIONS ----------------

print("\nREGRESSOR TEST")

original_distance = regressor.predict(regressor_X)

converted_distance = regressor_c.predict(regressor_X)

distance_error = np.abs(
    original_distance - converted_distance
)

distance_matches = np.isclose(
    original_distance,
    converted_distance,
    rtol=1e-4,
    atol=1e-5
)

distance_pass = np.all(distance_matches)

print("\nFirst 10 original predictions:")
print(original_distance[:10])

print("\nFirst 10 converted predictions:")
print(converted_distance[:10])

print("\nMaximum absolute error:")
print(np.max(distance_error))

print(
    "\nMatching predictions:",
    np.sum(distance_matches),
    "/",
    len(original_distance)
)


# ---------------- FINAL RESULTS ----------------

print("\n============================================")
print("FINAL EXPORT RESULTS")
print("============================================")

print(
    "ABNORMALITY CLASSIFIER:",
    "PASS" if classifier_pass else "CHECK REQUIRED"
)

print(
    "DISTANCE REGRESSOR:",
    "PASS" if distance_pass else "CHECK REQUIRED"
)

print("\nGenerated files:")

print("1.", classifier_header)
print("2.", regressor_header)

if classifier_pass and distance_pass:

    print("\nBOTH MODELS PASSED NUMERICAL VALIDATION.")

else:

    print("\nWARNING: DO NOT DEPLOY UNTIL VALIDATION IS RESOLVED.")

print("\nExport process completed.")
