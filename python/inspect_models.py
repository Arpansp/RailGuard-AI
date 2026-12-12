
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

files = [
    "railguard_abnormality_model.pkl",
    "railguard_ai_model.pkl"
]

for filename in files:

    path = MODEL_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not path.exists():
        print("File not found!")
        continue

    obj = joblib.load(path)

    print("Loaded object type:", type(obj).__name__)

    if isinstance(obj, dict):

        print("\nDictionary keys:", list(obj.keys()))

        for key, value in obj.items():

            print("\nKey:", repr(key))
            print("Value type:", type(value).__name__)

            if hasattr(value, "estimators_"):
                print("TREES:", len(value.estimators_))
                print("FEATURES:", value.n_features_in_)
                print("DEPTH:", value.max_depth)

            elif hasattr(value, "get_params"):
                print("Parameters:", value.get_params())

            elif isinstance(value, (list, tuple)):
                print("Value:", value[:10])

            else:
                print("Value:", repr(value)[:500])

    else:
        print("Object:", repr(obj)[:1000])

print("\nInspection completed.")
