from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify an SMS as spam or ham.")
    parser.add_argument("sms", nargs="?", help="Plain-text SMS to classify")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "sms_spam_pipeline.joblib",
        help="Path to the serialized pipeline",
    )
    return parser.parse_args()


def predict_sms(sms: object, model_path: Path) -> tuple[str, dict[str, float]]:
    if not isinstance(sms, str):
        raise TypeError("SMS input must be a string.")
    if not sms.strip():
        raise ValueError("SMS input cannot be empty.")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train.py first."
        )

    pipeline = joblib.load(model_path)
    prediction = pipeline.predict([sms])[0]
    probabilities = pipeline.predict_proba([sms])[0]
    probability_by_class = {
        str(label): round(float(probability), 6)
        for label, probability in zip(pipeline.classes_, probabilities)
    }
    return str(prediction), probability_by_class


def main() -> None:
    args = parse_args()

    if args.sms is None:
        if sys.stdin.isatty():
            raise SystemExit("Error: provide one SMS as a plain-text argument.")
        sms = sys.stdin.read().strip()
    elif isinstance(args.sms, str):
        sms = args.sms
    else:
        raise SystemExit("Error: SMS input must be a string.")

    try:
        prediction, probability_by_class = predict_sms(sms, args.model)
    except (TypeError, ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"prediction: {prediction}")
    print("probabilities:")
    for label in ("ham", "spam"):
        print(f"  {label}: {probability_by_class.get(label, 0.0):.6f}")


if __name__ == "__main__":
    main()
