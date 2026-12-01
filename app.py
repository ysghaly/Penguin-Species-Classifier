from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Load the trained pipeline from the parent app/ directory
MODEL_PATH = Path(__file__).resolve().parent / "penguin_model.joblib"
model = joblib.load(MODEL_PATH)

FEATURE_COLS = [
    "island",
    "culmen_length_mm",
    "culmen_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex",
]
VALID_ISLANDS = ["Biscoe", "Dream", "Torgersen"]
VALID_SEXES = ["MALE", "FEMALE"]


def parse_and_predict(data: dict) -> tuple[str, dict[str, float]]:
    """Validate raw input mapping, run the joblib pipeline, and return prediction + probabilities."""
    island = str(data.get("island", "")).strip()
    if island not in VALID_ISLANDS:
        raise ValueError(f"island must be one of {VALID_ISLANDS}")

    raw_sex = data.get("sex", "")
    sex_str = "" if raw_sex is None else str(raw_sex).strip().upper()
    if sex_str == "":
        sex = np.nan  # Pipeline SimpleImputer handles missing sex
    elif sex_str in VALID_SEXES:
        sex = sex_str
    else:
        raise ValueError(f"sex must be one of {VALID_SEXES} or left blank")

    numeric_values = {}
    for col in [
        "culmen_length_mm",
        "culmen_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]:
        val = data.get(col)
        if val is None or str(val).strip() == "":
            raise ValueError(f"{col} is required")
        try:
            numeric_values[col] = float(val)
        except ValueError as exc:
            raise ValueError(f"{col} must be a valid number") from exc

    row = {
        "island": island,
        "culmen_length_mm": numeric_values["culmen_length_mm"],
        "culmen_depth_mm": numeric_values["culmen_depth_mm"],
        "flipper_length_mm": numeric_values["flipper_length_mm"],
        "body_mass_g": numeric_values["body_mass_g"],
        "sex": sex,
    }
    input_df = pd.DataFrame([row], columns=FEATURE_COLS)

    prediction = str(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0]
    probabilities = {
        str(cls): round(float(prob) * 100, 2)
        for cls, prob in zip(model.classes_, probs)
    }
    return prediction, probabilities


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        islands=VALID_ISLANDS,
        sexes=VALID_SEXES,
        form_data={},
    )


@app.route("/predict", methods=["POST"])
def predict():
    is_json = request.is_json
    payload = request.get_json(silent=True) if is_json else request.form.to_dict()

    try:
        prediction, probabilities = parse_and_predict(payload or {})
    except ValueError as err:
        if is_json:
            return jsonify({"error": str(err)}), 400
        return (
            render_template(
                "index.html",
                islands=VALID_ISLANDS,
                sexes=VALID_SEXES,
                form_data=payload or {},
                error=str(err),
            ),
            400,
        )

    if is_json:
        return jsonify({"prediction": prediction, "probabilities": probabilities})

    return render_template(
        "index.html",
        islands=VALID_ISLANDS,
        sexes=VALID_SEXES,
        form_data=payload or {},
        prediction=prediction,
        probabilities=probabilities,
    )


if __name__ == "__main__":
    app.run(debug=True)
