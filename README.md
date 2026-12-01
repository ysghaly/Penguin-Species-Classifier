# Penguin Species Classifier (Flask App)

A Flask web application and JSON API that predicts penguin species (**Adelie**, **Chinstrap**, or **Gentoo**) from physical measurements and habitat features using a trained scikit-learn `Pipeline` (`penguin_model.joblib`).

## Project Structure

```text
flask/
├── app.py                  # Flask server, input validation, and /predict endpoint
├── penguin_model.joblib    # Trained preprocessing + LogisticRegression pipeline
├── requirements.txt        # Pinned Python dependencies
├── README.md
├── templates/
│   └── index.html          # HTML input form and prediction results view
└── static/
    └── css/
        └── styles.css      # Page styling
```

## Model Overview

Trained on the Palmer Penguins dataset (`penguins_size.csv`, 342 cleaned rows) using an 80/20 stratified train/test split and 5-fold Stratified Cross-Validation:

- **Preprocessing (`ColumnTransformer`)**:
  - Numeric features (`culmen_length_mm`, `culmen_depth_mm`, `flipper_length_mm`, `body_mass_g`): `SimpleImputer(strategy='median')` → `StandardScaler()`
  - Categorical features (`island`, `sex`): `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`
- **Classifier**: `LogisticRegression(max_iter=1000)`
- **Performance**: `0.9909` 5-fold CV Macro-F1 (`0.9927` CV accuracy) and `1.0000` test accuracy / Macro-F1 on the 69-sample holdout test set.

## Setup & Running Locally

1. Navigate to the `flask` directory:
   ```bash
   cd ARTI-404/Activities/app/flask
   ```

2. (Optional) Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Versions are pinned to match the environment that serialized `penguin_model.joblib`.)*

4. Start the Flask app:
   ```bash
   python app.py
   ```

5. Open your browser to `http://127.0.0.1:5000`.

## Inputs

| Feature | Type | Allowed Values / Typical Range | Required |
| :--- | :--- | :--- | :---: |
| `island` | string | `Biscoe`, `Dream`, `Torgersen` | Yes |
| `culmen_length_mm` | float | ~`32.1` – `59.6` mm | Yes |
| `culmen_depth_mm` | float | ~`13.1` – `21.5` mm | Yes |
| `flipper_length_mm` | float | ~`172` – `231` mm | Yes |
| `body_mass_g` | float | ~`2700` – `6300` g | Yes |
| `sex` | string | `MALE`, `FEMALE`, or blank (`Unknown`) | No |

## Routes & API Usage

- **`GET /`** — Renders the HTML prediction form.
- **`POST /predict`** — Accepts either form-encoded data (renders HTML with predicted species and class probabilities) or JSON (`Content-Type: application/json`).

### JSON Example (curl)

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "island": "Biscoe",
    "culmen_length_mm": 46.5,
    "culmen_depth_mm": 14.5,
    "flipper_length_mm": 215,
    "body_mass_g": 5000,
    "sex": "MALE"
  }'
```

### Example JSON Response

```json
{
  "prediction": "Gentoo",
  "probabilities": {
    "Adelie": 0.01,
    "Chinstrap": 0.02,
    "Gentoo": 99.97
  }
}
```
