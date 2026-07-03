import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
FEATURE_NAMES_PATH = BASE_DIR / "feature_names.pkl"


def load_model():
    """Load the trained Random Forest model from disk."""
    return joblib.load(MODEL_PATH)


def load_feature_names():
    """Load the feature order used during model training."""
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    if hasattr(feature_names, "tolist"):
        return list(feature_names.tolist())
    return list(feature_names)


def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "please-change-this-secret")

    model = load_model()
    feature_order = load_feature_names()

    def parse_numeric(value, field_name, cast_type=float):
        """Validate and convert a form field to a numeric value."""
        if value is None or str(value).strip() == "":
            raise ValueError(f"{field_name} is required.")
        try:
            return cast_type(value)
        except ValueError:
            raise ValueError(f"Invalid value for {field_name}. Please provide a valid number.")

    def build_feature_dict(form_data):
        """Build a dictionary of feature values from the submitted form data."""
        return {
            "bedrooms": parse_numeric(form_data.get("bedrooms"), "Bedrooms", int),
            "bathrooms": parse_numeric(form_data.get("bathrooms"), "Bathrooms"),
            "floors": parse_numeric(form_data.get("floors"), "Floors"),
            "grade": parse_numeric(form_data.get("grade"), "Grade", int),
            "condition": parse_numeric(form_data.get("condition"), "Condition", int),
            "sqft_living": parse_numeric(form_data.get("sqft_living"), "Living Area"),
            "sqft_lot": parse_numeric(form_data.get("sqft_lot"), "Lot Size"),
            "sqft_above": parse_numeric(form_data.get("sqft_above"), "Above Ground Area"),
            "sqft_basement": parse_numeric(form_data.get("sqft_basement"), "Basement Area"),
            "sqft_living15": parse_numeric(form_data.get("sqft_living15"), "Nearby Living Area"),
            "sqft_lot15": parse_numeric(form_data.get("sqft_lot15"), "Nearby Lot Size"),
            "lat": parse_numeric(form_data.get("lat"), "Latitude"),
            "long": parse_numeric(form_data.get("long"), "Longitude"),
            "zipcode": parse_numeric(form_data.get("zipcode"), "Zipcode", int),
            "waterfront": parse_numeric(form_data.get("waterfront"), "Waterfront", int),
            "view": parse_numeric(form_data.get("view"), "View", int),
            "house_age": parse_numeric(form_data.get("house_age"), "House Age", int),
            "renovated": parse_numeric(form_data.get("renovated"), "Renovated", int),
            "sale_year": parse_numeric(form_data.get("sale_year"), "Sale Year", int),
            "sale_month": parse_numeric(form_data.get("sale_month"), "Sale Month", int),
            "has_basement": parse_numeric(form_data.get("has_basement"), "Basement", int),
        }

    @app.route("/", methods=["GET", "POST"])
    def index():
        """Render the home page and handle prediction requests."""
        prediction = None
        error_message = None
        form_data = {
            "bedrooms": "",
            "bathrooms": "",
            "floors": "",
            "grade": "",
            "condition": "",
            "sqft_living": "",
            "sqft_lot": "",
            "sqft_above": "",
            "sqft_basement": "",
            "sqft_living15": "",
            "sqft_lot15": "",
            "lat": "",
            "long": "",
            "zipcode": "",
            "waterfront": "",
            "view": "",
            "house_age": "",
            "renovated": "",
            "sale_year": "",
            "sale_month": "",
            "has_basement": "",
        }

        if request.method == "POST":
            form_data = request.form.to_dict()
            try:
                feature_values = build_feature_dict(request.form)
                ordered_values = [feature_values[name] for name in feature_order]
                prediction_input = pd.DataFrame([ordered_values], columns=feature_order)
                predicted_price = float(model.predict(prediction_input)[0])
                prediction = f"${predicted_price:,.2f}"
            except Exception as error:
                error_message = str(error)

        return render_template(
            "index.html",
            prediction=prediction,
            error_message=error_message,
            form_data=form_data,
        )

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000)
