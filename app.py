from flask import Flask, render_template, request
import pickle
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# CRITICAL: Import your model class (fixes pickle error)
from src.content_based import ContentBasedRecommender

app = Flask(__name__)

print("🔄 Loading model...")
model_path = Path("model/tfidf_model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)
print("✅ Model loaded! Ready for recommendations.")


# @app.route("/", methods=["GET", "POST"])
# def index():
#     recommendations = None
#     query = ""
#     error = None
#
#     if request.method == "POST":
#         query = request.form.get("restaurant", "").strip()
#         if query:
#             try:
#                 if hasattr(model, 'recommend'):
#                     recommendations = model.recommend(query, top_k=10)
#                 else:
#                     error = "Model recommend() not found. Run src/content_based.py first."
#             except Exception as e:
#                 error = f"Error: {str(e)}"
#
#     return render_template("home.html",
#                            recommendations=recommendations,
#                            query=query,
#                            error=error)


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None
    query = ""
    error = None

    if request.method == "POST":
        query = request.form.get("restaurant", "").strip()
        if query:
            try:
                if hasattr(model, 'recommend'):
                    recommendations = model.recommend(query, top_k=10)
                    if recommendations is not None:
                        recommendations['rate_display'] = recommendations['rate'].fillna('New')
                        recommendations['approx_cost'] = recommendations['approx_cost'].fillna(0).astype(int)
                else:
                    error = "Model recommend() not found."
            except Exception as e:
                error = f"Error: {str(e)}"

    return render_template("home.html",
                           recommendations=recommendations,
                           query=query,
                           error=error)


if __name__ == "__main__":
    print("🚀 Starting Flask app at http://localhost:5000")
    app.run(debug=True, port=5000, host='127.0.0.1')
