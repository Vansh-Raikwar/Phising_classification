import os
from flask import Flask, request, render_template, jsonify, Response, send_from_directory
from flask_cors import CORS
import pandas as pd
from datetime import datetime

from src.pipeline.train_pipeline import TrainingPipeline
from src.pipeline.predict_pipeline import PredictionPipeline
from src.data_access.phishing_data import upload_training_data, clear_training_data, get_mongo_client, DB_NAME, TRAIN_COLLECTION, METRICS_COLLECTION, PRED_HISTORY_COLLECTION

app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html")

@app.route("/train", methods=["GET"])
def train_page():
    return render_template("train.html")

@app.route("/upload-data", methods=["GET"])
def upload_data_page():
    return render_template("upload_data.html")

@app.route("/dashboard", methods=["GET"])
def dashboard_page():
    return render_template("dashboard.html")

# --- API Endpoints ---

@app.route("/api/upload-data", methods=["POST"])
def api_upload_data():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        df = pd.read_csv(file)
        count = upload_training_data(df)
        client = get_mongo_client()
        total = client[DB_NAME][TRAIN_COLLECTION].count_documents({})
        return jsonify({
            "status": "success",
            "inserted_count": count,
            "total_in_collection": total,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/upload-data/clear", methods=["DELETE"])
def api_clear_data():
    try:
        deleted = clear_training_data()
        return jsonify({"status": "success", "deleted_count": deleted})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/data/stats", methods=["GET"])
def api_data_stats():
    try:
        client = get_mongo_client()
        coll = client[DB_NAME][TRAIN_COLLECTION]
        total = coll.count_documents({})
        phish = coll.count_documents({"Result": -1})
        legit = coll.count_documents({"Result": 1})
        return jsonify({
            "status": "success",
            "data": {
                "total_records": total,
                "phishing_count": phish,
                "legitimate_count": legit,
                "phishing_pct": round(phish / total * 100) if total > 0 else 0,
                "legitimate_pct": round(legit / total * 100) if total > 0 else 0
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/train/stream", methods=["GET"])
def api_train_stream():
    pipeline = TrainingPipeline()
    return Response(pipeline.run_pipeline_with_progress(), mimetype='text/event-stream')

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]

    try:
        pipeline = PredictionPipeline()
        detail = pipeline.run_pipeline(file)
        return jsonify({
            "status": "success",
            "total_records": detail.total_records,
            "phishing_count": detail.phishing_count,
            "legitimate_count": detail.legitimate_count,
            "download_file": os.path.basename(detail.prediction_file_path)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict/single", methods=["POST"])
def api_predict_single():
    data = request.json
    if not data:
        return jsonify({"error": "No JSON data provided"}), 400
    try:
        pipeline = PredictionPipeline()
        result = pipeline.predict_single(data)
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict/download/<filename>", methods=["GET"])
def download_predict(filename):
    directory = "/tmp/prediction_artifacts" if os.environ.get("VERCEL") else "prediction_artifacts"
    return send_from_directory(directory, filename, as_attachment=True)

@app.route("/api/health", methods=["GET"])
def api_health():
    try:
        client = get_mongo_client()
        client.admin.command('ping')
        mongo_status = "connected"
    except Exception:
        mongo_status = "disconnected"

    model_dir = "/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts"
    model_status = "loaded" if os.path.exists(os.path.join(model_dir, "model.pkl")) else "missing"
    return jsonify({"mongo": mongo_status, "model": model_status})

@app.route("/api/metrics/latest", methods=["GET"])
def api_metrics_latest():
    try:
        client = get_mongo_client()
        run = client[DB_NAME][METRICS_COLLECTION].find_one({}, sort=[("timestamp", -1)])
        if run:
            if "_id" in run: del run["_id"]
        return jsonify({"status": "success", "data": run})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/metrics/history", methods=["GET"])
def api_metrics_history():
    try:
        client = get_mongo_client()
        runs = list(client[DB_NAME][METRICS_COLLECTION].find({}, sort=[("timestamp", -1)]).limit(10))
        for r in runs:
            if "_id" in r: del r["_id"]
        return jsonify({"status": "success", "data": runs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predictions/recent", methods=["GET"])
def api_predictions_recent():
    try:
        client = get_mongo_client()
        runs = list(client[DB_NAME][PRED_HISTORY_COLLECTION].find({}, sort=[("timestamp", -1)]).limit(10))
        for r in runs:
            if "_id" in r: del r["_id"]
        return jsonify({"status": "success", "data": runs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
