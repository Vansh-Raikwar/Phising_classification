# Phishing Website Classification

A complete End-to-End Machine Learning project to classify websites as phishing or legitimate. This project features a Flask-based web application with functionalities for data ingestion, model training, and prediction. It utilizes LightGBM for classification and MongoDB for data storage and tracking.

## Features
- **Data Ingestion**: Upload training datasets directly through the web interface.
- **Model Training**: Train the model dynamically with a streaming progress interface.
- **Prediction**: Support for both bulk prediction via CSV uploads and single prediction via JSON API.
- **Dashboard**: Track training metrics, historical runs, and recent predictions.
- **Database Integration**: MongoDB for storing training data, metrics, and prediction history.

## Technologies Used
- **Backend Framework**: Flask, Waitress/Gunicorn
- **Machine Learning**: scikit-learn, LightGBM, imbalanced-learn
- **Data Processing**: pandas, numpy
- **Database**: MongoDB (PyMongo)
- **Frontend**: HTML, CSS, JavaScript (Vanilla, Fetch API)

## Project Structure
```text
phising_classifier/
├── artifacts/             # Stored models and preprocessors
├── config/                # Configuration files (e.g., database schemas)
├── logs/                  # Application and training logs
├── prediction_artifacts/  # Output files from bulk prediction
├── src/
│   ├── components/        # Data ingestion, model trainer, data transformation
│   ├── data_access/       # MongoDB interaction scripts
│   ├── pipeline/          # Training and prediction pipelines
│   ├── utils/             # Helper functions and utilities
│   ├── exception.py       # Custom exception handling
│   └── logger.py          # Custom logging setup
├── static/                # CSS, JS, and image assets
├── templates/             # HTML templates (index, train, predict, dashboard)
├── tests/                 # Unit and integration tests
├── .env                   # Environment variables (MongoDB URI)
├── app.py                 # Main Flask application entry point
└── requirements.txt       # Python dependencies
```

## Setup and Installation

### 1. Prerequisites
- Python 3.8 or higher
- MongoDB Atlas account or local MongoDB instance

### 2. Clone the Repository
```bash
git clone https://github.com/Vansh-Raikwar/Phising_classification.git
cd Phising_classification
```

### 3. Create Virtual Environment and Install Dependencies
```bash
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Environment Variables
Create a `.env` file in the root directory and add your MongoDB connection URI:
```env
MONGO_DB_URL=your_mongodb_connection_string
```

### 5. Run the Application
Start the Flask development server:
```bash
python app.py
```
The application will be accessible at `http://127.0.0.1:5000`.

## API Endpoints Overview

- `GET /` - Home page
- `GET /train` - Model training interface
- `GET /predict` - Prediction interface
- `GET /upload-data` - Interface for uploading new training data
- `GET /dashboard` - Analytics and metrics dashboard

### Core APIs
- `POST /api/upload-data` - Upload a CSV for training.
- `GET /api/train/stream` - Trigger training and stream progress.
- `POST /api/predict` - Upload a CSV for bulk prediction.
- `POST /api/predict/single` - Provide JSON data for a single prediction.

## License
This project is open-source and available under the MIT License.
