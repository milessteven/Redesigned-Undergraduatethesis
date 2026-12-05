import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier

# Create Flask app
app = Flask(__name__)

# Directory to save uploaded CSV files
UPLOAD_FOLDER = 'uploaded_files'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # Create the folder if it doesn't exist

# Path to store accumulated CSV data
ACCUMULATED_CSV_PATH = 'accumulated_data.csv'

# Saved model files
MODEL_PATH = 'model_new.pkl'
SCALER_PATH = 'scaler_new.pkl'
FORECASTER_PATH = 'forecaster_new.pkl'

FEATURE_COLS = ['Temperature', 'Humidity', 'Light Intensity', 'Air Quality']

# Minimum number of (this hour -> next hour) examples needed to train the forecaster
MIN_FORECAST_PAIRS = 10


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def model_ready():
    """True if a trained classifier and scaler already exist."""
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)


def hour_features(hour):
    """Encode hour of day as a cycle so 23:00 and 00:00 are treated as close."""
    return [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]


def build_forecaster(df):
    """
    Train a regressor that learns, from the training data, how the sensor
    values change from one hour to the next.

    Preferred: uses Date + Time to build an hourly series and includes the
    hour of day as an input (light and temperature depend strongly on it).
    Fallback: if dates/times can't be parsed, uses consecutive rows in file order.
    Returns None if there isn't enough data.
    """
    data = df.copy()
    for col in FEATURE_COLS:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    # --- Preferred: time-aware hourly forecaster ---
    data['Timestamp'] = pd.to_datetime(
        data['Date'].astype(str).str.strip() + ' ' + data['Time'].astype(str).str.strip(),
        errors='coerce'
    )
    timed = data.dropna(subset=['Timestamp'] + FEATURE_COLS)

    if len(timed) >= MIN_FORECAST_PAIRS:
        # Average readings into hourly buckets (handles any logging interval and duplicate uploads)
        hourly = timed.set_index('Timestamp').sort_index()[FEATURE_COLS].resample('h').mean()
        next_hour = hourly.shift(-1).add_suffix('_next')
        pairs = pd.concat([hourly, next_hour], axis=1).dropna()  # drops gaps in the data

        if len(pairs) >= MIN_FORECAST_PAIRS:
            hours = pairs.index.hour.values
            X = np.column_stack([
                pairs[FEATURE_COLS].values,
                np.sin(2 * np.pi * hours / 24),
                np.cos(2 * np.pi * hours / 24),
            ])
            y = pairs[[c + '_next' for c in FEATURE_COLS]].values

            regressor = RandomForestRegressor(n_estimators=200, random_state=42)
            regressor.fit(X, y)
            return {'model': regressor, 'uses_hour': True}

    # --- Fallback: consecutive rows in file order ---
    rows = data.dropna(subset=FEATURE_COLS)[FEATURE_COLS].values
    if len(rows) > MIN_FORECAST_PAIRS:
        regressor = RandomForestRegressor(n_estimators=200, random_state=42)
        regressor.fit(rows[:-1], rows[1:])
        return {'model': regressor, 'uses_hour': False}

    return None


def load_forecaster():
    """Load the saved forecaster, building it from accumulated data if it's missing."""
    if os.path.exists(FORECASTER_PATH):
        with open(FORECASTER_PATH, 'rb') as f:
            return pickle.load(f)

    # Models trained before the forecaster existed: build it now from stored data
    if os.path.exists(ACCUMULATED_CSV_PATH):
        forecaster = build_forecaster(pd.read_csv(ACCUMULATED_CSV_PATH))
        with open(FORECASTER_PATH, 'wb') as f:
            pickle.dump(forecaster, f)
        return forecaster

    return None


def forecast_next(forecaster, current_values, hour):
    """Predict the next hour's sensor values from the current hour's values."""
    if forecaster['uses_hour']:
        x = np.append(current_values, hour_features(hour)).reshape(1, -1)
    else:
        x = np.asarray(current_values).reshape(1, -1)
    return forecaster['model'].predict(x)[0]


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.route('/')
def home():
    return render_template('upload.html')  # Page for uploading CSV


@app.route('/skip')
def skip_upload():
    """Let the user skip uploading a CSV and go straight to the prediction page."""
    if not model_ready():
        # No saved model, but previously uploaded data exists: train from it
        if os.path.exists(ACCUMULATED_CSV_PATH):
            retrain_model(pd.read_csv(ACCUMULATED_CSV_PATH))
        else:
            return ("No trained model is available yet. Please upload a weather CSV file at least once. "
                    f"<a href='{url_for('home')}'>Go back</a>")
    return redirect(url_for('deploy'))


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    if 'file' not in request.files:
        return "No file part"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # Save the uploaded file
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Read the uploaded CSV file
    df = pd.read_csv(file_path)

    # Ensure the uploaded CSV file has the correct columns
    required_columns = ['Date', 'Time', 'Temperature', 'Humidity', 'Light Intensity', 'Air Quality',
                        'Weather Condition', 'Air-quality Condition']
    if not all(column in df.columns for column in required_columns):
        return ("Error: CSV file must contain 'Date', 'Time', 'Temperature', 'Humidity', 'Light Intensity', "
                "'Air Quality', 'Weather Condition', 'Air-quality Condition' columns")

    # Append the new data to the accumulated CSV file
    if os.path.exists(ACCUMULATED_CSV_PATH):
        accumulated_df = pd.read_csv(ACCUMULATED_CSV_PATH)
        accumulated_df = pd.concat([accumulated_df, df], ignore_index=True)
    else:
        accumulated_df = df

    # Save the updated accumulated data
    accumulated_df.to_csv(ACCUMULATED_CSV_PATH, index=False)

    # Retrain the models with the accumulated data
    retrain_model(accumulated_df)

    return render_template('deploy.html')  # Redirect to the input page


def retrain_model(df):
    """Retrain the classifier and the hourly forecaster with the accumulated data."""
    X = df[FEATURE_COLS]
    y = df[['Weather Condition', 'Air-quality Condition']]

    # Split the dataset into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Instantiate and train the classifier
    model = MultiOutputClassifier(RandomForestClassifier())
    model.fit(X_train, y_train)

    # Train the forecaster that predicts next hour's sensor values
    forecaster = build_forecaster(df)

    # Save the new model, scaler and forecaster as pickle files
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    with open(FORECASTER_PATH, 'wb') as f:
        pickle.dump(forecaster, f)


# Page for inputting X variables
@app.route('/deploy')
def deploy():
    if not model_ready():
        return redirect(url_for('home'))
    return render_template('deploy.html')


@app.route('/result', methods=['POST'])
def result():
    if not model_ready():
        return redirect(url_for('home'))

    # Load the newly generated model, scaler and forecaster
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    forecaster = load_forecaster()

    # Capture the input values from the form
    temperature = float(request.form.get('a'))
    humidity = float(request.form.get('b'))
    lightintensity = float(request.form.get('c'))
    airquality = float(request.form.get('d'))

    # Prepare the features for prediction
    features = pd.DataFrame([[temperature, humidity, lightintensity, airquality]], columns=FEATURE_COLS)

    # Apply scaling
    features_scaled = scaler.transform(features)

    # Predict using the model
    prediction = model.predict(features_scaled)[0]
    weather_data = prediction[0]  # Weather Condition
    air_quality_data = prediction[1]  # Air-quality Condition

    # Forecast the next 24 hours from the trained data, starting from the input values
    predicted_conditions = []
    temperature_values = []
    humidity_values = []
    lightintensity_values = []
    airquality_values = []
    hour_labels = []  # clock time of each forecast hour, used as the chart labels

    current = np.array([temperature, humidity, lightintensity, airquality], dtype=float)
    hour = datetime.now().hour  # forecast starts from the current hour

    for i in range(24):
        # Predict next hour's values from this hour's values (learned from the training data).
        # If there wasn't enough data to train a forecaster, values are held at the input.
        if forecaster is not None:
            current = forecast_next(forecaster, current, hour)
        hour = (hour + 1) % 24
        hour_labels.append(f"{hour:02d}:00")

        temperature_value, humidity_value, lightintensity_value, airquality_value = (float(v) for v in current)

        # Update the features for each hour
        features_hourly = pd.DataFrame(
            [[temperature_value, humidity_value, lightintensity_value, airquality_value]],
            columns=FEATURE_COLS
        )
        features_hourly_scaled = scaler.transform(features_hourly)

        # Predict weather condition for each hour
        prediction_hourly = model.predict(features_hourly_scaled)[0]

        # Append the forecast values
        predicted_conditions.append(prediction_hourly)
        temperature_values.append(temperature_value)
        humidity_values.append(humidity_value)
        lightintensity_values.append(lightintensity_value)
        airquality_values.append(airquality_value)

    # Render the result template with context
    return render_template('result.html',
                           predicted_conditions=predicted_conditions,
                           temperature_values=temperature_values,
                           humidity_values=humidity_values,
                           lightintensity_values=lightintensity_values,
                           airquality_values=airquality_values,
                           hour_labels=hour_labels,
                           weather_data=weather_data,
                           air_quality_data=air_quality_data)


if __name__ == "__main__":
    app.run(debug=True)
