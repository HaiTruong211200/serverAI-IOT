from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import os

app = Flask(__name__)

# --- CẤU HÌNH ---
# Sử dụng biến môi trường cho Port hoặc mặc định 5000
PORT = int(os.environ.get("PORT", 5000))
MODEL_PATH = 'irrigation_nn.h5'
SCALER_PATH = 'scaler_nn.pkl'

print("⏳ Đang khởi động AI Server...")

# Load Model và Scaler
try:
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Đã load Model và Scaler thành công!")
except Exception as e:
    print(f"LỖI: {e}")

@app.route('/', methods=['GET'])
def health_check():
    return "AI Server is running!", 200

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ép đọc JSON bất kể Content-Type
        data = request.get_json(force=True)
        
        temp = float(data['temp'])
        hum = float(data['hum'])
        soil = float(data['soil'])

        input_data = np.array([[temp, hum, soil]])
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled, verbose=0)
        score = float(prediction[0][0])

        return jsonify({
            'success': True,
            'score': score,
            'message': 'Prediction successful'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT)