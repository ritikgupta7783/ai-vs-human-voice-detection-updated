# AI Voice Detection API

REST API for detecting whether a voice sample is AI-generated or Human across 5 languages: Tamil, English, Hindi, Malayalam, and Telugu.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Edit `.env` file to set your API key:

```
API_KEY=sk_test_123456789
```

### 3. Start the Server

```bash
python main.py
```

The API will be available at: `http://localhost:8000`

### 4. View API Documentation

Open your browser and visit:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 📝 API Usage

### Endpoint

```
POST http://localhost:8000/api/voice-detection
```

### Headers

```
Content-Type: application/json
x-api-key: sk_test_123456789
```

### Request Body

```json
{
  "language": "Tamil",
  "audioFormat": "mp3",
  "audioBase64": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU2LjM2LjEwMAAAAAAA..."
}
```

### Response (Success)

```json
{
  "status": "success",
  "language": "Tamil",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.91,
  "explanation": "Unnatural pitch consistency and robotic speech patterns detected"
}
```

### Response (Error)

```json
{
  "status": "error",
  "message": "Invalid API key or malformed request"
}
```

## 🧪 Testing

### Method 1: Python Test Script

```bash
python test_api.py
```

Make sure to update the `AUDIO_FILE` path in the script.

### Method 2: cURL Script

```bash
chmod +x curl_test.sh
./curl_test.sh
```

### Method 3: cURL Command

```bash
# Encode your audio file
AUDIO_BASE64=$(base64 -i "sample voice 1.mp3" | tr -d '\n')

# Make the request
curl -X POST http://localhost:8000/api/voice-detection \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk_test_123456789" \
  -d "{
    \"language\": \"English\",
    \"audioFormat\": \"mp3\",
    \"audioBase64\": \"$AUDIO_BASE64\"
  }"
```

### Method 4: Using Python Requests

```python
import requests
import base64

# Read and encode audio
with open("sample voice 1.mp3", "rb") as f:
    audio_base64 = base64.b64encode(f.read()).decode('utf-8')

# Make request
response = requests.post(
    "http://localhost:8000/api/voice-detection",
    headers={
        "Content-Type": "application/json",
        "x-api-key": "sk_test_123456789"
    },
    json={
        "language": "English",
        "audioFormat": "mp3",
        "audioBase64": audio_base64
    }
)

print(response.json())
```

## 📋 Supported Languages

- Tamil
- English
- Hindi
- Malayalam
- Telugu

## 🔑 API Authentication

All requests must include the `x-api-key` header with a valid API key. Requests without a valid key will be rejected with a 401 or 403 status code.

## 📊 Classification Types

- `AI_GENERATED` - Voice created using AI or synthetic systems
- `HUMAN` - Voice spoken by a real human

## 🛠️ Files

- `main.py` - FastAPI application
- `inference.py` - Voice detection model inference
- `test_api.py` - Python test script
- `curl_test.sh` - Bash test script
- `sample_request.json` - Example request format
- `requirements.txt` - Python dependencies
- `.env` - API key configuration

## ⚙️ Environment Variables

- `API_KEY` - Your secret API key (default: sk_test_123456789)

## 📈 Response Fields

| Field             | Description                   |
| ----------------- | ----------------------------- |
| `status`          | "success" or "error"          |
| `language`        | Language of the audio         |
| `classification`  | "AI_GENERATED" or "HUMAN"     |
| `confidenceScore` | Value between 0.0 and 1.0     |
| `explanation`     | Brief reason for the decision |

## 🚨 Error Codes

- `400` - Bad request (invalid input)
- `401` - Unauthorized (missing API key)
- `403` - Forbidden (invalid API key)
- `500` - Internal server error

## 📦 Dependencies

- FastAPI
- Uvicorn
- Pydantic
- python-dotenv
- NumPy
- Librosa
- Joblib
- SciPy
