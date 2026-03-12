from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import base64
import os
import tempfile
from typing import Optional
from inference import predict
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# API Configuration
API_KEY = os.getenv("API_KEY", "sk_test_123456789")

app = FastAPI(
    title="AI Voice Detection API",
    description="Detects whether a voice sample is AI-generated or Human",
    version="1.0.0"
)

# Supported languages
SUPPORTED_LANGUAGES = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]

# Request Model
class VoiceDetectionRequest(BaseModel):
    language: str = Field(..., description="Language of the audio: Tamil, English, Hindi, Malayalam, or Telugu")
    audioFormat: str = Field(..., description="Audio format (must be mp3)")
    audioBase64: str = Field(..., description="Base64-encoded MP3 audio file")

# Response Models
class VoiceDetectionResponse(BaseModel):
    status: str
    language: str
    classification: str
    confidenceScore: float
    explanation: str

class ErrorResponse(BaseModel):
    status: str
    message: str

# API Key Authentication
async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Verify the API key from request headers"""
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="API key is missing. Please provide 'x-api-key' in headers."
        )
    
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )
    
    return x_api_key

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "AI Voice Detection API",
        "version": "1.0.0",
        "supported_languages": SUPPORTED_LANGUAGES,
        "endpoints": {
            "POST /api/voice-detection": "Analyze voice audio for AI detection"
        }
    }

@app.post(
    "/api/voice-detection",
    response_model=VoiceDetectionResponse,
    responses={
        200: {"description": "Successful voice analysis"},
        400: {"description": "Bad request - invalid input"},
        401: {"description": "Unauthorized - missing API key"},
        403: {"description": "Forbidden - invalid API key"},
        500: {"description": "Internal server error"}
    }
)
async def detect_voice(
    request: VoiceDetectionRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    Analyze an audio file to detect if it's AI-generated or Human.
    
    - **language**: One of Tamil, English, Hindi, Malayalam, Telugu
    - **audioFormat**: Must be "mp3"
    - **audioBase64**: Base64-encoded MP3 audio file
    """
    
    try:
        # Validate language
        if request.language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Must be one of: {', '.join(SUPPORTED_LANGUAGES)}"
            )
        
        # Validate audio format
        if request.audioFormat.lower() != "mp3":
            raise HTTPException(
                status_code=400,
                detail="Only MP3 format is supported"
            )
        
        # Validate base64 audio
        if not request.audioBase64:
            raise HTTPException(
                status_code=400,
                detail="audioBase64 field cannot be empty"
            )
        
        # Decode base64 audio
        try:
            audio_data = base64.b64decode(request.audioBase64)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid base64 encoding: {str(e)}"
            )
        
        # Create temporary file to store audio
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name
        
        try:
            # Run inference
            result = predict(temp_file_path, return_dict=True)
            
            # Check for errors in inference
            if "error" in result:
                raise HTTPException(
                    status_code=500,
                    detail=result["error"]
                )
            
            # Build response
            response = VoiceDetectionResponse(
                status="success",
                language=request.language,
                classification=result["classification"],
                confidenceScore=round(result["confidence_score"], 2),
                explanation=result["explanation"]
            )
            print(response)
            return response
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom exception handler for HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Custom exception handler for general exceptions"""
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "An unexpected error occurred"
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
