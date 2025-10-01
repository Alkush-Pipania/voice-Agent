from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import os
from dotenv import load_dotenv
from agent.voice_agent import VoiceAgent
import io

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="ElevenLabs Voice Agent API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Voice Agent
voice_agent = VoiceAgent()


# Request/Response Models
class TextInput(BaseModel):
    text: str
    stream_audio: Optional[bool] = False


class VoiceConfig(BaseModel):
    voice_id: Optional[str] = None
    system_prompt: Optional[str] = None


class ProcessResponse(BaseModel):
    response_text: str
    audio_available: bool


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "ElevenLabs Voice Agent API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "process": "/api/process",
            "process_stream": "/api/process-stream",
            "clear": "/api/clear-history",
            "config": "/api/config"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "gemini_api_configured": bool(os.getenv("GEMINI_API_KEY")),
        "elevenlabs_api_configured": bool(os.getenv("ELEVENLABS_API_KEY"))
    }


@app.post("/api/process", response_model=ProcessResponse)
async def process_text(input_data: TextInput):
    """
    Process text input and return response with audio.
    
    Args:
        input_data: TextInput containing the user's text
        
    Returns:
        ProcessResponse with text response and audio availability
    """
    try:
        if not input_data.text or not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Text input is required")
        
        # Process text and get audio
        response_text, audio_bytes = await voice_agent.process_and_speak(input_data.text)
        
        return ProcessResponse(
            response_text=response_text,
            audio_available=len(audio_bytes) > 0
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.post("/api/process-stream")
async def process_text_stream(input_data: TextInput):
    """
    Process text input and stream audio response.
    
    Args:
        input_data: TextInput containing the user's text
        
    Returns:
        Streaming audio response
    """
    try:
        if not input_data.text or not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Text input is required")
        
        # Get text response first
        response_text = await voice_agent.process_text(input_data.text)
        
        # Encode response text to base64 to safely pass in header
        import base64
        encoded_text = base64.b64encode(response_text.encode('utf-8')).decode('ascii')
        
        # Stream audio response
        async def audio_generator():
            async for chunk in voice_agent.text_to_speech_stream(response_text):
                yield chunk
        
        return StreamingResponse(
            audio_generator(),
            media_type="audio/mpeg",
            headers={
                "X-Response-Text": encoded_text,
                "Access-Control-Expose-Headers": "X-Response-Text"
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.post("/api/get-audio")
async def get_audio(input_data: TextInput):
    """
    Get audio for the processed text (use after /api/process).
    
    Args:
        input_data: TextInput containing the text to convert to audio
        
    Returns:
        Audio file as streaming response
    """
    try:
        if not input_data.text or not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Text input is required")
        
        # Convert text to speech
        audio_bytes = voice_agent.text_to_speech(input_data.text)
        
        if not audio_bytes:
            raise HTTPException(status_code=500, detail="Failed to generate audio")
        
        # Return audio as streaming response
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/mpeg"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating audio: {str(e)}")


@app.post("/api/clear-history")
async def clear_history():
    """
    Clear conversation history.
    
    Returns:
        Success message
    """
    try:
        voice_agent.clear_history()
        return {"message": "Conversation history cleared successfully"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing history: {str(e)}")


@app.post("/api/config")
async def update_config(config: VoiceConfig):
    """
    Update voice agent configuration.
    
    Args:
        config: VoiceConfig with optional voice_id and system_prompt
        
    Returns:
        Success message with updated config
    """
    try:
        updated = {}
        
        if config.voice_id:
            voice_agent.set_voice(config.voice_id)
            updated["voice_id"] = config.voice_id
        
        if config.system_prompt:
            voice_agent.set_system_prompt(config.system_prompt)
            updated["system_prompt"] = config.system_prompt
        
        return {
            "message": "Configuration updated successfully",
            "updated": updated
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating config: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)