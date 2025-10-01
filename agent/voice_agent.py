import os
from typing import AsyncGenerator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from elevenlabs.client import ElevenLabs
from elevenlabs import VoiceSettings
import io


class VoiceAgent:
    """
    Voice Agent that processes text input using Gemini via Langchain
    and converts the response to speech using ElevenLabs.
    """
    
    def __init__(self):
        """Initialize the Voice Agent with Gemini and ElevenLabs clients."""
        # Initialize Gemini LLM via Langchain
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",  # Using Gemini Flash
            temperature=0.7,
            google_api_key=os.getenv("GEMINI_API_KEY")
        )
        
        # Initialize ElevenLabs client
        self.elevenlabs_client = ElevenLabs(
            api_key=os.getenv("ELEVENLABS_API_KEY")
        )
        
        # Default voice ID (Rachel voice)
        self.voice_id = "21m00Tcm4TlvDq8ikWAM"
        
        # Conversation history
        self.conversation_history = []
        
        # System prompt for the agent
        self.system_prompt = """You are a helpful and friendly AI voice assistant. 
        You provide clear, concise, and engaging responses. 
        Keep your answers natural and conversational, as they will be spoken aloud.
        Avoid using special characters, markdown, or formatting that doesn't translate well to speech."""
    
    def add_to_history(self, role: str, content: str):
        """Add a message to conversation history."""
        self.conversation_history.append({"role": role, "content": content})
        
        # Keep only last 10 messages to avoid context overflow
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
    
    def get_messages_for_llm(self, user_input: str) -> list:
        """Prepare messages list for LLM including system prompt and history."""
        messages = [SystemMessage(content=self.system_prompt)]
        
        # Add conversation history
        for msg in self.conversation_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(SystemMessage(content=f"Assistant: {msg['content']}"))
        
        # Add current user input
        messages.append(HumanMessage(content=user_input))
        
        return messages
    
    async def process_text(self, user_input: str) -> str:
        """
        Process user input through Gemini LLM.
        
        Args:
            user_input: The text input from the user
            
        Returns:
            The generated response from Gemini
        """
        try:
            # Get messages with history
            messages = self.get_messages_for_llm(user_input)
            
            # Get response from Gemini
            response = await self.llm.ainvoke(messages)
            response_text = response.content
            
            # Add to conversation history
            self.add_to_history("user", user_input)
            self.add_to_history("assistant", response_text)
            
            return response_text
        
        except Exception as e:
            error_msg = f"Error processing text: {str(e)}"
            print(error_msg)
            return "I apologize, but I encountered an error processing your request."
    
    def text_to_speech(self, text: str) -> bytes:
        """
        Convert text to speech using ElevenLabs.
        
        Args:
            text: The text to convert to speech
            
        Returns:
            Audio bytes
        """
        try:
            # Generate audio using ElevenLabs
            audio = self.elevenlabs_client.text_to_speech.convert(
                text=text,
                voice_id=self.voice_id,
                model_id="eleven_turbo_v2_5",
                voice_settings=VoiceSettings(
                    stability=0.5,
                    similarity_boost=0.75,
                    style=0.0,
                    use_speaker_boost=True
                )
            )
            
            # Collect audio bytes
            audio_bytes = b""
            for chunk in audio:
                if isinstance(chunk, bytes):
                    audio_bytes += chunk
            
            return audio_bytes
        
        except Exception as e:
            error_msg = f"Error converting text to speech: {str(e)}"
            print(error_msg)
            return b""
    
    async def text_to_speech_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        """
        Convert text to speech using ElevenLabs with streaming.
        
        Args:
            text: The text to convert to speech
            
        Yields:
            Audio chunks as bytes
        """
        try:
            # Generate audio using ElevenLabs streaming
            audio_stream = self.elevenlabs_client.text_to_speech.stream(
                text=text,
                voice_id=self.voice_id,
                model_id="eleven_turbo_v2_5",
                voice_settings=VoiceSettings(
                    stability=0.5,
                    similarity_boost=0.75,
                    style=0.0,
                    use_speaker_boost=True
                )
            )
            
            # Stream audio chunks
            for chunk in audio_stream:
                if isinstance(chunk, bytes):
                    yield chunk
        
        except Exception as e:
            error_msg = f"Error streaming text to speech: {str(e)}"
            print(error_msg)
            yield b""
    
    async def process_and_speak(self, user_input: str) -> tuple[str, bytes]:
        """
        Process user input and convert response to speech.
        
        Args:
            user_input: The text input from the user
            
        Returns:
            Tuple of (response_text, audio_bytes)
        """
        # Get text response from Gemini
        response_text = await self.process_text(user_input)
        
        # Convert to speech
        audio_bytes = self.text_to_speech(response_text)
        
        return response_text, audio_bytes
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def set_voice(self, voice_id: str):
        """Change the voice used for text-to-speech."""
        self.voice_id = voice_id
    
    def set_system_prompt(self, prompt: str):
        """Update the system prompt for the agent."""
        self.system_prompt = prompt
