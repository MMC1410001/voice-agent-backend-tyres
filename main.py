from dotenv import load_dotenv
import os
import uuid
import logging
import yaml
import asyncio
from typing import List, Dict, Any
from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.agents import BackgroundAudioPlayer, AudioConfig, BuiltinAudioClip
from livekit.agents import JobContext, WorkerOptions, cli, RoomInputOptions
from livekit.agents.llm import function_tool
from livekit.plugins import (
    openai,
    cartesia,
    deepgram,
    silero,
    google
)
from livekit.plugins import noise_cancellation
from flask import Flask, jsonify, request, make_response
from flask_cors import CORS 
from livekit import api
# KNOWLEDGE BASE IMPORTS COMMENTED OUT - Using prompt.yaml for all information instead
# from qdrant_client import QdrantClient
# from qdrant_client.models import Filter, FieldCondition, MatchText, SearchParams
# import openai as openai_client

load_dotenv()

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# Silence all other libraries
for name in logging.root.manager.loggerDict.keys():
    if name != "acmetyres-assistant":
        logging.getLogger(name).setLevel(logging.WARNING)

# Your app logger
logger = logging.getLogger("acmetyres-assistant")
logger.setLevel(logging.INFO)

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# ----------------- Knowledge Base Configuration -----------------
# KNOWLEDGE BASE CODE COMMENTED OUT - Using prompt.yaml for all information instead
# QDRANT_COLLECTION = "acmetyres"  # Collection name for knowledge base
# QDRANT_URL = os.getenv("QDRANT_URL")  # Qdrant server URL

# Initialize Qdrant client for vector database
# _qdrant_client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else None

# Initialize OpenAI client for embeddings
# openai_client.api_key = os.getenv("OPENAI_API_KEY")

# def _get_query_embedding(text: str) -> List[float]:
#     """
#     Generate vector embedding using OpenAI (must match ingestion model).
#     
#     Args:
#         text: Input text to embed
#         
#     Returns:
#         List of float values representing the embedding vector
#     """
#     if not openai_client.api_key:
#         logger.warning("OpenAI API key not set. Embeddings will fail.")
#         return []
#     
#     try:
#         resp = openai_client.embeddings.create(
#             input=text,
#             model="text-embedding-3-small"
#         )
#         return resp.data[0].embedding
#     except Exception as e:
#         logger.error(f"Error generating embedding: {e}")
#         return []

# @function_tool()
# async def retrieve_info(query: str) -> str:
#     """
#     Search Acmetyress knowledge base for accurate information about services, fleet, pricing, and company details.
#     
#     Use this function when you need factual information about:
#     - Acmetyress services (airport transfers, hourly service, full-day service, city-to-city, event transport)
#     - Vehicle fleet information (types, capacity, features)
#     - Company information (contact details, headquarters, mission)
#     - Pricing and booking information
#     - Service features and benefits
#     
#     This function uses HNSW semantic search to find the most relevant information from Acmetyress documentation.
#     Always use this function instead of guessing or using general knowledge for Acmetyress-specific information.
#     
#     Args:
#         query: User's question or topic to search in knowledge base (e.g., "airport transfer features", "luxury fleet vehicles", "contact information")
#         
#     Returns:
#         Retrieved information from knowledge base or error message if not found
#     """
#     if not _qdrant_client:
#         logger.error("[Qdrant KB] Qdrant client not initialized")
#         return "Knowledge base is not available. Please configure QDRANT_URL."
#     
#     try:
#         logger.info(f"[Qdrant KB] Retrieving info for query: {query}")
#         
#         # Step 1: Try exact text match first (fast retrieval)
#         points, _ = await asyncio.to_thread(
#             _qdrant_client.scroll,
#             collection_name=QDRANT_COLLECTION,
#             scroll_filter=Filter(
#                 must=[FieldCondition(key="text", match=MatchText(text=query))]
#             ),
#             limit=1,
#         )
#         
#         if points:
#             # Return exact match if found
#             exact = points[0].payload.get("text", "").strip()
#             if exact:
#                 logger.info("[Qdrant KB] Found exact match in knowledge base")
#                 return f"{exact}\n\nSource: documents (exact match)"
#
#         # Step 2: Generate embedding for semantic search
#         query_vec = await asyncio.to_thread(_get_query_embedding, query)
#         
#         if not query_vec:
#             logger.warning("[Qdrant KB] Failed to generate embedding")
#             return "Unable to process query. Please try again."
#
#         # Step 3: Semantic search using HNSW (Hierarchical Navigable Small World)
#         # HNSW is a graph-based approximate nearest neighbor search algorithm
#         # that provides fast and accurate similarity search in high-dimensional spaces
#         results = await asyncio.to_thread(
#             _qdrant_client.search,
#             collection_name=QDRANT_COLLECTION,
#             query_vector=query_vec,
#             limit=3,  # Top 3 most relevant results
#             search_params=SearchParams(
#                 hnsw_ef=128,  # HNSW parameter: higher = more accurate but slower
#                 exact=False  # Use approximate search for speed
#             ),
#         )
#
#         if not results:
#             logger.info("[Qdrant KB] No relevant results found in knowledge base")
#             return "No relevant results found in the knowledge base."
#
#         # Extract text from results
#         snippets = []
#         for r in results:
#             txt = (r.payload or {}).get("text")
#             if txt:
#                 snippets.append(txt.strip())
#         
#         if not snippets:
#             return "No relevant results found in the knowledge base."
#
#         # Combine results and truncate to reasonable length
#         combined = "\n---\n".join(snippets)
#         logger.info(f"[Qdrant KB] Found {len(snippets)} semantic matches using HNSW")
#         
#         return f"{combined[:1200]}\n\nSource: documents (semantic HNSW)"  # Truncate to 1200 chars
#     
#     except Exception as e:
#         logger.error(f"[Qdrant KB] Error retrieving information: {e}", exc_info=True)
#         return f"Error retrieving information: {e}"

# async def should_use_knowledge_base(query: str) -> bool:
#     """
#     Classify if query needs KB using GPT-4o-mini.
#     
#     This intelligent classifier determines whether a user query requires
#     searching the knowledge base or can be answered with general knowledge.
#     
#     Args:
#         query: User query to classify
#         
#     Returns:
#         True if query needs KB search, False otherwise
#     """
#     if not openai_client.api_key:
#         logger.warning("[KB Classifier] OpenAI API key not set. Defaulting to KB search.")
#         return True
#     
#     try:
#         logger.info(f"[KB Classifier] 🔍 Analyzing query: '{query}'")
#         
#         response = await asyncio.to_thread(
#             openai_client.chat.completions.create,
#             model="gpt-4o-mini",
#             messages=[
#                 {
#                     "role": "system",
#                     "content": """You are a query classifier for Acmetyress AI assistant.
#
# Your job: Determine if the user's query requires searching the knowledge base for Acmetyress-specific information.
#
# **Search KB (Reply "YES") when query is about:**
# - Acmetyress services (airport transfers, hourly service, full-day service, city-to-city, event transport)
# - Vehicle fleet information (types, capacity, features, specifications)
# - Service details (features, benefits, pricing, availability)
# - Company information (contact details, headquarters, mission, about Acmetyress)
# - Booking and reservation inquiries
# - Specific questions about Acmetyress services or vehicles
# - Comparisons between services or vehicle types
# - Pricing information
# - Service policies and procedures
#
# **Don't search KB (Reply "NO") when query is:**
# - Greetings (Hello, Hi, Good morning, مرحبا)
# - Thanks/Acknowledgments (Thank you, Okay, Sure, شكراً)
# - Clarifications (Can you repeat? What did you say? ماذا قلت؟)
# - Casual chat (How are you? Nice talking to you)
# - Language switching requests
# - Very short responses (Yes, No, Hmm, نعم, لا)
# - General conversation not related to Acmetyress services
#
# **IMPORTANT:** 
# - Reply ONLY with "YES" or "NO" (nothing else)
# - Works for both English and Arabic queries
# - When uncertain, prefer "YES" (better to search than miss info)
# - Focus on Acmetyress-specific information needs
#
# Examples:
# "What services does Acmetyress offer?" → YES
# "Tell me about your airport transfer service" → YES
# "What vehicles are in your fleet?" → YES
# "What is your contact information?" → YES
# "How much does hourly service cost?" → YES
# "What are the features of full-day service?" → YES
# "Hello, how are you?" → NO
# "Thank you so much" → NO
# "Can you repeat that?" → NO
# "Okay" → NO
# "شكراً" → NO"""
#                 },
#                 {
#                     "role": "user",
#                     "content": query
#                 }
#             ],
#             temperature=0.1,
#             max_tokens=5,
#             timeout=5.0
#         )
#         
#         answer = response.choices[0].message.content.strip().upper()
#         needs_kb = (answer == "YES")
#         
#         if needs_kb:
#             logger.info(f"[KB Classifier] ✅ NEEDS KB - Will search knowledge base")
#         else:
#             logger.info(f"[KB Classifier] ❌ NO KB NEEDED - Using general knowledge")
#         
#         return needs_kb
#         
#     except asyncio.TimeoutError:
#         logger.warning(f"[KB Classifier] ⏱️ TIMEOUT - Defaulting to KB search for safety")
#         return True
#         
#     except Exception as e:
#         logger.warning(f"[KB Classifier] ⚠️ ERROR: {e} - Defaulting to KB search for safety")
#         return True

# ----------------- Load Prompt from YAML -----------------
def load_prompt_from_yaml(file_path="prompt.yaml"):
    """Load the assistant prompt from a YAML file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config.get('prompt', '')
    except FileNotFoundError:
        logger.error(f"Prompt file '{file_path}' not found. Using default prompt.")
        return "You are a helpful assistant for Acmetyress, a premium chauffeur service provider in Saudi Arabia."
    except Exception as e:
        logger.error(f"Error loading prompt from YAML: {e}")
        return "You are a helpful assistant for Acmetyress, a premium chauffeur service provider in Saudi Arabia."

# Load the prompt
ASSISTANT_PROMPT = load_prompt_from_yaml()
logger.info("Prompt loaded successfully from prompt.yaml")

# ---------------- Flask app for token generation ----------------
flask_app = Flask(__name__)
CORS(flask_app, resources={r"*": {"origins": "*"}})

@flask_app.route('/getToken', methods=['GET', 'OPTIONS'])
def get_token():
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET,OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        return response

    identity = request.args.get('identity', f"user-{uuid.uuid4()}")
    name = request.args.get('name', "User")
    room_name = request.args.get('room')
    if not room_name:
        room_name = f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    response = jsonify({
        "room": room_name,
        "token": jwt
    })
    response.headers['Access-Control-Allow-Origin'] = '*'
    return response

LANGUAGE_SETTINGS = {
    "english": {
        "tts": google.TTS(
            voice_name="en-US-Neural2-C",
            language="en-US",
        ),
        "prompt": "You are a helpful assistant that speaks English."
    },
    "arabic": {
        "tts": google.TTS(
            voice_name="ar-XA-Chirp3-HD-Erinome",
            language="ar-XA",
        ),
        "prompt": "You are a helpful assistant that speaks Arabic fluently."
    }
}

class Assistant(Agent):
    def __init__(self, language="english") -> None:
        # Initialize agent - Using prompt.yaml for all information (includes all Acmetyress company info)
        # KNOWLEDGE BASE TOOL COMMENTED OUT - Using prompt.yaml for all information instead
        super().__init__(
            instructions=ASSISTANT_PROMPT,  # Use comprehensive prompt from prompt.yaml
            # tools=[retrieve_info]  # Register the KB function tool - COMMENTED OUT
        )
        self.language = language

    async def handle_language_switch(self, text: str, session: AgentSession):
        text_lower = text.lower()
        if "arabic" in text_lower:
            target = "arabic"
        elif "english" in text_lower:
            target = "english"
        else:
            return  # no change
        if target == self.language:
            return  # already that language
        # update language
        self.language = target
        # update agent prompt - Keep using ASSISTANT_PROMPT (it contains all Acmetyress info)
        # The prompt.yaml already handles both Arabic and English
        self.instructions = ASSISTANT_PROMPT
        # update session TTS
        session.tts = LANGUAGE_SETTINGS[target]["tts"]
        # let user know
        await session.say(
            f"Language switched to {target.capitalize()}.",
            allow_interruptions=True
        )

    def _clean_transcript(self, text: str, language: str) -> str:
        """
        Clean transcript to ensure only the correct language appears.
        Removes words from the opposite language to maintain clean language separation.
        """
        if not text:
            return text
        
        # Basic Arabic character detection (Arabic Unicode range: 0600-06FF)
        arabic_chars = any('\u0600' <= char <= '\u06FF' for char in text)
        # Basic English detection (Latin characters)
        english_chars = any(char.isascii() and char.isalpha() for char in text)
        
        words = text.split()
        cleaned_words = []
        
        for word in words:
            # Remove punctuation for detection
            clean_word = word.strip('.,!?;:()[]{}"\'-')
            
            if not clean_word:
                cleaned_words.append(word)
                continue
            
            # Check if word contains Arabic characters
            has_arabic = any('\u0600' <= char <= '\u06FF' for char in clean_word)
            # Check if word contains English characters
            has_english = any(char.isascii() and char.isalpha() for char in clean_word)
            
            if language == "english":
                # Keep only English words, remove Arabic
                if has_english and not has_arabic:
                    cleaned_words.append(word)
                elif not has_arabic:  # Numbers, punctuation, etc.
                    cleaned_words.append(word)
                # Skip Arabic words
            elif language == "arabic":
                # Keep only Arabic words, remove English
                if has_arabic and not has_english:
                    cleaned_words.append(word)
                elif not has_english:  # Numbers, punctuation, etc.
                    cleaned_words.append(word)
                # Skip English words
            else:
                # Unknown language, keep all
                cleaned_words.append(word)
        
        cleaned_text = ' '.join(cleaned_words)
        
        if cleaned_text != text:
            logger.info(f"[Transcript Clean] Cleaned transcript: '{text}' -> '{cleaned_text}'")
        
        return cleaned_text

    async def on_transcript(self, segment) -> None:
        """
        Handle user transcript with clean language separation.
        
        Ensures transcripts are clean - English conversations only show English text,
        Arabic conversations only show Arabic text.
        """
        try:
            transcript_text = segment.text.strip()
            
            # Clean transcript based on current language
            cleaned_text = self._clean_transcript(transcript_text, self.language)
            
            # Update segment text if cleaned
            if cleaned_text != transcript_text:
                segment.text = cleaned_text
                logger.info(f"[Transcript] 🎤 Original: '{transcript_text}' -> Cleaned: '{cleaned_text}'")
            else:
                logger.info(f"[Transcript] 🎤 User said: '{transcript_text}'")
            
            # Add language enforcement to chat context
            chat_ctx = self.chat_ctx.copy()
            lang_instruction = "English" if self.language == "english" else "Arabic"
            chat_ctx.add_message(
                role="system",
                content=f"""CRITICAL LANGUAGE RULE: You are currently speaking in {lang_instruction}. 
Your response must contain ONLY {lang_instruction} text. 
- If speaking in English: ZERO Arabic words should appear in your response.
- If speaking in Arabic: ZERO English words should appear in your response.
- Keep the transcript clean and language-pure.
- No code-switching, no mixing languages, no foreign words."""
            )
            await self.update_chat_ctx(chat_ctx)

            # Call parent handler to process transcript normally
            await super().on_transcript(segment)
            
        except Exception as e:
            logger.error(f"[Transcript] ❌ ERROR in on_transcript: {e}", exc_info=True)
            # Continue even on error (graceful degradation)
            await super().on_transcript(segment)



async def entrypoint(ctx: agents.JobContext):
    # An audio player with automated ambient and thinking sounds
    background_audio = BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=1.5),
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
        ],
    )

    session = AgentSession(
        # stt=deepgram.STT(model="nova-3", language="multi"), #no need if using realtime llm
        # llm=openai.LLM(model="gpt-4o-mini"),
        llm=openai.realtime.RealtimeModel(modalities=["text"]),
        # tts=cartesia.TTS(voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
        # tts=cartesia.TTS(model="sonic-2", language="hi", voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
        tts=google.TTS(
            voice_name="ar-XA-Chirp3-HD-Erinome",
            language="ar-XA",
        ),
        vad=silero.VAD.load(),
        # turn_detection=MultilingualModel(), #cannot be used if using realtime llm, use vad instead.
        preemptive_generation=True, #add: allows the agent to begin generating a response before the user's end of turn is committed
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` instead for best results
            noise_cancellation=noise_cancellation.BVCTelephony(), 
        ),
    )

    await background_audio.start(room=ctx.room, agent_session=session)

    # await session.generate_reply(
    #     instructions="Greet the user and offer your assistance."
    # )

    await session.say(
        "Hello! Welcome to Acmetyress. I'm Acmevoice, your AI assistant. Would you like to continue in Arabic or English",
        allow_interruptions=True, #cannot be false if using realtime llm
    )

if __name__ == "__main__":
    import threading

    def run_flask():
        try:
            from waitress import serve
            serve(flask_app, host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 9001)))
        except ImportError:
            flask_app.run(host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 9001)))

    threading.Thread(target=run_flask, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "acmetyres-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"acmetyres-{uuid.uuid4().hex[:8]}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint 
        )
    )