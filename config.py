import os
import certifi  # Import certifi to find secure certificates
from dotenv import load_dotenv

# Load secrets once
load_dotenv()

# --- SSL CERTIFICATE FIX ---
# Keeps your python environment healthy on Windows
os.environ['SSL_CERT_FILE'] = certifi.where()


# ---------------------------

class Config:
    # --- API KEYS ---
    # We now look for the Groq key for the Chat Brain
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    # We keep Google key for Translation (optional)
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    # Paths (Absolute paths are safer)
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    VECTOR_STORE_PATH = os.path.join(BASE_DIR, 'vector_store')

    # --- CHANGED: MODEL SETTINGS (THE FIX) ---
    # "llama3-8b-8192" is deprecated. We now use the newer, smarter v3.3 model.
    CHAT_MODEL = "llama-3.3-70b-versatile"

    # We use local embeddings (HuggingFace) now
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    # -------------------------------

    # Text Splitting Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200


# Create directories if they don't exist
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)