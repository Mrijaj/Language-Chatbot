import os
import csv
import re
import shutil
from datetime import datetime
from groq import Groq  # The Groq Client
from deep_translator import GoogleTranslator
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from config import Config


# --- 1. Helper: Translation Layer ---
def translate_text(text, target_lang):
    """
    Translates text to the target language using Google Translate.
    """
    if not target_lang or target_lang == 'en':
        return text
    try:
        translator = GoogleTranslator(source='auto', target=target_lang)
        return translator.translate(text)
    except Exception as e:
        print(f"Translation Error: {e}")
        return text


# --- 2. Helper: Privacy Filter (Hackathon Requirement) ---
def sanitize_input(text):
    """
    Removes phone numbers and emails to protect student privacy before sending to AI.
    """
    # Remove Phone Numbers (looks for 10-digit patterns)
    text = re.sub(r'\b\d{10}\b', '[REDACTED_PHONE]', text)
    # Remove Email Addresses
    text = re.sub(r'\S+@\S+\.\S+', '[REDACTED_EMAIL]', text)
    return text


# --- 3. Helper: Logger (Hackathon Requirement) ---
def log_conversation(user_query, bot_response):
    """
    Saves the chat to a CSV file for student volunteers to review later.
    """
    log_file = 'conversation_logs.csv'
    file_exists = os.path.isfile(log_file)

    try:
        with open(log_file, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            # Write header if new file
            if not file_exists:
                writer.writerow(['Timestamp', 'User Query', 'Bot Response'])

            writer.writerow([datetime.now(), user_query, bot_response])
    except Exception as e:
        print(f"Logging Error: {e}")


# --- 4. Core: Knowledge Base (Local Memory) ---
def get_embeddings():
    """
    Uses Local Embeddings (HuggingFace) to avoid SSL/Handshake errors.
    """
    # We use print here only on first load ideally, but for now it confirms it's working
    # print("DEBUG: Loading Local Embeddings...")
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def ingest_pdf(filepath):
    """
    Reads PDF -> Splits Text -> Saves to Local FAISS DB
    """
    try:
        # A. Load PDF
        loader = PyPDFLoader(filepath)
        pages = loader.load()

        # B. Split Text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        docs = text_splitter.split_documents(pages)

        # C. Generate Embeddings (Locally)
        embeddings = get_embeddings()

        # Handle DB Creation/Merging
        if os.path.exists(os.path.join(Config.VECTOR_STORE_PATH, "index.faiss")):
            try:
                # Try to merge with existing DB
                new_db = FAISS.from_documents(docs, embeddings)
                old_db = FAISS.load_local(
                    Config.VECTOR_STORE_PATH,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
                old_db.merge_from(new_db)
                old_db.save_local(Config.VECTOR_STORE_PATH)
            except RuntimeError:
                # If dimensions don't match (old Google DB vs new Local DB), reset it.
                print("DEBUG: Dimension mismatch. Resetting database for new local model.")
                if os.path.exists(Config.VECTOR_STORE_PATH):
                    shutil.rmtree(Config.VECTOR_STORE_PATH)
                os.makedirs(Config.VECTOR_STORE_PATH)
                db = FAISS.from_documents(docs, embeddings)
                db.save_local(Config.VECTOR_STORE_PATH)
        else:
            # Create fresh DB
            db = FAISS.from_documents(docs, embeddings)
            db.save_local(Config.VECTOR_STORE_PATH)

        return True, f"Processed {len(docs)} chunks using Local AI."

    except Exception as e:
        print(f"!!! CRITICAL ERROR !!! {str(e)}")
        return False, f"Error processing PDF: {str(e)}"


# --- 5. Core: The Chat Loop (Groq + Context + Logging) ---
def get_answer(user_query, target_lang='en', chat_history=[]):
    """
    1. Sanitizes Input (Privacy)
    2. Translates Query -> English
    3. Searches Local DB for context
    4. Sends to Groq (Llama 3) with History (Context)
    5. Translates Answer -> User Language
    6. Logs the interaction
    """

    # A. Privacy Check & Translation
    clean_query = sanitize_input(user_query)
    english_query = translate_text(clean_query, 'en')
    print(f"DEBUG: Processed Query: {english_query}")

    # B. Load Local Database
    if not os.path.exists(os.path.join(Config.VECTOR_STORE_PATH, "index.faiss")):
        return "System is empty. Please upload a PDF first."

    embeddings = get_embeddings()
    db = FAISS.load_local(
        Config.VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # C. RETRIEVAL: Find relevant info
    docs = db.similarity_search(english_query, k=3)

    # Join into context string
    context_text = "\n\n".join([doc.page_content for doc in docs])

    if not context_text:
        return "I couldn't find any relevant information in the uploaded documents."

    # D. GENERATION: Talk to Groq with Memory
    try:
        # Initialize Groq Client
        client = Groq(api_key=Config.GROQ_API_KEY)

        # 1. Start with the System Prompt (The Bot's Personality & Knowledge)
        messages = [
            {
                "role": "system",
                "content": f"""You are a helpful college assistant. 
                Answer the student's question based ONLY on the context provided below. 
                If the answer is not in the context, say you don't know.

                CONTEXT:
                {context_text}"""
            }
        ]

        # 2. Add Conversation History (Context Awareness)
        # We take the last 3 turns to keep it fast and accurate
        for turn in chat_history[-3:]:
            messages.append({"role": "user", "content": turn['user']})
            messages.append({"role": "assistant", "content": turn['bot']})

        # 3. Add the Current Question
        messages.append({"role": "user", "content": english_query})

        # 4. Generate Response
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=Config.CHAT_MODEL,
        )

        english_answer = chat_completion.choices[0].message.content

    except Exception as e:
        return f"Groq Error: {str(e)}"

    # E. Translate back & Log
    final_answer = translate_text(english_answer, target_lang)

    # Save to CSV for the "Volunteers"
    log_conversation(clean_query, final_answer)

    return final_answer