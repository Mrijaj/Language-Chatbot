from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS  # Good practice for APIs
from werkzeug.utils import secure_filename
import os
from config import Config
import chatbot_engine

app = Flask(__name__)
app.config.from_object(Config)

# --- IMPORTANT: SECRET KEY ---
# This is required to use "Session" (Memory).
# In a real app, keep this hidden. For hackathon, any string works.
app.secret_key = "hackathon_super_secret_key_123"

# Enable CORS (Cross-Origin Resource Sharing)
CORS(app)


# --- Routes ---

@app.route('/')
def chat_page():
    """Renders the Student Chat Interface."""
    return render_template('chat.html')


@app.route('/admin')
def admin_page():
    """Renders the Admin Upload Interface."""
    return render_template('admin.html')


@app.route('/api/upload', methods=['POST'])
def api_upload():
    """API Endpoint: Uploads PDF -> Triggers Ingestion"""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Call the engine to process the PDF
        success, message = chatbot_engine.ingest_pdf(filepath)

        if success:
            # RESET HISTORY: New document means new context, so we clear old chat memory.
            session['history'] = []
            return jsonify({"message": message}), 200
        else:
            return jsonify({"error": message}), 500


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """API Endpoint: Receives Question -> Returns Answer"""
    data = request.json
    user_query = data.get('query')
    language = data.get('language', 'en')  # Default to English

    if not user_query:
        return jsonify({"error": "Query is required"}), 400

    # --- 1. Retrieve History from Session ---
    # We get the list of previous messages (or empty list if none)
    if 'history' not in session:
        session['history'] = []

    current_history = session['history']

    # --- 2. Call the Engine (Pass History) ---
    try:
        # We pass the history so the AI knows what happened before
        answer = chatbot_engine.get_answer(user_query, target_lang=language, chat_history=current_history)

        # --- 3. Update History ---
        # Append the new interaction
        current_history.append({"user": user_query, "bot": answer})

        # Keep only the last 10 turns to save memory
        if len(current_history) > 10:
            current_history.pop(0)

        # Save back to session
        session['history'] = current_history

        return jsonify({"answer": answer}), 200

    except Exception as e:
        print(f"Server Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    """Optional Endpoint: Button to restart conversation"""
    session['history'] = []
    return jsonify({"message": "Memory cleared"}), 200


if __name__ == '__main__':
    app.run(debug=True)