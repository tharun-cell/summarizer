from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq
from pypdf import PdfReader
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def summarize_text(text):
    text = text.strip()
    if not text:
        return "No readable text found in the file."
    if len(text) > 15000:
        text = text[:15000]  # stay within free model limits

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You summarize content clearly and concisely using bullet points and a short overview."},
            {"role": "user", "content": f"Summarize this:\n\n{text}"}
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content

@app.route("/summarize/text", methods=["POST"])
def summarize_txt():
    file = request.files["file"]
    text = file.read().decode("utf-8", errors="ignore")
    return jsonify({"summary": summarize_text(text)})

@app.route("/summarize/pdf", methods=["POST"])
def summarize_pdf():
    file = request.files["file"]
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return jsonify({"summary": summarize_text(text)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
