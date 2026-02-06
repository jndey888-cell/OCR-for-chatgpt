import os
import base64
from io import BytesIO

from flask import Flask, request, jsonify
from PIL import Image
import fitz  # PyMuPDF

from dotenv import load_dotenv
from openai import OpenAI


# Load .env file
load_dotenv()

# Get API key
API_KEY = os.getenv("OPENAI_API_KEY")

# Create OpenAI client
client = OpenAI(api_key=API_KEY)

app = Flask(__name__)


# Convert image to base64
def image_to_base64(img):
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# OCR using AI
def ai_ocr(img):

    img_b64 = image_to_base64(img)

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Extract all readable text from this image exactly."
                    },
                    {
                        "type": "input_image",
                        "image_base64": img_b64
                    }
                ]
            }
        ]
    )

    return response.output_text


# Convert PDF to images
def pdf_to_images(pdf_bytes):

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    for page in doc:
        pix = page.get_pixmap(dpi=300)
        img = Image.open(BytesIO(pix.tobytes("png")))
        images.append(img)

    return images


# Home
@app.route("/")
def home():
    return "AI OCR Server Running 🚀"


# OCR API
@app.route("/ocr", methods=["POST"])
def ocr():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    name = file.filename.lower()

    try:

        final_text = ""

        # If PDF
        if name.endswith(".pdf"):

            images = pdf_to_images(file.read())

            for i, img in enumerate(images):
                page_text = ai_ocr(img)
                final_text += f"\n--- Page {i+1} ---\n{page_text}"

        # If Image
        else:

            img = Image.open(file.stream)
            final_text = ai_ocr(img)

        return jsonify({
            "filename": name,
            "text": final_text
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 500


# Run locally
if __name__ == "__main__":
    app.run(debug=True)
