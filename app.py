import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge
from pipeline import run_document_pipeline, DocumentProcessingError, logger

app = Flask(__name__)

MAX_MB = int(os.getenv("MAX_FILE_SIZE_MB", 10))
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def is_allowed_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    logger.warning("Rejected upload exceeding %d MB limit.", MAX_MB)
    return jsonify({"error": f"File exceeds the {MAX_MB}MB maximum upload limit."}), 413


@app.errorhandler(500)
def handle_server_error(e):
    logger.exception("Unhandled server exception: %s", str(e))
    return jsonify({"error": "An unexpected internal server error occurred."}), 500


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", max_mb=MAX_MB)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "document" not in request.files:
        logger.warning("API request missing 'document' file field.")
        return jsonify({"error": "No file part in the request."}), 400

    file = request.files["document"]

    if not file or file.filename == "":
        logger.warning("Empty file submitted.")
        return jsonify({"error": "Please select a PDF or Word (.docx) file."}), 400

    filename = secure_filename(file.filename)
    if not is_allowed_file(filename):
        logger.warning("Invalid file type uploaded: %s", filename)
        return jsonify({"error": "Invalid file type. Only .pdf and .docx files are supported."}), 400

    try:
        result = run_document_pipeline(file.stream, filename)
        return jsonify(result), 200
    except DocumentProcessingError as e:
        return jsonify({"error": str(e)}), 422


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)