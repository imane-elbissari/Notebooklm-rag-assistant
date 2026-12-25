from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from config import STORE_DIR, UPLOADS_DIR
from services.ingestion import ingest_file, is_allowed_file
from services.rag_chain import RagService
from services.vectorstore import LocalVectorStore

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
STORE_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

vectorstore = LocalVectorStore(store_dir=STORE_DIR)
rag_service = RagService(vectorstore=vectorstore)


def _get_source(payload: dict) -> str | None:
    source = payload.get("source")
    if isinstance(source, str) and source.strip():
        return source.strip()
    return None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/sources")
def get_sources():
    return jsonify({"sources": vectorstore.list_sources()})


@app.post("/api/upload")
def upload_source():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier reçu."}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Nom de fichier invalide."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": "Format non supporté. Utilisez .pdf, .txt ou .md."}), 400

    safe_name = secure_filename(file.filename)
    if not safe_name:
        return jsonify({"error": "Nom de fichier non sécurisé."}), 400

    destination: Path = UPLOADS_DIR / safe_name
    file.save(destination)

    try:
        chunks = ingest_file(destination)
        added_count = vectorstore.add_documents(chunks)
    except Exception as exc:
        return jsonify({"error": f"Erreur lors de l'indexation : {exc}"}), 500

    return jsonify(
        {
            "message": f"'{safe_name}' indexé ({added_count} segments).",
            "source": safe_name,
            "chunks_added": added_count,
            "sources": vectorstore.list_sources(),
        }
    )


@app.post("/api/ask")
def ask_question():
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    history = payload.get("history", [])

    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "La question est vide."}), 400
    if not isinstance(history, list):
        history = []

    try:
        result = rag_service.ask(question, history=history)
    except Exception as exc:
        return jsonify({"error": f"Erreur lors de la génération : {exc}"}), 500

    return jsonify(result)


@app.post("/api/summary")
def summarize():
    payload = request.get_json(silent=True) or {}
    if not vectorstore.records:
        return jsonify({"error": "Importez d'abord un document à résumer."}), 400

    try:
        result = rag_service.summarize(source=_get_source(payload))
    except Exception as exc:
        return jsonify({"error": f"Erreur lors du résumé : {exc}"}), 500

    return jsonify(result)


@app.post("/api/qcm")
def generate_qcm():
    payload = request.get_json(silent=True) or {}
    if not vectorstore.records:
        return jsonify({"error": "Importez d'abord un document pour générer un QCM."}), 400

    try:
        count = int(payload.get("count", 5))
    except (TypeError, ValueError):
        count = 5
    count = max(1, min(count, 10))

    try:
        result = rag_service.generate_qcm(source=_get_source(payload), count=count)
    except Exception as exc:
        return jsonify({"error": f"Erreur lors de la génération du QCM : {exc}"}), 500

    if not result["questions"]:
        return jsonify({"error": "Le modèle n'a pas produit de QCM valide. Cliquez à nouveau sur QCM."}), 500

    return jsonify(result)


@app.post("/api/reset")
def reset_all():
    vectorstore.reset()
    for item in UPLOADS_DIR.iterdir():
        if item.is_file():
            item.unlink()
    return jsonify({"message": "Sources et index réinitialisés.", "sources": []})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)