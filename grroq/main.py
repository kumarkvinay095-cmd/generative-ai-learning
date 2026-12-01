import os
import shutil
import re
import unicodedata

from fastapi import (
    FastAPI,
    Request,
    UploadFile,
    File,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agent import ask_agent
from rag import load_new_pdf, refresh_rag


# ==========================================================
# FASTAPI APPLICATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
TEMPLATES_FOLDER = os.path.join(BASE_DIR, "templates")

MAX_SIZE = 300 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory=STATIC_FOLDER),
    name="static",
)

templates = Jinja2Templates(directory=TEMPLATES_FOLDER)


class UserRequest(BaseModel):
    question: str


# ==========================================================
# HOME PAGE
# ==========================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


# ==========================================================
# UPLOAD PDF
# ==========================================================

@app.post("/upload")
async def upload_pdf(files: list[UploadFile] = File(...)):
    try:
        uploaded_files = []

        for file in files:
            if (
                not file.filename
                or not file.filename.lower().endswith(".pdf")
            ):
                return {
                    "success": False,
                    "message": f"{file.filename} is not a PDF file.",
                }

            filename = os.path.basename(file.filename)

            file.file.seek(0, os.SEEK_END)
            file_size = file.file.tell()
            file.file.seek(0)

            if file_size > MAX_SIZE:
                return {
                    "success": False,
                    "message": f"{filename} exceeds the 300 MB limit.",
                }

            if file_size == 0:
                return {
                    "success": False,
                    "message": f"{filename} is empty.",
                }

            if (
                file.content_type
                and file.content_type != "application/pdf"
            ):
                return {
                    "success": False,
                    "message": f"{filename} has an invalid file type.",
                }

            file_path = os.path.join(UPLOAD_FOLDER, filename)

            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            result = load_new_pdf(
                file_path,
                UPLOAD_FOLDER,
            )

            uploaded_files.append({
                "filename": filename,
                "message": result,
            })

        return {
            "success": True,
            "files": uploaded_files,
            "message": "PDF upload and processing completed.",
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Upload Error: {e}",
        }


# ==========================================================
# DELETE PDF
# ==========================================================

@app.delete("/delete/{filename:path}")
async def delete_pdf(filename: str):
    try:
        filename = os.path.basename(filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)

        if not os.path.isfile(file_path):
            return {
                "success": False,
                "message": "PDF not found.",
            }

        os.remove(file_path)

        result = refresh_rag(UPLOAD_FOLDER)

        return {
            "success": True,
            "message": f"{filename} deleted successfully.",
            "rag": result,
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Delete Error: {e}",
        }


# ==========================================================
# OPEN PDF AT A CITED PAGE
# ==========================================================

def normalize_filename(filename: str) -> str:
    filename = os.path.basename(filename).strip()

    filename = re.sub(r"^📄\s*", "", filename)
    filename = re.sub(
        r"^(?:Source|PDF)\s*:\s*",
        "",
        filename,
        flags=re.IGNORECASE,
    )

    filename = filename.strip().strip("*_` ")

    filename = unicodedata.normalize("NFKC", filename)

    filename = re.sub(
        r"[\u2010\u2011\u2012\u2013\u2014\u2212]",
        "-",
        filename,
    )

    filename = re.sub(r"\s+", " ", filename).strip()

    return filename


@app.get("/pdf/{filename:path}")
async def open_pdf(filename: str):
    try:
        requested = normalize_filename(filename)

        print("\n========== OPEN PDF ==========")
        print("Requested filename:", requested)

        actual_filename = None

        for existing_file in os.listdir(UPLOAD_FOLDER):
            if not existing_file.lower().endswith(".pdf"):
                continue

            existing_normalized = normalize_filename(existing_file)

            if existing_normalized.casefold() == requested.casefold():
                actual_filename = existing_file
                break

        if actual_filename is None:
            available = [
                f for f in os.listdir(UPLOAD_FOLDER)
                if f.lower().endswith(".pdf")
            ]

            print("PDF NOT FOUND")
            print("Available PDFs:", available)

            return {
                "success": False,
                "message": "PDF not found.",
            }

        file_path = os.path.join(UPLOAD_FOLDER, actual_filename)

        if not os.path.isfile(file_path):
            return {
                "success": False,
                "message": "PDF not found.",
            }

        print("Opening:", file_path)

        return FileResponse(
            path=file_path,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "inline",
            },
        )

    except Exception as e:
        print("PDF OPEN ERROR:", e)

        return {
            "success": False,
            "message": f"PDF open error: {e}",
        }


# ==========================================================
# HTTP ASK ENDPOINT
# ==========================================================

@app.post("/ask")
async def ask_ai(request: UserRequest):
    try:
        answer = ask_agent(request.question)

        return {
            "question": request.question,
            "answer": answer,
        }

    except Exception as e:
        return {
            "question": request.question,
            "answer": f"Agent Error: {e}",
        }


# ==========================================================
# WEBSOCKET CHAT
# ==========================================================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            question = await websocket.receive_text()

            answer = ask_agent(question)

            await websocket.send_text(answer)

    except WebSocketDisconnect:
        print("Client disconnected")

    except Exception as e:
        print("WebSocket error:", e)

        try:
            await websocket.send_text(f"Agent Error: {e}")
        except Exception:
            pass
