"""The web service: send a PDF, get fields, and work through what needs a person."""

import hashlib
import io
import logging
import secrets
import time

import pypdfium2 as pdfium
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .desk import AlreadyAnswered
from .pdf import upright

log = logging.getLogger(__name__)
LARGEST, MOST_PAGES = 20 * 2**20, 50


class Answer(BaseModel):
    text: str = Field(max_length=500)
    person: str = Field(min_length=1, max_length=100)


def create_app(reader, desk, files, limits, key="", checked=0.02):
    """`reader(path)` gives a Reading. `files` is the folder for the PDFs."""
    app = FastAPI(title="Document reader")
    files.mkdir(parents=True, exist_ok=True)
    registry = CollectorRegistry()
    seconds = Histogram("read_seconds", "Time to read a document", registry=registry)
    values = Counter("values", "Values by what happened to them", ["state"], registry=registry)

    def allowed(request: Request):
        given = request.headers.get("Authorization", "").removeprefix("Bearer ")
        if key and not secrets.compare_digest(given.encode(), key.encode()):
            raise HTTPException(401, "wrong or missing key")

    guard = [Depends(allowed)]

    def path_of(name):
        path = files / f"{name}.pdf"
        if not name.isalnum() or not path.exists():
            raise HTTPException(404, "no such document")
        return path

    @app.post("/documents", dependencies=guard)
    async def add(file: UploadFile):
        data = await file.read(LARGEST + 1)
        if len(data) > LARGEST:
            raise HTTPException(413, "the file is larger than 20 MB")
        try:
            pdf = pdfium.PdfDocument(data)
            pages = len(pdf)
            pdf.close()
        except pdfium.PdfiumError:
            raise HTTPException(422, "this is not a PDF that can be opened") from None
        if not 1 <= pages <= MOST_PAGES:
            raise HTTPException(422, f"send 1 to {MOST_PAGES} pages")
        name = hashlib.sha256(data).hexdigest()[:24]  # the same file twice is one document
        try:
            return desk.document(name)  # people's answers stay
        except KeyError:
            pass
        path = files / f"{name}.pdf"
        path.write_bytes(data)
        began = time.perf_counter()
        reading = await run_in_threadpool(reader, path)
        seconds.observe(time.perf_counter() - began)
        desk.add(name, (file.filename or "document.pdf")[:200], reading, limits, checked)
        found = desk.document(name)
        for value in found["values"]:
            values.labels(value["state"]).inc()
        log.info("read %s, %d pages, %d values", name, pages, len(found["values"]))
        return found

    @app.get("/documents/{name}", dependencies=guard)
    def show(name: str):
        path_of(name)
        try:
            return desk.document(name)
        except KeyError:
            raise HTTPException(404, "this document is still being read") from None

    @app.get("/documents/{name}/pages/{number}.png", dependencies=guard)
    def picture(name: str, number: int):
        pdf = pdfium.PdfDocument(path_of(name))
        try:
            if not 0 <= number < len(pdf):
                raise HTTPException(404, "no such page")
            image = upright(pdf[number], 1.5)
        finally:
            pdf.close()
        out = io.BytesIO()
        image.save(out, "PNG")
        return Response(out.getvalue(), media_type="image/png")

    @app.get("/queue", dependencies=guard)
    def queue(most: int = 50):
        return desk.waiting(min(max(most, 1), 500))

    @app.post("/values/{number}", dependencies=guard)
    def answer(number: int, body: Answer):
        try:
            state = desk.answer(number, body.text, body.person)
        except KeyError:
            raise HTTPException(404, "no such value") from None
        except AlreadyAnswered:
            raise HTTPException(409, "somebody else has answered this value") from None
        values.labels(state).inc()
        return {"state": state}

    @app.get("/quality", dependencies=guard)
    def quality():
        """Is the promise kept? Measured on the approved values that a person checks at random."""
        return desk.quality()

    @app.get("/health")
    def health():
        return {"status": "ok", "limits": limits}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type="text/plain")

    return app
