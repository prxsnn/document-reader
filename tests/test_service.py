"""The web service with a reader that always gives the same answer."""

import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient

from document_reader.desk import Desk
from document_reader.service import create_app
from test_reader import reading_of

HEADERS = {"Authorization": "Bearer secret-key"}


def a_pdf(tmp_path):
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(600, 800)
    pdf.save(tmp_path / "in.pdf")
    return (tmp_path / "in.pdf").read_bytes()


@pytest.fixture
def client(tmp_path):
    limits = {"numbers": 0.95, "texts": 0.95, "lines": 0.999}
    app = create_app(lambda path: reading_of(), Desk(), tmp_path / "files", limits, "secret-key", 0)
    return TestClient(app, headers=HEADERS)


def send(client, data):
    return client.post("/documents", files={"file": ("a.pdf", data, "application/pdf")})


def test_from_upload_to_done(client, tmp_path):
    found = send(client, a_pdf(tmp_path)).json()
    states = {(v["line"], v["field"]): v["state"] for v in found["values"]}
    assert states[None, "gross_amount"] == "approved"
    assert states[0, "sub_amount"] == "waiting"
    assert found["state"] == "open"
    for value in client.get("/queue").json():
        reply = client.post(f"/values/{value['id']}", json={"text": value["text"], "person": "a"})
        assert reply.json() == {"state": "confirmed"}
    assert client.get(f"/documents/{found['id']}").json()["state"] == "done"
    assert client.get("/queue").json() == []
    assert 'values_total{state="approved"} 9.0' in client.get("/metrics").text


def test_the_same_file_twice_is_one_document(client, tmp_path):
    data = a_pdf(tmp_path)
    assert send(client, data).json()["id"] == send(client, data).json()["id"]
    assert len(client.get("/queue").json()) == 4


def test_sending_a_file_again_keeps_the_answers(client, tmp_path):
    data = a_pdf(tmp_path)
    send(client, data)
    value = client.get("/queue").json()[0]["id"]
    client.post(f"/values/{value}", json={"text": "corrected", "person": "a"})
    again = client.post(f"/values/{value}", json={"text": "other", "person": "b"})
    assert again.status_code == 409
    found = {v["id"]: v for v in send(client, data).json()["values"]}
    assert found[value]["final"] == "corrected"


def test_page_picture(client, tmp_path):
    name = send(client, a_pdf(tmp_path)).json()["id"]
    assert client.get(f"/documents/{name}/pages/0.png").content[:4] == b"\x89PNG"
    assert client.get(f"/documents/{name}/pages/1.png").status_code == 404
    assert client.get("/documents/nothing/pages/0.png").status_code == 404


def test_bad_files_are_refused(client):
    assert send(client, b"hello").status_code == 422
    assert send(client, b"0" * (20 * 2**20 + 1)).status_code == 413


def test_a_key_is_needed(client, tmp_path):
    assert client.get("/queue", headers={"Authorization": "Bearer no"}).status_code == 401
    assert client.get("/health", headers={"Authorization": ""}).status_code == 200


def test_unknown_value(client):
    assert client.post("/values/99", json={"text": "x", "person": "a"}).status_code == 404
