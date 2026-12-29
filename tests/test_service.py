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
    assert states[0, "sub_amount"] == "approved"  # the two amounts add up to the total
    assert states[0, "channel"] == "waiting"
    assert found["state"] == "open"
    for value in client.get("/queue").json():
        reply = client.post(f"/values/{value['id']}", json={"text": value["text"], "person": "a"})
        assert reply.json() == {"state": "confirmed"}
    assert client.get(f"/documents/{found['id']}").json()["state"] == "done"
    assert client.get("/queue").json() == []
    assert 'values_total{state="approved"} 11.0' in client.get("/metrics").text


def test_the_same_file_twice_is_one_document(client, tmp_path):
    data = a_pdf(tmp_path)
    assert send(client, data).json()["id"] == send(client, data).json()["id"]
    assert len(client.get("/queue").json()) == 2


def test_sending_a_file_again_keeps_the_answers(client, tmp_path):
    data = a_pdf(tmp_path)
    send(client, data)
    value = client.get("/queue").json()[0]["id"]
    client.post(f"/values/{value}", json={"text": "corrected", "person": "a"})
    again = client.post(f"/values/{value}", json={"text": "other", "person": "b"})
    assert again.status_code == 409
    found = {v["id"]: v for v in send(client, data).json()["values"]}
    assert found[value]["final"] == "corrected"


def test_the_same_file_at_the_same_moment_is_read_once(tmp_path):
    desk = Desk()
    limits = {"numbers": 0.95, "texts": 0.95, "lines": None}

    def slow(path):  # while this file is being read, the same file has arrived again and is done
        if not desk.counts():
            desk.add(path.stem, "a.pdf", reading_of(), limits)
        return reading_of()

    client = TestClient(create_app(slow, desk, tmp_path / "files", limits, "", 0))
    assert send(client, a_pdf(tmp_path)).status_code == 200
    assert sum(desk.counts().values()) == 13  # 9 header values and 2 lines with 2 values, once


def test_a_document_that_is_still_being_read(client, tmp_path):
    (tmp_path / "files" / "abc123.pdf").write_bytes(a_pdf(tmp_path))
    assert client.get("/documents/abc123").status_code == 404


def test_random_checks_show_the_real_error(tmp_path):
    limits, desk = {"numbers": 0.95, "texts": 0.95, "lines": None}, Desk()
    app = create_app(lambda path: reading_of(), desk, tmp_path / "files", limits, "", 1.0)
    client = TestClient(app)
    assert client.get("/quality").json()["error_at_most"] == 1.0  # nothing checked, nothing known
    send(client, a_pdf(tmp_path))
    for value in client.get("/queue").json():
        text = "9999" if value["field"] == "contract_num" else value["text"]
        client.post(f"/values/{value['id']}", json={"text": text, "person": "a"})
    found = client.get("/quality").json()
    assert (found["checked"], found["wrong"], found["broken"]) == (11, 1, False)
    for n in range(20):
        desk.add(str(n), "a.pdf", reading_of(), limits, 1.0)
    for value in desk.waiting(500):
        wrong = value["field"] == "contract_num"
        desk.answer(value["id"], "9999" if wrong else value["text"], "a")
    assert desk.quality()["broken"]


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
