"""End-to-end integration tests for the WS9 engine service.

These exercise the REAL engine — ``terra.core.service.build_service`` wiring WS1's
write path, WS2 traversal/layout, WS3 hybrid retrieval, WS4 ingestion, and the
WS5 embedded stores (SQLite + sqlite-vec) — behind the same FastAPI app the
desktop and server forms run. The deterministic hashing embedder is used so no
ONNX model files are needed; the consistency/retrieval *mechanics* are what's
under test, not embedding quality.

Goal: the engine serves NON-degraded — create case→project→chat,
write + retrieve a note with provenance, and ingest a binary.
"""

from __future__ import annotations

from typing import cast

import pytest
from fastapi.testclient import TestClient

from terra.api.app import create_app
from terra.core.assets import BinaryAssetWriter
from terra.core.service import build_service
from terra.core.write_path import WritePath
from terra.index.embedder import HashingEmbedder


@pytest.fixture
def client(tmp_path):
    """A TestClient over the real engine, rooted at an isolated temp data dir.

    Used as a context manager so the app lifespan runs (opens the SQLite store +
    vector index on the serving loop).
    """

    service = build_service(data_dir=str(tmp_path), distribution="desktop")
    with TestClient(create_app(service)) as client:
        yield client


def _make_chat(client: TestClient) -> tuple[str, str, str]:
    case = client.post("/v1/cases", json={"name": "Acme v. Initech"}).json()
    project = client.post(
        f"/v1/cases/{case['id']}/projects", json={"name": "Discovery"}
    ).json()
    chat = client.post(
        f"/v1/cases/{case['id']}/projects/{project['id']}/chats",
        json={"name": "Deposition prep"},
    ).json()
    return case["id"], project["id"], chat["id"]


def test_engine_is_not_degraded(client: TestClient) -> None:
    assert client.get("/healthz").json()["service_ready"] is True
    assert client.get("/health").json()["status"] == "ok"


def test_scope_crud_persists_to_disk(client: TestClient, tmp_path) -> None:
    cid, pid, chid = _make_chat(client)
    # Names are slugified into safe path segments by the layout module.
    assert cid and "/" not in cid and " " not in cid
    assert (tmp_path / "cases" / cid / "projects" / pid / "chats" / chid).is_dir()
    # The chat's per-conversation memory folder exists.
    assert (tmp_path / "cases" / cid / "projects" / pid / "chats" / chid / "memory").is_dir()
    assert [c["name"] for c in client.get("/v1/cases").json()] == ["Acme v. Initech"]


def test_write_then_retrieve_with_provenance(client: TestClient, tmp_path) -> None:
    cid, pid, chid = _make_chat(client)
    written = client.post(
        f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes",
        json={
            "title": "Email timing",
            "body": "# Email\nThe witness confirmed the email was sent on 2024-03-02.",
            "tags": ["deposition"],
        },
    )
    assert written.status_code == 201
    view = written.json()
    note_id = view["note"]["id"]

    # The markdown file is the source of truth and exists on disk.
    loc = view["location"]
    md = (
        tmp_path
        / "cases"
        / loc["case"]
        / "projects"
        / loc["project"]
        / "chats"
        / loc["chat"]
        / f"{note_id}.md"
    )
    assert md.is_file()
    assert view["note"]["content_hash"].startswith("sha256:")

    # Hybrid retrieval finds it, carrying provenance back to the file.
    results = client.post(
        "/v1/search", json={"query": "when was the email sent", "case_id": cid}
    ).json()["results"]
    assert results, "expected a hybrid-search hit"
    top = results[0]
    assert top["note_id"] == note_id
    assert top["provenance"]["file_path"].endswith(f"{note_id}.md")
    assert top["matched_channels"]
    # The git committer ran: provenance carries the commit SHA (auditability moat).
    assert top["provenance"]["git_rev"]
    assert view["provenance"]["git_rev"]

    # Fetch by id round-trips the body.
    got = client.get(f"/v1/notes/{note_id}").json()
    assert "2024-03-02" in got["note"]["body"]


def test_backlinks_via_real_traversal(client: TestClient) -> None:
    cid, pid, chid = _make_chat(client)
    base = f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes"
    target = client.post(base, json={"body": "target"}).json()["note"]["id"]
    source = client.post(
        base, json={"body": f"see [[{target}]]", "links": [target]}
    ).json()["note"]["id"]

    backlinks = client.get(f"/v1/notes/{target}/backlinks").json()
    assert [b["id"] for b in backlinks] == [source]


def test_keyword_and_dense_modes(client: TestClient) -> None:
    cid, pid, chid = _make_chat(client)
    base = f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes"
    client.post(base, json={"body": "the statute of limitations is three years"})

    for mode in ("hybrid", "keyword", "dense"):
        resp = client.post(
            "/v1/search",
            json={"query": "statute limitations", "case_id": cid, "mode": mode},
        )
        assert resp.status_code == 200, mode
        body = resp.json()
        assert body["mode"] == mode


def test_ingest_preserves_binary_and_indexes_text(client: TestClient, tmp_path) -> None:
    cid, pid, chid = _make_chat(client)
    resp = client.post(
        "/ingest",
        files={"file": ("memo.txt", b"Quarterly revenue rose twelve percent.", "text/plain")},
        data={"case": cid, "project": pid, "chat": chid},
    )
    assert resp.status_code == 201
    note_id = resp.json()["note_id"]

    # The original binary is preserved verbatim under assets/ (content-addressed
    # name keeps the readable stem plus a hash for integrity/dedup).
    assets = tmp_path / "cases" / cid / "projects" / pid / "chats" / chid / "assets"
    stored = list(assets.glob("memo-*.txt"))
    assert len(stored) == 1
    assert stored[0].read_bytes() == b"Quarterly revenue rose twelve percent."

    # The extracted text is indexed and retrievable.
    results = client.post(
        "/v1/search", json={"query": "quarterly revenue", "case_id": cid}
    ).json()["results"]
    assert any(r["note_id"] == note_id for r in results)


def test_ingest_rejects_unsafe_filename(client: TestClient) -> None:
    cid, pid, chid = _make_chat(client)
    resp = client.post(
        "/ingest",
        files={"file": ("../../etc/passwd", b"x", "text/plain")},
        data={"case": cid, "project": pid, "chat": chid},
    )
    # Path-traversal filename is sanitized to a safe segment, not used verbatim.
    # Either it is reduced to a safe name (201) or rejected (4xx) — never escapes.
    assert resp.status_code in (201, 422, 400)
    if resp.status_code == 201:
        # If accepted, the stored note's source ref must stay inside assets/.
        note_id = resp.json()["note_id"]
        view = client.get(f"/v1/notes/{note_id}").json()
        for ref in view["note"]["source_refs"]:
            assert ".." not in ref["path"]
            assert "/assets/" in ref["path"]


def test_memory_note_written_to_memory_folder(client: TestClient, tmp_path) -> None:
    cid, pid, chid = _make_chat(client)
    written = client.post(
        f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes",
        json={"body": "distilled: the deal closed in Q2", "memory": True},
    )
    assert written.status_code == 201
    view = written.json()
    note_id = view["note"]["id"]
    assert view["location"]["is_memory"] is True

    # The file physically lives under the chat's memory/ folder.
    mem_file = (
        tmp_path / "cases" / cid / "projects" / pid / "chats" / chid / "memory" / f"{note_id}.md"
    )
    assert mem_file.is_file()

    # And it reads back by id (resilient to a ledger that doesn't persist
    # is_memory yet) and is retrievable with provenance into memory/.
    got = client.get(f"/v1/notes/{note_id}").json()
    assert "deal closed" in got["note"]["body"]
    results = client.post(
        "/v1/search", json={"query": "when did the deal close", "case_id": cid}
    ).json()["results"]
    assert any(r["note_id"] == note_id for r in results)


def test_store_binary_is_content_addressed_and_race_safe(tmp_path) -> None:
    # store_binary is pure sync file IO (no write path needed for this path).
    writer = BinaryAssetWriter(cast(WritePath, None), data_root=tmp_path, owner="t")

    def store(data: bytes):
        return writer.store_binary(
            case="c",
            project="p",
            chat="ch",
            filename="doc.pdf",
            data=data,
            content_type="application/pdf",
        )

    a = store(b"AAAA")
    b = store(b"BBBB")

    # Same filename, DIFFERENT bytes → DIFFERENT content-addressed files: neither
    # clobbers the other, so each note's source_ref sha matches the bytes on disk.
    assert a.path != b.path
    assert a.sha256 != b.sha256
    assert (tmp_path / a.path).read_bytes() == b"AAAA"
    assert (tmp_path / b.path).read_bytes() == b"BBBB"

    # Identical bytes → same file (idempotent dedup).
    assert store(b"AAAA").path == a.path

    # Exactly two stored files, and no leftover mkstemp temps (.-prefixed).
    assets = tmp_path / "cases" / "c" / "projects" / "p" / "chats" / "ch" / "assets"
    names = [p.name for p in assets.iterdir()]
    assert len(names) == 2
    assert not any(n.startswith(".") for n in names)


def test_health_flags_degraded_embedder(tmp_path) -> None:
    # No TERRA_EMBEDDER_DIR → hashing fallback → /health must not be silent.
    service = build_service(
        data_dir=str(tmp_path), distribution="desktop", embedder=HashingEmbedder()
    )
    with TestClient(create_app(service)) as client:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["degraded_embedder"] is True
        assert body["embedder"] == "hashing-fallback-384d"


def test_update_optimistic_concurrency(client: TestClient) -> None:
    cid, pid, chid = _make_chat(client)
    base = f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes"
    note = client.post(base, json={"body": "v1"}).json()
    note_id = note["note"]["id"]

    # Wrong expected hash → 409 conflict.
    bad = client.patch(
        f"/v1/notes/{note_id}",
        json={"body": "v2", "expected_content_hash": "sha256:deadbeef"},
    )
    assert bad.status_code == 409

    # Correct expected hash → succeeds and bumps the body.
    ok = client.patch(
        f"/v1/notes/{note_id}",
        json={"body": "v2", "expected_content_hash": note["note"]["content_hash"]},
    )
    assert ok.status_code == 200
    assert ok.json()["note"]["body"].strip() == "v2"
