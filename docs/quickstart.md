# Terra Quickstart

Terra ships the **same core** two ways, both **fully local** (no cloud, no data leaves your
network):

| | **Terra Desktop** | **Terra Server** |
| --- | --- | --- |
| For | a single user on a Mac | a team, on-prem |
| Distribution | a macOS `.dmg` (double-click) | Docker Compose |
| Stores | embedded SQLite + sqlite-vec + ONNX embedder | Postgres + Qdrant |
| Needs Docker? | **No** | Yes |

The markdown-on-disk — your inspectable, git-versioned source of truth — is **identical** in
both. Pick whichever fits; you can move the markdown tree between them.

---

## A. Terra Desktop (macOS `.dmg`)

### Install (end users)

1. Download `Terra.dmg`.
2. Open it and drag **Terra.app** to **Applications**.
3. Double-click **Terra.app**.

That's it — no Docker, no setup. The app bundles the engine (SQLite + sqlite-vec + an ONNX
embedder) as a loopback **sidecar**; nothing listens off your machine. From the UI you can
create a case → project → chat, write and search cross-linked markdown memories, and ingest a
document. See [desktop.md](desktop.md) for how the app is built, signed, and notarized.

> Terra bundles only an **embedder** — never an LLM. Your agents (Claude or a local model)
> connect *to* Terra; Terra does not run them.

### Run from source (developers)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[desktop]'           # embedded stores: SQLite + sqlite-vec + ONNX
python -m terra.api --data-dir ~/.terra
```

The engine serves on **http://127.0.0.1:8787** (loopback). It is single-user with auth
disabled by default; pass `--token <secret>` (or `TERRA_AUTH_TOKEN`) to require a bearer
token. To build the distributable `.dmg`, see [desktop.md](desktop.md) and
`scripts/build_dmg.sh`.

---

## B. Terra Server (Docker, on-prem)

Runs the same core wired to Postgres (operational tier + FTS + consistency ledger) and Qdrant
(vector index). Both run locally via Docker Compose; the markdown tree is bind-mounted to the
host so it stays inspectable and git-versionable.

```bash
# Choose a strong DB password (required by docker-compose.yml).
export TERRA_DB_PASSWORD='change-me-to-something-strong'

docker compose up --build
```

This starts three local services — `terra-api`, `postgres`, `qdrant` — with the API on
**http://localhost:8000**. The markdown source of truth lands on the host at `./terra-data`.
Stop with `docker compose down` (add `-v` to also drop the Postgres/Qdrant volumes; your
markdown in `./terra-data` is untouched). See [storage.md](storage.md) and
[integration.md](integration.md) for what each service owns.

---

## Smoke test (either distribution)

Set `PORT` to `8787` for desktop-from-source or `8000` for the Docker server, then walk the
core flow. (Add `-H "Authorization: Bearer $TERRA_AUTH_TOKEN"` to each call if you enabled a
token.)

```bash
PORT=8787
H='-H content-type:application/json'

# Engine is up and serving non-degraded.
curl -s localhost:$PORT/healthz

# Create a case -> project -> chat.
CASE=$(curl -s localhost:$PORT/v1/cases $H -d '{"name":"Acme v. Initech"}' | jq -r .id)
PROJ=$(curl -s localhost:$PORT/v1/cases/$CASE/projects $H -d '{"name":"Discovery"}' | jq -r .id)
CHAT=$(curl -s localhost:$PORT/v1/cases/$CASE/projects/$PROJ/chats $H -d '{"name":"Prep"}' | jq -r .id)

# Write a markdown memory note.
curl -s localhost:$PORT/v1/cases/$CASE/projects/$PROJ/chats/$CHAT/notes $H \
  -d '{"title":"Email timing","body":"# Email\nThe email was sent on 2024-03-02.","tags":["deposition"]}'

# Retrieve it via hybrid search, with provenance.
curl -s localhost:$PORT/v1/search $H \
  -d "{\"query\":\"when was the email sent\",\"case_id\":\"$CASE\"}" | jq '.results[0].provenance'

# Ingest a document (PDF/image needs the optional `ingest` extra; text always works).
curl -s localhost:$PORT/ingest \
  -F "file=@./exhibit.txt" -F "case=$CASE" -F "project=$PROJ" -F "chat=$CHAT"
```

### Inspect the source of truth

Everything an agent "remembers" is a plain markdown file you can read, `grep`, and `git diff`:

```bash
# Desktop-from-source: ~/.terra ; Docker server: ./terra-data
find ~/.terra/cases -name '*.md' | head
git -C ~/.terra log --oneline    # full audit history of every memory
```

The folder tree is `cases/<case>/projects/<project>/chats/<chat>/`, with a per-chat
`memory/` folder for distilled memories and an `assets/` folder for preserved binaries. See
[note-format.md](note-format.md) for the layout and [note-schema.md](note-schema.md) for the
frontmatter schema.

---

## Where to next

- The full doc map and recommended reading order: [index.md](index.md).
- How your agents connect: [api.md](api.md).
- Why three stores and how they stay consistent: [architecture.md](architecture.md) and
  [consistency-spec.md](consistency-spec.md).
