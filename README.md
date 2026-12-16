# RUCAI

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20622874-blue)](https://doi.org/10.5281/zenodo.20622874)

RUCAI is a self-hosted teaching and supervision platform developed at Roskilde University. Teachers choose the readings, design activities and decide what students can explore in a separate chat. The interface supports Danish and English.

## From a reading list to a seminar

1. **Build a course.** Upload PDFs, Word documents (.docx) or PowerPoint slides (.pptx). Organise them by teaching session, reuse material from your personal library or paste a Moodle course plan. Slide text is indexed, not speaker notes.
2. **Prepare a discussion.** Ask the teacher chat to compare two authors. Check the cited passages in the readings. Turn the comparison into a classroom exercise and add it to a copy of your slide deck.
3. **Teach together.** Invite another teacher under *Course information → Teachers on the course*. Co-teachers share materials, exercises and student access codes. Use the Notice board for handover notes. Teacher chats remain separate.
4. **Publish a student chat.** Choose the material and instructions, preview the chat and share its access details privately. Students can ask for feedback on a draft. Teachers cannot browse individual student conversations through the teaching interface.

RUCAI retrieves passages, not necessarily every relevant text. Check quotations, citations and coverage before relying on an answer. For changes between versions, see [Releases](https://github.com/RUC-Digital-Media-Lab/RUCAI/releases).

## Run a local pilot

Start in the repository root with `uv`, PostgreSQL with pgvector installed, and a running Ollama service. The commands below assume a Unix shell, Python 3.14 and local PostgreSQL administrator access. Use a new database, never a production database. The database role must own the new database and be allowed to connect locally.

```sh
uv venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.txt
uv pip check --python .venv/bin/python
createuser --pwprompt rucai
createdb --owner=rucai rucai
psql -v ON_ERROR_STOP=1 -d rucai -c 'CREATE EXTENSION IF NOT EXISTS vector;'
```

Enable `vector` **before** starting the API. The application registers its vector type on the first connection and creates the remaining schema at startup.

Create a private `.env` in the repository root with permissions `0600`. Replace the two values in angle brackets before starting. Use different, randomly generated passwords. Do not copy production credentials or commit this file.

```dotenv
DB_HOST=127.0.0.1
DB_PORT=5432
DB_NAME=rucai
DB_USER=rucai
DB_PASSWORD=<database password chosen above>
AUTH_USERNAME=teacher
AUTH_PASSWORD=<unique teacher password>
OLLAMA_BASE_URL=http://127.0.0.1:11434
EMBED_MODEL=bge-m3
CHAT_MODEL=gemma4:12b
```

For a single local teacher, the environment login applies only when no user file exists. With `AUTH_USERS_FILE` (default `data/auth_users.json`) the file takes precedence. Give each co-teacher a separate account before inviting them. Inviting someone does not provision an account.

```sh
ollama pull bge-m3
ollama pull gemma4:12b
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8011 --workers 1
```

Open `http://127.0.0.1:8011/` and sign in. `GET /health` checks the API, not model readiness. To check the full workflow, upload a short document you may use, wait for processing and ask a question with a verifiable answer. Confirm the cited passage matches the document.

## Data and deployment

- FastAPI serves the browser interface and API. PostgreSQL stores course data, messages and pgvector embeddings. Protect both the database and `DATA_ROOT` (default `data/`), including backups. Keep one worker because sessions and some job state are held in memory.
- Local Ollama is the default. Optional SDU processing can send prompts, conversation history and retrieved passages to an external service. Review provider settings before using confidential material. Model and OCR setup can require downloads.
- Moodle sign-in (`MOODLE_LOGIN=on`) requires a compatible Moodle site and mobile service. Configure `MOODLE_URL` for your institution. Zotero imports require access to the relevant library. Experimental audio and article tools may require additional services; they are not prerequisites for course chat.
- Before network deployment, review authentication, TLS, secure cookies (`COOKIE_SECURE=1`), access to files, retention, copyright and institutional privacy requirements. Review institution-specific contact links and integrations. Do not expose PostgreSQL or Ollama publicly.

## Test

Use a disposable database with `vector` enabled, separate credentials and a temporary data directory. Point the `DB_*` settings at that database. From a clean checkout without a production `.env`, run:

```sh
export DATA_ROOT="$(mktemp -d)"
.venv/bin/python -c 'from app.db import ensure_schema; from app.config import load_settings; ensure_schema(load_settings())'
.venv/bin/python -m pytest -q
```

The automated suite does not certify external integrations or the quality of model responses.

## License

[MIT](LICENSE). The license covers the software, not uploaded readings, third-party model weights or course content.
