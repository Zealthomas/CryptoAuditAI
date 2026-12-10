# Testing in VS Code

## 1. Open the backend

Open the repository folder in VS Code. Create and activate a virtual environment from the integrated terminal:

```powershell
cd apps/backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

## 2. Configure required environment variables

Create `apps/backend/.env` from `.env.example` and set `SECRET_KEY` (at least 32 characters) and `ENCRYPTION_KEY` (exactly 32 characters). Do not commit the real `.env` file.

## 3. Run unit tests

From the repository root, with the backend virtual environment active:

```bash
python -m pytest -q
```

The `pytest.ini` config discovers tests under `tests/`. Unit tests use temporary files and need no running Ollama or blockchain node.

## 4. Run live API integration test (optional)

In one terminal, start the backend from `apps/backend`:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal, with the same virtual environment active, set the API URL and run integration tests:

```powershell
$env:CRYPTOAUDITAI_TEST_BASE_URL = "http://127.0.0.1:8000"
python -m pytest -q tests/integration
```

In macOS/Linux use `export CRYPTOAUDITAI_TEST_BASE_URL=http://127.0.0.1:8000`.

## VS Code Test Explorer

Install the Microsoft Python extension, select `.venv` using **Python: Select Interpreter**, then choose **Testing: Configure Python Tests** and select `pytest` with `tests` as the test directory. Unit tests should be discoverable without external services; integration checks skip unless `CRYPTOAUDITAI_TEST_BASE_URL` is set.
