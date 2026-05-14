# Remote DB + Dashboard (Docker)

## 1. Prepare env files

Create local config files from examples:

```powershell
Copy-Item .env.api.example .env.api
Copy-Item .env.detector.example .env.detector
```

Important:
- `INGEST_SHARED_TOKEN` in `.env.api` must equal `REMOTE_INGEST_SHARED_TOKEN` in `.env.detector`.
- `EVIDENCE_HMAC_KEY` in `.env.api` must equal `EVIDENCE_HMAC_KEY` in `.env.detector`.
- Set strong secrets before production use.

## 2. Start containers

```powershell
docker compose up -d --build
```

Services:
- `db` (PostgreSQL): `localhost:5432`
- `api` (Node.js backend): `http://localhost:8081`
- `dashboard` (React UI): `http://localhost:8080`
- `adminer` (DB GUI): `http://localhost:8082`

Adminer DB login:
- System: `PostgreSQL`
- Server: `db`
- Username: `violations`
- Password: `violations`
- Database: `violations`

## 3. Run detector client

```powershell
python .\detector\violation_detector_client.py
```

The client sends manifest updates on:
- case creation
- evidence video finalization

## 4. Verify API is alive

```powershell
Invoke-RestMethod http://127.0.0.1:8081/api/health
```

## 5. Register verified camera in dashboard

Open `http://127.0.0.1:8080`, use **Register Verified Camera**:
- `camera_id` from manifest
- `camera_identity_hash` from manifest

Dashboard combines this hash with internal backend key part and marks cases as verified.

## 6. Review violations in dashboard

In **Recent Cases** click **Review**:
- Watch uploaded evidence video.
- Confirm (`confirmed`) or cancel (`cancelled`) violation.
- Manually correct plate text (for OCR mistakes) and save.

## 7. Useful commands

```powershell
docker compose logs -f api
docker compose logs -f dashboard
docker compose logs -f db
docker compose down
```
