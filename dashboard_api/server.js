import cors from "cors";
import crypto from "crypto";
import express from "express";
import fs from "fs";
import path from "path";
import { spawnSync } from "child_process";
import { fileURLToPath } from "url";
import pg from "pg";

const { Pool } = pg;

function loadEnvFile(filePath) {
  if (!filePath || !fs.existsSync(filePath)) {
    return;
  }
  const content = fs.readFileSync(filePath, "utf-8");
  for (const rawLine of content.split(/\r?\n/)) {
    const line = String(rawLine || "").trim();
    if (!line || line.startsWith("#")) {
      continue;
    }
    const eq = line.indexOf("=");
    if (eq <= 0) {
      continue;
    }
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (
      value.length >= 2 &&
      ((value.startsWith('"') && value.endsWith('"')) ||
        (value.startsWith("'") && value.endsWith("'")))
    ) {
      value = value.slice(1, -1);
    }
    if (!Object.prototype.hasOwnProperty.call(process.env, key)) {
      process.env[key] = value;
    }
  }
}

const CURRENT_FILE_PATH = fileURLToPath(import.meta.url);
const CURRENT_DIR = path.dirname(CURRENT_FILE_PATH);
const ENV_CANDIDATES = [
  process.env.API_ENV_FILE ? path.resolve(process.env.API_ENV_FILE) : null,
  path.resolve(process.cwd(), ".env.api"),
  path.resolve(process.cwd(), "..", ".env.api"),
  path.resolve(CURRENT_DIR, "..", ".env.api"),
].filter(Boolean);
for (const envPath of ENV_CANDIDATES) {
  loadEnvFile(envPath);
}

function envInt(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || raw === "") {
    return fallback;
  }
  const value = Number.parseInt(String(raw), 10);
  return Number.isFinite(value) ? value : fallback;
}

function envFloat(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || raw === "") {
    return fallback;
  }
  const value = Number.parseFloat(String(raw));
  return Number.isFinite(value) ? value : fallback;
}

function envBool(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || raw === "") {
    return fallback;
  }
  const normalized = String(raw).trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(normalized)) {
    return true;
  }
  if (["0", "false", "no", "off"].includes(normalized)) {
    return false;
  }
  return fallback;
}

function envStr(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null) {
    return fallback;
  }
  return String(raw);
}

const CONFIG = {
  API_HOST: envStr("API_HOST", "0.0.0.0"),
  API_PORT: envInt("API_PORT", 8081),
  DB_HOST: envStr("DB_HOST", "db"),
  DB_PORT: envInt("DB_PORT", 5432),
  DB_NAME: envStr("DB_NAME", "violations"),
  DB_USER: envStr("DB_USER", "violations"),
  DB_PASSWORD: envStr("DB_PASSWORD", ""),
  DASHBOARD_TITLE: envStr("DASHBOARD_TITLE", "Violation Dashboard"),
  DASHBOARD_KEY_PART: envStr("DASHBOARD_KEY_PART", ""),
  MEDIA_ROOT: envStr("MEDIA_ROOT", "/data/media"),
  MEDIA_MAX_FILE_BYTES: envInt("MEDIA_MAX_FILE_BYTES", 180 * 1024 * 1024),
  MIN_VIDEO_DURATION_SEC: envFloat("MIN_VIDEO_DURATION_SEC", 0.2),
  AUTH_TOKEN_TTL_MS: envInt("AUTH_TOKEN_TTL_MS", 12 * 60 * 60 * 1000),
  AUTH_PASSWORD_PEPPER: envStr("AUTH_PASSWORD_PEPPER", ""),
  AUTH_PASSWORD_SCRYPT_N: envInt("AUTH_PASSWORD_SCRYPT_N", 16384),
  INGEST_SHARED_TOKEN: envStr("INGEST_SHARED_TOKEN", ""),
  EVIDENCE_HMAC_KEY: envStr("EVIDENCE_HMAC_KEY", ""),
  ENABLE_BOOTSTRAP_ADMIN: envBool("ENABLE_BOOTSTRAP_ADMIN", true),
  BOOTSTRAP_ADMIN_USERNAME: envStr("BOOTSTRAP_ADMIN_USERNAME", ""),
  BOOTSTRAP_ADMIN_PASSWORD: envStr("BOOTSTRAP_ADMIN_PASSWORD", ""),
  BOOTSTRAP_ADMIN_DISPLAY_NAME: envStr("BOOTSTRAP_ADMIN_DISPLAY_NAME", "Central Admin"),
  CORS_ORIGIN: envStr("CORS_ORIGIN", ""),
};

const WEB_PLAYABLE_VIDEO_CODECS = new Set(["h264", "hevc", "vp8", "vp9", "av1"]);
const AUTH_SESSIONS = new Map();

fs.mkdirSync(CONFIG.MEDIA_ROOT, { recursive: true });

const pool = new Pool({
  host: CONFIG.DB_HOST,
  port: CONFIG.DB_PORT,
  database: CONFIG.DB_NAME,
  user: CONFIG.DB_USER,
  password: CONFIG.DB_PASSWORD,
  max: 15,
});

const app = express();
const corsOrigins = String(CONFIG.CORS_ORIGIN || "")
  .split(",")
  .map((value) => value.trim())
  .filter(Boolean);
app.use(cors(corsOrigins.length > 0 ? { origin: corsOrigins } : undefined));
app.use(express.json({ limit: "250mb" }));
app.use("/media", requireMediaAuth, express.static(CONFIG.MEDIA_ROOT));

const SCHEMA_SQL = `
DO $$
DECLARE
    legacy_kind CHAR;
BEGIN
    SELECT c.relkind
    INTO legacy_kind
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public'
      AND c.relname = 'violations';

    IF legacy_kind = 'r' AND to_regclass('public.violations_legacy') IS NULL THEN
        ALTER TABLE violations RENAME TO violations_legacy;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS violation_cases (
    case_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending_review', 'confirmed', 'cancelled')),
    violation_type TEXT NOT NULL,
    camera_id TEXT,
    manifest_sha256 TEXT,
    track_id INTEGER,
    case_dir TEXT NOT NULL,
    manifest_json JSONB NOT NULL,
    last_updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_camera_attestations (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    camera_identity_hash TEXT,
    camera_verification_method TEXT,
    camera_attestation_hmac TEXT,
    camera_attestation_alg TEXT,
    camera_attestation_key_env TEXT
);

CREATE TABLE IF NOT EXISTS case_detection_details (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    stable_light_state TEXT,
    raw_light_state TEXT,
    direction TEXT,
    motion_angle_deg DOUBLE PRECISION,
    monitored_motion_lane TEXT,
    crossing_x INTEGER,
    crossing_y INTEGER,
    stop_line_source TEXT,
    bbox_x1 INTEGER,
    bbox_y1 INTEGER,
    bbox_x2 INTEGER,
    bbox_y2 INTEGER,
    frame_width INTEGER,
    frame_height INTEGER
);

CREATE TABLE IF NOT EXISTS case_locations (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    geo_provider TEXT,
    geo_town TEXT,
    geo_lat DOUBLE PRECISION,
    geo_lon DOUBLE PRECISION,
    geo_map_x INTEGER,
    geo_map_y INTEGER,
    geo_label TEXT
);

CREATE TABLE IF NOT EXISTS case_plate_reads (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    plate_text TEXT,
    plate_confidence DOUBLE PRECISION,
    plate_file TEXT
);

CREATE TABLE IF NOT EXISTS case_evidence (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    evidence_file TEXT,
    evidence_sha256 TEXT,
    evidence_hmac_sha256 TEXT,
    evidence_hmac_key_env TEXT,
    evidence_video_file TEXT,
    evidence_video_sha256 TEXT,
    evidence_video_fps INTEGER,
    evidence_video_frame_count INTEGER,
    evidence_pre_seconds INTEGER,
    evidence_post_seconds INTEGER
);

CREATE TABLE IF NOT EXISTS case_reviews (
    case_id TEXT PRIMARY KEY REFERENCES violation_cases(case_id) ON DELETE CASCADE,
    plate_text_manual TEXT,
    review_note TEXT,
    reviewed_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS verified_cameras (
    camera_id TEXT PRIMARY KEY,
    verification_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    verified_at_utc TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS dashboard_users (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
    display_name TEXT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    created_by TEXT
);

ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS plate_text_manual TEXT;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS review_note TEXT;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS reviewed_at_utc TEXT;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_provider TEXT;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_town TEXT;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_lat DOUBLE PRECISION;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_lon DOUBLE PRECISION;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_map_x INTEGER;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_map_y INTEGER;
ALTER TABLE IF EXISTS violations_legacy ADD COLUMN IF NOT EXISTS geo_label TEXT;

DO $$
BEGIN
    IF to_regclass('public.violations_legacy') IS NOT NULL THEN
        INSERT INTO violation_cases (
            case_id, created_at_utc, status, violation_type, camera_id, manifest_sha256,
            track_id, case_dir, manifest_json, last_updated_utc
        )
        SELECT
            case_id, created_at_utc, status, violation_type, camera_id, manifest_sha256,
            track_id, case_dir, manifest_json, last_updated_utc
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_camera_attestations (
            case_id, camera_identity_hash, camera_verification_method, camera_attestation_hmac,
            camera_attestation_alg, camera_attestation_key_env
        )
        SELECT
            case_id, camera_identity_hash, camera_verification_method, camera_attestation_hmac,
            camera_attestation_alg, camera_attestation_key_env
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_detection_details (
            case_id, stable_light_state, raw_light_state, direction, motion_angle_deg,
            monitored_motion_lane, crossing_x, crossing_y, stop_line_source, bbox_x1,
            bbox_y1, bbox_x2, bbox_y2, frame_width, frame_height
        )
        SELECT
            case_id, stable_light_state, raw_light_state, direction, motion_angle_deg,
            monitored_motion_lane, crossing_x, crossing_y, stop_line_source, bbox_x1,
            bbox_y1, bbox_x2, bbox_y2, frame_width, frame_height
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_locations (
            case_id, geo_provider, geo_town, geo_lat, geo_lon, geo_map_x, geo_map_y, geo_label
        )
        SELECT
            case_id, geo_provider, geo_town, geo_lat, geo_lon, geo_map_x, geo_map_y, geo_label
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_plate_reads (
            case_id, plate_text, plate_confidence, plate_file
        )
        SELECT
            case_id, plate_text, plate_confidence, plate_file
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_evidence (
            case_id, evidence_file, evidence_sha256, evidence_hmac_sha256, evidence_hmac_key_env,
            evidence_video_file, evidence_video_sha256, evidence_video_fps,
            evidence_video_frame_count, evidence_pre_seconds, evidence_post_seconds
        )
        SELECT
            case_id, evidence_file, evidence_sha256, evidence_hmac_sha256, evidence_hmac_key_env,
            evidence_video_file, evidence_video_sha256, evidence_video_fps,
            evidence_video_frame_count, evidence_pre_seconds, evidence_post_seconds
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;

        INSERT INTO case_reviews (
            case_id, plate_text_manual, review_note, reviewed_at_utc
        )
        SELECT
            case_id, plate_text_manual, review_note, reviewed_at_utc
        FROM violations_legacy
        ON CONFLICT (case_id) DO NOTHING;
    END IF;
END $$;

DROP TABLE IF EXISTS violations_legacy;

CREATE INDEX IF NOT EXISTS idx_violation_cases_created_at
ON violation_cases(created_at_utc DESC);

CREATE INDEX IF NOT EXISTS idx_violation_cases_status
ON violation_cases(status);

CREATE INDEX IF NOT EXISTS idx_violation_cases_camera
ON violation_cases(camera_id);

CREATE INDEX IF NOT EXISTS idx_dashboard_users_role
ON dashboard_users(role);
`;

const CASE_COLUMNS = [
  "case_id",
  "created_at_utc",
  "status",
  "violation_type",
  "camera_id",
  "manifest_sha256",
  "track_id",
  "case_dir",
  "manifest_json",
  "last_updated_utc",
];

const CASE_CAMERA_ATTESTATION_COLUMNS = [
  "case_id",
  "camera_identity_hash",
  "camera_verification_method",
  "camera_attestation_hmac",
  "camera_attestation_alg",
  "camera_attestation_key_env",
];

const CASE_DETECTION_COLUMNS = [
  "case_id",
  "stable_light_state",
  "raw_light_state",
  "direction",
  "motion_angle_deg",
  "monitored_motion_lane",
  "crossing_x",
  "crossing_y",
  "stop_line_source",
  "bbox_x1",
  "bbox_y1",
  "bbox_x2",
  "bbox_y2",
  "frame_width",
  "frame_height",
];

const CASE_LOCATION_COLUMNS = [
  "case_id",
  "geo_provider",
  "geo_town",
  "geo_lat",
  "geo_lon",
  "geo_map_x",
  "geo_map_y",
  "geo_label",
];

const CASE_PLATE_COLUMNS = [
  "case_id",
  "plate_text",
  "plate_confidence",
  "plate_file",
];

const CASE_EVIDENCE_COLUMNS = [
  "case_id",
  "evidence_file",
  "evidence_sha256",
  "evidence_hmac_sha256",
  "evidence_hmac_key_env",
  "evidence_video_file",
  "evidence_video_sha256",
  "evidence_video_fps",
  "evidence_video_frame_count",
  "evidence_pre_seconds",
  "evidence_post_seconds",
];

const CASE_REVIEW_COLUMNS = [
  "case_id",
  "plate_text_manual",
  "review_note",
  "reviewed_at_utc",
];

const CASE_SELECT_SQL = `
SELECT
  c.case_id,
  c.created_at_utc,
  c.status,
  c.violation_type,
  c.camera_id,
  c.manifest_sha256,
  c.track_id,
  c.case_dir,
  c.manifest_json,
  c.last_updated_utc,
  ca.camera_identity_hash,
  ca.camera_verification_method,
  ca.camera_attestation_hmac,
  ca.camera_attestation_alg,
  ca.camera_attestation_key_env,
  d.stable_light_state,
  d.raw_light_state,
  d.direction,
  d.motion_angle_deg,
  d.monitored_motion_lane,
  d.crossing_x,
  d.crossing_y,
  d.stop_line_source,
  d.bbox_x1,
  d.bbox_y1,
  d.bbox_x2,
  d.bbox_y2,
  d.frame_width,
  d.frame_height,
  l.geo_provider,
  l.geo_town,
  l.geo_lat,
  l.geo_lon,
  l.geo_map_x,
  l.geo_map_y,
  l.geo_label,
  p.plate_text,
  p.plate_confidence,
  p.plate_file,
  e.evidence_file,
  e.evidence_sha256,
  e.evidence_hmac_sha256,
  e.evidence_hmac_key_env,
  e.evidence_video_file,
  e.evidence_video_sha256,
  e.evidence_video_fps,
  e.evidence_video_frame_count,
  e.evidence_pre_seconds,
  e.evidence_post_seconds,
  r.plate_text_manual,
  r.review_note,
  r.reviewed_at_utc
FROM violation_cases c
LEFT JOIN case_camera_attestations ca ON ca.case_id = c.case_id
LEFT JOIN case_detection_details d ON d.case_id = c.case_id
LEFT JOIN case_locations l ON l.case_id = c.case_id
LEFT JOIN case_plate_reads p ON p.case_id = c.case_id
LEFT JOIN case_evidence e ON e.case_id = c.case_id
LEFT JOIN case_reviews r ON r.case_id = c.case_id
`;

function buildUpsertSql(tableName, columns, updateColumns) {
  return `
INSERT INTO ${tableName} (${columns.join(", ")})
VALUES (${columns.map((_, idx) => `$${idx + 1}`).join(", ")})
ON CONFLICT (case_id) DO UPDATE SET
${updateColumns.map((column) => `${column} = EXCLUDED.${column}`).join(", ")}
`;
}

const CASE_UPSERT_SQL = `
INSERT INTO violation_cases (${CASE_COLUMNS.join(", ")})
VALUES (${CASE_COLUMNS.map((_, idx) => `$${idx + 1}`).join(", ")})
ON CONFLICT (case_id) DO UPDATE SET
  created_at_utc = EXCLUDED.created_at_utc,
  status = CASE
    WHEN violation_cases.status IN ('confirmed', 'cancelled') THEN violation_cases.status
    ELSE EXCLUDED.status
  END,
  violation_type = EXCLUDED.violation_type,
  camera_id = EXCLUDED.camera_id,
  manifest_sha256 = EXCLUDED.manifest_sha256,
  track_id = EXCLUDED.track_id,
  case_dir = EXCLUDED.case_dir,
  manifest_json = EXCLUDED.manifest_json,
  last_updated_utc = EXCLUDED.last_updated_utc
`;

const CASE_CAMERA_ATTESTATION_UPSERT_SQL = buildUpsertSql(
  "case_camera_attestations",
  CASE_CAMERA_ATTESTATION_COLUMNS,
  CASE_CAMERA_ATTESTATION_COLUMNS.filter((column) => column !== "case_id")
);
const CASE_DETECTION_UPSERT_SQL = buildUpsertSql(
  "case_detection_details",
  CASE_DETECTION_COLUMNS,
  CASE_DETECTION_COLUMNS.filter((column) => column !== "case_id")
);
const CASE_LOCATION_UPSERT_SQL = buildUpsertSql(
  "case_locations",
  CASE_LOCATION_COLUMNS,
  CASE_LOCATION_COLUMNS.filter((column) => column !== "case_id")
);
const CASE_PLATE_UPSERT_SQL = buildUpsertSql(
  "case_plate_reads",
  CASE_PLATE_COLUMNS,
  CASE_PLATE_COLUMNS.filter((column) => column !== "case_id")
);
const CASE_EVIDENCE_UPSERT_SQL = buildUpsertSql(
  "case_evidence",
  CASE_EVIDENCE_COLUMNS,
  CASE_EVIDENCE_COLUMNS.filter((column) => column !== "case_id")
);

function nowUtcIso() {
  return new Date().toISOString();
}

function toInt(value) {
  if (value === null || value === undefined) {
    return null;
  }
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : null;
}

function toFloat(value) {
  if (value === null || value === undefined) {
    return null;
  }
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function sha256Hex(buffer) {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

function hmacSha256Hex(key, payload) {
  return crypto.createHmac("sha256", Buffer.from(String(key || ""), "utf-8")).update(payload).digest("hex");
}

function deepSortObject(value) {
  if (Array.isArray(value)) {
    return value.map((item) => deepSortObject(item));
  }
  if (value && typeof value === "object") {
    const output = {};
    for (const key of Object.keys(value).sort()) {
      output[key] = deepSortObject(value[key]);
    }
    return output;
  }
  return value;
}

const MANIFEST_ATTESTATION_EXCLUDED_FIELDS = new Set([
  "camera_attestation_hmac",
  "manifest_sha256",
]);

function canonicalManifestBytes(manifest) {
  const payload = {};
  for (const [key, value] of Object.entries(manifest || {})) {
    if (!MANIFEST_ATTESTATION_EXCLUDED_FIELDS.has(key)) {
      payload[key] = value;
    }
  }
  return Buffer.from(JSON.stringify(deepSortObject(payload)), "utf-8");
}

function verifyManifestIntegrity(manifest) {
  const declared = String(manifest?.manifest_sha256 || "").trim().toLowerCase();
  if (!declared) {
    return { ok: false, error: "missing_manifest_sha256" };
  }
  const actual = sha256Hex(canonicalManifestBytes(manifest));
  if (!safeCompareStrings(actual, declared)) {
    return { ok: false, error: "manifest_sha256_mismatch" };
  }
  return { ok: true };
}

function buildEvidenceHmacPayload(caseId, evidenceSha256) {
  return Buffer.from(`${String(caseId || "")}:${String(evidenceSha256 || "")}`, "utf-8");
}

function verifyEvidenceHmac(manifest, evidenceBytes, evidenceSha256) {
  const declaredHmac = String(manifest?.evidence_hmac_sha256 || "").trim().toLowerCase();
  if (!declaredHmac) {
    return { ok: false, error: "missing_evidence_hmac_sha256" };
  }
  if (!CONFIG.EVIDENCE_HMAC_KEY) {
    return { ok: false, error: "server_missing_evidence_hmac_key" };
  }
  const payload = Buffer.concat([
    evidenceBytes,
    buildEvidenceHmacPayload(manifest.case_id, evidenceSha256),
  ]);
  const actualHmac = hmacSha256Hex(CONFIG.EVIDENCE_HMAC_KEY, payload);
  if (!safeCompareStrings(actualHmac, declaredHmac)) {
    return { ok: false, error: "evidence_hmac_mismatch" };
  }
  return { ok: true };
}

function computeVerificationHash(cameraIdentityHash) {
  return sha256Hex(Buffer.from(`${cameraIdentityHash}:${CONFIG.DASHBOARD_KEY_PART}`, "utf-8"));
}

function sanitizeCaseId(caseId) {
  return String(caseId || "").replace(/[^a-zA-Z0-9._-]/g, "_");
}

function sanitizeFileName(fileName) {
  const base = path.basename(String(fileName || ""));
  return base.replace(/[^a-zA-Z0-9._-]/g, "_");
}

function mediaRelativeUrl(caseId, fileName) {
  if (!caseId || !fileName) {
    return null;
  }
  return `/media/${encodeURIComponent(caseId)}/${encodeURIComponent(fileName)}`;
}

function normalizePlate(value) {
  if (typeof value !== "string") {
    return null;
  }
  const cleaned = value.trim().toUpperCase();
  return cleaned.length > 0 ? cleaned : null;
}

function normalizeUsername(value) {
  const username = String(value || "").trim().toLowerCase();
  if (!/^[a-z0-9._-]{3,32}$/.test(username)) {
    return null;
  }
  return username;
}

function passwordSaltBytes(saltHex) {
  if (!/^[a-f0-9]{32}$/i.test(String(saltHex || ""))) {
    throw new Error("invalid_password_salt");
  }
  return Buffer.from(String(saltHex), "hex");
}

function passwordPepperBuffer() {
  return Buffer.from(String(CONFIG.AUTH_PASSWORD_PEPPER || ""), "utf-8");
}

function derivePasswordHashHex(password, saltHex) {
  const salt = passwordSaltBytes(saltHex);
  const pepper = passwordPepperBuffer();
  const key = crypto.scryptSync(
    Buffer.from(String(password || ""), "utf-8"),
    Buffer.concat([salt, pepper]),
    64,
    { N: Math.max(1024, Number(CONFIG.AUTH_PASSWORD_SCRYPT_N) || 16384) }
  );
  return key.toString("hex");
}

function hashPassword(password) {
  const saltHex = crypto.randomBytes(16).toString("hex");
  const hashHex = derivePasswordHashHex(password, saltHex);
  return `scrypt$${saltHex}$${hashHex}`;
}

function safeCompareStrings(a, b) {
  const left = Buffer.from(String(a || ""), "utf-8");
  const right = Buffer.from(String(b || ""), "utf-8");
  if (left.length !== right.length) {
    return false;
  }
  return crypto.timingSafeEqual(left, right);
}

function verifyPassword(password, storedHash) {
  const value = String(storedHash || "");
  if (value.startsWith("scrypt$")) {
    const parts = value.split("$");
    if (parts.length !== 3) {
      return { ok: false, shouldUpgrade: false };
    }
    const [, saltHex, expectedHex] = parts;
    try {
      const actualHex = derivePasswordHashHex(password, saltHex);
      return {
        ok: safeCompareStrings(actualHex, String(expectedHex || "")),
        shouldUpgrade: false,
      };
    } catch (_error) {
      return { ok: false, shouldUpgrade: false };
    }
  }

  // Legacy compatibility for pre-migration rows.
  const legacy = sha256Hex(
    Buffer.from(`dashboard-auth-salt-v1:${String(password || "")}`, "utf-8")
  );
  return {
    ok: safeCompareStrings(legacy, value),
    shouldUpgrade: true,
  };
}

function pruneExpiredSessions() {
  const now = Date.now();
  for (const [token, session] of AUTH_SESSIONS.entries()) {
    if (!session || session.expires_at_ms <= now) {
      AUTH_SESSIONS.delete(token);
    }
  }
}

function issueSession(user) {
  pruneExpiredSessions();
  const token = crypto.randomBytes(24).toString("hex");
  const expiresAtMs = Date.now() + CONFIG.AUTH_TOKEN_TTL_MS;
  const session = {
    token,
    username: user.username,
    role: user.role,
    display_name: user.display_name,
    expires_at_ms: expiresAtMs,
  };
  AUTH_SESSIONS.set(token, session);
  return session;
}

function extractBearerToken(req) {
  const value = String(req.headers.authorization || "");
  if (!value.startsWith("Bearer ")) {
    return null;
  }
  const token = value.slice("Bearer ".length).trim();
  return token || null;
}

function getSessionByToken(token) {
  pruneExpiredSessions();
  if (!token) {
    return null;
  }
  return AUTH_SESSIONS.get(token) || null;
}

function requireMediaAuth(req, res, next) {
  const bearer = extractBearerToken(req);
  const queryToken = String(req.query?.token || "").trim();
  const token = bearer || queryToken || null;
  const session = getSessionByToken(token);
  if (!session) {
    res.status(401).json({ error: "media_auth_required" });
    return;
  }
  req.auth = session;
  next();
}

function requireIngestAuth(req, res, next) {
  const sharedToken = String(CONFIG.INGEST_SHARED_TOKEN || "");
  if (!sharedToken) {
    res.status(503).json({ error: "ingest_token_not_configured" });
    return;
  }
  const provided = String(req.headers["x-ingest-token"] || "").trim();
  if (!provided || !safeCompareStrings(sharedToken, provided)) {
    res.status(401).json({ error: "invalid_ingest_token" });
    return;
  }
  next();
}

function requireAuth(req, res, next) {
  const token = extractBearerToken(req);
  const session = getSessionByToken(token);
  if (!session) {
    res.status(401).json({ error: "invalid_or_expired_token" });
    return;
  }
  req.auth = session;
  next();
}

function requireRole(role) {
  return (req, res, next) => {
    const auth = req.auth || null;
    if (!auth || auth.role !== role) {
      res.status(403).json({ error: "forbidden" });
      return;
    }
    next();
  };
}

async function getActiveUserByUsername(username) {
  const result = await pool.query(
    `
    SELECT username, password_hash, role, display_name, is_active
    FROM dashboard_users
    WHERE username = $1
    LIMIT 1
    `,
    [username]
  );
  if (result.rowCount === 0) {
    return null;
  }
  return result.rows[0];
}

async function ensureBootstrapAdminUser() {
  if (!CONFIG.ENABLE_BOOTSTRAP_ADMIN) {
    return;
  }
  const username = normalizeUsername(CONFIG.BOOTSTRAP_ADMIN_USERNAME);
  if (!username) {
    throw new Error("invalid BOOTSTRAP_ADMIN_USERNAME");
  }
  const password = String(CONFIG.BOOTSTRAP_ADMIN_PASSWORD || "");
  if (password.length < 8) {
    throw new Error("BOOTSTRAP_ADMIN_PASSWORD must be at least 8 characters");
  }

  const existing = await pool.query(
    `
    SELECT 1
    FROM dashboard_users
    WHERE username = $1
    LIMIT 1
    `,
    [username]
  );
  if (existing.rowCount > 0) {
    return;
  }

  const passwordHash = hashPassword(CONFIG.BOOTSTRAP_ADMIN_PASSWORD);
  const now = nowUtcIso();
  await pool.query(
    `
    INSERT INTO dashboard_users (
      username, password_hash, role, display_name, is_active, created_at_utc, updated_at_utc, created_by
    )
    VALUES ($1, $2, 'admin', $3, TRUE, $4, $4, 'system')
    `,
    [username, passwordHash, CONFIG.BOOTSTRAP_ADMIN_DISPLAY_NAME, now]
  );
}

function validateVideoFile(videoPath) {
  const probe = spawnSync(
    "ffprobe",
    [
      "-v",
      "error",
      "-print_format",
      "json",
      "-show_format",
      "-show_streams",
      videoPath,
    ],
    { encoding: "utf-8" }
  );

  if (probe.status !== 0) {
    return {
      ok: false,
      error: probe.stderr ? probe.stderr.trim() : "ffprobe_failed",
    };
  }

  let parsed;
  try {
    parsed = JSON.parse(probe.stdout || "{}");
  } catch (error) {
    return {
      ok: false,
      error: `ffprobe_json_parse_error: ${String(error)}`,
    };
  }

  const streams = Array.isArray(parsed.streams) ? parsed.streams : [];
  const format = parsed.format || {};
  const videoStream = streams.find((stream) => stream.codec_type === "video");
  if (!videoStream) {
    return { ok: false, error: "no_video_stream" };
  }

  const formatDuration = Number.parseFloat(String(format.duration || "0"));
  const streamDuration = Number.parseFloat(String(videoStream.duration || "0"));
  const duration = Number.isFinite(formatDuration) && formatDuration > 0
    ? formatDuration
    : Number.isFinite(streamDuration)
      ? streamDuration
      : 0;

  if (!Number.isFinite(duration) || duration < CONFIG.MIN_VIDEO_DURATION_SEC) {
    return {
      ok: false,
      error: `video_duration_too_small:${duration}`,
      duration,
      codec: videoStream.codec_name || null,
    };
  }

  return {
    ok: true,
    duration,
    codec: videoStream.codec_name || null,
    browser_playable: WEB_PLAYABLE_VIDEO_CODECS.has(String(videoStream.codec_name || "").toLowerCase()),
  };
}

function browserVideoName(fileName) {
  const ext = path.extname(fileName);
  const base = fileName.slice(0, fileName.length - ext.length);
  return `${base}_web.mp4`;
}

function transcodeVideoToBrowser(inputPath, outputPath) {
  const transcode = spawnSync(
    "ffmpeg",
    [
      "-y",
      "-i",
      inputPath,
      "-c:v",
      "libx264",
      "-preset",
      "veryfast",
      "-crf",
      "23",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      "-c:a",
      "aac",
      "-b:a",
      "128k",
      outputPath,
    ],
    { encoding: "utf-8" }
  );

  if (transcode.status !== 0) {
    return {
      ok: false,
      error: transcode.stderr ? transcode.stderr.trim() : "ffmpeg_failed",
    };
  }

  const check = validateVideoFile(outputPath);
  if (!check.ok) {
    return {
      ok: false,
      error: check.error || "transcoded_video_invalid",
    };
  }

  return {
    ok: true,
    codec: check.codec || null,
    duration: check.duration || null,
    browser_playable: true,
  };
}

function extractRow(manifest, caseDir) {
  const crossing = manifest.crossing_point || {};
  const stopLine = manifest.stop_line || {};
  const bbox = manifest.bbox_xyxy || {};
  const frameSize = manifest.frame_size || {};
  const geo = manifest.geo || {};

  return {
    case_id: manifest.case_id || null,
    created_at_utc: manifest.created_at_utc || nowUtcIso(),
    status: manifest.status || "pending_review",
    violation_type: manifest.violation_type || "red_light",
    camera_id: manifest.camera_id || null,
    camera_identity_hash: manifest.camera_identity_hash || null,
    camera_verification_method: manifest.camera_verification_method || null,
    camera_attestation_hmac: manifest.camera_attestation_hmac || null,
    camera_attestation_alg: manifest.camera_attestation_alg || null,
    camera_attestation_key_env: manifest.camera_attestation_key_env || null,
    manifest_sha256: manifest.manifest_sha256 || null,
    track_id: toInt(manifest.track_id),
    stable_light_state: manifest.stable_light_state || null,
    raw_light_state: manifest.raw_light_state || null,
    direction: manifest.direction || null,
    motion_angle_deg: toFloat(manifest.motion_angle_deg),
    monitored_motion_lane: manifest.monitored_motion_lane || null,
    crossing_x: toInt(crossing.x),
    crossing_y: toInt(crossing.y),
    stop_line_source: stopLine.source || null,
    bbox_x1: toInt(bbox.x1),
    bbox_y1: toInt(bbox.y1),
    bbox_x2: toInt(bbox.x2),
    bbox_y2: toInt(bbox.y2),
    frame_width: toInt(frameSize.width),
    frame_height: toInt(frameSize.height),
    geo_provider: geo.provider || manifest.geo_provider || null,
    geo_town: geo.town || manifest.geo_town || null,
    geo_lat: toFloat(geo.lat ?? manifest.geo_lat),
    geo_lon: toFloat(geo.lon ?? manifest.geo_lon),
    geo_map_x: toInt(geo.map_x_pct ?? manifest.geo_map_x),
    geo_map_y: toInt(geo.map_y_pct ?? manifest.geo_map_y),
    geo_label: geo.map_label || manifest.geo_label || null,
    plate_text: manifest.plate_text || null,
    plate_text_manual: null,
    plate_confidence: toFloat(manifest.plate_confidence),
    plate_file: manifest.plate_file || null,
    evidence_file: manifest.evidence_file || null,
    evidence_sha256: manifest.evidence_sha256 || null,
    evidence_hmac_sha256: manifest.evidence_hmac_sha256 || null,
    evidence_hmac_key_env: manifest.evidence_hmac_key_env || null,
    evidence_video_file: manifest.evidence_video_file || null,
    evidence_video_sha256: manifest.evidence_video_sha256 || null,
    evidence_video_fps: toInt(manifest.evidence_video_fps),
    evidence_video_frame_count: toInt(manifest.evidence_video_frame_count),
    evidence_pre_seconds: toInt(manifest.evidence_pre_seconds),
    evidence_post_seconds: toInt(manifest.evidence_post_seconds),
    review_note: null,
    reviewed_at_utc: null,
    case_dir: caseDir || `cases/${manifest.case_id || "unknown"}`,
    manifest_json: manifest,
    last_updated_utc: nowUtcIso(),
  };
}

async function ensureSchema() {
  const client = await pool.connect();
  try {
    await client.query(SCHEMA_SQL);
  } finally {
    client.release();
  }
}

async function loadVerifiedHashMap() {
  const result = await pool.query(
    `
      SELECT camera_id, verification_hash
      FROM verified_cameras
      WHERE is_active = TRUE
    `
  );
  const map = new Map();
  for (const row of result.rows) {
    map.set(String(row.camera_id), String(row.verification_hash));
  }
  return map;
}

function attachVerification(caseRow, verifiedMap) {
  const cameraId = caseRow.camera_id || null;
  const cameraIdentityHash = caseRow.camera_identity_hash || null;
  const expectedHash =
    cameraIdentityHash && CONFIG.DASHBOARD_KEY_PART
      ? computeVerificationHash(cameraIdentityHash)
      : null;
  const registeredHash = cameraId ? verifiedMap.get(String(cameraId)) || null : null;

  return {
    ...caseRow,
    camera_expected_hash: expectedHash,
    camera_registered_hash: registeredHash,
    camera_verified: Boolean(
      expectedHash && registeredHash && expectedHash === registeredHash
    ),
  };
}

function enrichCaseRow(caseRow, verifiedMap) {
  const withVerification = attachVerification(caseRow, verifiedMap);
  const caseId = withVerification.case_id;
  const plateTextOcr = withVerification.plate_text || null;
  const plateTextManual = withVerification.plate_text_manual || null;
  const originalVideoFile = withVerification.evidence_video_file || null;
  let preferredVideoFile = originalVideoFile;

  if (caseId && originalVideoFile) {
    const webFile = browserVideoName(originalVideoFile);
    const webPath = path.join(CONFIG.MEDIA_ROOT, String(caseId), webFile);
    if (fs.existsSync(webPath)) {
      preferredVideoFile = webFile;
    }
  }

  return {
    ...withVerification,
    geo_is_fake: withVerification.geo_provider
      ? String(withVerification.geo_provider).toLowerCase().includes("sim")
      : null,
    plate_text_ocr: plateTextOcr,
    plate_text_effective: plateTextManual || plateTextOcr,
    evidence_video_url: mediaRelativeUrl(caseId, preferredVideoFile),
    evidence_video_url_original: mediaRelativeUrl(caseId, originalVideoFile),
    evidence_image_url: mediaRelativeUrl(caseId, withVerification.evidence_file),
    plate_image_url: mediaRelativeUrl(caseId, withVerification.plate_file),
  };
}

async function upsertCase(manifest, caseDir) {
  const row = extractRow(manifest, caseDir);
  if (!row.case_id) {
    throw new Error("manifest.case_id is required");
  }

  const valuesFor = (columns) => columns.map((column) => {
    if (column === "manifest_json") {
      return JSON.stringify(row[column] || {});
    }
    return row[column] ?? null;
  });

  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    await client.query(CASE_UPSERT_SQL, valuesFor(CASE_COLUMNS));
    await client.query(CASE_CAMERA_ATTESTATION_UPSERT_SQL, valuesFor(CASE_CAMERA_ATTESTATION_COLUMNS));
    await client.query(CASE_DETECTION_UPSERT_SQL, valuesFor(CASE_DETECTION_COLUMNS));
    await client.query(CASE_LOCATION_UPSERT_SQL, valuesFor(CASE_LOCATION_COLUMNS));
    await client.query(CASE_PLATE_UPSERT_SQL, valuesFor(CASE_PLATE_COLUMNS));
    await client.query(CASE_EVIDENCE_UPSERT_SQL, valuesFor(CASE_EVIDENCE_COLUMNS));
    await client.query(
      `
      INSERT INTO case_reviews (${CASE_REVIEW_COLUMNS.join(", ")})
      VALUES (${CASE_REVIEW_COLUMNS.map((_, idx) => `$${idx + 1}`).join(", ")})
      ON CONFLICT (case_id) DO NOTHING
      `,
      valuesFor(CASE_REVIEW_COLUMNS)
    );
    await client.query("COMMIT");
  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
  return row.case_id;
}

async function getCaseRow(caseId) {
  const result = await pool.query(`${CASE_SELECT_SQL} WHERE c.case_id = $1`, [caseId]);
  return result.rowCount > 0 ? result.rows[0] : null;
}

async function getCaseEnriched(caseId) {
  const [row, verifiedMap] = await Promise.all([getCaseRow(caseId), loadVerifiedHashMap()]);
  if (!row) {
    return null;
  }
  return enrichCaseRow(row, verifiedMap);
}

app.get("/api/health", async (_req, res, next) => {
  try {
    await pool.query("SELECT 1");
    res.json({ status: "ok", service: "violations-api" });
  } catch (error) {
    next(error);
  }
});

app.post("/api/auth/login", async (req, res, next) => {
  try {
    const payload = req.body || {};
    const username = normalizeUsername(payload.username);
    const password = String(payload.password || "");
    if (!username || !password) {
      res.status(401).json({ error: "invalid_credentials" });
      return;
    }

    const user = await getActiveUserByUsername(username);
    if (!user || !user.is_active) {
      res.status(401).json({ error: "invalid_credentials" });
      return;
    }
    const passwordCheck = verifyPassword(password, user.password_hash);
    if (!passwordCheck.ok) {
      res.status(401).json({ error: "invalid_credentials" });
      return;
    }
    if (passwordCheck.shouldUpgrade) {
      const upgradedHash = hashPassword(password);
      await pool.query(
        `
        UPDATE dashboard_users
        SET password_hash = $1, updated_at_utc = $2
        WHERE username = $3
        `,
        [upgradedHash, nowUtcIso(), user.username]
      );
    }

    const session = issueSession({
      username: user.username,
      role: user.role,
      display_name: user.display_name || user.username,
    });
    res.json({
      status: "ok",
      token: session.token,
      expires_at_utc: new Date(session.expires_at_ms).toISOString(),
      user: {
        username: session.username,
        role: session.role,
        display_name: session.display_name,
      },
    });
  } catch (error) {
    next(error);
  }
});

app.get("/api/auth/me", requireAuth, (req, res) => {
  const auth = req.auth;
  res.json({
    user: {
      username: auth.username,
      role: auth.role,
      display_name: auth.display_name,
    },
    expires_at_utc: new Date(auth.expires_at_ms).toISOString(),
  });
});

app.post("/api/auth/logout", requireAuth, (req, res) => {
  const token = extractBearerToken(req);
  if (token) {
    AUTH_SESSIONS.delete(token);
  }
  res.json({ status: "ok" });
});

app.get("/api/config", (_req, res) => {
  res.json({
    title: CONFIG.DASHBOARD_TITLE,
    api_port: CONFIG.API_PORT,
    has_dashboard_key: Boolean(CONFIG.DASHBOARD_KEY_PART),
    auth_enabled: true,
    bootstrap_admin_enabled: Boolean(CONFIG.ENABLE_BOOTSTRAP_ADMIN),
  });
});

app.get("/api/admin/users", requireAuth, requireRole("admin"), async (req, res, next) => {
  try {
    const rawLimit = Number.parseInt(String(req.query.limit || "200"), 10);
    const limit = Number.isFinite(rawLimit) ? Math.min(Math.max(rawLimit, 1), 1000) : 200;
    const result = await pool.query(
      `
      SELECT username, role, display_name, is_active, created_at_utc, updated_at_utc, created_by
      FROM dashboard_users
      ORDER BY role ASC, username ASC
      LIMIT $1
      `,
      [limit]
    );
    res.json({ items: result.rows });
  } catch (error) {
    next(error);
  }
});

app.post("/api/admin/operators/register", requireAuth, requireRole("admin"), async (req, res, next) => {
  try {
    const payload = req.body || {};
    const username = normalizeUsername(payload.username);
    const password = String(payload.password || "");
    const displayName = String(payload.display_name || "").trim() || null;

    if (!username || password.length < 6) {
      res.status(422).json({
        error: "username must match [a-z0-9._-]{3,32} and password must be at least 6 chars",
      });
      return;
    }
    if (username === normalizeUsername(CONFIG.BOOTSTRAP_ADMIN_USERNAME)) {
      res.status(422).json({ error: "bootstrap admin user cannot be overridden here" });
      return;
    }

    const now = nowUtcIso();
    await pool.query(
      `
      INSERT INTO dashboard_users (
        username, password_hash, role, display_name, is_active, created_at_utc, updated_at_utc, created_by
      )
      VALUES ($1, $2, 'operator', $3, TRUE, $4, $4, $5)
      ON CONFLICT (username) DO UPDATE SET
        password_hash = EXCLUDED.password_hash,
        role = 'operator',
        display_name = EXCLUDED.display_name,
        is_active = TRUE,
        updated_at_utc = EXCLUDED.updated_at_utc,
        created_by = EXCLUDED.created_by
      `,
      [username, hashPassword(password), displayName, now, req.auth.username]
    );

    const user = await getActiveUserByUsername(username);
    res.json({
      status: "ok",
      item: {
        username: user.username,
        role: user.role,
        display_name: user.display_name,
        is_active: user.is_active,
      },
    });
  } catch (error) {
    next(error);
  }
});

app.post("/api/cases/upsert", requireIngestAuth, async (req, res, next) => {
  try {
    const payload = req.body || {};
    const manifest = payload.manifest;
    const caseDirRaw = String(payload.case_dir || "");
    const caseDir = caseDirRaw.replace(/[^a-zA-Z0-9._/-]/g, "_").slice(0, 240);

    if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
      res.status(422).json({ error: "manifest object is required" });
      return;
    }

    const integrity = verifyManifestIntegrity(manifest);
    if (!integrity.ok) {
      res.status(422).json({ error: integrity.error || "manifest_integrity_failed" });
      return;
    }

    const caseId = await upsertCase(manifest, caseDir || `cases/${manifest.case_id}`);
    res.json({ status: "ok", case_id: caseId });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (message.includes("manifest.case_id")) {
      res.status(422).json({ error: message });
      return;
    }
    next(error);
  }
});

app.post("/api/cases/:caseId/media", requireIngestAuth, async (req, res, next) => {
  try {
    const caseId = sanitizeCaseId(req.params.caseId);
    const payload = req.body || {};
    const files = Array.isArray(payload.files) ? payload.files : [];
    if (files.length === 0) {
      res.status(422).json({ error: "files array is required" });
      return;
    }

    const existing = await getCaseRow(caseId);
    if (!existing) {
      res.status(404).json({ error: "case not found" });
      return;
    }
    let manifest = {};
    if (existing.manifest_json && typeof existing.manifest_json === "object") {
      manifest = existing.manifest_json;
    } else if (typeof existing.manifest_json === "string") {
      try {
        const parsed = JSON.parse(existing.manifest_json);
        if (parsed && typeof parsed === "object") {
          manifest = parsed;
        }
      } catch (_error) {
        manifest = {};
      }
    }
    const manifestIntegrity = verifyManifestIntegrity(manifest);
    if (!manifestIntegrity.ok) {
      res.status(422).json({ error: manifestIntegrity.error || "manifest_integrity_failed" });
      return;
    }

    const caseDir = path.join(CONFIG.MEDIA_ROOT, caseId);
    fs.mkdirSync(caseDir, { recursive: true });

    const saved = [];
    const validation = [];
    for (const file of files) {
      const fileName = sanitizeFileName(file.name);
      const contentB64 = String(file.content_b64 || "");
      if (!fileName || !contentB64) {
        continue;
      }
      const buffer = Buffer.from(contentB64, "base64");
      if (buffer.length === 0) {
        continue;
      }
      if (buffer.length > CONFIG.MEDIA_MAX_FILE_BYTES) {
        res.status(413).json({ error: `file too large: ${fileName}` });
        return;
      }

      const hash = sha256Hex(buffer);
      const declared = file.sha256 ? String(file.sha256) : null;
      if (declared && declared !== hash) {
        res.status(422).json({ error: `sha256 mismatch for ${fileName}` });
        return;
      }

       if (fileName === String(manifest.evidence_file || "")) {
        const manifestEvidenceHash = String(manifest.evidence_sha256 || "");
        if (!manifestEvidenceHash) {
          res.status(422).json({ error: "missing_manifest_evidence_sha256" });
          return;
        }
        if (!safeCompareStrings(manifestEvidenceHash.toLowerCase(), hash.toLowerCase())) {
          res.status(422).json({ error: "evidence_sha256_mismatch" });
          return;
        }
        const hmacCheck = verifyEvidenceHmac(manifest, buffer, hash);
        if (!hmacCheck.ok) {
          res.status(422).json({ error: hmacCheck.error || "evidence_hmac_invalid" });
          return;
        }
      }

      if (fileName === String(manifest.evidence_video_file || "")) {
        const manifestVideoHash = String(manifest.evidence_video_sha256 || "");
        if (manifestVideoHash && !safeCompareStrings(manifestVideoHash.toLowerCase(), hash.toLowerCase())) {
          res.status(422).json({ error: "evidence_video_sha256_mismatch" });
          return;
        }
      }

      const target = path.join(caseDir, fileName);
      fs.writeFileSync(target, buffer);

      if (fileName.toLowerCase().endsWith(".mp4")) {
        const videoCheck = validateVideoFile(target);
        validation.push({ file: fileName, ...videoCheck });
        if (!videoCheck.ok) {
          try {
            fs.unlinkSync(target);
          } catch (_error) {
            // keep original error path
          }
          res.status(422).json({
            error: `invalid_video_file:${fileName}`,
            detail: videoCheck.error || "unknown_video_error",
          });
          return;
        }

        if (!videoCheck.browser_playable) {
          const webFileName = browserVideoName(fileName);
          const webTarget = path.join(caseDir, webFileName);
          const tr = transcodeVideoToBrowser(target, webTarget);
          validation.push({ file: webFileName, source: fileName, transcode: true, ...tr });
          if (!tr.ok) {
            try {
              fs.unlinkSync(webTarget);
            } catch (_error) {
              // ignore cleanup error
            }
          }
        }
      }

      saved.push({
        name: fileName,
        size_bytes: buffer.length,
        sha256: hash,
        url: mediaRelativeUrl(caseId, fileName),
      });
    }

    if (saved.length === 0) {
      res.status(422).json({ error: "no valid files to save" });
      return;
    }

    res.json({ status: "ok", case_id: caseId, saved, validation });
  } catch (error) {
    next(error);
  }
});

app.patch("/api/cases/:caseId/review", requireAuth, async (req, res, next) => {
  try {
    const caseId = req.params.caseId;
    const payload = req.body || {};
    const decision = payload.decision ? String(payload.decision).toLowerCase() : null;
    const manualPlate =
      Object.prototype.hasOwnProperty.call(payload, "plate_text_manual")
        ? normalizePlate(payload.plate_text_manual)
        : undefined;
    const reviewNote =
      Object.prototype.hasOwnProperty.call(payload, "review_note")
        ? String(payload.review_note || "").trim() || null
        : undefined;

    if (decision && !["confirm", "cancel", "reset"].includes(decision)) {
      res.status(422).json({ error: "decision must be confirm, cancel, or reset" });
      return;
    }

    const current = await getCaseRow(caseId);
    if (!current) {
      res.status(404).json({ error: "case not found" });
      return;
    }

    let newStatus = current.status || "pending_review";
    if (decision === "confirm") {
      newStatus = "confirmed";
    } else if (decision === "cancel") {
      newStatus = "cancelled";
    } else if (decision === "reset") {
      newStatus = "pending_review";
    }

    const nextPlate = manualPlate === undefined ? current.plate_text_manual : manualPlate;
    const nextNote = reviewNote === undefined ? current.review_note : reviewNote;
    const reviewedAt = nowUtcIso();

    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      await client.query(
        `
        UPDATE violation_cases
        SET status = $1, last_updated_utc = $2
        WHERE case_id = $3
        `,
        [newStatus, reviewedAt, caseId]
      );
      await client.query(
        `
        INSERT INTO case_reviews (case_id, plate_text_manual, review_note, reviewed_at_utc)
        VALUES ($1, $2, $3, $4)
        ON CONFLICT (case_id) DO UPDATE SET
          plate_text_manual = EXCLUDED.plate_text_manual,
          review_note = EXCLUDED.review_note,
          reviewed_at_utc = EXCLUDED.reviewed_at_utc
        `,
        [caseId, nextPlate, nextNote, reviewedAt]
      );
      await client.query("COMMIT");
    } catch (error) {
      await client.query("ROLLBACK");
      throw error;
    } finally {
      client.release();
    }

    const verifiedMap = await loadVerifiedHashMap();
    const updated = await getCaseRow(caseId);
    res.json({ status: "ok", item: enrichCaseRow(updated, verifiedMap) });
  } catch (error) {
    next(error);
  }
});

app.delete("/api/cases/:caseId", requireAuth, requireRole("admin"), async (req, res, next) => {
  try {
    const caseId = req.params.caseId;
    if (!caseId || !/^[a-zA-Z0-9._-]+$/.test(caseId)) {
      res.status(422).json({ error: "invalid case_id" });
      return;
    }

    const current = await getCaseRow(caseId);
    if (!current) {
      res.status(404).json({ error: "case not found" });
      return;
    }

    await pool.query("DELETE FROM violation_cases WHERE case_id = $1", [caseId]);

    const caseDir = path.join(CONFIG.MEDIA_ROOT, caseId);
    const resolvedRoot = path.resolve(CONFIG.MEDIA_ROOT);
    const resolvedDir  = path.resolve(caseDir);
    if (resolvedDir.startsWith(resolvedRoot + path.sep) && fs.existsSync(resolvedDir)) {
      try {
        fs.rmSync(resolvedDir, { recursive: true, force: true });
      } catch (err) {
        console.warn(`[cases] Failed to remove media dir for ${caseId}:`, err.message);
      }
    }

    res.json({ status: "ok", case_id: caseId });
  } catch (error) {
    next(error);
  }
});

app.get("/api/cases", requireAuth, async (req, res, next) => {
  try {
    const rawLimit = Number.parseInt(String(req.query.limit || "200"), 10);
    const limit = Number.isFinite(rawLimit) ? Math.min(Math.max(rawLimit, 1), 2000) : 200;

    const [casesResult, verifiedMap] = await Promise.all([
      pool.query(`${CASE_SELECT_SQL} ORDER BY c.created_at_utc DESC LIMIT $1`, [limit]),
      loadVerifiedHashMap(),
    ]);

    const items = casesResult.rows.map((row) => enrichCaseRow(row, verifiedMap));
    res.json({ items });
  } catch (error) {
    next(error);
  }
});

app.get("/api/cases/:caseId", requireAuth, async (req, res, next) => {
  try {
    const caseId = req.params.caseId;
    const item = await getCaseEnriched(caseId);
    if (!item) {
      res.status(404).json({ error: "case not found" });
      return;
    }
    res.json(item);
  } catch (error) {
    next(error);
  }
});

app.get("/api/cameras", requireAuth, requireRole("admin"), async (req, res, next) => {
  try {
    const rawLimit = Number.parseInt(String(req.query.limit || "200"), 10);
    const limit = Number.isFinite(rawLimit) ? Math.min(Math.max(rawLimit, 1), 1000) : 200;

    const result = await pool.query(
      `
      SELECT camera_id, verification_hash, is_active, verified_at_utc, notes
      FROM verified_cameras
      ORDER BY verified_at_utc DESC
      LIMIT $1
      `,
      [limit]
    );

    res.json({ items: result.rows });
  } catch (error) {
    next(error);
  }
});

app.post("/api/cameras/register", requireAuth, requireRole("admin"), async (req, res, next) => {
  try {
    const payload = req.body || {};
    const cameraId = String(payload.camera_id || "").trim();
    const cameraIdentityHash = String(payload.camera_identity_hash || "").trim();
    const notes = String(payload.notes || "").trim();

    if (!cameraId || !cameraIdentityHash) {
      res.status(422).json({ error: "camera_id and camera_identity_hash are required" });
      return;
    }

    if (!CONFIG.DASHBOARD_KEY_PART) {
      res.status(400).json({ error: "dashboard key part is not configured" });
      return;
    }

    const verificationHash = computeVerificationHash(cameraIdentityHash);
    const verifiedAt = nowUtcIso();

    await pool.query(
      `
      INSERT INTO verified_cameras (
        camera_id, verification_hash, is_active, verified_at_utc, notes
      )
      VALUES ($1, $2, TRUE, $3, $4)
      ON CONFLICT (camera_id) DO UPDATE SET
        verification_hash = EXCLUDED.verification_hash,
        is_active = TRUE,
        verified_at_utc = EXCLUDED.verified_at_utc,
        notes = EXCLUDED.notes
      `,
      [cameraId, verificationHash, verifiedAt, notes]
    );

    res.json({ status: "ok", camera_id: cameraId, verification_hash: verificationHash });
  } catch (error) {
    next(error);
  }
});

app.use((error, _req, res, _next) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error("[API] Error:", message);
  res.status(500).json({ error: "internal_server_error", detail: message });
});

function validateRuntimeConfig() {
  const required = [
    "AUTH_PASSWORD_PEPPER",
    "DASHBOARD_KEY_PART",
    "INGEST_SHARED_TOKEN",
    "EVIDENCE_HMAC_KEY",
  ];
  const missing = required.filter((name) => !String(CONFIG[name] || "").trim());
  if (missing.length > 0) {
    throw new Error(`Missing required env vars: ${missing.join(", ")}`);
  }
}

validateRuntimeConfig();
await ensureSchema();
await ensureBootstrapAdminUser();

app.listen(CONFIG.API_PORT, CONFIG.API_HOST, () => {
  console.log(
    `[API] Running on http://${CONFIG.API_HOST}:${CONFIG.API_PORT} | DB: ${CONFIG.DB_HOST}:${CONFIG.DB_PORT}/${CONFIG.DB_NAME}`
  );
});
