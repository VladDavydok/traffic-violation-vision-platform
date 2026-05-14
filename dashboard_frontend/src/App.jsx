import { useEffect, useMemo, useState } from "react";

const API = import.meta.env.VITE_API_URL || `${window.location.protocol}//${window.location.hostname}:8081`;
const TOKEN_KEY = "violations_dashboard_token";
const LANG_KEY = "violations_dashboard_lang";
const LIMIT = 200;

const TXT = {
  en: {
    home: "Home", login: "Login", logout: "Logout", open: "Open Dashboard",
    heroTag: "Automated Enforcement Platform", heroTitle: "Violation Dashboard",
    heroSub: "Review evidence, verify camera trust and make operator decisions in one secure workflow.",
    about: "About us", mission: "Mission",
    aboutLead: "Transparent violation review with full media evidence and human moderation.",
    about1: "Video, snapshot and plate crop are bundled in every case.",
    about2: "Camera trust is validated by split-key verification hash.",
    about3: "Only admins register operators and verified cameras.",
    missionText: "Reduce false penalties through auditable decisions, role-based access and evidence integrity.",
    flow: "Control Room", flow1: "Camera -> Detector -> API", flow2: "Operator confirms/cancels and fixes plate", flow3: "Trusted camera hash check",
    card1t: "Evidence integrity", card1d: "Media and manifest hashes are stored with every incident.",
    card2t: "Human review", card2d: "Detector proposes, operator decides.",
    card3t: "Admin control", card3d: "Operator and camera management is admin-only.",
    live: "live", saving: "Saving...", saved: "Saved", loadErr: "Load error", expired: "Session expired. Please login again.",
    total: "Total", pending: "Pending", confirmed: "Confirmed", cancelled: "Cancelled", recent: "Recent Cases", review: "Review", caseReview: "Case Review",
    noVideo: "No uploaded video yet.", status: "Status", ocr: "OCR Plate", corrected: "Corrected Plate", note: "Review Note",
    confirm: "Confirm Violation", cancel: "Cancel Violation", save: "Save Plate Only", delete: "Delete Case", deleteConfirm: "Delete this case permanently? Media files will be removed.",
    created: "Created UTC", caseId: "Case ID", camera: "Camera", verified: "Verified", notReg: "not registered", mismatch: "hash mismatch", noData: "insufficient data",
    track: "Track", tl: "TL", direction: "Direction", plate: "Plate", videoHash: "Video Hash", actions: "Actions",
    operators: "Operator Accounts (Admin Only)", opBtn: "Register / Update Operator",
    cameras: "Camera Verification (Admin Only)", camBtn: "Register / Update Camera", verifiedCams: "Verified Cameras",
    username: "Username", password: "Password", displayName: "Display Name", role: "Role", active: "Active", yes: "yes", no: "no",
    cameraId: "Camera ID", cameraHash: "Camera Identity Hash", verificationHash: "Verification Hash", verifiedAt: "Verified At (UTC)", notes: "Notes",
    loginSub: "Accounts are created only by administrator.", signIn: "Sign In", back: "Back to Home", bootstrap: "Bootstrap admin",
    lat: "Lat", lon: "Lon", loc: "Location", noGeo: "No geo in manifest", town: "Town10HD", provider: "simulated-client",
    searchPh: "Search by ID, plate or camera...", filterAll: "All", empty: "No cases match your filters.", close: "Close", dangerZone: "Admin-only · Danger zone", signedInAs: "Signed in as",
    evidenceShot: "Evidence snapshot", plateCrop: "Plate crop", typeLabel: "Type",
  },
  uk: {
    home: "Головна", login: "Вхід", logout: "Вийти", open: "Відкрити Панель",
    heroTag: "Платформа Автоматичного Контролю", heroTitle: "Панель Порушень",
    heroSub: "Переглядайте докази, перевіряйте довіру до камери та ухвалюйте рішення в єдиному процесі.",
    about: "Про нас", mission: "Місія",
    aboutLead: "Прозора перевірка порушень з повним пакетом медіа-доказів і ручною модерацією.",
    about1: "Кожен кейс містить відео, стоп-кадр і кроп номерного знака.",
    about2: "Довіра до камери підтверджується split-key verification hash.",
    about3: "Лише адміністратор керує операторами та верифікацією камер.",
    missionText: "Зменшити хибні штрафи через аудит рішень, рольовий доступ і цілісність доказів.",
    flow: "Control Room", flow1: "Камера -> Детектор -> API", flow2: "Оператор підтверджує/скасовує і править номер", flow3: "Перевірка trusted camera hash",
    card1t: "Цілісність доказів", card1d: "Хеші медіа і маніфесту зберігаються для кожного кейсу.",
    card2t: "Ручна перевірка", card2d: "Детектор пропонує, оператор вирішує.",
    card3t: "Адмін-контроль", card3d: "Керування операторами і камерами лише для адміна.",
    live: "активно", saving: "Збереження...", saved: "Збережено", loadErr: "Помилка завантаження", expired: "Сесія завершена. Увійдіть знову.",
    total: "Всього", pending: "Очікує", confirmed: "Підтверджено", cancelled: "Скасовано", recent: "Останні справи", review: "Переглянути", caseReview: "Перевірка справи",
    noVideo: "Відео ще не завантажено.", status: "Статус", ocr: "OCR Номер", corrected: "Виправлений номер", note: "Нотатка",
    confirm: "Підтвердити порушення", cancel: "Скасувати порушення", save: "Зберегти лише номер", delete: "Видалити справу", deleteConfirm: "Видалити цю справу остаточно? Медіа-файли буде видалено.",
    created: "Час UTC", caseId: "Case ID", camera: "Камера", verified: "Верифіковано", notReg: "не зареєстровано", mismatch: "хеш не збігається", noData: "недостатньо даних",
    track: "Трек", tl: "Світлофор", direction: "Напрямок", plate: "Номер", videoHash: "Хеш відео", actions: "Дії",
    operators: "Оператори (лише адмін)", opBtn: "Створити / Оновити оператора",
    cameras: "Верифікація камер (лише адмін)", camBtn: "Зареєструвати / Оновити камеру", verifiedCams: "Верифіковані камери",
    username: "Логін", password: "Пароль", displayName: "Ім'я", role: "Роль", active: "Активний", yes: "так", no: "ні",
    cameraId: "ID Камери", cameraHash: "Хеш ідентичності камери", verificationHash: "Хеш верифікації", verifiedAt: "Верифіковано (UTC)", notes: "Нотатки",
    loginSub: "Користувачів створює лише адміністратор.", signIn: "Увійти", back: "На головну", bootstrap: "Базовий адмін",
    lat: "Широта", lon: "Довгота", loc: "Локація", noGeo: "Немає geo у маніфесті", town: "Town10HD", provider: "симуляція-клієнт",
    searchPh: "Пошук за ID, номером або камерою...", filterAll: "Усі", empty: "Немає справ за вашими фільтрами.", close: "Закрити", dangerZone: "Лише для адміна · Небезпечна зона", signedInAs: "Вхід як",
    evidenceShot: "Стоп-кадр", plateCrop: "Кроп номера", typeLabel: "Тип",
  },
};

const routeOf = (p) => (p === "/login" ? "login" : p === "/dashboard" ? "dashboard" : "home");
const go = (p, setPage) => { window.history.pushState({}, "", p); setPage(routeOf(p)); };
const statusClass = (s) => (s === "confirmed" ? "pill ok" : s === "cancelled" ? "pill bad" : "pill warn");
const shortHash = (v) => (v ? `${v.slice(0, 16)}...` : "-");
const violationLabel = (v, lang) => {
  if (v === "oncoming_lane") return lang === "uk" ? "Зустрічна смуга" : "Oncoming lane";
  if (v === "red_light") return lang === "uk" ? "Проїзд на червоне" : "Red light";
  return v || "-";
};
const pct = (v, d = 50) => (Number.isFinite(Number(v)) ? Math.max(0, Math.min(100, Number(v))) : d);
const coord = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(6) : "-");
const vBadge = (i, t) => i?.camera_verified
  ? { className: "pill ok", label: t.verified }
  : i?.camera_expected_hash && i?.camera_registered_hash
    ? { className: "pill bad", label: t.mismatch }
    : i?.camera_expected_hash
      ? { className: "pill warn", label: t.notReg }
      : { className: "pill warn", label: t.noData };

function Lang({ lang, setLang }) {
  return <div className="lang-switch"><button type="button" className={`lang-btn ${lang === "en" ? "active" : ""}`} onClick={() => setLang("en")}>EN</button><button type="button" className={`lang-btn ${lang === "uk" ? "active" : ""}`} onClick={() => setLang("uk")}>UA</button></div>;
}

function HomeVisuals() {
  return (
    <div className="visual-grid">
      <article className="visual-card"><svg viewBox="0 0 360 210"><defs><linearGradient id="h1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stopColor="#0c2b61"/><stop offset="100%" stopColor="#1f5ea7"/></linearGradient></defs><rect width="360" height="210" fill="url(#h1)"/><rect x="20" y="24" width="320" height="154" rx="16" fill="rgba(9,20,44,.74)"/><circle cx="76" cy="78" r="24" fill="#2eb2ff"/><rect x="114" y="62" width="178" height="16" rx="8" fill="#8fd8ff"/><rect x="114" y="88" width="130" height="12" rx="6" fill="#5cb9f0"/><rect x="48" y="132" width="264" height="16" rx="8" fill="#ffb247"/></svg></article>
      <article className="visual-card"><svg viewBox="0 0 360 210"><rect width="360" height="210" fill="#e6dece"/><g fill="none" stroke="#727272" strokeWidth="28" strokeLinejoin="round"><path d="M34 36H326V174H34Z"/><path d="M34 105H326"/><path d="M180 36V174"/></g><g stroke="#f2e7ab" strokeWidth="2" strokeDasharray="8 6"><line x1="34" y1="105" x2="326" y2="105"/><line x1="180" y1="36" x2="180" y2="174"/></g><rect x="161" y="86" width="38" height="38" fill="none" stroke="#f0c657" strokeWidth="3"/></svg></article>
      <article className="visual-card"><svg viewBox="0 0 360 210"><rect width="360" height="210" fill="#0e1d3d"/><rect x="40" y="45" width="280" height="120" rx="12" fill="#1c366b"/><rect x="88" y="78" width="184" height="50" rx="6" fill="#f9f9f4"/><text x="106" y="110" fontSize="24" fontFamily="JetBrains Mono, monospace" fill="#151515">ICVC995</text><circle cx="60" cy="160" r="7" fill="#ff9a1a"/><circle cx="300" cy="160" r="7" fill="#22c55e"/></svg></article>
    </div>
  );
}

function TownMap({ item, t }) {
  return (
    <div className="town10-card">
      <div className="town10-header"><strong>{item?.geo_town || t.town}</strong><span className="muted">{item?.geo_provider || t.provider}</span></div>
      <div className="town10-shell">
        <svg className="town10-svg" viewBox="0 0 1600 960">
          <defs><pattern id="gridA" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#c8bfad" strokeWidth="1"/></pattern></defs>
          <rect width="1600" height="960" fill="#e7deca"/><rect width="1600" height="960" fill="url(#gridA)" opacity=".35"/>
          <g fill="#cfbea0"><rect x="110" y="130" width="290" height="190"/><rect x="510" y="130" width="350" height="190"/><rect x="940" y="130" width="530" height="190"/><rect x="120" y="560" width="420" height="250"/><rect x="620" y="560" width="320" height="190"/><rect x="980" y="560" width="420" height="200"/></g>
          <g fill="none" stroke="#6f6f6f" strokeWidth="95" strokeLinejoin="round"><path d="M90 90H1510V870H90Z"/><path d="M90 480H1510"/><path d="M800 90V870"/><path d="M90 280H520"/><path d="M1050 280H1510"/><path d="M90 680H470"/><path d="M1120 680H1510"/></g>
          <g fill="none" stroke="#f3e6a8" strokeWidth="5" strokeDasharray="17 13"><line x1="90" y1="480" x2="1510" y2="480"/><line x1="800" y1="90" x2="800" y2="870"/><line x1="90" y1="280" x2="520" y2="280"/><line x1="1050" y1="280" x2="1510" y2="280"/><line x1="90" y1="680" x2="470" y2="680"/><line x1="1120" y1="680" x2="1510" y2="680"/></g>
          <rect x="730" y="410" width="140" height="140" fill="none" stroke="#e8c965" strokeWidth="6"/>
        </svg>
        <div className="town10-marker-wrap" style={{ left: `${pct(item?.geo_map_x)}%`, top: `${pct(item?.geo_map_y)}%` }}><div className="town10-marker-pulse"/><div className="town10-marker"/></div>
      </div>
      <div className="map-meta"><div><span className="muted">{t.lat}</span><strong>{coord(item?.geo_lat)}</strong></div><div><span className="muted">{t.lon}</span><strong>{coord(item?.geo_lon)}</strong></div><div><span className="muted">{t.loc}</span><strong>{item?.geo_label || t.noGeo}</strong></div></div>
    </div>
  );
}

async function safeJson(r) { try { return await r.json(); } catch { return null; } }

export default function App() {
  const [page, setPage] = useState(routeOf(window.location.pathname));
  const [lang, setLangInner] = useState(() => window.localStorage.getItem(LANG_KEY) || "en");
  const t = TXT[lang] || TXT.en;
  const setLang = (v) => { window.localStorage.setItem(LANG_KEY, v); setLangInner(v); };
  const [title, setTitle] = useState("Violation Dashboard");
  const [cfg, setCfg] = useState(null);
  const [token, setToken] = useState(() => window.localStorage.getItem(TOKEN_KEY));
  const [user, setUser] = useState(null);
  const [msg, setMsg] = useState("");
  const [loading, setLoading] = useState(false);
  const [loginForm, setLoginForm] = useState({ username: "", password: "" });
  const [cases, setCases] = useState([]);
  const [cameras, setCameras] = useState([]);
  const [users, setUsers] = useState([]);
  const [camForm, setCamForm] = useState({ camera_id: "camera-001", camera_identity_hash: "", notes: "" });
  const [opForm, setOpForm] = useState({ username: "", display_name: "", password: "" });
  const [camMsg, setCamMsg] = useState("");
  const [opMsg, setOpMsg] = useState("");
  const [sel, setSel] = useState(null);
  const [selId, setSelId] = useState(null);
  const [plate, setPlate] = useState("");
  const [note, setNote] = useState("");
  const [revMsg, setRevMsg] = useState("");
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const isAdmin = user?.role === "admin";
  const filteredCases = useMemo(() => {
    const q = query.trim().toLowerCase();
    return cases.filter((i) => {
      if (statusFilter !== "all" && i.status !== statusFilter) return false;
      if (!q) return true;
      return [i.case_id, i.plate_text_effective, i.camera_id].some((v) => (v || "").toString().toLowerCase().includes(q));
    });
  }, [cases, query, statusFilter]);
  const pendingCount = useMemo(() => cases.filter((i) => i.status === "pending_review").length, [cases]);
  const confirmedCount = useMemo(() => cases.filter((i) => i.status === "confirmed").length, [cases]);
  const cancelledCount = useMemo(() => cases.filter((i) => i.status === "cancelled").length, [cases]);
  const auth = useMemo(() => (token ? { Authorization: `Bearer ${token}` } : {}), [token]);
  const mediaUrl = (relativePath) => {
    if (!relativePath) return null;
    if (!token) return `${API}${relativePath}`;
    const sep = relativePath.includes("?") ? "&" : "?";
    return `${API}${relativePath}${sep}token=${encodeURIComponent(token)}`;
  };
  const logout = (callApi = true) => { const tk = token; window.localStorage.removeItem(TOKEN_KEY); setToken(null); setUser(null); setCases([]); setCameras([]); setUsers([]); setSel(null); setSelId(null); if (callApi && tk) void fetch(`${API}/api/auth/logout`, { method: "POST", headers: { Authorization: `Bearer ${tk}` } }); };

  const loadAll = async () => {
    if (!token || !user) return;
    setLoading(true);
    try {
      const req = [fetch(`${API}/api/cases?limit=${LIMIT}`, { headers: auth })];
      if (isAdmin) req.push(fetch(`${API}/api/cameras?limit=200`, { headers: auth }), fetch(`${API}/api/admin/users?limit=200`, { headers: auth }));
      const res = await Promise.all(req);
      if (res.some((r) => r.status === 401)) throw new Error("401");
      const c = await safeJson(res[0]); setCases(Array.isArray(c?.items) ? c.items : []);
      if (isAdmin) {
        const cm = await safeJson(res[1]); const us = await safeJson(res[2]);
        setCameras(Array.isArray(cm?.items) ? cm.items : []); setUsers(Array.isArray(us?.items) ? us.items : []);
      } else { setCameras([]); setUsers([]); }
    } catch {
      logout(false); go("/login", setPage); setMsg(`${t.loadErr}: ${t.expired}`);
    } finally { setLoading(false); }
  };

  useEffect(() => { void fetch(`${API}/api/config`).then((r) => safeJson(r)).then((d) => { if (d) { setCfg(d); if (d.title) setTitle(d.title); } }); const p = () => setPage(routeOf(window.location.pathname)); window.addEventListener("popstate", p); return () => window.removeEventListener("popstate", p); }, []);
  useEffect(() => { if (!token) return; void fetch(`${API}/api/auth/me`, { headers: { Authorization: `Bearer ${token}` } }).then((r) => (r.ok ? safeJson(r) : Promise.reject())).then((d) => setUser(d?.user || null)).catch(() => { logout(false); go("/login", setPage); }); }, [token]);
  useEffect(() => { if (page !== "dashboard" || !token || !user) return; void loadAll(); const tm = setInterval(() => void loadAll(), 4500); return () => clearInterval(tm); }, [page, token, user?.role]);

  const onLogin = async (e) => { e.preventDefault(); setMsg(""); const r = await fetch(`${API}/api/auth/login`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(loginForm) }); const d = await safeJson(r); if (!r.ok || !d?.token) return setMsg(`Error: ${d?.error || r.statusText}`); window.localStorage.setItem(TOKEN_KEY, d.token); setToken(d.token); setUser(d.user || null); go("/dashboard", setPage); };
  const openCase = async (id) => { const r = await fetch(`${API}/api/cases/${id}`, { headers: auth }); const d = await safeJson(r); if (!r.ok || !d) return; setSel(d); setSelId(id); setPlate(d.plate_text_effective || ""); setNote(d.review_note || ""); setRevMsg(""); };
  const submitReview = async (decision) => { if (!selId) return; setRevMsg(t.saving); const r = await fetch(`${API}/api/cases/${selId}/review`, { method: "PATCH", headers: { "Content-Type": "application/json", ...auth }, body: JSON.stringify({ decision, plate_text_manual: plate, review_note: note }) }); const d = await safeJson(r); if (!r.ok || !d?.item) return setRevMsg(`Error: ${d?.error || r.statusText}`); setSel(d.item); setRevMsg(t.saved); await loadAll(); };
  const deleteCase = async () => { if (!selId) return; if (!window.confirm(t.deleteConfirm)) return; setRevMsg(t.saving); const r = await fetch(`${API}/api/cases/${selId}`, { method: "DELETE", headers: auth }); const d = await safeJson(r); if (!r.ok) return setRevMsg(`Error: ${d?.error || r.statusText}`); setSel(null); setSelId(null); setRevMsg(""); await loadAll(); };
  const regCam = async (e) => { e.preventDefault(); setCamMsg(t.saving); const r = await fetch(`${API}/api/cameras/register`, { method: "POST", headers: { "Content-Type": "application/json", ...auth }, body: JSON.stringify(camForm) }); const d = await safeJson(r); if (!r.ok) return setCamMsg(`Error: ${d?.error || r.statusText}`); setCamMsg(`OK: ${d.camera_id}`); await loadAll(); };
  const regOp = async (e) => { e.preventDefault(); setOpMsg(t.saving); const r = await fetch(`${API}/api/admin/operators/register`, { method: "POST", headers: { "Content-Type": "application/json", ...auth }, body: JSON.stringify(opForm) }); const d = await safeJson(r); if (!r.ok) return setOpMsg(`Error: ${d?.error || r.statusText}`); setOpMsg(`OK: ${d?.item?.username || "-"}`); setOpForm((p) => ({ ...p, password: "" })); await loadAll(); };

  if (page === "home") return <div className="landing"><header className="home-topbar"><div className="home-brand">{t.heroTag}</div><div className="home-actions"><Lang lang={lang} setLang={setLang}/><button className="ghost" onClick={() => go("/login", setPage)}>{t.login}</button>{token && user && <button onClick={() => go("/dashboard", setPage)}>{t.open}</button>}</div></header><section className="hero-panel"><div className="hero-main"><p className="eyebrow">{t.heroTag}</p><h1>{t.heroTitle}</h1><p>{t.heroSub}</p><div className="hero-actions"><button onClick={() => go("/login", setPage)}>{t.login}</button></div></div><aside className="hero-side"><h3>{t.flow}</h3><div className="hero-list"><div>{t.flow1}</div><div>{t.flow2}</div><div>{t.flow3}</div></div></aside></section><section className="about-panel"><div><h2>{t.about}</h2><p>{t.aboutLead}</p><ul className="about-list"><li>{t.about1}</li><li>{t.about2}</li><li>{t.about3}</li></ul></div><div className="mission-card"><h3>{t.mission}</h3><p>{t.missionText}</p></div></section><HomeVisuals/><section className="feature-grid"><article className="feature-card"><h3>{t.card1t}</h3><p>{t.card1d}</p></article><article className="feature-card"><h3>{t.card2t}</h3><p>{t.card2d}</p></article><article className="feature-card"><h3>{t.card3t}</h3><p>{t.card3d}</p></article></section></div>;

  if (page === "login" || !token || !user) return <div className="auth-page"><section className="auth-card"><div className="auth-top"><h2>{t.login}</h2><Lang lang={lang} setLang={setLang}/></div><p className="muted">{t.loginSub}</p><form onSubmit={onLogin} className="auth-form"><div><label>{t.username}</label><input value={loginForm.username} onChange={(e) => setLoginForm((p) => ({ ...p, username: e.target.value }))} required/></div><div><label>{t.password}</label><input type="password" value={loginForm.password} onChange={(e) => setLoginForm((p) => ({ ...p, password: e.target.value }))} required/></div><button type="submit">{t.signIn}</button><button type="button" className="ghost" onClick={() => go("/", setPage)}>{t.back}</button></form><p className="muted">{msg}</p>{cfg?.bootstrap_admin_enabled && <div className="demo-box"><span className="muted">{t.bootstrap}</span></div>}</section></div>;

  const filters = [
    { k: "all", label: t.filterAll, count: cases.length },
    { k: "pending_review", label: t.pending, count: pendingCount },
    { k: "confirmed", label: t.confirmed, count: confirmedCount },
    { k: "cancelled", label: t.cancelled, count: cancelledCount },
  ];

  return (
    <div className="page">
      <header className="topbar card">
        <div className="topbar-left">
          <p className="eyebrow">{t.heroTag}</p>
          <h1>{title}</h1>
          <p className="muted">
            API <code>{API}</code> · <span className={loading ? "status-dot loading" : "status-dot live"}/> {loading ? t.saving : t.live}
          </p>
        </div>
        <div className="topbar-actions">
          {user && (
            <div className="user-chip" title={t.signedInAs}>
              <span className="user-chip-name">{user.display_name || user.username}</span>
              <span className={`user-chip-role role-${user.role}`}>{user.role}</span>
            </div>
          )}
          <Lang lang={lang} setLang={setLang}/>
          <button className="ghost" onClick={() => go("/", setPage)}>{t.home}</button>
          <button className="ghost" onClick={() => logout(true)}>{t.logout}</button>
        </div>
      </header>

      <section className="stats-grid">
        <article className="stat-card"><span>{t.total}</span><strong>{cases.length}</strong></article>
        <article className="stat-card stat-pending"><span>{t.pending}</span><strong>{pendingCount}</strong></article>
        <article className="stat-card stat-ok"><span>{t.confirmed}</span><strong>{confirmedCount}</strong></article>
        <article className="stat-card stat-bad"><span>{t.cancelled}</span><strong>{cancelledCount}</strong></article>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>{t.recent} <span className="count-badge">{filteredCases.length}</span></h2>
          <div className="toolbar">
            <input className="search-input" placeholder={t.searchPh} value={query} onChange={(e) => setQuery(e.target.value)}/>
            <div className="filter-pills">
              {filters.map((f) => (
                <button key={f.k} type="button" className={`filter-pill ${statusFilter === f.k ? "active" : ""}`} onClick={() => setStatusFilter(f.k)}>
                  {f.label} <span className="filter-pill-count">{f.count}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{t.created}</th><th>{t.caseId}</th><th>{t.status}</th>
                <th>{lang === "uk" ? "Тип" : "Type"}</th><th>{t.camera}</th><th>{t.verified}</th>
                <th>{t.track}</th><th>{t.tl}</th><th>{t.direction}</th>
                <th>{t.plate}</th><th>{t.videoHash}</th><th>{t.actions}</th>
              </tr>
            </thead>
            <tbody>
              {filteredCases.map((i) => {
                const b = vBadge(i, t);
                const isSelected = selId === i.case_id;
                return (
                  <tr key={i.case_id} className={isSelected ? "row-selected" : ""}>
                    <td className="mono">{i.created_at_utc}</td>
                    <td className="mono">{i.case_id}</td>
                    <td><span className={statusClass(i.status)}>{i.status}</span></td>
                    <td>{violationLabel(i.violation_type, lang)}</td>
                    <td className="mono">{i.camera_id || "-"}</td>
                    <td><span className={b.className}>{b.label}</span></td>
                    <td>{i.track_id ?? "-"}</td>
                    <td>{i.stable_light_state || "-"}</td>
                    <td>{i.direction || "-"}</td>
                    <td className="mono">{i.plate_text_effective || "-"}</td>
                    <td className="mono">{shortHash(i.evidence_video_sha256)}</td>
                    <td><button className="small-btn" onClick={() => openCase(i.case_id)}>{t.review}</button></td>
                  </tr>
                );
              })}
              {filteredCases.length === 0 && (
                <tr><td colSpan={12} className="empty-state">{t.empty}</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {sel && (
        <section className="card review-card">
          <div className="review-head">
            <div className="review-title">
              <p className="eyebrow">{t.caseReview}</p>
              <div className="review-meta">
                <code className="case-id-tag">{sel.case_id}</code>
                <span className={statusClass(sel.status)}>{sel.status}</span>
                <span className="type-tag">{violationLabel(sel.violation_type, lang)}</span>
              </div>
            </div>
            <button className="ghost close-btn" onClick={() => { setSel(null); setSelId(null); }}>✕ {t.close}</button>
          </div>

          <div className="review-grid">
            <div className="review-media">
              {sel.evidence_video_url
                ? <video controls preload="metadata" src={mediaUrl(sel.evidence_video_url)}/>
                : <div className="video-empty"><p className="muted">{t.noVideo}</p></div>}
              <div className="image-row">
                {sel.evidence_image_url && (
                  <figure className="evidence-fig">
                    <img src={mediaUrl(sel.evidence_image_url)} alt="Evidence"/>
                    <figcaption>{t.evidenceShot}</figcaption>
                  </figure>
                )}
                {sel.plate_image_url && (
                  <figure className="evidence-fig">
                    <img src={mediaUrl(sel.plate_image_url)} alt="Plate"/>
                    <figcaption>{t.plateCrop}</figcaption>
                  </figure>
                )}
              </div>
              <TownMap item={sel} t={t}/>
            </div>

            <div className="review-form">
              <div className="info-grid">
                <div className="info-card">
                  <span className="info-label">{t.ocr}</span>
                  <span className="info-value mono">{sel.plate_text_ocr || "—"}</span>
                </div>
                <div className="info-card">
                  <span className="info-label">{t.camera}</span>
                  <span className="info-value mono">{sel.camera_id || "—"}</span>
                </div>
                <div className="info-card">
                  <span className="info-label">{t.tl}</span>
                  <span className="info-value">{sel.stable_light_state || "—"}</span>
                </div>
                <div className="info-card">
                  <span className="info-label">{t.direction}</span>
                  <span className="info-value">{sel.direction || "—"}</span>
                </div>
              </div>

              <div className="field">
                <label>{t.corrected}</label>
                <input className="plate-input mono" value={plate} onChange={(e) => setPlate(e.target.value)} placeholder="AA1234BB"/>
              </div>

              <div className="field">
                <label>{t.note}</label>
                <textarea rows={3} value={note} onChange={(e) => setNote(e.target.value)}/>
              </div>

              <div className="review-actions">
                <button className="btn-primary" onClick={() => submitReview("confirm")}>{t.confirm}</button>
                <div className="review-actions-row">
                  <button className="btn-cancel" onClick={() => submitReview("cancel")}>{t.cancel}</button>
                  <button className="btn-neutral" onClick={() => submitReview(null)}>{t.save}</button>
                </div>
              </div>

              {isAdmin && (
                <div className="danger-zone">
                  <span className="danger-label">{t.dangerZone}</span>
                  <button className="btn-danger" onClick={deleteCase}>{t.delete}</button>
                </div>
              )}

              {revMsg && <p className={`review-msg ${revMsg.startsWith("Error") ? "err" : "ok"}`}>{revMsg}</p>}
            </div>
          </div>
        </section>
      )}

      {isAdmin && (
        <>
          <section className="card">
            <h2>{t.operators}</h2>
            <form className="form-grid operator-grid" onSubmit={regOp}>
              <div><label>{t.username}</label><input value={opForm.username} onChange={(e) => setOpForm((p) => ({ ...p, username: e.target.value }))} required/></div>
              <div><label>{t.displayName}</label><input value={opForm.display_name} onChange={(e) => setOpForm((p) => ({ ...p, display_name: e.target.value }))}/></div>
              <div><label>{t.password}</label><input type="password" minLength={6} value={opForm.password} onChange={(e) => setOpForm((p) => ({ ...p, password: e.target.value }))} required/></div>
              <button type="submit">{t.opBtn}</button>
            </form>
            <p className="muted">{opMsg}</p>
            <div className="table-wrap">
              <table>
                <thead><tr><th>{t.username}</th><th>{t.role}</th><th>{t.active}</th><th>{t.displayName}</th></tr></thead>
                <tbody>{users.map((u) => <tr key={u.username}><td className="mono">{u.username}</td><td>{u.role}</td><td>{u.is_active ? t.yes : t.no}</td><td>{u.display_name || "-"}</td></tr>)}</tbody>
              </table>
            </div>
          </section>
          <section className="card">
            <h2>{t.cameras}</h2>
            <form className="form-grid" onSubmit={regCam}>
              <div><label>{t.cameraId}</label><input value={camForm.camera_id} onChange={(e) => setCamForm((p) => ({ ...p, camera_id: e.target.value }))} required/></div>
              <div><label>{t.cameraHash}</label><input value={camForm.camera_identity_hash} onChange={(e) => setCamForm((p) => ({ ...p, camera_identity_hash: e.target.value }))} required/></div>
              <div><label>{t.notes}</label><textarea value={camForm.notes} onChange={(e) => setCamForm((p) => ({ ...p, notes: e.target.value }))}/></div>
              <button type="submit">{t.camBtn}</button>
            </form>
            <p className="muted">{camMsg}</p>
          </section>
          <section className="card">
            <h2>{t.verifiedCams} <span className="count-badge">{cameras.length}</span></h2>
            <div className="table-wrap">
              <table>
                <thead><tr><th>{t.cameraId}</th><th>{t.verifiedAt}</th><th>{t.active}</th><th>{t.verificationHash}</th><th>{t.notes}</th></tr></thead>
                <tbody>{cameras.map((c) => <tr key={`${c.camera_id}-${c.verified_at_utc}`}><td className="mono">{c.camera_id}</td><td className="mono">{c.verified_at_utc}</td><td>{c.is_active ? t.yes : t.no}</td><td className="mono">{c.verification_hash}</td><td>{c.notes || "-"}</td></tr>)}</tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
