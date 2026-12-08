"""약속 — 서버 안 처리 일꾼 (학교 GPU 서버에서 실행).

PillBag(pillbag_core.py)의 글자 인식(EasyOCR)과 쉬운 말 변환(KoBART)을 그대로 쓴다.
이 서버는 밖에서 접속이 안 되므로, 이 프로그램이 약속 서버로 일감을 가지러 간다.

실행:
    cd ~/deploy/medapp
    YAKSOK_URL=https://... YAKSOK_TOKEN=... python -u yaksok_worker.py

- 약봉투 사진은 메모리에서만 처리하고 파일로 저장하지 않는다.
- 사진에서 읽은 글자 가운데 "약 이름 후보"만 돌려준다. 이름·주민번호 같은 다른 글자는 돌려주지 않는다.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import pillbag_core as P  # noqa: E402

# 약 원문 조회는 약속 서버가 한다. 이 일꾼은 글자 인식과 쉬운 말 변환만 하므로 공공데이터 키가 필요 없다.
# PillBag 은 키가 없으면 프로그램을 끝내 버리므로, 키를 읽는 부분만 건너뛴다.
try:
    P.F.load_key = lambda *a, **k: None
except Exception:
    pass

BASE = os.environ["YAKSOK_URL"].rstrip("/")
TOKEN = os.environ["YAKSOK_TOKEN"]


def post(path, body, timeout=40):
    req = urllib.request.Request(BASE + path, data=json.dumps(body, default=str).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "X-Worker-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw else None


def do_ocr(payload):
    data = payload.get("image") or ""
    raw = base64.b64decode(data.split(",", 1)[1] if "," in data else data)
    lines = P.ocr(raw)
    return {"names": P.candidates(lines), "count": len(lines)}


# ---------- 개인정보 가리기 ----------
# 사진에서 글자의 자리와 내용을 읽어, 이름·주민번호·나이처럼 사람을 알아볼 수 있는 글자의 "자리"만 돌려준다.
# 읽은 글자 자체는 돌려주지 않는다. 약속 서버는 그 자리를 검게 칠한 사진만 외부 AI로 보낸다.
import re as _re

_LABEL = _re.compile(r"환\s*자|성\s*명|수진자|조제\s*약사|약\s*사\s*[:;]|의\s*사\s*[:;]|보호자|수령인")
_ID = _re.compile(r"\d{6}\s*[-~]\s*[\d*xX]|\(\s*\d{6}|만\s*\d{1,3}\s*세|(19|20)\d\d\s*년\s*생|\d{2,3}\s*세\s*/\s*[남여]|/\s*[남여]\s*\)")
_HONOR = _re.compile(r"[가-힣]{2,4}\s*(님|귀하)$")
_NOT_NAME = _re.compile(r"약사님|선생님|어르신|손님|고객님|환자님|보호자님")
_ROW_TOP1 = _re.compile(r"영\s*수\s*증\s*번\s*호")
_ROW_BOT1 = _re.compile(r"조\s*제\s*일\s*자")
_ROW_TOP2 = _re.compile(r"^\s*상\s*호")
_ROW_BOT2 = _re.compile(r"발\s*행\s*일")
_RCPT = _re.compile(r"약\s*제\s*비\s*계\s*산\s*서|계\s*산\s*서\s*\W?\s*영\s*수\s*증")
# 병원·약국 이름 바로 뒤 괄호만 사람 이름으로 본다 ("가래(객담)" 같은 약 설명은 가리지 않음)
_PAREN_NAME =_re.compile(r"(?:의원|병원|약국|센터|클리닉|[내외안부후년아경학인뇨]과)\s*(\(\s*[가-힣]{2,4}\s*\))")


def _rect(box):
    xs = [float(p[0]) for p in box]; ys = [float(p[1]) for p in box]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _find_pii(items):
    """글자 덩어리들(자리, 글자)에서 가릴 자리와, 찾아낸 이름을 돌려준다."""
    out, names = [], set()

    def add(r, grow=0.25):
        x, y, w, h = r; g = h * grow
        out.append([int(x - g), int(y - g), int(w + 2 * g), int(h + 2 * g)])

    def remember(t):
        for m in _re.findall(r"[가-힣]{2,4}", _LABEL.sub("", t)):
            if not _re.search(r"정보|번호|일자|약국|의원|병원|내과|외과|과$|조제|발행|기관|복약|안내|성별", m):
                names.add(m)

    for (r, t) in items:
        x, y, w, h = r
        tt = t.strip()
        if _ID.search(tt):
            add(r); remember(_re.split(r"[\(\d]", tt)[0]); continue
        if _HONOR.search(tt) and not _NOT_NAME.search(tt):
            add(r); remember(_re.sub(r"(님|귀하)$", "", tt)); continue
        m = _PAREN_NAME.search(tt)
        if m and len(tt) > 0:                      # "○○의원(홍길동)" → 괄호 부분만 가린다
            a, b = m.start(1) / len(tt), m.end(1) / len(tt)
            add((x + w * a, y, w * (b - a), h))
        if _LABEL.search(tt):
            rest = _LABEL.sub("", tt)
            if len(_re.sub(r"[^가-힣A-Za-z0-9]", "", rest)) >= 2:   # 표시와 이름이 한 덩어리로 읽힌 경우
                add(r); remember(rest)
            # 같은 줄에서 표시 바로 오른쪽에 있는 글자 덩어리 두 개까지 가린다
            cy = y + h / 2
            right = sorted([(r2, t2) for (r2, t2) in items
                            if r2 is not r and r2[0] >= x + w * 0.6 and abs((r2[1] + r2[3] / 2) - cy) < max(h, r2[3]) * 0.7
                            and r2[0] - (x + w) < h * 14], key=lambda z: z[0][0])
            for (r2, t2) in right[:2]:
                if _LABEL.search(t2):
                    break
                add(r2); remember(t2)
    # 영수증 서식은 줄 순서가 정해져 있다(영수증번호-환자성명-조제일자, 상호-성명-발행일).
    # 이름 줄이 작거나 겹쳐 찍혀 글자를 못 읽어도, 위아래 줄을 찾으면 그 사이 줄을 통째로 가린다.
    for top_re, bot_re in ((_ROW_TOP1, _ROW_BOT1), (_ROW_TOP2, _ROW_BOT2)):
        for (rt, tt) in items:
            if not top_re.search(tt):
                continue
            xt, yt, wt, ht = rt
            for (rb, tb) in items:
                xb, yb, wb, hb = rb
                gap = yb - (yt + ht)
                if bot_re.search(tb) and -0.3 * ht < gap < 3.5 * ht and abs(xb - xt) < 3 * ht:
                    lw = max(wt, wb, ht * 4)
                    y0 = yt + ht * 0.9
                    out.append([int(min(xt, xb) - ht * 0.3), int(y0), int(lw * 3.4), int(max(yb + hb * 0.1 - y0, ht))])
                    break
    # 줄 이름이 띄엄띄엄 찍혀 위아래 줄도 못 읽는 영수증이 있다. 큰 제목 "약제비 계산서·영수증"은 잘 읽히므로,
    # 제목 바로 아래 두 줄(영수증번호·환자성명)을 제목 높이를 기준으로 가린다.
    for (r, t) in items:
        if not _RCPT.search(t):
            continue
        x, y, w, h = r
        if w < h * 3:          # 옆으로 누운 글자는 건너뛴다
            continue
        we = w * (1.0 if _re.search(r"영\s*수\s*증", t) else 1.6)
        if "별지" in t or "서식" in t:
            we *= 0.72
        out.append([int(x - we * 0.08), int(y + h * 1.75), int(we * 1.7), int(h * 1.65)])
    # 제목도 접힌 자국 때문에 못 읽는 수가 있다. 조제일자 줄에만 있는 "야간·공휴" 글자를 찾아 바로 윗줄(환자성명)을 가린다.
    for (r, t) in items:
        if not _re.search(r"야\s*간|공\s*휴", t):
            continue
        x, y, w, h = r
        if w < h * 1.2 or h <= 0:
            continue
        left = h * (18 if _re.search(r"야\s*간", t) else 22)
        cy = y + h / 2
        out.append([int(x - left), int(cy - h * 2.9), int(left + w + h * 2), int(h * 2.5)])
    # 한 번 찾은 이름은 사진의 다른 자리에서도 찾아 가린다(영수증 칸처럼 표시와 떨어져 적힌 이름)
    import difflib
    for (r, t) in items:
        core = _re.sub(r"[^가-힣]", "", t)
        if not (2 <= len(core) <= 6):
            continue
        for n in names:
            if n in core or difflib.SequenceMatcher(None, n, core[:len(n) + 1]).ratio() >= 0.66:
                add(r); break
    return out, len(names)


def _ocr_items(raw):
    return [(_rect(b), str(t)) for b, t, c in P.ocr(raw, prep=False, min_conf=0.05)]


def do_mask(payload):
    data = payload.get("image") or ""
    raw = base64.b64decode(data.split(",", 1)[1] if "," in data else data)
    items = _ocr_items(raw)
    boxes, n = _find_pii(items)
    turned = 0
    if not boxes:
        # 옆으로 누운 사진일 수 있다. 90도씩 돌려 다시 읽고, 찾은 자리를 원래 사진의 자리로 되돌린다.
        try:
            import io as _io
            from PIL import Image
            img = Image.open(_io.BytesIO(raw)).convert("RGB"); W, H = img.size
            for deg in (90, 270):
                buf = _io.BytesIO(); img.rotate(deg, expand=True).save(buf, "JPEG", quality=90)
                b2, n2 = _find_pii(_ocr_items(buf.getvalue()))
                if len(b2) > len(boxes):
                    if deg == 90:      # 반시계 90도: (x, y) -> (y, W - x)
                        boxes = [[W - yr - hr, xr, hr, wr] for xr, yr, wr, hr in b2]
                    else:              # 시계 90도: (x, y) -> (H - y, x)
                        boxes = [[yr, H - xr - wr, hr, wr] for xr, yr, wr, hr in b2]
                    turned = deg
        except Exception as e:
            print("회전 시도 실패", type(e).__name__, flush=True)
    return {"boxes": boxes, "count": len(items), "turned": turned}


def do_simplify(payload):
    out = {}
    for sec, text in (payload.get("sections") or {}).items():
        text = (text or "").strip()
        if not text:
            continue
        o = P.simplify(sec, text)
        chk = P.check(text, o["rerank"])
        out[sec] = {"text": o["rerank"], "ok": bool(chk.get("ok")), "recall": chk.get("recall"),
                    "halluc": bool(chk.get("halluc")), "neg_lost": bool(chk.get("neg_lost"))}
    return {"sections": out}


# ---------- 기록 나누기 (시연용) ----------
# 어르신이 "약사님과 기록 나누기"를 켰을 때만, 이름 없이 연결 번호로 복약 기록 요약을 이 서버의 파일에 둔다.
# 사진·이름·주민번호는 받지 않는다. 끄면 그 번호의 기록을 지운다.
import sqlite3

_DB = os.path.join(HERE, "yaksok_records.db")


def _db():
    con = sqlite3.connect(_DB)
    con.execute("CREATE TABLE IF NOT EXISTS rec (code TEXT PRIMARY KEY, data TEXT, updated TEXT)")
    return con


def do_save(payload):
    code = str(payload.get("code") or "")
    data = payload.get("data")
    con = _db()
    try:
        if data is None:
            con.execute("DELETE FROM rec WHERE code=?", (code,))
        else:
            con.execute("INSERT OR REPLACE INTO rec VALUES (?,?,?)",
                        (code, json.dumps(data, ensure_ascii=False)[:20000], time.strftime("%Y-%m-%d %H:%M")))
        con.commit()
    finally:
        con.close()
    return {"ok": True}


def do_load(payload):
    con = _db()
    try:
        row = con.execute("SELECT data, updated FROM rec WHERE code=?", (str(payload.get("code") or ""),)).fetchone()
    finally:
        con.close()
    return {"ok": True, "data": json.loads(row[0]) if row else None, "updated": row[1] if row else None}


# ---------- 계정 · 어르신 연결 (학교 서버 DB) ----------
# 약사: 아이디·비밀번호(PBKDF2 해시)로 로그인한다. 세션 토큰은 12시간.
# 어르신: 약사가 등록하면 연결 번호(6자리)와 확인 번호(4자리)가 나온다. 어르신 휴대폰에서 두 번호를 넣으면
#         그 휴대폰에 기기 토큰이 생기고, 이후 기록은 그 토큰으로만 저장할 수 있다. 확인 번호 5번 틀리면 잠긴다.
# 어르신 이름(부르는 이름)과 전화번호는 그 어르신을 맡은 약사만 볼 수 있다.
import hashlib
import hmac
import secrets

_FAILS = {}   # 약사 아이디별 로그인 실패 횟수(메모리)


def _init(con):
    con.executescript("""
    CREATE TABLE IF NOT EXISTS rec (code TEXT PRIMARY KEY, data TEXT, updated TEXT);
    CREATE TABLE IF NOT EXISTS pharm (id TEXT PRIMARY KEY, name TEXT, salt TEXT, pw TEXT, created TEXT);
    CREATE TABLE IF NOT EXISTS sess (token TEXT PRIMARY KEY, kind TEXT, who TEXT, expires REAL);
    CREATE TABLE IF NOT EXISTS patient (code TEXT PRIMARY KEY, pharm_id TEXT, alias TEXT, phone TEXT,
        pin_salt TEXT, pin TEXT, paired INTEGER DEFAULT 0, fails INTEGER DEFAULT 0, created TEXT);
    CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT, pharm_id TEXT, at TEXT, memo TEXT);
    CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, who TEXT, action TEXT, code TEXT);
    CREATE TABLE IF NOT EXISTS kakao (id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT, tok TEXT, created TEXT, last TEXT);
    """)
    # 나중에 더한 칸: 약국 주소·좌표, 어르신이 앱에서 약국을 골라 보낸 연결 요청
    cols = {r[1] for r in con.execute("PRAGMA table_info(pharm)")}
    for c, t in (("addr", "TEXT"), ("lat", "REAL"), ("lon", "REAL")):
        if c not in cols:
            con.execute(f"ALTER TABLE pharm ADD COLUMN {c} {t}")
    if "requested" not in {r[1] for r in con.execute("PRAGMA table_info(patient)")}:
        con.execute("ALTER TABLE patient ADD COLUMN requested INTEGER DEFAULT 0")
    return con


def _audit(con, who, action, code=""):
    # 누가 언제 어르신 정보를 보거나 바꿨는지 남긴다(나중에 확인할 수 있게)
    con.execute("INSERT INTO audit (at, who, action, code) VALUES (?,?,?,?)", (_now(), who, action, code))


def _hash(secret, salt):
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), bytes.fromhex(salt), 120000).hex()


def _now():
    return time.strftime("%Y-%m-%d %H:%M")


def _new_session(con, kind, who, hours):
    token = secrets.token_urlsafe(32)
    con.execute("INSERT INTO sess VALUES (?,?,?,?)", (token, kind, who, time.time() + hours * 3600))
    return token


def _who(con, token, kind):
    if not token:
        return None
    row = con.execute("SELECT who, expires FROM sess WHERE token=? AND kind=?", (str(token), kind)).fetchone()
    if not row or row[1] < time.time():
        return None
    return row[0]


def _rec(con, code):
    row = con.execute("SELECT data, updated FROM rec WHERE code=?", (code,)).fetchone()
    return (json.loads(row[0]) if row else None), (row[1] if row else None)


def _db_action(con, p):
    a = p.get("action")
    if a == "signup":
        if con.execute("SELECT 1 FROM pharm WHERE id=?", (p["id"],)).fetchone():
            return {"ok": False, "error": "이미 있는 아이디예요."}
        salt = secrets.token_hex(16)
        con.execute("INSERT INTO pharm (id, name, salt, pw, created, addr, lat, lon) VALUES (?,?,?,?,?,?,?,?)",
                    (p["id"], p["name"], salt, _hash(p["pw"], salt), _now(), p.get("addr", ""), p.get("lat"), p.get("lon")))
        return {"ok": True}
    if a == "pharmacies":     # 연결할 수 있는 약국 목록(약국 이름·주소·좌표만. 공개 정보)
        return {"ok": True, "list": [{"id": i, "name": n, "addr": ad, "lat": la, "lon": lo} for i, n, ad, la, lo in
                                     con.execute("SELECT id, name, addr, lat, lon FROM pharm WHERE lat IS NOT NULL")]}
    if a == "request":        # 어르신이 앱에서 약국을 골랐다 → 그 약국에 "연결 요청"으로 등록하고 이 휴대폰을 바로 잇는다
        row = con.execute("SELECT name FROM pharm WHERE id=? AND lat IS NOT NULL", (p.get("pharm_id", ""),)).fetchone()
        if not row:
            return {"ok": False, "error": "그 약국을 찾지 못했어요."}
        for _ in range(20):
            code = str(secrets.randbelow(900000) + 100000)
            if not con.execute("SELECT 1 FROM patient WHERE code=?", (code,)).fetchone():
                break
        salt = secrets.token_hex(16)
        con.execute("INSERT INTO patient (code, pharm_id, alias, phone, pin_salt, pin, paired, fails, created, requested) VALUES (?,?,?,?,?,?,1,0,?,1)",
                    (code, p["pharm_id"], "", "", salt, _hash(secrets.token_hex(8), salt), _now()))
        _audit(con, "pt:" + code, "request", code)
        return {"ok": True, "token": _new_session(con, "pt", code, 24 * 365), "pharm": row[0], "code": code}
    if a == "login":
        if _FAILS.get(p["id"], 0) >= 10:
            return {"ok": False, "error": "로그인을 너무 많이 틀렸어요. 잠시 뒤에 다시 해 주세요."}
        row = con.execute("SELECT name, salt, pw FROM pharm WHERE id=?", (p["id"],)).fetchone()
        if not row or not hmac.compare_digest(row[2], _hash(p["pw"], row[1])):
            _FAILS[p["id"]] = _FAILS.get(p["id"], 0) + 1
            return {"ok": False, "error": "아이디나 비밀번호가 맞지 않아요."}
        _FAILS.pop(p["id"], None)
        return {"ok": True, "token": _new_session(con, "pharm", p["id"], 12), "name": row[0]}
    if a == "logout":
        con.execute("DELETE FROM sess WHERE token=?", (str(p.get("token") or ""),))
        return {"ok": True}
    if a == "pair":
        row = con.execute("SELECT pin_salt, pin, fails, pharm_id FROM patient WHERE code=?", (p["code"],)).fetchone()
        if not row:
            return {"ok": False, "error": "연결 번호를 찾지 못했어요. 약국에 다시 여쭤봐 주세요."}
        if row[2] >= 5:
            return {"ok": False, "error": "확인 번호를 여러 번 틀려 잠겼어요. 약국에서 번호를 다시 받아 주세요."}
        if not hmac.compare_digest(row[1], _hash(p["pin"], row[0])):
            con.execute("UPDATE patient SET fails=fails+1 WHERE code=?", (p["code"],))
            return {"ok": False, "error": "확인 번호가 맞지 않아요."}
        con.execute("DELETE FROM sess WHERE kind='pt' AND who=?", (p["code"],))   # 한 분에 휴대폰 하나
        con.execute("UPDATE patient SET paired=1, fails=0 WHERE code=?", (p["code"],))
        name = con.execute("SELECT name FROM pharm WHERE id=?", (row[3],)).fetchone()
        return {"ok": True, "token": _new_session(con, "pt", p["code"], 24 * 365), "pharm": name[0] if name else ""}

    if a == "kakao_add":      # 보호자가 카톡 소식을 켰다(보고서 열쇠로 확인). 토큰은 AWS에서 암호화해 온다
        code = _who(con, p.get("token"), "fam") or _who(con, p.get("token"), "famk")
        if not code:
            return {"ok": False, "error": "보고서 링크가 만료됐어요."}
        con.execute("INSERT INTO kakao (code, tok, created, last) VALUES (?,?,?,?)", (code, p.get("tok", ""), _now(), ""))
        _audit(con, "fam", "kakao_add", code)
        return {"ok": True, "id": con.execute("SELECT last_insert_rowid()").fetchone()[0], "code": code}
    if a == "kakao_list":     # 서버가 자동으로 보낼 때: 구독 목록(코드·토큰·마지막 보낸 날)
        return {"ok": True, "rows": [{"id": i, "code": c, "tok": t, "last": l} for i, c, t, l in
                                     con.execute("SELECT id, code, tok, last FROM kakao WHERE code IN (SELECT code FROM patient)")]}
    if a == "kakao_payload":  # 보낼 내용: 그 어르신의 기록 + 약국 + 30일 보고서 열쇠
        code = str(p.get("code", ""))
        data, updated = _rec(con, code)
        row = con.execute("SELECT ph.name FROM patient pt JOIN pharm ph ON ph.id=pt.pharm_id WHERE pt.code=?", (code,)).fetchone()
        con.execute("DELETE FROM sess WHERE kind='famk' AND who=? AND expires < ?", (code, time.time()))
        return {"ok": True, "data": data, "pharm": row[0] if row else "", "k": _new_session(con, "famk", code, 24 * 30)}
    if a == "kakao_mark":
        if p.get("tok"):
            con.execute("UPDATE kakao SET last=?, tok=? WHERE id=?", (p.get("last", ""), p["tok"], int(p.get("id", 0))))
        else:
            con.execute("UPDATE kakao SET last=? WHERE id=?", (p.get("last", ""), int(p.get("id", 0))))
        return {"ok": True}
    if a == "kakao_drop":
        con.execute("DELETE FROM kakao WHERE id=?", (int(p.get("id", 0)),))
        return {"ok": True}
    if a == "fam_view":       # 보호자: 링크의 열쇠로 보고서만 본다(고칠 수 없음)
        code = _who(con, p.get("token"), "fam") or _who(con, p.get("token"), "famk")
        if not code:
            return {"ok": False, "error": "보고서 링크가 만료됐거나 연결이 끊겼어요. 어르신 휴대폰에서 다시 보내 주세요."}
        data, updated = _rec(con, code)
        row = con.execute("SELECT ph.name, ph.addr, pt.requested FROM patient pt JOIN pharm ph ON ph.id=pt.pharm_id WHERE pt.code=?", (code,)).fetchone()
        cl = [d for (d,) in con.execute("SELECT at FROM calls WHERE code=? ORDER BY id DESC LIMIT 10", (code,)).fetchall()]
        _audit(con, "fam", "fam_view", code)
        return {"ok": True, "data": data, "updated": updated, "pharm": row[0] if row else "", "pharm_addr": row[1] if row else "",
                "requested": bool(row and row[2]), "calls": cl}

    # ---- 어르신 기기 토큰이 필요한 것 ----
    if a in ("pt_save", "pt_me", "pt_unpair", "pt_famlink", "pt_kakao_rows"):
        code = _who(con, p.get("token"), "pt")
        if not code:
            return {"ok": False, "error": "연결이 끊겼어요. 약국에서 번호를 다시 받아 주세요.", "unpaired": True}
        if a == "pt_save":
            con.execute("INSERT OR REPLACE INTO rec VALUES (?,?,?)",
                        (code, json.dumps(p.get("data"), ensure_ascii=False)[:30000], _now()))
            return {"ok": True}
        if a == "pt_kakao_rows":
            return {"ok": True, "code": code, "rows": [{"id": i, "tok": t, "last": l} for i, t, l in
                                                      con.execute("SELECT id, tok, last FROM kakao WHERE code=?", (code,))]}
        if a == "pt_famlink":
            con.execute("DELETE FROM sess WHERE kind='fam' AND who=?", (code,))   # 새 링크를 만들면 옛 링크는 끊는다
            return {"ok": True, "token": _new_session(con, "fam", code, 24 * 30)}
        if a == "pt_unpair":
            con.execute("DELETE FROM rec WHERE code=?", (code,))
            con.execute("DELETE FROM sess WHERE kind IN ('pt','fam','famk') AND who=?", (code,))
            con.execute("DELETE FROM kakao WHERE code=?", (code,))
            con.execute("UPDATE patient SET paired=0 WHERE code=?", (code,))
            return {"ok": True}
        row = con.execute("SELECT ph.name, ph.addr, pt.requested FROM patient pt JOIN pharm ph ON ph.id=pt.pharm_id WHERE pt.code=?", (code,)).fetchone()
        # 어르신에게는 약사님이 전화한 날짜만 알려 준다(약사 메모는 약국 내부용이라 보내지 않는다)
        cl = [d for (d,) in con.execute("SELECT at FROM calls WHERE code=? ORDER BY id DESC LIMIT 10", (code,)).fetchall()]
        kk = con.execute("SELECT count(*) FROM kakao WHERE code=?", (code,)).fetchone()[0]
        return {"ok": True, "pharm": row[0] if row else "", "addr": row[1] if row else "", "requested": bool(row and row[2]), "calls": cl, "kakao": kk}

    # ---- 약사 로그인이 필요한 것 ----
    pid = _who(con, p.get("token"), "pharm")
    if not pid:
        return {"ok": False, "error": "다시 로그인해 주세요.", "login": True}
    if a == "me":
        row = con.execute("SELECT name, addr, lat FROM pharm WHERE id=?", (pid,)).fetchone()
        return {"ok": True, "id": pid, "name": row[0] if row else "", "addr": row[1] if row else "", "located": bool(row and row[2] is not None)}
    if a == "set_location":
        con.execute("UPDATE pharm SET addr=?, lat=?, lon=? WHERE id=?", (p.get("addr", ""), p.get("lat"), p.get("lon"), pid))
        _audit(con, pid, "set_location")
        return {"ok": True}
    if a == "add_patient":
        for _ in range(20):
            code = str(secrets.randbelow(900000) + 100000)
            if not con.execute("SELECT 1 FROM patient WHERE code=?", (code,)).fetchone():
                break
        pin = str(secrets.randbelow(9000) + 1000)
        salt = secrets.token_hex(16)
        con.execute("INSERT INTO patient (code, pharm_id, alias, phone, pin_salt, pin, paired, fails, created) VALUES (?,?,?,?,?,?,0,0,?)",
                    (code, pid, p.get("alias", ""), p.get("phone", ""), salt, _hash(pin, salt), _now()))
        return {"ok": True, "code": code, "pin": pin}
    own = lambda c: con.execute("SELECT 1 FROM patient WHERE code=? AND pharm_id=?", (c, pid)).fetchone()
    if a == "list":
        out = []
        _audit(con, pid, "list")
        for code, alias, phone, paired, created, requested in con.execute(
                "SELECT code, alias, phone, paired, created, requested FROM patient WHERE pharm_id=? ORDER BY created", (pid,)).fetchall():
            data, updated = _rec(con, code)
            calls = [{"d": d, "memo": m} for d, m in con.execute(
                "SELECT at, memo FROM calls WHERE code=? AND pharm_id=? ORDER BY id DESC LIMIT 20", (code, pid)).fetchall()][::-1]
            fam = con.execute("SELECT count(*), max(at) FROM audit WHERE action='fam_view' AND code=?", (code,)).fetchone()
            kk = con.execute("SELECT count(*), max(last) FROM kakao WHERE code=?", (code,)).fetchone()
            out.append({"code": code, "alias": alias, "phone": phone, "paired": bool(paired), "created": created,
                        "data": data, "updated": updated, "calls": calls, "requested": bool(requested),
                        "fam_views": fam[0] or 0, "fam_last": fam[1], "kakao": kk[0] or 0, "kakao_last": kk[1] or ""})
        return {"ok": True, "patients": out}
    if not own(p.get("code", "")):
        return {"ok": False, "error": "맡은 어르신이 아니에요."}
    _audit(con, pid, a, p.get("code", ""))
    if a == "accept":
        con.execute("UPDATE patient SET alias=?, phone=?, requested=0 WHERE code=?", (p.get("alias", ""), p.get("phone", ""), p["code"]))
        return {"ok": True}
    if a == "update_patient":
        con.execute("UPDATE patient SET alias=?, phone=? WHERE code=?", (p.get("alias", ""), p.get("phone", ""), p["code"]))
        return {"ok": True}
    if a == "del_patient":
        for t in ("patient", "rec", "calls"):
            con.execute(f"DELETE FROM {t} WHERE code=?", (p["code"],))
        con.execute("DELETE FROM sess WHERE kind IN ('pt','fam','famk') AND who=?", (p["code"],))
        con.execute("DELETE FROM kakao WHERE code=?", (p["code"],))
        return {"ok": True}
    if a == "reissue":
        pin = str(secrets.randbelow(9000) + 1000)
        salt = secrets.token_hex(16)
        con.execute("UPDATE patient SET pin_salt=?, pin=?, fails=0, paired=0 WHERE code=?", (salt, _hash(pin, salt), p["code"]))
        con.execute("DELETE FROM sess WHERE kind='pt' AND who=?", (p["code"],))
        return {"ok": True, "code": p["code"], "pin": pin}
    if a == "call":
        con.execute("INSERT INTO calls (code, pharm_id, at, memo) VALUES (?,?,?,?)", (p["code"], pid, p.get("at", _now()), p.get("memo", "")[:200]))
        return {"ok": True}
    return {"ok": False, "error": "알 수 없는 요청"}


def do_db(payload):
    con = _init(sqlite3.connect(_DB))
    try:
        res = _db_action(con, payload)
        con.commit()
        return res
    finally:
        con.close()


_KINDS = {"mask": do_mask, "ocr": do_ocr, "simplify": do_simplify, "db": do_db}


def main():
    print("모델을 올리는 중…", flush=True)
    P.load()
    print("준비 완료. 일감을 기다립니다:", BASE, flush=True)
    while True:
        try:
            job = post("/api/worker/pull", {})
        except urllib.error.HTTPError as e:
            print("서버 응답", e.code, flush=True); time.sleep(5); continue
        except Exception as e:
            print("연결 실패", type(e).__name__, flush=True); time.sleep(5); continue
        if not job or not job.get("id"):
            continue
        t = time.time()
        try:
            kind = job["kind"]
            result = _KINDS[kind](job["payload"])
        except Exception as e:
            result = {"error": type(e).__name__ + ": " + str(e)[:200]}
        print(job["kind"], round(time.time() - t, 1), "초", "오류" if result.get("error") else "완료", flush=True)
        try:
            post("/api/worker/push", {"id": job["id"], "result": result})
        except Exception as e:
            print("결과 전송 실패", type(e).__name__, flush=True)


if __name__ == "__main__":
    main()
