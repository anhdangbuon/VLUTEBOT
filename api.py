from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import random
import re
import secrets
import shutil
import threading
import time
import unicodedata
import urllib.parse
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"


def _load_env_file(env_path: Path) -> None:
    """Đọc tệp .env vào os.environ (hỗ trợ cả khi có hoặc không có python-dotenv)."""
    try:
        from dotenv import load_dotenv
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            return
    except Exception:
        pass
    if env_path.is_file():
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            pass


_load_env_file(ENV_FILE)

import rag
from ingest import (
    DATA_PATH,
    DEFAULT_FOLDERS,
    INCOMING_DIR_NAME,
    SUPPORTED_EXTENSIONS,
    _iter_valid_data_files,
    build_chunks_for_file_timed,
    classify_document_folder,
    embed_and_add_chunks,
    ensure_default_folders,
    find_data_file_path,
    folder_display_label,
    get_file_folder,
    is_administrative_boilerplate,
    list_all_folder_paths,
    list_data_folders,
    load_departments,
    organize_root_files_into_folders,
    sanitize_folder_name,
    sanitize_folder_path,
)
from rag import (
    EMBEDDING_MODEL_NAME,
    FRIENDLY_ERROR_MESSAGE,
    MAX_QUERY_LENGTH,
    MODEL_TOPK_PROFILES,
    REFUSAL_MESSAGE,
    STREAM_INTERRUPTED_NOTICE,
    SUPPORTED_AI_MODELS,
    TOO_LONG_QUERY_MESSAGE,
    ThinkTagStreamFilter,
    _AUTO_SYNC_LOCK,
    _on_kb_changed,
    _truncate_at_word_boundary,
    auto_sync_knowledge_base,
    build_adaptive_followup_pool,
    build_corpus_welcome_questions,
    build_extractive_offline_fallback,
    clip_context_text,
    dedupe_display_acronyms,
    dedupe_display_codes,
    dedupe_display_terms,
    encode_queries_l2_batch,
    encode_query_l2_vector,
    extract_article_info,
    get_active_model_id,
    get_active_top_k,
    get_corpus_lexicon,
    get_data_dir_signature,
    get_default_top_k_for_model,
    get_greeting_or_chitchat_reply,
    get_rag_chain,
    get_semantic_cache,
    get_supported_models_info,
    is_llm_refusal_answer,
    is_prompt_injection,
    load_departments_config,
    normalize_chat_slang,
    rewrite_conversational_query,
    sanitize_client_error_message,
    sanitize_no_markdown_tables,
    set_active_model_id,
    set_active_top_k,
    strip_think_tags,
)

PROMPTS_FILE = BASE_DIR / "prompts.json"
TELEMETRY_FILE = BASE_DIR / "admin_telemetry.json"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
LOGO_PATH = BASE_DIR / "logo_vlute.png"
AVATAR_PATH = BASE_DIR / "lucas_avatar.png"

ADMIN_SESSION_TTL_SECONDS = 86400  # 24 giờ
ADMIN_LOGIN_ERROR_MSG = "Tên đăng nhập hoặc mật khẩu quản trị không chính xác."
ADMIN_UNAUTH_ERROR_MSG = "Phiên đăng nhập quản trị không hợp lệ hoặc đã hết hạn."


def _get_admin_credentials() -> tuple[str, str]:
    _load_env_file(ENV_FILE)
    user = (os.getenv("ADMIN_USERNAME") or "admin").strip() or "admin"
    pwd = (os.getenv("ADMIN_PASSWORD") or "vlute2026").strip() or "vlute2026"
    return user, pwd


def _admin_hmac_secret() -> bytes:
    user, pwd = _get_admin_credentials()
    return hashlib.sha256(f"vlutebot-admin-auth-v2::{user}::{pwd}".encode("utf-8")).digest()


_revoked_tokens_lock = threading.Lock()
_REVOKED_TOKEN_JTIS: set[str] = set()


def issue_admin_bearer_token(username: str) -> str:
    now_ts = int(time.time())
    payload = {
        "sub": username,
        "iat": now_ts,
        "exp": now_ts + ADMIN_SESSION_TTL_SECONDS,
        "jti": secrets.token_hex(12),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(_admin_hmac_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_admin_bearer_token(token: str) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    parts = token.strip().split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig_hex = parts
    expected_sig = hmac.new(_admin_hmac_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig_hex, expected_sig):
        return None
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    jti = str(payload.get("jti", "") or "")
    with _revoked_tokens_lock:
        if jti and jti in _REVOKED_TOKEN_JTIS:
            return None
    expected_user, _ = _get_admin_credentials()
    if str(payload.get("sub", "")) != expected_user:
        return None
    return payload


def require_admin_auth(request: Request) -> str:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if not auth_header.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail=ADMIN_UNAUTH_ERROR_MSG,
            headers={"WWW-Authenticate": "Bearer"},
        )
    raw_token = auth_header[7:].strip()
    payload = verify_admin_bearer_token(raw_token)
    if payload is None:
        raise HTTPException(
            status_code=401,
            detail=ADMIN_UNAUTH_ERROR_MSG,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return str(payload.get("sub", "admin"))


ANSWER_CACHE_TTL = 1800
WELCOME_CONTENT = (
    "**Xin chào! Mình là Lucas** – Trợ lý AI Công tác Đào tạo VLUTE.\n\n"
    "Bạn có thể chọn nhanh một câu hỏi gợi ý bên dưới hoặc nhập trực tiếp thắc mắc về thông tin tuyển sinh, "
    "tổ hợp xét tuyển, học phí dự kiến, chương trình đào tạo, đề cương học phần hay quy định học vụ!"
)
INPUT_PLACEHOLDER = "Hỏi về tuyển sinh, tổ hợp môn, học phí, chương trình đào tạo, học vụ VLUTE..."

RATE_LIMIT_MESSAGE = (
    "⚠️ Hệ thống tra cứu đang nhận lượng truy cập cao trong cùng thời điểm. "
    "Bạn vui lòng đợi khoảng 30–60 giây rồi thử hỏi lại nhé!"
)
CLARIFY_EMPTY_QUERY_MESSAGE = (
    "Bạn vui lòng nhập nội dung câu hỏi cụ thể hoặc chọn một gợi ý bên dưới để Lucas hỗ trợ nhé!"
)

GREETING_KEYWORDS = [
    "chào", "hello", "hi", "bạn là ai", "tên gì", "giới thiệu", "alo", "lucas", "xin chào", "hey", "ad"
]
GREETING_REPLIES = [
    "Chào bạn! Mình là **Lucas – Trợ lý AI Công tác Đào tạo VLUTE**. Hôm nay bạn muốn tra cứu thông tin tuyển sinh, tổ hợp môn, học phí hay chương trình đào tạo? *(Bạn có thể chọn gợi ý bên dưới hoặc đặt câu hỏi trực tiếp nhé!)*",
    "Xin chào! Rất vui được đồng hành cùng bạn. Bạn đang quan tâm đến ngành đào tạo, ngưỡng điểm xét học bạ, học phí hay các quy định học vụ tại VLUTE?",
    "Chào bạn nhé! Lucas luôn sẵn sàng giải đáp nhanh chóng từ kho văn bản chính thức của Nhà trường về tuyển sinh, đào tạo, học bổng và học vụ.",
]

_FOLLOWUP_Q_STOPWORDS = frozenset({
    "ai", "nao", "nhung", "cac", "cua", "va", "hoac", "duoc", "la", "gi",
    "the", "ra", "sao", "bao", "nhieu", "theo", "hien", "hanh", "nhu", "co",
    "bi", "xin", "cho", "tai", "voi", "trong", "ve", "de", "den", "hay",
    "thi", "ma", "sinh", "vien", "nha", "truong", "quy", "dinh", "xem",
    "xet", "thuoc", "dien", "dieu", "o", "dau",
})

SIDEBAR_LINK_GROUPS = [
    {
        "title": "HỆ THỐNG HỌC TẬP",
        "icon": "link",
        "items": [
            {"label": "My VLUTE", "title": "Cổng thông tin My VLUTE", "url": "https://vlute.edu.vn/", "icon": "globe"},
            {"label": "ĐK Học phần", "title": "Đăng ký học phần", "url": "https://daotao.vlute.edu.vn/sinh-vien", "icon": "file-edit"},
            {"label": "E-Learning", "title": "Học trực tuyến E-Learning", "url": "http://elearning.vlute.edu.vn/", "icon": "monitor"},
            {"label": "Thanh toán", "title": "Cổng thanh toán Trực tuyến", "url": "https://thanhtoan.vlute.edu.vn/", "icon": "credit-card"},
        ],
    },
    {
        "title": "ĐƠN VỊ HỖ TRỢ",
        "icon": "landmark",
        "items": [
            {"label": "Tuyển sinh", "title": "Phòng Tuyển sinh", "url": "https://tuyensinh.vlute.edu.vn/", "icon": "compass"},
            {"label": "Đào tạo (A1.101)", "title": "Phòng Đào tạo - Đảm bảo chất lượng (A1.101)", "url": "http://pdt.vlute.edu.vn/", "icon": "clipboard-list"},
            {"label": "CTSV (A1.102)", "title": "Phòng Công tác sinh viên và Truyền thông (A1.102)", "url": "http://cgtdt-dsa.vlute.edu.vn/", "icon": "users"},
            {"label": "KHTC (Tầng trệt)", "title": "Phòng Kế hoạch - Tài chính (Tầng trệt)", "url": "https://vlute.edu.vn/phong-ke-hoach-tai-chinh", "icon": "wallet"},
        ],
    },
]

_chain_lock = threading.Lock()
_cache_lock = threading.Lock()
_greeting_lock = threading.Lock()
_rate_limit_lock = threading.Lock()
_telemetry_lock = threading.RLock()
_upload_progress_lock = threading.Lock()
_welcome_cache_lock = threading.Lock()

_rag_chain: Any = None
_ANSWER_CACHE: dict[str, dict[str, Any]] = {}
_WELCOME_POOL_CACHE: dict[str, Any] = {"version": -1, "items": []}
_greeting_counter = 0

_UPLOAD_PROGRESS_STATE: dict[str, Any] = {
    "active": False,
    "stage": "idle",
    "stage_label": "Sẵn sàng",
    "percent": 0,
    "filenames": [],
    "started_at": 0.0,
}


def _set_upload_progress(
    active: bool,
    stage: str,
    stage_label: str,
    filenames: list[str] | None = None,
    percent: int | None = None,
) -> None:
    with _upload_progress_lock:
        _UPLOAD_PROGRESS_STATE["active"] = active
        _UPLOAD_PROGRESS_STATE["stage"] = stage
        _UPLOAD_PROGRESS_STATE["stage_label"] = stage_label
        if percent is not None:
            _UPLOAD_PROGRESS_STATE["percent"] = max(0, min(100, int(percent)))
        elif not active:
            _UPLOAD_PROGRESS_STATE["percent"] = 0
        if filenames is not None:
            _UPLOAD_PROGRESS_STATE["filenames"] = list(filenames)
        if active and _UPLOAD_PROGRESS_STATE.get("started_at", 0.0) <= 0.0:
            _UPLOAD_PROGRESS_STATE["started_at"] = time.perf_counter()
        elif not active:
            _UPLOAD_PROGRESS_STATE["started_at"] = 0.0


RATE_LIMIT_MAX_REQUESTS = 30
RATE_LIMIT_WINDOW_SECONDS = 60.0
CLIENT_RATE_LIMIT_MESSAGE = (
    "⚠️ Bạn đang gửi yêu cầu quá nhanh. Bạn vui lòng chờ vài giây rồi thử hỏi lại nhé!"
)
_client_request_timestamps: dict[str, list[float]] = {}


def _format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _load_telemetry_store() -> dict[str, Any]:
    with _telemetry_lock:
        if TELEMETRY_FILE.exists():
            try:
                data = json.loads(TELEMETRY_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("file_stats", {})
                    data.setdefault("events", [])
                    data.setdefault("folder_labels", {})
                    data.setdefault("latest_ingest_time_sec", 0.0)
                    return data
            except Exception:
                pass
        return {"file_stats": {}, "events": [], "folder_labels": {}, "latest_ingest_time_sec": 0.0}


def _normalize_rel_folder(folder_path: str) -> str:
    return str(folder_path or "").replace("\\", "/").strip("/")


def _resolve_folder_label(folder_name: str, store: dict[str, Any] | None = None) -> str:
    norm = _normalize_rel_folder(folder_name)
    if not norm or norm.lower() == "__root__":
        return "Ngoài thư mục (Gốc)"
    st = store if store is not None else _load_telemetry_store()
    labels = st.get("folder_labels") or {}
    custom = labels.get(norm)
    if custom:
        return str(custom)
    return folder_display_label(norm)


def _resolve_folder_full_label(folder_name: str, store: dict[str, Any] | None = None) -> str:
    norm = _normalize_rel_folder(folder_name)
    if not norm or norm.lower() == "__root__":
        return "Ngoài thư mục (Gốc)"
    st = store if store is not None else _load_telemetry_store()
    parts = [p for p in norm.split("/") if p]
    labels_out: list[str] = []
    cur = ""
    for seg in parts:
        cur = f"{cur}/{seg}" if cur else seg
        labels_out.append(_resolve_folder_label(cur, st))
    return " / ".join(labels_out)


def _set_folder_label(folder_name: str, label: str, old_folder: str | None = None) -> None:
    norm_new = _normalize_rel_folder(folder_name)
    norm_old = _normalize_rel_folder(old_folder) if old_folder else None
    with _telemetry_lock:
        store = _load_telemetry_store()
        labels = store.setdefault("folder_labels", {})
        if norm_old:
            old_prefix = f"{norm_old}/"
            to_migrate = [k for k in list(labels.keys()) if k == norm_old or k.startswith(old_prefix)]
            for k in to_migrate:
                val = labels.pop(k)
                if k != norm_old and norm_new:
                    suffix = k[len(norm_old):]
                    labels[f"{norm_new}{suffix}"] = val
        clean_lbl = re.sub(r"\s+", " ", str(label or "")).strip()
        if clean_lbl and norm_new:
            labels[norm_new] = clean_lbl
        _save_telemetry_store(store)


def _delete_folder_label(folder_name: str) -> None:
    norm = _normalize_rel_folder(folder_name)
    if not norm:
        return
    with _telemetry_lock:
        store = _load_telemetry_store()
        labels = store.setdefault("folder_labels", {})
        prefix = f"{norm}/"
        removed = False
        for k in [k for k in list(labels.keys()) if k == norm or k.startswith(prefix)]:
            labels.pop(k, None)
            removed = True
        if removed:
            _save_telemetry_store(store)


def _save_telemetry_store(store: dict[str, Any]) -> None:
    with _telemetry_lock:
        store["events"] = list(store.get("events") or [])[:40]
        TELEMETRY_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def record_telemetry_event(
    action: str,
    filenames: list[str],
    chunks_count: int,
    parse_ocr_sec: float,
    embed_sec: float,
    lexicon_sec: float,
    total_sec: float,
    lexicon_diff: dict[str, Any] | None = None,
    per_file_stats: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    diff = lexicon_diff or {}
    rounded_total = round(float(total_sec), 2)
    evt = {
        "id": f"evt-{int(time.time() * 1000)}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "filenames": list(filenames),
        "chunks_count": int(chunks_count),
        "parse_ocr_sec": round(float(parse_ocr_sec), 2),
        "embed_sec": round(float(embed_sec), 2),
        "lexicon_sec": round(float(lexicon_sec), 2),
        "total_sec": rounded_total,
        "new_codes": list(diff.get("new_codes") or [])[:40],
        "new_acronyms": list(diff.get("new_acronyms") or [])[:30],
        "new_sections": list(diff.get("new_sections") or [])[:20],
        "new_terms": list(diff.get("new_terms") or [])[:40],
    }
    with _telemetry_lock:
        store = _load_telemetry_store()
        f_stats = store.setdefault("file_stats", {})
        if per_file_stats:
            for fname, fm in per_file_stats.items():
                f_stats[fname] = {
                    "ingest_time_sec": round(float(fm.get("total_sec", 0.0)), 2),
                    "parse_ocr_sec": round(float(fm.get("parse_ocr_sec", 0.0)), 2),
                    "embed_sec": round(float(fm.get("embed_sec", 0.0)), 2),
                    "lexicon_sec": round(float(fm.get("lexicon_sec", 0.0)), 2),
                    "chunks_count": int(fm.get("chunks_count", 0)),
                    "updated_at": evt["timestamp"],
                }
        if action == "delete":
            for fname in filenames:
                f_stats.pop(fname, None)
        if action in ("upload", "auto_sync", "rebuild") and rounded_total > 0:
            store["latest_ingest_time_sec"] = rounded_total
        events = list(store.get("events") or [])
        events.insert(0, evt)
        store["events"] = events[:40]
        _save_telemetry_store(store)
    return evt


def _check_client_rate_limit(request: Request | None) -> bool:
    if request is None:
        return False
    client_key = (
        request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        or request.headers.get("X-Client-Session", "").strip()
        or (request.client.host if request.client else "127.0.0.1")
    )
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    with _rate_limit_lock:
        recent_ts = [ts for ts in _client_request_timestamps.get(client_key, []) if ts > cutoff]
        if len(recent_ts) >= RATE_LIMIT_MAX_REQUESTS:
            _client_request_timestamps[client_key] = recent_ts
            return True
        recent_ts.append(now)
        _client_request_timestamps[client_key] = recent_ts
        return False


def get_cached_rag_chain():
    global _rag_chain
    if _rag_chain is not None:
        return _rag_chain
    with _chain_lock:
        if _rag_chain is None:
            _rag_chain = get_rag_chain()
    return _rag_chain


def invalidate_welcome_prompts_cache() -> None:
    with _welcome_cache_lock:
        _WELCOME_POOL_CACHE["version"] = -1
        _WELCOME_POOL_CACHE["items"] = []


def clear_all_answer_caches() -> None:
    with _cache_lock:
        _ANSWER_CACHE.clear()
    get_semantic_cache().clear()
    invalidate_welcome_prompts_cache()


def ensure_kb_synced_and_fresh_cache() -> dict:
    sync_res = auto_sync_knowledge_base()
    if isinstance(sync_res, dict) and (sync_res.get("changed") or sync_res.get("folder_synced") or sync_res.get("moved_root")):
        clear_all_answer_caches()
        changed_files = list(sync_res.get("added") or []) + list(sync_res.get("updated") or []) + list(sync_res.get("deleted") or [])
        f_timings = sync_res.get("file_timings") or {}
        total_chunks_added = sum(int(v.get("chunks_count", 0)) for v in f_timings.values())
        parse_s = float(sync_res.get("parse_ocr_sec", 0.0))
        emb_s = float(sync_res.get("embed_sec", 0.0))
        lex_s = float(sync_res.get("lexicon_sec", 0.0))
        tot_s = round(parse_s + emb_s + lex_s, 2)
        if changed_files:
            record_telemetry_event(
                action="auto_sync",
                filenames=changed_files,
                chunks_count=total_chunks_added,
                parse_ocr_sec=parse_s,
                embed_sec=emb_s,
                lexicon_sec=lex_s,
                total_sec=tot_s,
                lexicon_diff=sync_res.get("lexicon_diff") or {},
                per_file_stats=f_timings,
            )
    return sync_res if isinstance(sync_res, dict) else {"changed": False}


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    s = text.lower().replace("đ", "d")
    s = "".join(
        ch for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def load_prompts_config() -> dict:
    if PROMPTS_FILE.exists():
        try:
            with PROMPTS_FILE.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"initial_prompts": [], "categories": {}}


def get_random_welcome_prompts(previous_queries: list[str] | None = None) -> list[dict[str, str]]:
    """Sinh gợi ý câu hỏi ban đầu tròn câu kết thúc bằng dấu '?' trực tiếp từ các tài liệu hiện có trong kho."""
    prev_set = {_strip_accents(str(q)) for q in (previous_queries or []) if str(q).strip()}

    pool: list[dict[str, str]] = []
    try:
        lexicon = get_corpus_lexicon()
        if not lexicon.is_loaded():
            lexicon.ensure_loaded(get_cached_rag_chain().vector_db)
        cur_ver = lexicon.version
        with _welcome_cache_lock:
            if _WELCOME_POOL_CACHE["version"] == cur_ver and _WELCOME_POOL_CACHE["items"]:
                pool = list(_WELCOME_POOL_CACHE["items"])
        if not pool:
            built = build_corpus_welcome_questions(get_cached_rag_chain().vector_db)
            with _welcome_cache_lock:
                _WELCOME_POOL_CACHE["version"] = cur_ver
                _WELCOME_POOL_CACHE["items"] = list(built)
            pool = built
    except Exception:
        pool = []

    if not pool:
        config = load_prompts_config()
        for cat_data in (config.get("categories") or {}).values():
            for p in cat_data.get("prompts", []):
                if isinstance(p, dict) and p.get("query"):
                    q_str = str(p["query"]).strip()
                    lbl_str = str(p.get("label") or q_str).lstrip("◈ ").strip()
                    if not lbl_str.endswith("?"):
                        lbl_str = q_str
                    if len(lbl_str) <= 105:
                        pool.append({"label": lbl_str, "query": q_str, "source": "", "folder": ""})

    deduped = []
    seen_q = set()
    for item in pool:
        q = str(item.get("query", "")).strip()
        lbl = str(item.get("label", "")).strip()
        if not q.endswith("?") or not lbl.endswith("?") or "[" in lbl or "]" in lbl or is_administrative_boilerplate(lbl):
            continue
        qn = _strip_accents(q)
        ln = _strip_accents(lbl)
        if not qn or qn in seen_q or ln in seen_q:
            continue
        seen_q.add(qn)
        seen_q.add(ln)
        deduped.append({
            "label": lbl,
            "query": q,
            "source": str(item.get("source", "")),
            "folder": str(item.get("folder", "")),
        })

    fresh = [p for p in deduped if _strip_accents(p["query"]) not in prev_set]
    source_list = fresh if len(fresh) >= 4 else deduped
    if len(source_list) <= 4:
        return [{"label": p["label"], "query": p["query"]} for p in source_list]

    # Ưu tiên phân bổ đều qua các thư mục/tài liệu khác nhau trước khi chọn ngẫu nhiên phần còn lại
    by_bucket: dict[str, list[dict[str, str]]] = {}
    for item in source_list:
        bkey = item.get("folder") or item.get("source") or "general"
        by_bucket.setdefault(bkey, []).append(item)

    picked = []
    picked_q = set()
    buckets = list(by_bucket.keys())
    random.shuffle(buckets)
    for bk in buckets:
        if len(picked) >= 4:
            break
        choice = random.choice(by_bucket[bk])
        qn = _strip_accents(choice["query"])
        if qn not in picked_q:
            picked.append(choice)
            picked_q.add(qn)

    if len(picked) < 4:
        rest = [p for p in source_list if _strip_accents(p["query"]) not in picked_q]
        if rest:
            picked.extend(random.sample(rest, min(4 - len(picked), len(rest))))

    return [{"label": p["label"], "query": p["query"]} for p in picked[:4]]


def is_greeting(query: str) -> bool:
    clean = (query or "").lower().strip()
    words = clean.split()
    if len(words) <= 4 and any(re.search(rf"\b{re.escape(k)}\b", clean) for k in GREETING_KEYWORDS):
        try:
            if get_corpus_lexicon().has_domain_match(clean):
                return False
        except Exception:
            pass
        return True
    return False


def check_social_or_command_reply(query: str) -> str | None:
    return get_greeting_or_chitchat_reply(query)


def is_refusal_answer(text: str) -> bool:
    return is_llm_refusal_answer(text)


def normalize_query_intent(query: str) -> str:
    if not query:
        return ""
    return re.sub(r"\s+", " ", normalize_chat_slang(query.strip()))


def _content_tokens(text: str) -> set[str]:
    return {t for t in _strip_accents(text).split("_") if t and t not in _FOLLOWUP_Q_STOPWORDS}


def _build_chronological_asked_turns(
    messages: list[dict[str, Any]] | None,
    query_or_content: str = "",
    asked_queries: list[str] | set[str] | None = None,
) -> list[dict[str, Any]]:
    turns: list[list[str]] = []
    msg_list = messages or []
    for idx, msg in enumerate(msg_list):
        if isinstance(msg, dict) and msg.get("role") == "user" and msg.get("content"):
            texts = [str(msg.get("content", ""))]
            if idx + 1 < len(msg_list) and isinstance(msg_list[idx + 1], dict):
                nxt = msg_list[idx + 1]
                if nxt.get("role") == "assistant" and nxt.get("query"):
                    texts.append(str(nxt.get("query", "")))
            turns.append(texts)

    seen_all_norms = {_strip_accents(t) for grp in turns for t in grp if _strip_accents(t)}
    for extra in (asked_queries or []):
        en = _strip_accents(str(extra or ""))
        if en and en not in seen_all_norms:
            turns.append([str(extra)])
            seen_all_norms.add(en)

    cur_norm = _strip_accents(query_or_content)
    if cur_norm:
        if turns:
            last_norms = {_strip_accents(t) for t in turns[-1] if _strip_accents(t)}
            if cur_norm not in last_norms:
                turns[-1].append(query_or_content)
        else:
            turns.append([query_or_content])

    compiled = []
    for grp in turns:
        norms = {_strip_accents(t) for t in grp if _strip_accents(t)}
        token_sets = [_content_tokens(t) for t in grp if len(_content_tokens(t)) >= 3]
        if norms:
            compiled.append({"norms": norms, "token_sets": token_sets})
    return compiled


def _last_asked_turn_index(cand_q: str, cand_lbl: str, compiled_turns: list[dict[str, Any]]) -> int:
    cq_norm = _strip_accents(cand_q)
    if not cq_norm:
        return -1
    cq_tokens = _content_tokens(cand_q)
    cl_tokens = _content_tokens(cand_lbl)

    for t_idx in range(len(compiled_turns) - 1, -1, -1):
        turn = compiled_turns[t_idx]
        t_norms = turn["norms"]
        if cq_norm in t_norms:
            return t_idx
        if any(min(len(cq_norm), len(an)) >= 18 and (cq_norm in an or an in cq_norm) for an in t_norms):
            return t_idx
        for atoks in turn["token_sets"]:
            if len(cq_tokens) >= 3:
                inter_q = len(cq_tokens & atoks)
                if (inter_q / min(len(cq_tokens), len(atoks))) >= 0.80 and (inter_q / max(len(cq_tokens), len(atoks))) >= 0.45:
                    return t_idx
            if len(cl_tokens) >= 3:
                inter_l = len(cl_tokens & atoks)
                if (inter_l / min(len(cl_tokens), len(atoks))) >= 0.85 and (inter_l / len(cl_tokens)) >= 0.60:
                    return t_idx
    return -1


def select_followup_prompts(
    query_or_content: str,
    config: dict,
    messages: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    assistant_reply: str = "",
    asked_queries: list[str] | set[str] | None = None,
    limit: int = 2,
) -> list[dict[str, str]]:
    primary_raw, secondary_raw = build_adaptive_followup_pool(
        config=config,
        query_or_content=query_or_content,
        sources=sources,
        assistant_reply=assistant_reply,
    )
    compiled_turns = _build_chronological_asked_turns(messages, query_or_content, asked_queries)

    all_candidates = []
    catalog_q_norms = set()
    catalog_l_norms = set()
    for cat_prio, pool in ((0, primary_raw), (1, secondary_raw)):
        for order_idx, (lbl, q) in enumerate(pool):
            clean_lbl = re.sub(r"\s+", " ", str(lbl)).strip()
            clean_q = re.sub(r"\s+", " ", str(q)).strip()
            if not clean_lbl.endswith("?") or not clean_q.endswith("?"):
                continue
            if "[" in clean_lbl or "]" in clean_lbl or len(clean_lbl) > 108:
                continue
            qn = _strip_accents(clean_q)
            ln = _strip_accents(clean_lbl)
            if qn and ln and qn not in catalog_q_norms and ln not in catalog_l_norms:
                catalog_q_norms.add(qn)
                catalog_l_norms.add(ln)
                last_idx = _last_asked_turn_index(clean_q, clean_lbl, compiled_turns)
                all_candidates.append((last_idx, cat_prio, order_idx, clean_lbl, clean_q, qn, ln))

    prompts_to_show: list[dict[str, str]] = []
    selected_q_norms: set[str] = set()
    selected_l_norms: set[str] = set()

    def _can_add(lbl: str, q: str, qn: str, ln: str) -> bool:
        if qn in selected_q_norms or ln in selected_l_norms:
            return False
        for existing in prompts_to_show:
            e_toks = _content_tokens(existing["label"])
            c_toks = _content_tokens(lbl)
            if e_toks and c_toks and (len(e_toks & c_toks) / max(len(e_toks | c_toks), 1)) >= 0.65:
                return False
        return True

    def _add(lbl: str, q: str, qn: str, ln: str):
        prompts_to_show.append({"label": lbl, "query": q})
        selected_q_norms.add(qn)
        selected_l_norms.add(ln)

    for target_prio in (0, 1):
        for last_idx, cat_prio, _order_idx, lbl, q, qn, ln in all_candidates:
            if cat_prio == target_prio and last_idx == -1 and _can_add(lbl, q, qn, ln):
                _add(lbl, q, qn, ln)
                if len(prompts_to_show) >= limit:
                    return prompts_to_show

    remaining = [item for item in all_candidates if _can_add(item[3], item[4], item[5], item[6])]
    for _last_idx, _cat_prio, _order_idx, lbl, q, qn, ln in sorted(remaining, key=lambda x: (x[0], x[1], x[2])):
        if _can_add(lbl, q, qn, ln):
            _add(lbl, q, qn, ln)
            if len(prompts_to_show) >= limit:
                break

    return prompts_to_show


def _build_filtered_history(messages: list[dict[str, Any]], current_query: str) -> list[dict[str, str]]:
    work_msgs = list(messages or [])
    if work_msgs and work_msgs[0].get("role") == "assistant":
        if work_msgs[0].get("is_welcome") or str(work_msgs[0].get("content", "")).strip() == WELCOME_CONTENT.strip():
            work_msgs = work_msgs[1:]
    if work_msgs and work_msgs[-1].get("role") == "user":
        if str(work_msgs[-1].get("content", "")).strip() == current_query:
            work_msgs = work_msgs[:-1]

    filtered_history: list[dict[str, str]] = []
    for m in work_msgs:
        role = m.get("role")
        content = str(m.get("content", "") or "")
        if role == "user":
            filtered_history.append({"role": "user", "content": content})
        elif role == "assistant":
            is_excluded = (
                bool(m.get("is_greeting", False))
                or bool(m.get("is_refusal", False))
                or (REFUSAL_MESSAGE in content)
                or (RATE_LIMIT_MESSAGE in content)
                or is_refusal_answer(content)
            )
            if is_excluded:
                if filtered_history and filtered_history[-1].get("role") == "user":
                    filtered_history.pop()
                continue
            filtered_history.append({"role": "assistant", "content": content})
    return filtered_history[-6:]


def _build_rag_prompt_and_sources(effective_query: str, docs: list, chain) -> tuple[str, list[dict[str, Any]]]:
    active_k = get_active_top_k()
    context_parts = []
    sources: list[dict[str, Any]] = []
    for doc in docs[:active_k]:
        src_file = os.path.basename(str(doc.metadata.get("source", "Tài liệu")))
        title = doc.metadata.get("title", src_file)
        page = doc.metadata.get("page", 1)
        sec = doc.metadata.get("section", "Thông tin chung")
        raw_content = doc.page_content.strip()
        article = extract_article_info(doc.page_content)

        header_line = (
            f"--- [TÀI LIỆU: {title} | Mục: {sec} | "
            f"Năm: {doc.metadata.get('year', 'Chưa rõ')} | Trang {page}] ---"
        )
        context_parts.append(f"{header_line}\n{clip_context_text(raw_content)}")

        sources.append({
            "file": src_file,
            "source": src_file,
            "title": title,
            "short_title": title,
            "section": sec,
            "dept_key": doc.metadata.get("dept_key", "dao_tao"),
            "page": page,
            "article": article,
            "snippet": raw_content,
        })

    context_str = "\n\n".join(context_parts)
    formatted_prompt = chain.prompt.format(context=context_str, input=effective_query)
    return formatted_prompt, sources


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _find_existing_folder(name: str) -> str | None:
    """Giải mã và xác thực đường dẫn thư mục tương đối nhiều cấp (chống path traversal)."""
    raw = urllib.parse.unquote(str(name or "")).replace("\\", "/").strip("/")
    if not raw:
        return None
    segs = [s.strip() for s in raw.split("/") if s.strip()]
    if not segs or any(s in (".", "..") or s.startswith((".", "__")) for s in segs):
        return None
    data_abs = os.path.abspath(DATA_PATH)
    cur_abs = data_abs
    actual_parts: list[str] = []
    for seg in segs:
        if not os.path.isdir(cur_abs):
            return None
        clean_target = sanitize_folder_name(seg).lower()
        seg_low = seg.lower()
        matched_dir = None
        for entry in os.listdir(cur_abs):
            if entry.startswith((".", "__", "~$")):
                continue
            entry_abs = os.path.join(cur_abs, entry)
            if not os.path.isdir(entry_abs):
                continue
            if entry.lower() == seg_low or (clean_target and entry.lower() == clean_target):
                matched_dir = entry
                break
        if not matched_dir:
            return None
        cur_abs = os.path.abspath(os.path.join(cur_abs, matched_dir))
        try:
            if os.path.commonpath([data_abs, cur_abs]) != data_abs:
                return None
        except ValueError:
            return None
        actual_parts.append(matched_dir)
    return "/".join(actual_parts)


def _build_folder_summaries(docs_list: list[dict[str, Any]], store: dict[str, Any]) -> list[dict[str, Any]]:
    all_paths = list_all_folder_paths(DATA_PATH)
    out: list[dict[str, Any]] = []
    for fpath in all_paths:
        parent = fpath.rsplit("/", 1)[0] if "/" in fpath else ""
        depth = fpath.count("/")
        prefix = f"{fpath}/"
        direct_docs = [d for d in docs_list if d.get("folder") == fpath]
        tree_docs = [d for d in docs_list if d.get("folder") == fpath or str(d.get("folder", "")).startswith(prefix)]
        subfolders_count = sum(
            1 for other in all_paths if (other.rsplit("/", 1)[0] if "/" in other else "") == fpath
        )
        disk_dir = os.path.join(DATA_PATH, *fpath.split("/"))
        try:
            dir_mtime = os.path.getmtime(disk_dir)
        except OSError:
            dir_mtime = 0.0
        latest = max([d["mtime"] for d in tree_docs] + [dir_mtime]) if (tree_docs or dir_mtime) else 0.0
        out.append({
            "name": fpath,
            "parent": parent,
            "depth": depth,
            "label": _resolve_folder_label(fpath, store),
            "full_label": _resolve_folder_full_label(fpath, store),
            "is_default": fpath in DEFAULT_FOLDERS,
            "direct_files_count": len(direct_docs),
            "files_count": len(tree_docs),
            "chunks_count": sum(int(d.get("chunks_count", 0)) for d in tree_docs),
            "subfolders_count": subfolders_count,
            "updated_at": datetime.fromtimestamp(latest).strftime("%Y-%m-%d %H:%M") if latest else "",
        })
    root_docs = [d for d in docs_list if not d.get("folder")]
    if root_docs:
        latest_root = max(d["mtime"] for d in root_docs)
        out.append({
            "name": "",
            "parent": "",
            "depth": 0,
            "label": "Chưa phân loại",
            "full_label": "Chưa phân loại",
            "is_default": False,
            "direct_files_count": len(root_docs),
            "files_count": len(root_docs),
            "chunks_count": sum(int(d.get("chunks_count", 0)) for d in root_docs),
            "subfolders_count": 0,
            "updated_at": datetime.fromtimestamp(latest_root).strftime("%Y-%m-%d %H:%M"),
        })
    return out


def _build_admin_overview_and_documents(
    preloaded_metas: list[Any] | None = None,
    preloaded_store: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tổng hợp KPI, danh sách thư mục & danh sách tài liệu (quét đệ quy theo thư mục nghiệp vụ)."""
    if preloaded_metas is None:
        chain = get_cached_rag_chain()
        vdb = chain.vector_db
        existing = vdb.get(include=["metadatas"])
        metas = existing.get("metadatas") or []
    else:
        metas = preloaded_metas

    chunks_by_src: dict[str, int] = {}
    title_by_src: dict[str, str] = {}
    for m in metas:
        md = dict(m or {})
        src = os.path.basename(str(md.get("source", "") or ""))
        if not src:
            continue
        chunks_by_src[src] = chunks_by_src.get(src, 0) + 1
        if src not in title_by_src and md.get("title"):
            title_by_src[src] = str(md.get("title"))

    store = preloaded_store if preloaded_store is not None else _load_telemetry_store()
    file_stats = store.get("file_stats") or {}

    docs_list: list[dict[str, Any]] = []
    for full_path in _iter_valid_data_files(DATA_PATH):
        fname = os.path.basename(full_path)
        st_info = os.stat(full_path)
        f_chunks = chunks_by_src.get(fname, 0)
        f_stat = file_stats.get(fname) or {}
        ingest_sec = round(float(f_stat.get("ingest_time_sec", 0.0)), 2)
        folder_name = get_file_folder(full_path, DATA_PATH)
        docs_list.append({
            "filename": fname,
            "title": title_by_src.get(fname, fname),
            "folder": folder_name,
            "folder_label": _resolve_folder_full_label(folder_name, store),
            "folder_leaf_label": _resolve_folder_label(folder_name, store),
            "size_bytes": int(st_info.st_size),
            "size_display": _format_file_size(int(st_info.st_size)),
            "mtime": float(st_info.st_mtime),
            "updated_at": datetime.fromtimestamp(st_info.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "chunks_count": int(f_chunks),
            "ingest_time_sec": ingest_sec,
            "parse_ocr_sec": round(float(f_stat.get("parse_ocr_sec", 0.0)), 2),
            "embed_sec": round(float(f_stat.get("embed_sec", 0.0)), 2),
            "lexicon_sec": round(float(f_stat.get("lexicon_sec", 0.0)), 2),
            "status": "Đã đồng bộ" if f_chunks > 0 else "Đang chờ nạp",
        })

    docs_list.sort(key=lambda x: (x["folder"].lower(), x["filename"].lower()))
    active_model = get_active_model_id()
    active_label = next((m["label"] for m in SUPPORTED_AI_MODELS if m["id"] == active_model), active_model)
    latest_sec = round(float(store.get("latest_ingest_time_sec", 0.0)), 2)
    if latest_sec <= 0 and docs_list:
        latest_sec = max((d["ingest_time_sec"] for d in docs_list), default=0.0)

    non_zero_times = [d["ingest_time_sec"] for d in docs_list if d["ingest_time_sec"] > 0]
    avg_sec = round(sum(non_zero_times) / len(non_zero_times), 2) if non_zero_times else 0.0

    return {
        "kpis": {
            "total_documents": len(docs_list),
            "total_chunks": len(metas),
            "active_model": active_model,
            "active_model_label": active_label,
            "avg_ingest_time_sec": avg_sec,
            "latest_ingest_time_sec": latest_sec,
            "top_k": get_active_top_k(),
        },
        "folders": _build_folder_summaries(docs_list, store),
        "documents": docs_list,
    }


def _sanitize_event_for_display(evt: dict[str, Any] | None) -> dict[str, Any] | None:
    """Chỉ trả về bản chuẩn có dấu tiếng Việt, đã làm sạch & khử trùng lặp cho 3 hộp giám sát từ điển."""
    if not evt:
        return evt
    e = dict(evt)
    e["new_codes"] = dedupe_display_codes(e.get("new_codes") or [])
    e["new_acronyms"] = dedupe_display_acronyms(e.get("new_acronyms") or [])
    e["new_sections"] = dedupe_display_terms(e.get("new_sections") or [])
    e["new_terms"] = dedupe_display_terms(e.get("new_terms") or [])
    return e


def _finalize_kb_change(
    vdb,
    action: str,
    filenames: list[str],
    t_start: float,
    chunks_count: int = 0,
    parse_sec: float = 0.0,
    embed_sec: float = 0.0,
    per_file_stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Chạy cập nhật BM25 + Từ điển tự thích ứng + Câu hỏi gợi ý ĐÚNG 1 LẦN, xóa cache và ghi telemetry."""
    t_lex0 = time.perf_counter()
    lex_diff = _on_kb_changed(
        vdb,
        {
            "changed": True,
            "added": filenames if action == "upload" else [],
            "deleted": filenames if action == "delete" else [],
        },
    )
    lex_sec = round(time.perf_counter() - t_lex0, 4)
    clear_all_answer_caches()
    rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
    evt = record_telemetry_event(
        action=action,
        filenames=filenames,
        chunks_count=chunks_count,
        parse_ocr_sec=parse_sec,
        embed_sec=embed_sec,
        lexicon_sec=lex_sec,
        total_sec=round(time.perf_counter() - t_start, 2),
        lexicon_diff=lex_diff,
        per_file_stats=per_file_stats,
    )
    return evt, lex_diff


def _chroma_set_folder(vdb, source_names: list[str], new_folder: str) -> int:
    """Cập nhật metadata folder/category của các chunk và CorpusAdaptiveLexicon.doc_catalog (KHÔNG nhúng lại)."""
    if not source_names:
        return 0
    where_filter = {"source": source_names[0]} if len(source_names) == 1 else {"source": {"$in": list(source_names)}}
    res = vdb.get(where=where_filter, include=["metadatas"])
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    for i in range(0, len(ids), 500):
        batch_ids = ids[i:i + 500]
        batch_metas = []
        for m in metas[i:i + 500]:
            nm = dict(m or {})
            nm["folder"] = new_folder
            nm["category"] = new_folder
            batch_metas.append(nm)
        vdb._collection.update(ids=batch_ids, metadatas=batch_metas)
    try:
        lex = get_corpus_lexicon(vdb)
        src_set = set(source_names)
        with lex._lock:
            for entry in lex.doc_catalog:
                if entry.get("source") in src_set:
                    entry["folder"] = new_folder
    except Exception:
        pass
    return len(ids)


def _chroma_rename_folder_subtree(vdb, old_prefix: str, new_prefix: str) -> int:
    """Cập nhật tức thì metadata category/folder cho cả thư mục cha lẫn mọi thư mục con khi đổi tên (KHÔNG nhúng lại)."""
    norm_old = _normalize_rel_folder(old_prefix)
    norm_new = _normalize_rel_folder(new_prefix)
    if not norm_old or not norm_new or norm_old == norm_new:
        return 0
    old_slash = f"{norm_old}/"
    res = vdb._collection.get(include=["metadatas"])
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    upd_ids: list[str] = []
    upd_metas: list[dict[str, Any]] = []
    for cid, m in zip(ids, metas):
        md = dict(m or {})
        cat = _normalize_rel_folder(md.get("category") or md.get("folder") or "")
        if cat == norm_old or cat.startswith(old_slash):
            suffix = cat[len(norm_old):]
            updated_cat = f"{norm_new}{suffix}"
            md["folder"] = updated_cat
            md["category"] = updated_cat
            upd_ids.append(cid)
            upd_metas.append(md)
    for i in range(0, len(upd_ids), 500):
        vdb._collection.update(ids=upd_ids[i:i + 500], metadatas=upd_metas[i:i + 500])
    try:
        lex = get_corpus_lexicon(vdb)
        with lex._lock:
            for entry in lex.doc_catalog:
                ef = _normalize_rel_folder(entry.get("folder") or "")
                if ef == norm_old or ef.startswith(old_slash):
                    entry["folder"] = f"{norm_new}{ef[len(norm_old):]}"
    except Exception:
        pass
    return len(upd_ids)


def _rebuild_indexes_in_background(deleted_files: list[str], chunks_deleted: int) -> None:
    """Chạy ngầm làm mới BM25 + CorpusAdaptiveLexicon sau khi API xóa thư mục đã phản hồi tức thì (< 0.5s)."""
    t0 = time.perf_counter()
    try:
        with _AUTO_SYNC_LOCK:
            chain = get_cached_rag_chain()
            _finalize_kb_change(
                chain.vector_db,
                "delete",
                deleted_files,
                t0,
                chunks_count=chunks_deleted,
            )
    except Exception as exc:
        print(f"[Background Folder Rebuild Warning] {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    def _prewarm():
        try:
            chain = get_cached_rag_chain()
            ensure_kb_synced_and_fresh_cache()
            get_corpus_lexicon(chain.vector_db).ensure_loaded(chain.vector_db)
            encode_query_l2_vector("học phí năm đầu tiên ngành công nghệ thông tin", chain=chain)
        except Exception as exc:
            print(f"[FastAPI Prewarm Warning] {exc}")

    await asyncio.to_thread(_prewarm)

    stop_watcher = threading.Event()

    def _kb_hot_ingest_watcher():
        while not stop_watcher.wait(2.0):
            try:
                ensure_kb_synced_and_fresh_cache()
            except Exception as watch_exc:
                print(f"[Hot-Ingest Watcher Warning] {watch_exc}")

    watcher_thread = threading.Thread(
        target=_kb_hot_ingest_watcher,
        name="vlutebot-hot-ingest-watcher",
        daemon=True,
    )
    watcher_thread.start()
    try:
        yield
    finally:
        stop_watcher.set()
        watcher_thread.join(timeout=3.0)


app = FastAPI(title="VLUTEBOT Universal Zero-Touch RAG API", version="2.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ShufflePromptsRequest(BaseModel):
    previous_queries: list[str] = Field(default_factory=list)


class ChatStreamRequest(BaseModel):
    query: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    asked_queries: list[str] = Field(default_factory=list)
    greeting_turn_count: int | None = None


class AdminLoginRequest(BaseModel):
    username: str = ""
    password: str = ""


class UpdateModelRequest(BaseModel):
    model: str | None = None
    active_model: str | None = None
    top_k: int | None = None


class TestRetrievalRequest(BaseModel):
    query: str
    top_k: int | None = None


class FolderCreateRequest(BaseModel):
    name: str
    parent: str = ""


class FolderRenameRequest(BaseModel):
    old_name: str
    new_name: str


class BatchDeleteFoldersRequest(BaseModel):
    folder_names: list[str] = Field(default_factory=list)


class BatchDeleteRequest(BaseModel):
    filenames: list[str] = Field(default_factory=list)


class MoveDocumentsRequest(BaseModel):
    filenames: list[str] = Field(default_factory=list)
    target_folder: str


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "rag_ready": _rag_chain is not None,
        "active_model": get_active_model_id(),
        "top_k": get_active_top_k(),
    }


@app.get("/api/init")
def init_portal():
    depts_cfg = load_departments_config()
    sidebar_order = [k for k in ("dao_tao", "ctsv", "khtc", "cntt") if k in depts_cfg] + [
        k for k in depts_cfg.keys() if k not in ("dao_tao", "ctsv", "khtc", "cntt")
    ]
    departments_list = []
    for d_key in sidebar_order:
        d_item = depts_cfg.get(d_key, {})
        full_name = str(d_item.get("name", d_key))
        departments_list.append({
            "key": d_key,
            "name": full_name,
            "short_name": full_name.replace(" (VLUTE)", ""),
            "location": str(d_item.get("location", "")),
            "phone": str(d_item.get("phone", "")),
            "email": str(d_item.get("email", "")),
        })

    return {
        "welcome_content": WELCOME_CONTENT,
        "input_placeholder": INPUT_PLACEHOLDER,
        "prompts": get_random_welcome_prompts(),
        "branding": {
            "title": "LUCAS – TRỢ LÝ AI CÔNG TÁC ĐÀO TẠO",
            "subtitle": "Hệ thống AI tra cứu tuyển sinh, chương trình đào tạo, học phí & học vụ VLUTE",
            "university_line_1": "TRƯỜNG ĐẠI HỌC",
            "university_line_2": "CNKT VĨNH LONG",
            "university_unit": "CÔNG TÁC ĐÀO TẠO & TUYỂN SINH",
            "address": "Số 73 Nguyễn Huệ, Phường Long Châu, Tỉnh Vĩnh Long",
            "copyright_title": "© Trường ĐH Công nghệ Kỹ thuật Vĩnh Long",
            "copyright_sub": "(Tiền thân: Trường ĐH Sư phạm Kỹ thuật Vĩnh Long)",
            "logo_url": "/assets/logo_vlute.png",
            "avatar_url": "/assets/lucas_avatar.png",
            "badges": [
                {"id": "search", "label": "Tra cứu đào tạo & tuyển sinh", "variant": "primary"},
                {"id": "official", "label": "Văn bản chính thức", "variant": "official"},
                {"id": "verified", "label": "Trả lời có căn cứ", "variant": "verified"},
            ],
        },
        "sidebar_links": SIDEBAR_LINK_GROUPS,
        "departments": departments_list,
    }


@app.post("/api/prompts/shuffle")
def shuffle_prompts(body: ShufflePromptsRequest):
    return {"prompts": get_random_welcome_prompts(previous_queries=body.previous_queries)}


# =======================================================
# ADMIN AUTHENTICATION & PROTECTED ADMIN PORTAL ENDPOINTS
# =======================================================
@app.post("/api/admin/login")
def admin_login(body: AdminLoginRequest):
    expected_user, expected_pwd = _get_admin_credentials()
    in_user = (body.username or "").strip()
    in_pwd = body.password or ""
    user_ok = hmac.compare_digest(in_user.encode("utf-8"), expected_user.encode("utf-8"))
    pwd_ok = hmac.compare_digest(in_pwd.encode("utf-8"), expected_pwd.encode("utf-8"))
    if not (user_ok and pwd_ok):
        raise HTTPException(status_code=401, detail=ADMIN_LOGIN_ERROR_MSG)
    token = issue_admin_bearer_token(expected_user)
    return {
        "status": "ok",
        "access_token": token,
        "token_type": "bearer",
        "username": expected_user,
    }


@app.post("/api/admin/logout")
def admin_logout(request: Request, _admin: str = Depends(require_admin_auth)):
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        payload = verify_admin_bearer_token(auth_header[7:].strip())
        if payload and payload.get("jti"):
            with _revoked_tokens_lock:
                _REVOKED_TOKEN_JTIS.add(str(payload["jti"]))
    return {"status": "ok"}


@app.get("/api/admin/documents")
def admin_list_documents(folder: str | None = None, _admin: str = Depends(require_admin_auth)):
    overview = _build_admin_overview_and_documents()
    if folder is not None:
        raw_f = str(folder).strip()
        if not raw_f or raw_f.lower() == "__root__":
            overview["documents"] = [d for d in overview["documents"] if (d.get("folder") or "") == ""]
        else:
            wanted = _find_existing_folder(raw_f)
            if wanted is None:
                overview["documents"] = []
            else:
                overview["documents"] = [d for d in overview["documents"] if d.get("folder") == wanted]
    return overview


@app.get("/api/admin/tree")
def admin_get_tree(_admin: str = Depends(require_admin_auth)):
    overview = _build_admin_overview_and_documents()
    root_docs = [d for d in overview["documents"] if (d.get("folder") or "") == ""]
    return {
        "status": "ok",
        "kpis": overview["kpis"],
        "folders": overview["folders"],
        "root_documents": root_docs,
        "documents": overview["documents"],
    }


@app.get("/api/admin/upload-progress")
def admin_get_upload_progress(_admin: str = Depends(require_admin_auth)):
    with _upload_progress_lock:
        started = float(_UPLOAD_PROGRESS_STATE.get("started_at", 0.0))
        elapsed = round(time.perf_counter() - started, 2) if _UPLOAD_PROGRESS_STATE.get("active") and started > 0 else 0.0
        return {
            "active": bool(_UPLOAD_PROGRESS_STATE.get("active", False)),
            "stage": str(_UPLOAD_PROGRESS_STATE.get("stage", "idle")),
            "stage_label": str(_UPLOAD_PROGRESS_STATE.get("stage_label", "Sẵn sàng")),
            "percent": int(_UPLOAD_PROGRESS_STATE.get("percent", 0)),
            "filenames": list(_UPLOAD_PROGRESS_STATE.get("filenames") or []),
            "elapsed_sec": elapsed,
        }


# ---------------- FOLDERS (Windows Explorer multi-level style) ----------------
@app.get("/api/admin/folders")
def admin_list_folders(_admin: str = Depends(require_admin_auth)):
    overview = _build_admin_overview_and_documents()
    return {"folders": overview["folders"], "kpis": overview["kpis"]}


@app.post("/api/admin/folders")
def admin_create_folder(body: FolderCreateRequest, _admin: str = Depends(require_admin_auth)):
    raw_name = str(body.name or "").strip()
    clean_rel = sanitize_folder_path(raw_name)
    if not clean_rel:
        raise HTTPException(status_code=400, detail="Tên thư mục không hợp lệ. Vui lòng dùng chữ, số, dấu gạch dưới hoặc gạch nối.")

    parent_real = ""
    if (body.parent or "").strip():
        parent_real = _find_existing_folder(body.parent) or ""
        if not parent_real:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy thư mục cha '{body.parent}'.")

    full_rel = f"{parent_real}/{clean_rel}" if parent_real else clean_rel
    if _find_existing_folder(full_rel):
        raise HTTPException(status_code=409, detail=f"Thư mục '{full_rel}' đã tồn tại.")

    os.makedirs(os.path.join(DATA_PATH, *full_rel.split("/")), exist_ok=True)
    rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
    leaf_raw = raw_name.replace("\\", "/").strip("/").split("/")[-1].strip()
    _set_folder_label(full_rel, leaf_raw or clean_rel.split("/")[-1])
    invalidate_welcome_prompts_cache()
    overview = _build_admin_overview_and_documents()
    return {"status": "ok", "created": full_rel, **overview}


@app.put("/api/admin/folders/rename")
async def admin_rename_folder(body: FolderRenameRequest, _admin: str = Depends(require_admin_auth)):
    def _do_rename():
        with _AUTO_SYNC_LOCK:
            old_real = _find_existing_folder(body.old_name)
            if not old_real:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy thư mục '{body.old_name}'.")
            raw_new_leaf = str(body.new_name or "").replace("\\", "/").strip("/").split("/")[-1].strip()
            new_leaf = sanitize_folder_name(raw_new_leaf)
            if not new_leaf or new_leaf.startswith("__"):
                raise HTTPException(status_code=400, detail="Tên thư mục mới không hợp lệ.")
            parent_prefix = old_real.rsplit("/", 1)[0] if "/" in old_real else ""
            new_real = f"{parent_prefix}/{new_leaf}" if parent_prefix else new_leaf

            conflict = _find_existing_folder(new_real)
            if conflict and conflict.lower() != old_real.lower():
                raise HTTPException(status_code=409, detail=f"Thư mục '{conflict}' đã tồn tại.")

            old_path = os.path.join(DATA_PATH, *old_real.split("/"))
            new_path = os.path.join(DATA_PATH, *new_real.split("/"))
            if old_real != new_real:
                try:
                    os.rename(old_path, new_path)
                except PermissionError as exc:
                    raise HTTPException(status_code=409, detail="Không thể đổi tên: thư mục đang được ứng dụng khác sử dụng.") from exc

            _set_folder_label(new_real, raw_new_leaf, old_folder=old_real)
            chain = get_cached_rag_chain()
            updated_chunks = _chroma_rename_folder_subtree(chain.vector_db, old_real, new_real)
            clear_all_answer_caches()
            rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
            overview = _build_admin_overview_and_documents()
            return {"status": "ok", "old_name": old_real, "new_name": new_real, "updated_chunks": updated_chunks, **overview}

    return await asyncio.to_thread(_do_rename)


def _execute_fast_folder_delete(
    raw_names: list[str],
    background_tasks: BackgroundTasks,
    strict_missing: bool = False,
) -> dict[str, Any]:
    """Xóa vật lý 1 hoặc nhiều thư mục (cả cây con) + gọi collection.delete(ids=...) 1 lần duy nhất (< 0.5s), đẩy rebuild sang BackgroundTasks."""
    t_start = time.perf_counter()
    resolved: list[str] = []
    missing_folders: list[str] = []
    for raw in raw_names:
        found = _find_existing_folder(raw)
        if found:
            resolved.append(found)
        else:
            missing_folders.append(raw)

    if strict_missing and not resolved:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy thư mục '{raw_names[0] if raw_names else ''}'.")
    if not resolved:
        raise HTTPException(status_code=400, detail="Chưa chọn thư mục hợp lệ để xóa.")

    # Loại bỏ thư mục con nếu thư mục cha đã nằm trong danh sách xóa
    ordered = sorted(set(resolved), key=lambda p: (len(p.split("/")), len(p)))
    root_targets: list[str] = []
    for p in ordered:
        if any(p == anc or p.startswith(f"{anc}/") for anc in root_targets):
            continue
        root_targets.append(p)

    with _AUTO_SYNC_LOCK:
        deleted_files: list[str] = []
        for target_rel in root_targets:
            folder_path = os.path.join(DATA_PATH, *target_rel.split("/"))
            if os.path.isdir(folder_path):
                for fp in _iter_valid_data_files(folder_path):
                    deleted_files.append(os.path.basename(fp))
                try:
                    shutil.rmtree(folder_path)
                except PermissionError as exc:
                    raise HTTPException(status_code=409, detail=f"Không thể xóa '{target_rel}': có tệp bên trong đang được ứng dụng khác mở.") from exc

        deleted_file_set = set(deleted_files)
        with _telemetry_lock:
            store = _load_telemetry_store()
            labels = store.setdefault("folder_labels", {})
            f_stats = store.setdefault("file_stats", {})
            dirty_store = False
            for target_rel in root_targets:
                norm_t = _normalize_rel_folder(target_rel)
                pref = f"{norm_t}/"
                for k in [k for k in list(labels.keys()) if k == norm_t or k.startswith(pref)]:
                    labels.pop(k, None)
                    dirty_store = True
            for fn in deleted_file_set:
                if fn in f_stats:
                    f_stats.pop(fn, None)
                    dirty_store = True
            if dirty_store:
                _save_telemetry_store(store)

        chain = get_cached_rag_chain()
        vdb = chain.vector_db
        all_meta = vdb._collection.get(include=["metadatas"])
        all_ids = all_meta.get("ids") or []
        all_metas = all_meta.get("metadatas") or []

        matched_ids: list[str] = []
        remaining_metas: list[Any] = []
        for cid, md in zip(all_ids, all_metas):
            m = md or {}
            cat = _normalize_rel_folder(m.get("category") or m.get("folder") or "")
            src = os.path.basename(str(m.get("source", "") or ""))
            in_deleted_tree = bool(cat) and any(cat == rt or cat.startswith(f"{rt}/") for rt in root_targets)
            if in_deleted_tree or (src and src in deleted_file_set):
                matched_ids.append(cid)
            else:
                remaining_metas.append(md)

        if matched_ids:
            vdb._collection.delete(ids=matched_ids)

        clear_all_answer_caches()
        rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
        overview = _build_admin_overview_and_documents(preloaded_metas=remaining_metas, preloaded_store=store)

    if matched_ids or deleted_files:
        background_tasks.add_task(_rebuild_indexes_in_background, deleted_files, len(matched_ids))

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": "ok",
        "deleted_folders": root_targets,
        "deleted_files": deleted_files,
        "deleted_chunks_count": len(matched_ids),
        "missing_folders": missing_folders,
        "elapsed_ms": elapsed_ms,
        **overview,
    }


@app.post("/api/admin/folders/batch-delete")
async def admin_batch_delete_folders(
    body: BatchDeleteFoldersRequest,
    background_tasks: BackgroundTasks,
    _admin: str = Depends(require_admin_auth),
):
    raw_names = [str(n).strip() for n in (body.folder_names or []) if str(n).strip()]
    if not raw_names:
        raise HTTPException(status_code=400, detail="Chưa chọn thư mục nào để xóa.")
    return await asyncio.to_thread(_execute_fast_folder_delete, raw_names, background_tasks, False)


@app.delete("/api/admin/folders/{folder_name:path}")
async def admin_delete_folder(
    folder_name: str,
    background_tasks: BackgroundTasks,
    _admin: str = Depends(require_admin_auth),
):
    res = await asyncio.to_thread(_execute_fast_folder_delete, [folder_name], background_tasks, True)
    res["deleted_folder"] = res["deleted_folders"][0] if res.get("deleted_folders") else folder_name
    return res


@app.get("/api/admin/documents/{filename:path}/chunks")
def admin_get_document_chunks(filename: str, _admin: str = Depends(require_admin_auth)):
    clean_name = os.path.basename(filename.strip())
    if not clean_name or clean_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    chain = get_cached_rag_chain()
    vdb = chain.vector_db
    res = vdb.get(where={"source": clean_name}, include=["documents", "metadatas"])
    ids = res.get("ids") or []
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []

    if not docs:
        all_data = vdb.get(include=["documents", "metadatas"])
        for cid, cdoc, cmeta in zip(all_data.get("ids") or [], all_data.get("documents") or [], all_data.get("metadatas") or []):
            md = dict(cmeta or {})
            if os.path.basename(str(md.get("source", "") or "")) == clean_name:
                ids.append(cid)
                docs.append(cdoc)
                metas.append(md)

    raw_items = []
    doc_title = clean_name
    doc_folder = ""
    for order_idx, (cid, content, meta) in enumerate(zip(ids, docs, metas)):
        md = dict(meta or {})
        if md.get("title"):
            doc_title = str(md.get("title"))
        doc_folder = str(md.get("folder", doc_folder) or doc_folder)
        page_num = int(md.get("page", 1) or 1)
        sec_str = str(md.get("section", "") or "Thông tin chung")
        text_str = str(content or "").strip()
        raw_items.append((
            page_num,
            order_idx,
            {
                "id": str(cid),
                "page": page_num,
                "section": sec_str,
                "title": str(md.get("title", clean_name)),
                "doc_code": str(md.get("doc_code", "N/A")),
                "year": str(md.get("year", "")),
                "folder": str(md.get("folder", "") or ""),
                "has_table": bool(md.get("has_table", False) or ("|" in text_str and ":" in text_str)),
                "char_count": len(text_str),
                "content": text_str,
            },
        ))

    raw_items.sort(key=lambda x: (x[0], x[1]))
    chunks_out = []
    for seq_num, (_pg, _ord, item_dict) in enumerate(raw_items, start=1):
        item_dict["index"] = seq_num
        chunks_out.append(item_dict)

    return {
        "filename": clean_name,
        "title": doc_title,
        "folder": doc_folder,
        "total_chunks": len(chunks_out),
        "chunks": chunks_out,
    }


def _generate_keep_both_filename(raw_name: str, data_root: str, extra_taken: set[str] | None = None) -> str:
    """Tạo tên tệp không trùng dạng 'ten_file (1).ext' nếu đã tồn tại trong kho dữ liệu."""
    base_name = os.path.basename(str(raw_name or "").strip())
    existing_lower = {os.path.basename(p).lower() for p in _iter_valid_data_files(data_root)}
    if extra_taken:
        existing_lower.update(n.lower() for n in extra_taken)
    if base_name.lower() not in existing_lower:
        return base_name
    stem, ext = os.path.splitext(base_name)
    idx = 1
    while True:
        cand = f"{stem} ({idx}){ext}"
        if cand.lower() not in existing_lower:
            return cand
        idx += 1


@app.post("/api/admin/documents/upload")
@app.post("/api/admin/upload")
async def admin_upload_documents(
    files: list[UploadFile] = File(...),
    folder: str = Form(""),
    auto_classify: bool = Form(True),
    defer_rebuild: bool = Form(False),
    conflict_mode: str = Form("overwrite"),
    _admin: str = Depends(require_admin_auth),
):
    """Tải 1 hoặc nhiều tệp. Hỗ trợ folder='__root__' (lưu trực tiếp ở thư mục gốc data/ với folder='') và conflict_mode='overwrite'|'keep_both'."""
    if not files:
        raise HTTPException(status_code=400, detail="Chưa chọn tệp tài liệu nào để tải lên.")

    ensure_default_folders(DATA_PATH, only_if_empty=True)
    incoming_dir = os.path.join(DATA_PATH, INCOMING_DIR_NAME)
    os.makedirs(incoming_dir, exist_ok=True)

    mode = (conflict_mode or "overwrite").strip().lower()
    if mode not in ("overwrite", "keep_both"):
        mode = "overwrite"

    raw_folder_param = str(folder or "").strip()
    is_explicit_root = raw_folder_param.lower() == "__root__"
    explicit_folder = ""
    if not is_explicit_root and raw_folder_param:
        resolved = _find_existing_folder(raw_folder_param)
        if resolved:
            explicit_folder = resolved
        else:
            explicit_folder = sanitize_folder_path(raw_folder_param)
            if not explicit_folder:
                raise HTTPException(status_code=400, detail="Tên thư mục đích không hợp lệ.")

    staged: list[tuple[str, str]] = []
    batch_taken_names: set[str] = set()
    for uf in files:
        raw_name = os.path.basename(str(uf.filename or "").strip())
        if not raw_name or raw_name.startswith(("~$", ".")):
            continue
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{ext}' của tệp '{raw_name}' không được hỗ trợ. Hỗ trợ: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            )
        content_bytes = await uf.read()
        if not content_bytes:
            raise HTTPException(status_code=400, detail=f"Tệp '{raw_name}' rỗng (0 bytes).")
        final_name = (
            _generate_keep_both_filename(raw_name, DATA_PATH, batch_taken_names)
            if mode == "keep_both"
            else raw_name
        )
        batch_taken_names.add(final_name)
        stage_path = os.path.join(incoming_dir, final_name)
        Path(stage_path).write_bytes(content_bytes)
        staged.append((final_name, stage_path))

    if not staged:
        raise HTTPException(status_code=400, detail="Không có tệp hợp lệ nào để xử lý.")

    batch_names = [x[0] for x in staged]

    def _process_uploaded_batch():
        t_batch_start = time.perf_counter()
        _set_upload_progress(True, "reading_ocr", "Đang đọc & tách bảng", batch_names, percent=12)
        try:
            with _AUTO_SYNC_LOCK:
                chain = get_cached_rag_chain()
                vdb = chain.vector_db
                departments = load_departments()

                parsed_batches: list[tuple[str, str, list, dict[str, Any]]] = []
                total_parse = 0.0
                for f_idx, (fname, stage_path) in enumerate(staged, start=1):
                    new_chunks, f_meta = build_chunks_for_file_timed(stage_path, departments, folder_override="")
                    total_parse += float(f_meta.get("parse_ocr_sec", 0.0))
                    if not new_chunks:
                        raise HTTPException(status_code=422, detail=f"Không trích xuất được nội dung văn bản từ tệp '{fname}'.")
                    parsed_batches.append((fname, stage_path, new_chunks, f_meta))
                    read_pct = 12 + int(23 * f_idx / max(len(staged), 1))
                    _set_upload_progress(True, "reading_ocr", f"Đã đọc & chia {len(new_chunks)} chunks", batch_names, percent=read_pct)

                grand_total_chunks = max(sum(len(x[2]) for x in parsed_batches), 1)
                embedded_so_far = 0
                _set_upload_progress(True, "embedding", f"Đang nhúng vector (0/{grand_total_chunks} chunks)", batch_names, percent=36)
                per_file_stats: dict[str, dict[str, Any]] = {}
                total_embed = 0.0
                total_new_chunks = 0

                for fname, stage_path, new_chunks, f_meta in parsed_batches:
                    p_sec = float(f_meta.get("parse_ocr_sec", 0.0))
                    avail_folders = list_data_folders(DATA_PATH)
                    if is_explicit_root:
                        target_folder = ""
                    elif explicit_folder:
                        target_folder = explicit_folder
                    elif auto_classify:
                        preview_text = " ".join(c.page_content for c in new_chunks[:6])
                        target_folder = classify_document_folder(
                            fname,
                            title=str(f_meta.get("title", "") or ""),
                            preview=preview_text,
                            available_folders=avail_folders,
                        )
                    else:
                        target_folder = ""

                    if not is_explicit_root and not explicit_folder and auto_classify and avail_folders and target_folder not in avail_folders:
                        target_folder = "Van_ban_khac" if "Van_ban_khac" in avail_folders else avail_folders[0]

                    old_path = find_data_file_path(fname, DATA_PATH)
                    old_source_name = os.path.basename(old_path) if old_path else fname
                    if mode == "overwrite" and old_path and not is_explicit_root and not explicit_folder and not auto_classify:
                        target_folder = get_file_folder(old_path, DATA_PATH)

                    target_dir = os.path.join(DATA_PATH, *target_folder.split("/")) if target_folder else DATA_PATH
                    os.makedirs(target_dir, exist_ok=True)
                    dest_path = os.path.join(target_dir, fname)
                    if mode == "overwrite" and old_path and os.path.abspath(old_path) != os.path.abspath(dest_path) and os.path.isfile(old_path):
                        os.remove(old_path)
                    os.replace(stage_path, dest_path)
                    for c in new_chunks:
                        c.metadata["folder"] = target_folder
                        c.metadata["category"] = target_folder

                    if mode == "overwrite":
                        vdb.delete(where={"source": fname})
                        if old_source_name and old_source_name != fname:
                            vdb.delete(where={"source": old_source_name})

                    base_done = embedded_so_far

                    def _on_batch_progress(done_in_file: int, _total_in_file: int) -> None:
                        cur_done = min(grand_total_chunks, base_done + done_in_file)
                        pct = 36 + int(58 * cur_done / grand_total_chunks)
                        _set_upload_progress(
                            True,
                            "embedding",
                            f"Đang nhúng vector ({cur_done}/{grand_total_chunks} chunks)",
                            batch_names,
                            percent=pct,
                        )

                    e_sec = embed_and_add_chunks(
                        vdb,
                        new_chunks,
                        batch_size=32,
                        add_batch=200,
                        progress_callback=_on_batch_progress,
                    )
                    embedded_so_far += len(new_chunks)

                    total_embed += e_sec
                    total_new_chunks += len(new_chunks)
                    per_file_stats[fname] = {
                        "filename": fname,
                        "title": f_meta.get("title", fname),
                        "folder": target_folder,
                        "folder_label": _resolve_folder_full_label(target_folder),
                        "chunks_count": len(new_chunks),
                        "parse_ocr_sec": p_sec,
                        "embed_sec": e_sec,
                        "lexicon_sec": 0.0,
                        "total_sec": round(p_sec + e_sec, 2),
                    }

                if defer_rebuild:
                    clear_all_answer_caches()
                    rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
                    evt = record_telemetry_event(
                        action="upload",
                        filenames=batch_names,
                        chunks_count=total_new_chunks,
                        parse_ocr_sec=total_parse,
                        embed_sec=total_embed,
                        lexicon_sec=0.0,
                        total_sec=round(time.perf_counter() - t_batch_start, 2),
                        lexicon_diff={},
                        per_file_stats=per_file_stats,
                    )
                else:
                    evt, _lex_diff = _finalize_kb_change(
                        vdb,
                        "upload",
                        batch_names,
                        t_batch_start,
                        chunks_count=total_new_chunks,
                        parse_sec=total_parse,
                        embed_sec=total_embed,
                        per_file_stats=per_file_stats,
                    )
                    lex_total = float(evt.get("lexicon_sec", 0.0))
                    share_lex = round(lex_total / max(len(per_file_stats), 1), 4)
                    for fm in per_file_stats.values():
                        fm["lexicon_sec"] = share_lex
                        fm["total_sec"] = round(float(fm["parse_ocr_sec"]) + float(fm["embed_sec"]) + share_lex, 2)

                overview = _build_admin_overview_and_documents()
                return {
                    "status": "ok",
                    "deferred": bool(defer_rebuild),
                    "uploaded_files": list(per_file_stats.values()),
                    "telemetry_event": evt,
                    **overview,
                }
        finally:
            for _n, p in staged:
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except OSError:
                    pass
            _set_upload_progress(False, "done", "Hoàn tất", batch_names)

    return await asyncio.to_thread(_process_uploaded_batch)


@app.post("/api/admin/documents/finalize")
async def admin_finalize_documents(_admin: str = Depends(require_admin_auth)):
    """Cập nhật BM25 + Từ điển tự thích ứng + Gợi ý đúng 1 lần (an toàn khi tệp cuối hàng đợi lỗi)."""
    def _do_finalize():
        t0 = time.perf_counter()
        with _AUTO_SYNC_LOCK:
            chain = get_cached_rag_chain()
            evt, _ = _finalize_kb_change(chain.vector_db, "upload", [], t0)
            overview = _build_admin_overview_and_documents()
            return {"status": "ok", "telemetry_event": evt, **overview}

    return await asyncio.to_thread(_do_finalize)


@app.post("/api/admin/documents/batch-delete")
async def admin_batch_delete_documents(body: BatchDeleteRequest, _admin: str = Depends(require_admin_auth)):
    names = list(dict.fromkeys(os.path.basename(str(n).strip()) for n in (body.filenames or []) if str(n).strip()))
    if not names:
        raise HTTPException(status_code=400, detail="Chưa chọn tệp nào để xóa.")

    def _do_batch_delete():
        t0 = time.perf_counter()
        with _AUTO_SYNC_LOCK:
            chain = get_cached_rag_chain()
            vdb = chain.vector_db
            deleted: list[str] = []
            missing: list[str] = []
            for nm in names:
                p = find_data_file_path(nm, DATA_PATH)
                if p and os.path.isfile(p):
                    try:
                        os.remove(p)
                    except PermissionError as exc:
                        raise HTTPException(status_code=409, detail=f"Tệp '{nm}' đang được ứng dụng khác mở nên chưa thể xóa.") from exc
                    deleted.append(nm)
                else:
                    missing.append(nm)
            targets = list(dict.fromkeys(deleted + missing))
            if targets:
                where_del = {"source": targets[0]} if len(targets) == 1 else {"source": {"$in": targets}}
                vdb.delete(where=where_del)
            evt, _ = _finalize_kb_change(vdb, "delete", targets, t0)
            overview = _build_admin_overview_and_documents()
            return {"status": "ok", "deleted": deleted, "missing": missing, "telemetry_event": evt, **overview}

    return await asyncio.to_thread(_do_batch_delete)


@app.post("/api/admin/documents/move")
async def admin_move_documents(body: MoveDocumentsRequest, _admin: str = Depends(require_admin_auth)):
    names = list(dict.fromkeys(os.path.basename(str(n).strip()) for n in (body.filenames or []) if str(n).strip()))
    if not names:
        raise HTTPException(status_code=400, detail="Chưa chọn tệp nào để di chuyển.")

    def _do_move():
        with _AUTO_SYNC_LOCK:
            raw_dest = str(body.target_folder or "").strip()
            is_root_dest = raw_dest.lower() in ("__root__", "")
            if is_root_dest:
                target = ""
                target_dir = DATA_PATH
            else:
                found_target = _find_existing_folder(raw_dest)
                if not found_target:
                    raise HTTPException(status_code=404, detail=f"Không tìm thấy thư mục đích '{body.target_folder}'.")
                target = found_target
                target_dir = os.path.join(DATA_PATH, *target.split("/"))
            chain = get_cached_rag_chain()
            vdb = chain.vector_db
            moved: list[str] = []
            skipped: list[str] = []
            for nm in names:
                p = find_data_file_path(nm, DATA_PATH)
                if not p:
                    skipped.append(nm)
                    continue
                dest = os.path.join(target_dir, nm)
                if os.path.abspath(p) == os.path.abspath(dest):
                    skipped.append(nm)
                    continue
                try:
                    os.replace(p, dest)
                except PermissionError as exc:
                    raise HTTPException(status_code=409, detail=f"Tệp '{nm}' đang được ứng dụng khác mở nên chưa thể di chuyển.") from exc
                moved.append(nm)
            updated_chunks = _chroma_set_folder(vdb, moved, target)
            clear_all_answer_caches()
            rag._LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
            overview = _build_admin_overview_and_documents()
            return {
                "status": "ok",
                "moved": moved,
                "skipped": skipped,
                "target_folder": target,
                "updated_chunks": updated_chunks,
                **overview,
            }

    return await asyncio.to_thread(_do_move)


@app.delete("/api/admin/documents/{filename:path}")
async def admin_delete_document(filename: str, _admin: str = Depends(require_admin_auth)):
    clean_name = os.path.basename(filename.strip())
    if not clean_name or clean_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")

    def _do_delete():
        t0 = time.perf_counter()
        with _AUTO_SYNC_LOCK:
            p = find_data_file_path(clean_name, DATA_PATH)
            if p and os.path.isfile(p):
                try:
                    os.remove(p)
                except PermissionError as exc:
                    raise HTTPException(status_code=409, detail=f"Tệp '{clean_name}' đang được ứng dụng khác mở nên chưa thể xóa.") from exc
            chain = get_cached_rag_chain()
            vdb = chain.vector_db
            vdb.delete(where={"source": clean_name})
            evt, _ = _finalize_kb_change(vdb, "delete", [clean_name], t0)
            overview = _build_admin_overview_and_documents()
            return {"status": "ok", "deleted": clean_name, "telemetry_event": evt, **overview}

    return await asyncio.to_thread(_do_delete)


@app.get("/api/admin/telemetry")
def admin_get_telemetry(_admin: str = Depends(require_admin_auth)):
    store = _load_telemetry_store()
    chain = get_cached_rag_chain()
    lex_stats = get_corpus_lexicon(chain.vector_db).get_snapshot_stats()
    events = [_sanitize_event_for_display(e) for e in list(store.get("events") or [])]
    latest_ingest_evt = next(
        (ev for ev in events if ev.get("action") in ("upload", "auto_sync", "rebuild") and ev.get("filenames")),
        events[0] if events else None,
    )
    file_stats = store.get("file_stats") or {}
    non_zero = [float(v.get("ingest_time_sec", 0.0)) for v in file_stats.values() if float(v.get("ingest_time_sec", 0.0)) > 0]
    avg_sec = round(sum(non_zero) / len(non_zero), 2) if non_zero else 0.0
    return {
        "latest_event": latest_ingest_evt,
        "events": events,
        "latest_ingest_time_sec": round(float(store.get("latest_ingest_time_sec", 0.0)), 2),
        "avg_ingest_time_sec": avg_sec,
        "lexicon": lex_stats,
    }


@app.get("/api/admin/models")
def admin_get_models(_admin: str = Depends(require_admin_auth)):
    info = get_supported_models_info()
    chain = get_cached_rag_chain()
    try:
        chunk_total = int(chain.vector_db._collection.count())
        db_ok = True
    except Exception:
        chunk_total = 0
        db_ok = False
    info["vector_db"]["connected"] = db_ok
    info["vector_db"]["total_chunks"] = chunk_total
    return info


@app.post("/api/admin/models")
def admin_update_model(body: UpdateModelRequest, _admin: str = Depends(require_admin_auth)):
    chosen = (body.model or body.active_model or "").strip()
    if not chosen and body.top_k is None:
        raise HTTPException(status_code=400, detail="Vui lòng cung cấp model AI hoặc tham số Top-K cần cập nhật.")
    try:
        if chosen:
            effective_top_k = body.top_k if body.top_k is not None else get_default_top_k_for_model(chosen)
            updated = set_active_model_id(chosen, top_k=effective_top_k)
        else:
            updated = set_active_top_k(int(body.top_k))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    clear_all_answer_caches()
    chain = get_cached_rag_chain()
    try:
        updated["vector_db"]["connected"] = True
        updated["vector_db"]["total_chunks"] = int(chain.vector_db._collection.count())
    except Exception:
        updated["vector_db"]["connected"] = False
    return {
        "status": "ok",
        "model_topk_profiles": MODEL_TOPK_PROFILES,
        **updated,
    }


@app.get("/api/admin/system-check")
def admin_system_check(_admin: str = Depends(require_admin_auth)):
    t0 = time.perf_counter()
    chain = get_cached_rag_chain()
    vdb_ok = False
    chunk_count = 0
    try:
        chunk_count = int(chain.vector_db._collection.count())
        vdb_ok = True
    except Exception:
        vdb_ok = False

    emb_ok = False
    emb_dim = 0
    try:
        probe_vec = encode_query_l2_vector("kiểm tra kết nối hệ thống vlute", chain=chain)
        emb_dim = int(probe_vec.shape[0])
        emb_ok = emb_dim > 0
    except Exception:
        emb_ok = False

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "ok" if (vdb_ok and emb_ok) else "degraded",
        "vector_db_ok": vdb_ok,
        "embedding_ok": emb_ok,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": emb_dim,
        "total_chunks": chunk_count,
        "active_model": get_active_model_id(),
        "top_k": get_active_top_k(),
        "latency_ms": latency_ms,
        "checked_at": datetime.now().strftime("%H:%M:%S"),
    }


@app.post("/api/admin/test-retrieval")
def admin_test_retrieval(body: TestRetrievalRequest, _admin: str = Depends(require_admin_auth)):
    raw_query = (body.query or "").strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="Vui lòng nhập câu hỏi cần kiểm thử truy xuất.")

    k_val = max(1, min(20, int(body.top_k))) if body.top_k is not None else get_active_top_k()
    t0 = time.perf_counter()
    chain = get_cached_rag_chain()
    norm_q = normalize_query_intent(raw_query)
    lex = get_corpus_lexicon(chain.vector_db).ensure_loaded(chain.vector_db)
    expanded_q = lex.expand_query_with_learned_lexicon(norm_q)

    docs = chain.filter_documents(norm_q, k=k_val)
    debug_info = dict(getattr(chain, "last_retrieval_debug", {}) or {})
    gate_passed = bool(docs)

    results: list[dict[str, Any]] = []
    if docs:
        # Tính chính xác điểm tương đồng Cosine trực tiếp bằng vietnamese-bi-encoder trong RAM
        q_vec = encode_query_l2_vector(expanded_q, chain=chain)
        doc_vecs = encode_queries_l2_batch([d.page_content for d in docs], chain=chain)
        for rank_idx, (doc, d_vec) in enumerate(zip(docs, doc_vecs), start=1):
            md = dict(doc.metadata or {})
            cos_sim = float(np.dot(q_vec, d_vec)) if q_vec.shape == d_vec.shape else float(md.get("similarity_score", 0.0))
            dense_sim = float(md.get("similarity_score", cos_sim))
            final_sim = round(max(cos_sim, dense_sim), 4)
            results.append({
                "rank": rank_idx,
                "source": os.path.basename(str(md.get("source", "Tài liệu"))),
                "folder": str(md.get("folder", "") or ""),
                "title": str(md.get("title", md.get("source", "Tài liệu"))),
                "page": int(md.get("page", 1) or 1),
                "section": str(md.get("section", "Thông tin chung")),
                "similarity_score": final_sim,
                "bm25_score": round(float(md.get("bm25_score", 0.0)), 4),
                "rrf_score": round(float(md.get("rrf_score", 0.0)), 6),
                "has_table": bool(md.get("has_table", False)),
                "content": doc.page_content.strip(),
            })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "ok",
        "query": raw_query,
        "normalized_query": norm_q,
        "expanded_query": expanded_q,
        "top_k": k_val,
        "gate_passed": gate_passed,
        "refusal_preview": None if gate_passed else REFUSAL_MESSAGE,
        "elapsed_ms": elapsed_ms,
        "debug": debug_info,
        "results": results,
    }


# =======================================================
# USER CHAT ENDPOINTS (/api/chat & /api/chat/stream) — contact=None
# =======================================================
@app.post("/api/chat")
def chat_sync(body: ChatStreamRequest, request: Request):
    current_user_query = (body.query or "").strip()
    if _check_client_rate_limit(request):
        return {"answer": CLIENT_RATE_LIMIT_MESSAGE, "verified": False, "is_refusal": True, "contact": None, "sources": []}
    if len(current_user_query) > MAX_QUERY_LENGTH:
        return {"answer": TOO_LONG_QUERY_MESSAGE, "verified": False, "is_refusal": True, "contact": None, "sources": []}
    if is_prompt_injection(current_user_query):
        return {"answer": REFUSAL_MESSAGE, "verified": False, "is_refusal": True, "contact": None, "sources": []}
    try:
        norm_q = normalize_query_intent(current_user_query)
        ensure_kb_synced_and_fresh_cache()
        recent_chat_history = _build_filtered_history(body.messages, current_user_query)
        effective_query = normalize_chat_slang(rewrite_conversational_query(norm_q, recent_chat_history))

        chain = get_cached_rag_chain()
        sem_cache = get_semantic_cache()
        t0 = time.perf_counter()
        sem_hit = sem_cache.lookup(effective_query, chain=chain)
        if sem_hit:
            hit_elapsed = round(max(0.0005, time.perf_counter() - t0), 4)
            return {
                "answer": sem_hit["answer"],
                "verified": True,
                "is_refusal": False,
                "cache_hit": True,
                "elapsed_time": hit_elapsed,
                "semantic_similarity": sem_hit.get("semantic_similarity"),
                "contact": None,
                "sources": list(sem_hit.get("sources") or []),
            }

        res = chain.invoke({"input": effective_query})
        ans = sanitize_no_markdown_tables(str(res.get("answer") or REFUSAL_MESSAGE))
        is_ref = bool(res.get("is_refusal")) or is_refusal_answer(ans)
        if is_ref and len(ans) < 200:
            ans = REFUSAL_MESSAGE
        api_err = bool(res.get("api_error"))
        docs = res.get("context") or []
        verified_ok = not is_ref and not api_err and bool(docs)
        sources_list = [] if is_ref else [os.path.basename(str(d.metadata.get("source", ""))) for d in docs]
        elapsed_sync = round(time.perf_counter() - t0, 2)
        if verified_ok:
            sem_cache.store(
                effective_query,
                {
                    "answer": ans,
                    "sources": sources_list,
                    "contact": None,
                    "verified": True,
                    "is_refusal": False,
                    "api_error": False,
                },
                chain=chain,
            )
        return {
            "answer": ans,
            "verified": verified_ok,
            "is_refusal": is_ref,
            "offline_fallback": bool(res.get("offline_fallback")),
            "cache_hit": False,
            "elapsed_time": elapsed_sync,
            "contact": None,
            "sources": sources_list,
        }
    except Exception as err:
        return {
            "answer": sanitize_client_error_message(err, rate_limit_msg=RATE_LIMIT_MESSAGE),
            "verified": False,
            "is_refusal": True,
            "contact": None,
            "sources": [],
        }


@app.post("/api/chat/stream")
def chat_stream(body: ChatStreamRequest, request: Request):
    current_user_query = (body.query or "").strip()
    prompts_cfg = load_prompts_config()
    rate_limited = _check_client_rate_limit(request)

    def _event_generator():
        global _greeting_counter

        def _emit_short_reply(text_msg: str, is_ref: bool = True, is_greet: bool = False):
            turns_msgs_local = list(body.messages or []) + [{"role": "user", "content": current_user_query[:200]}]
            fups = select_followup_prompts(
                current_user_query[:200],
                prompts_cfg,
                messages=turns_msgs_local,
                sources=[],
                assistant_reply=text_msg,
                asked_queries=body.asked_queries,
            )
            yield _sse_event({"type": "chunk", "content": text_msg})
            yield _sse_event({
                "type": "meta",
                "verified": False,
                "elapsed_time": None,
                "cache_hit": False,
                "contact": None,
                "followups": fups,
                "sources": [],
                "rewritten_query": current_user_query[:200],
                "is_refusal": is_ref,
                "is_greeting": is_greet,
                "is_dept_inquiry": False,
            })
            yield _sse_event({"type": "done", "verified": False, "is_refusal": is_ref, "contact": None})

        if rate_limited:
            yield from _emit_short_reply(CLIENT_RATE_LIMIT_MESSAGE, is_ref=True)
            return
        if len(current_user_query) > MAX_QUERY_LENGTH:
            yield from _emit_short_reply(TOO_LONG_QUERY_MESSAGE, is_ref=True)
            return
        if is_prompt_injection(current_user_query):
            yield from _emit_short_reply(REFUSAL_MESSAGE, is_ref=True)
            return
        if not current_user_query or not re.search(r"[0-9a-zA-ZÀ-ỹ]", current_user_query):
            yield from _emit_short_reply(CLARIFY_EMPTY_QUERY_MESSAGE, is_ref=True, is_greet=True)
            return

        social_reply = check_social_or_command_reply(current_user_query)
        if social_reply or is_greeting(current_user_query):
            if social_reply:
                greeting_reply = social_reply
            else:
                if body.greeting_turn_count is not None:
                    idx = int(body.greeting_turn_count) % len(GREETING_REPLIES)
                else:
                    with _greeting_lock:
                        idx = _greeting_counter % len(GREETING_REPLIES)
                        _greeting_counter += 1
                greeting_reply = GREETING_REPLIES[idx]
            yield from _emit_short_reply(greeting_reply, is_ref=True, is_greet=True)
            return

        recent_chat_history = _build_filtered_history(body.messages, current_user_query)
        canonical_query = normalize_query_intent(current_user_query)
        ensure_kb_synced_and_fresh_cache()

        rewritten_query = normalize_chat_slang(rewrite_conversational_query(canonical_query, recent_chat_history))
        canonical_cache_key = _strip_accents(canonical_query)
        turns_msgs = list(body.messages or []) + [{"role": "user", "content": current_user_query}]

        chain = get_cached_rag_chain()
        sem_cache = get_semantic_cache()
        sem_start = time.perf_counter()
        sem_hit = sem_cache.lookup(rewritten_query, chain=chain)
        cache_key = _strip_accents(rewritten_query)

        if sem_hit and sem_hit.get("answer"):
            cached_answer = sem_hit["answer"]
            cached_sources = list(sem_hit.get("sources") or [])
            followups = select_followup_prompts(
                rewritten_query,
                prompts_cfg,
                messages=turns_msgs,
                sources=cached_sources,
                assistant_reply=cached_answer,
                asked_queries=body.asked_queries,
            )
            hit_elapsed = round(max(0.0005, time.perf_counter() - sem_start), 4)
            yield _sse_event({"type": "chunk", "content": cached_answer})
            yield _sse_event({
                "type": "meta",
                "verified": True,
                "elapsed_time": hit_elapsed,
                "cache_hit": True,
                "semantic_similarity": sem_hit.get("semantic_similarity"),
                "contact": None,
                "followups": followups,
                "sources": cached_sources,
                "rewritten_query": rewritten_query,
                "is_refusal": False,
                "is_greeting": False,
                "is_dept_inquiry": False,
            })
            yield _sse_event({"type": "done", "verified": True, "is_refusal": False, "contact": None})
            return

        with _cache_lock:
            cached_entry = _ANSWER_CACHE.get(cache_key) if cache_key else None
            if cached_entry and (time.time() - float(cached_entry.get("timestamp", 0))) > ANSWER_CACHE_TTL:
                _ANSWER_CACHE.pop(cache_key, None)
                cached_entry = None
            if cached_entry and cached_entry.get("answer") and is_refusal_answer(cached_entry.get("answer")):
                _ANSWER_CACHE.pop(cache_key, None)
                cached_entry = None

        if cached_entry and cached_entry.get("answer"):
            cached_answer = cached_entry["answer"]
            cached_sources = cached_entry.get("sources") or []
            followups = select_followup_prompts(
                rewritten_query,
                prompts_cfg,
                messages=turns_msgs,
                sources=cached_sources,
                assistant_reply=cached_answer,
                asked_queries=body.asked_queries,
            )
            hit_elapsed = round(max(0.0005, time.perf_counter() - sem_start), 4)
            yield _sse_event({"type": "chunk", "content": cached_answer})
            yield _sse_event({
                "type": "meta",
                "verified": True,
                "elapsed_time": hit_elapsed,
                "cache_hit": True,
                "contact": None,
                "followups": followups,
                "sources": cached_sources,
                "rewritten_query": rewritten_query,
                "is_refusal": False,
                "is_greeting": False,
                "is_dept_inquiry": False,
            })
            yield _sse_event({"type": "done", "verified": True, "is_refusal": False, "contact": None})
            return

        start_time = time.time()
        try:
            active_k = get_active_top_k()
            docs = chain.filter_documents(rewritten_query, k=active_k)
            if not docs:
                followups = select_followup_prompts(
                    rewritten_query,
                    prompts_cfg,
                    messages=turns_msgs,
                    sources=[],
                    assistant_reply=REFUSAL_MESSAGE,
                    asked_queries=body.asked_queries,
                )
                yield _sse_event({"type": "chunk", "content": REFUSAL_MESSAGE})
                yield _sse_event({
                    "type": "meta",
                    "verified": False,
                    "elapsed_time": None,
                    "cache_hit": False,
                    "contact": None,
                    "followups": followups,
                    "sources": [],
                    "rewritten_query": rewritten_query,
                    "is_refusal": True,
                    "is_greeting": False,
                    "is_dept_inquiry": False,
                })
                yield _sse_event({"type": "done", "verified": False, "is_refusal": True, "contact": None})
                return

            formatted_prompt, sources_to_save = _build_rag_prompt_and_sources(rewritten_query, docs, chain)
            streamed_chunks: list[str] = []
            yielded_any = False
            had_stream_error = False
            think_filter = ThinkTagStreamFilter()

            try:
                for chunk in chain.llm.stream(formatted_prompt):
                    chunk_text = getattr(chunk, "content", str(chunk))
                    if isinstance(chunk_text, list):
                        chunk_text = "".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in chunk_text
                        )
                    if chunk_text:
                        yielded_any = True
                        clean_chunk = think_filter.feed(chunk_text)
                        if clean_chunk:
                            streamed_chunks.append(clean_chunk)
                            yield _sse_event({"type": "chunk", "content": clean_chunk})

                tail_clean = think_filter.flush()
                if tail_clean:
                    streamed_chunks.append(tail_clean)
                    yield _sse_event({"type": "chunk", "content": tail_clean})

                if not yielded_any:
                    resp_obj = chain.llm.invoke(formatted_prompt)
                    text_str = strip_think_tags(str(getattr(resp_obj, "content", str(resp_obj)) or ""))
                    if text_str.strip():
                        streamed_chunks.append(text_str)
                        yield _sse_event({"type": "chunk", "content": text_str})
            except Exception as stream_err:
                had_stream_error = True
                tail_clean = think_filter.flush()
                if tail_clean:
                    streamed_chunks.append(tail_clean)
                    yield _sse_event({"type": "chunk", "content": tail_clean})
                if not yielded_any:
                    if docs:
                        fallback_text = build_extractive_offline_fallback(
                            rewritten_query,
                            docs,
                            err=stream_err,
                            rate_limit_msg=RATE_LIMIT_MESSAGE,
                        )
                        followups = select_followup_prompts(
                            rewritten_query,
                            prompts_cfg,
                            messages=turns_msgs,
                            sources=sources_to_save,
                            assistant_reply=fallback_text,
                            asked_queries=body.asked_queries,
                        )
                        yield _sse_event({"type": "chunk", "content": fallback_text})
                        yield _sse_event({
                            "type": "meta",
                            "verified": False,
                            "elapsed_time": None,
                            "cache_hit": False,
                            "offline_fallback": True,
                            "contact": None,
                            "followups": followups,
                            "sources": sources_to_save,
                            "rewritten_query": rewritten_query,
                            "is_refusal": False,
                            "is_greeting": False,
                            "is_dept_inquiry": False,
                        })
                        yield _sse_event({"type": "done", "verified": False, "is_refusal": False, "contact": None})
                        return
                    raise stream_err
                err_str = str(stream_err)
                notice = f"\n\n{RATE_LIMIT_MESSAGE}" if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str.upper()) else f"\n\n{STREAM_INTERRUPTED_NOTICE}"
                streamed_chunks.append(notice)
                yield _sse_event({"type": "chunk", "content": notice})

            full_answer = sanitize_no_markdown_tables(strip_think_tags("".join(streamed_chunks)).strip())
            elapsed_time = round(time.time() - start_time, 2)
            is_interrupted = had_stream_error or ("phản hồi bị gián đoạn giữa chừng" in full_answer.lower())

            if is_interrupted:
                followups = select_followup_prompts(
                    rewritten_query, prompts_cfg, messages=turns_msgs, sources=sources_to_save, assistant_reply=full_answer, asked_queries=body.asked_queries
                )
                yield _sse_event({
                    "type": "meta",
                    "verified": False,
                    "elapsed_time": None,
                    "cache_hit": False,
                    "contact": None,
                    "followups": followups,
                    "sources": [],
                    "rewritten_query": rewritten_query,
                    "is_refusal": True,
                    "is_greeting": False,
                    "is_dept_inquiry": False,
                })
                done_meta = {"type": "done", "verified": False, "is_refusal": True, "contact": None}
            elif is_refusal_answer(full_answer) or not full_answer:
                final_text = REFUSAL_MESSAGE
                if not full_answer:
                    yield _sse_event({"type": "chunk", "content": final_text})
                followups = select_followup_prompts(
                    rewritten_query, prompts_cfg, messages=turns_msgs, sources=[], assistant_reply=final_text, asked_queries=body.asked_queries
                )
                yield _sse_event({
                    "type": "meta",
                    "verified": False,
                    "elapsed_time": None,
                    "cache_hit": False,
                    "contact": None,
                    "followups": followups,
                    "sources": [],
                    "rewritten_query": rewritten_query,
                    "is_refusal": True,
                    "is_greeting": False,
                    "is_dept_inquiry": False,
                })
                done_meta = {"type": "done", "verified": False, "is_refusal": True, "contact": None}
            else:
                followups = select_followup_prompts(
                    rewritten_query,
                    prompts_cfg,
                    messages=turns_msgs,
                    sources=sources_to_save,
                    assistant_reply=full_answer,
                    asked_queries=body.asked_queries,
                )
                if not had_stream_error:
                    sem_cache.store(
                        rewritten_query,
                        {
                            "answer": full_answer,
                            "sources": sources_to_save,
                            "contact": None,
                            "followups": followups,
                            "verified": True,
                            "is_refusal": False,
                            "api_error": False,
                        },
                        chain=chain,
                    )
                if cache_key and not had_stream_error:
                    record = {
                        "answer": full_answer,
                        "contact": None,
                        "sources": sources_to_save,
                        "timestamp": time.time(),
                    }
                    with _cache_lock:
                        _ANSWER_CACHE[cache_key] = record
                        if rewritten_query == canonical_query and canonical_cache_key and canonical_cache_key != cache_key:
                            _ANSWER_CACHE[canonical_cache_key] = record
                yield _sse_event({
                    "type": "meta",
                    "verified": True,
                    "elapsed_time": elapsed_time,
                    "cache_hit": False,
                    "contact": None,
                    "followups": followups,
                    "sources": sources_to_save,
                    "rewritten_query": rewritten_query,
                    "is_refusal": False,
                    "is_greeting": False,
                    "is_dept_inquiry": False,
                })
                done_meta = {"type": "done", "verified": True, "is_refusal": False, "contact": None}
            yield _sse_event(done_meta)

        except Exception as err:
            print(f"[API STREAM ERROR] {type(err).__name__}: {err}")
            reply = sanitize_client_error_message(err, rate_limit_msg=RATE_LIMIT_MESSAGE)
            followups = select_followup_prompts(
                rewritten_query, prompts_cfg, messages=turns_msgs, sources=[], assistant_reply=reply, asked_queries=body.asked_queries
            )
            yield _sse_event({"type": "chunk", "content": reply})
            yield _sse_event({
                "type": "meta",
                "verified": False,
                "elapsed_time": None,
                "cache_hit": False,
                "contact": None,
                "followups": followups,
                "sources": [],
                "rewritten_query": rewritten_query,
                "is_refusal": True,
                "is_greeting": False,
                "is_dept_inquiry": False,
            })
            yield _sse_event({"type": "done", "verified": False, "is_refusal": True, "contact": None})

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/assets/logo_vlute.png")
def serve_logo():
    if LOGO_PATH.exists():
        return FileResponse(LOGO_PATH, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    return JSONResponse({"detail": "logo_vlute.png not found"}, status_code=404)


@app.get("/assets/lucas_avatar.png")
def serve_avatar():
    if AVATAR_PATH.exists():
        return FileResponse(AVATAR_PATH, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    return JSONResponse({"detail": "lucas_avatar.png not found"}, status_code=404)


@app.get("/admin")
@app.get("/admin/")
@app.get("/admin/{subpath:path}")
def serve_admin_spa(subpath: str = ""):
    index_file = FRONTEND_DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, media_type="text/html")
    return JSONResponse({"detail": "Frontend dist not built yet"}, status_code=404)


if FRONTEND_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
