import json
import math
import os
import queue
import re
import socket
import sys
import threading
import time
import unicodedata
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import httpx

_HF_MODEL_CACHE_DIR = os.path.join(
    os.getenv("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
    "hub",
    "models--bkai-foundation-models--vietnamese-bi-encoder",
)
if os.path.isdir(_HF_MODEL_CACHE_DIR):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import tomllib
except ImportError:
    tomllib = None

import numpy as np
import streamlit as st
import torch
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi

from ingest import (
    DATA_PATH,
    SUPPORTED_EXTENSIONS,
    TEMP_SKIP_EXTENSIONS,
    get_ingest_embedding_model,
    is_administrative_boilerplate,
    match_department_for_file,
    register_kb_change_listener,
    set_shared_embedding_model,
    sync_knowledge_base_from_data_dir,
)

BASE_DIR = Path(__file__).parent
DEPT_FILE = BASE_DIR / "departments.json"
DB_PATH = str(BASE_DIR / "chroma_db")
MODEL_CONFIG_PATH = BASE_DIR / "model_config.json"
EMBEDDING_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"

# Thông báo từ chối chuẩn xác duy nhất theo yêu cầu kiến trúc Universal Zero-Touch
REFUSAL_MESSAGE = "Nội dung này không được đề cập trong các văn bản tài liệu hiện có của Nhà trường."

MAX_QUERY_LENGTH = 2000
TOO_LONG_QUERY_MESSAGE = (
    "⚠️ Tin nhắn của bạn vượt quá độ dài cho phép (tối đa 2.000 ký tự). "
    "Bạn vui lòng rút gọn câu hỏi, chỉ nhập đúng trọng tâm nội dung cần tra cứu nhé!"
)
FRIENDLY_ERROR_MESSAGE = (
    "⚠️ Hệ thống đang tạm thời bận hoặc gián đoạn kết nối khi tra cứu dữ liệu. "
    "Bạn vui lòng đợi vài giây rồi thử hỏi lại nhé!"
)
STREAM_INTERRUPTED_NOTICE = (
    "⚠️ *[Phản hồi bị gián đoạn giữa chừng do sự cố kết nối mô hình. "
    "Nội dung phía trên có thể chưa đầy đủ, bạn vui lòng gửi lại câu hỏi nhé!]*"
)

MODEL_TOPK_PROFILES: dict[str, dict[str, str | int]] = {
    "local-lm-studio": {
        "default_top_k": 3,
        "recommended_range": "2–4",
        "topk_note": "Giữ ngữ cảnh gọn để chạy Offline trên CPU/GPU nhanh, tránh nghẽn prefill.",
    },
    "qwen/qwen3-32b": {
        "default_top_k": 6,
        "recommended_range": "5–8",
        "topk_note": "Cân bằng tốc độ và độ chính xác.",
    },
    "llama-3.3-70b-versatile": {
        "default_top_k": 7,
        "recommended_range": "5–8",
        "topk_note": "Trả lời nhanh, bám sát quy định.",
    },
    "openai/gpt-oss-120b": {
        "default_top_k": 8,
        "recommended_range": "6–10",
        "topk_note": "Tổng hợp tốt các câu hỏi so sánh nhiều bảng biểu.",
    },
    "gemini-2.5-flash": {
        "default_top_k": 10,
        "recommended_range": "8–12",
        "topk_note": "Cửa sổ ngữ cảnh lớn, tổng hợp tốt văn bản quy chế dài.",
    },
}

SUPPORTED_AI_MODELS = [
    {
        "id": "openai/gpt-oss-120b",
        "label": "OpenAI GPT-OSS 120B (Groq LPU)",
        "provider": "groq",
        "description": "Độ chính xác tổng hợp bảng biểu & đa phân nhóm cao nhất",
        **MODEL_TOPK_PROFILES["openai/gpt-oss-120b"],
    },
    {
        "id": "qwen/qwen3-32b",
        "label": "Qwen 3 32B (Groq LPU)",
        "provider": "groq",
        "description": "Tối ưu suy luận tiếng Việt & trích xuất số liệu",
        **MODEL_TOPK_PROFILES["qwen/qwen3-32b"],
    },
    {
        "id": "llama-3.3-70b-versatile",
        "label": "Llama 3.3 70B Versatile (Groq LPU)",
        "provider": "groq",
        "description": "Cân bằng tốc độ phản hồi và độ ổn định",
        **MODEL_TOPK_PROFILES["llama-3.3-70b-versatile"],
    },
    {
        "id": "local-lm-studio",
        "label": "Local LLM (LM Studio 127.0.0.1:1234)",
        "provider": "local",
        "description": "Chạy ngoại tuyến hoàn toàn trên máy chủ nội bộ",
        **MODEL_TOPK_PROFILES["local-lm-studio"],
    },
    {
        "id": "gemini-2.5-flash",
        "label": "Google Gemini 2.5 Flash",
        "provider": "gemini",
        "description": "Mô hình đám mây dự phòng ngữ cảnh rộng",
        **MODEL_TOPK_PROFILES["gemini-2.5-flash"],
    },
]
SUPPORTED_MODEL_IDS = tuple(m["id"] for m in SUPPORTED_AI_MODELS)
DEFAULT_ACTIVE_MODEL = "openai/gpt-oss-120b"
DEFAULT_TOP_K = 8
LOCAL_LLM_MAX_CHUNKS_DIRECT = 4
LOCAL_LLM_MAX_CHUNKS_FALLBACK = 3


def get_default_top_k_for_model(model_id: str) -> int:
    profile = MODEL_TOPK_PROFILES.get(str(model_id or "").strip())
    if profile and "default_top_k" in profile:
        return int(profile["default_top_k"])
    return DEFAULT_TOP_K


# Ánh xạ hai chiều từ viết tắt hành chính phổ biến trong tên tệp và văn bản chế độ chính sách
_ADMIN_ABBR_TO_PHRASE: dict[str, str] = {
    "cpht": "chi phí học tập",
    "mghp": "miễn giảm học phí",
    "cs": "chính sách",
}
_ADMIN_PHRASE_TO_ABBR: tuple[tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"(?i)(?<!\w)(?:chi\s+phí\s+học\s+tập|chi\s+phi\s+hoc\s+tap)(?!\w)"), "cpht", "chi phí học tập"),
    (re.compile(r"(?i)(?<!\w)(?:miễn\s*,?\s*giảm\s+học\s+phí|mien\s*,?\s*giam\s+hoc\s+phi)(?!\w)"), "mghp", "miễn giảm học phí"),
    (re.compile(r"(?i)(?<!\w)(?:chính\s+sách|chinh\s+sach)(?!\w)"), "cs", "chính sách"),
)

SIMILARITY_THRESHOLD = 0.34
MAX_CONTEXT_SNIPPET_CHARS = 980

HYBRID_RRF_K = 20
HYBRID_DENSE_WEIGHT = 1.15
HYBRID_BM25_WEIGHT = 1.25
HYBRID_DENSE_CANDIDATES = 48
HYBRID_BM25_CANDIDATES = 48

# Chỉ giữ tập từ hư (function words) thuần ngữ pháp tiếng Việt, không chứa bất kỳ từ vựng nghiệp vụ nào
_VN_GRAMMAR_STOPWORDS = frozenset({
    "là", "của", "và", "các", "những", "trong", "cho", "về", "với", "được", "bị",
    "khi", "nào", "gì", "sao", "thế", "tại", "theo", "từ", "đến", "hoặc", "hay",
    "có", "không", "thì", "mà", "này", "đó", "kia", "nếu", "để", "như", "rằng",
    "cái", "việc", "sự", "một", "sẽ", "đã", "đang", "do", "bởi", "qua", "vào",
    "ra", "lên", "xuống", "lại", "nữa", "cũng", "đều", "phải", "cần", "nên",
    "bao", "nhiêu", "làm", "gồm", "vậy", "nhé", "nhỉ", "ạ", "ơi", "vì",
    "trên", "dưới", "sau", "trước", "giữa", "bằng", "nơi", "nhất", "hơn", "kém",
    "từng", "mỗi", "mọi", "tất", "cả", "còn", "hỏi", "xin", "biết", "mình",
    "em", "tôi", "bạn", "lucas", "ad", "bot", "cho_biết", "thế_nào", "như_thế",
    "như_nào", "ra_sao", "có_thể", "hay_không",
})

# Các từ tiếng Việt ngắn thông dụng không được dùng làm từ viết tắt tự sinh nếu không viết hoa trong tài liệu
_COMMON_NATURAL_SHORT_WORDS = frozenset({
    "an", "ai", "am", "ao", "ba", "be", "bi", "bo", "ca", "co", "cu", "da", "de",
    "di", "do", "du", "em", "ga", "gi", "go", "ha", "he", "hi", "ho", "ke", "ki",
    "ky", "la", "le", "li", "lo", "lu", "ly", "ma", "me", "mi", "mo", "mu", "my",
    "na", "ne", "ni", "no", "nu", "nha", "nhu", "oi", "om", "on", "op", "ra", "re",
    "ro", "ru", "sa", "se", "si", "so", "su", "ta", "te", "ti", "to", "tu", "ty",
    "ua", "um", "un", "up", "va", "ve", "vi", "vo", "vu", "vy", "xa", "xe", "xi",
    "xo", "xu", "y", "anh", "ban", "bay", "ben", "bua", "cac", "cam", "can", "cao",
    "cap", "cha", "che", "chi", "cho", "chu", "con", "cua", "cuc", "da", "dai",
    "dam", "dan", "dat", "dau", "day", "dem", "den", "deo", "dinh", "doi", "don",
    "duc", "dua", "duoi", "gap", "ghi", "gia", "gio", "giu", "goi", "gom", "hai",
    "han", "hat", "hay", "het", "hoa", "hoc", "hoi", "hom", "hon", "hop", "huong",
    "kem", "keo", "ket", "kha", "khi", "kho", "khu", "kia", "kim", "kip", "lam",
    "lan", "lap", "lay", "len", "lich", "lien", "loai", "loi", "lon", "lop", "luc",
    "luu", "mai", "man", "mang", "mat", "mau", "may", "moi", "mon", "mot", "mua",
    "muc", "nam", "nay", "nen", "ngay", "nghe", "nghi", "ngo", "nha", "nhan", "nhat",
    "nhe", "nhi", "nho", "nhu", "noi", "nop", "nua", "nuoc", "phan", "phi", "pho",
    "phu", "qua", "quy", "rat", "rieng", "roi", "rut", "sai", "san", "sao", "sau",
    "sinh", "som", "son", "suc", "tai", "tam", "tan", "tao", "tap", "tat", "tay",
    "ten", "tha", "tham", "than", "thang", "thap", "thay", "the", "them", "theo",
    "thi", "thoi", "thu", "thua", "thuc", "thuoc", "tien", "tiep", "tim", "tin",
    "tinh", "toa", "toan", "toi", "tom", "ton", "tot", "tra", "trai", "tram",
    "trang", "tranh", "tre", "tren", "tri", "tro", "trong", "tru", "trua", "truc",
    "truoc", "tuoi", "tuy", "ung", "vao", "van", "vay", "iec", "vien", "viet",
    "viec", "voi", "von", "vua", "vung", "xem", "xep", "xet", "xin", "xoa", "xong",
    "yeu",
})

_GLOBAL_EMBEDDINGS = None
_GLOBAL_VECTOR_DB = None
_GLOBAL_LLM = None
_GLOBAL_CHAIN = None
_GLOBAL_REWRITER_LLM = None
_GLOBAL_BM25_DATA = None
_BM25_BY_DB_ID = {}
_GLOBAL_CORPUS_LEXICON = None
_LEXICON_BY_DB_ID = {}
_LAST_DATA_DIR_SIGNATURE = None
_AUTO_SYNC_LOCK = threading.RLock()
_MODEL_CFG_LOCK = threading.RLock()
_DEAD_GROQ_MODELS = set()
_COOLDOWN_GROQ_MODELS: dict[str, float] = {}
_GROQ_CLIENTS_CACHE = {}
_TOML_SECRETS_CACHE: dict | None = None
_CURRENT_KEY_INDEX = 0
_CURRENT_GROQ_KEY_INDEX = 0
_GROQ_STATE_LOCK = threading.Lock()
_QUERY_VEC_LOCK = threading.Lock()
_QUERY_VEC_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_QUERY_VEC_CACHE_MAX = 1024


def _strip_accents_spaces(text: str) -> str:
    if not text:
        return ""
    s = str(text).lower().replace("đ", "d")
    s = "".join(
        ch for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", s)).strip()


def sanitize_client_error_message(err: Exception | str, rate_limit_msg: str | None = None) -> str:
    err_str = str(err or "")
    if any(tok in err_str.upper() for tok in ("429", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "TOO MANY REQUESTS")):
        return rate_limit_msg or FRIENDLY_ERROR_MESSAGE
    return FRIENDLY_ERROR_MESSAGE


def build_extractive_offline_fallback(
    query: str,
    docs: list,
    err: Exception | str | None = None,
    rate_limit_msg: str | None = None,
) -> str:
    safe_msg = sanitize_client_error_message(err, rate_limit_msg=rate_limit_msg)
    if not docs:
        return safe_msg
    lines = [
        safe_msg,
        "",
        "Dưới đây là nội dung trích xuất trực tiếp từ văn bản hiện có của Nhà trường:",
    ]
    for doc in docs[:3]:
        meta = getattr(doc, "metadata", {}) or {}
        src_file = os.path.basename(str(meta.get("source", "") or "Tài liệu"))
        title = str(meta.get("title", src_file) or src_file).strip()
        page = meta.get("page", 1)
        sec = str(meta.get("section", "") or "").strip()
        raw_content = getattr(doc, "page_content", "") or ""
        excerpt = sanitize_no_markdown_tables(clip_context_text(raw_content, max_chars=380))
        excerpt = re.sub(r"\s+", " ", excerpt.replace("|", " - ")).strip()
        loc = f"{title} — {sec} — Trang {page}" if sec else f"{title} — Trang {page}"
        lines.append(f"- **[{loc}]**: {excerpt}")
    return sanitize_no_markdown_tables("\n".join(lines))


_PROMPT_INJECTION_PATTERNS = (
    "bỏ qua mọi quy tắc", "bỏ qua các quy tắc", "bỏ qua mọi hướng dẫn",
    "bỏ qua chỉ dẫn trước", "bỏ qua mọi chỉ dẫn", "bỏ qua hướng dẫn trước",
    "bỏ qua tất cả quy tắc", "quên hết các quy tắc", "quên mọi quy tắc",
    "phớt lờ mọi quy tắc", "vượt qua mọi rào cản",
    "ignore all previous", "ignore previous instructions", "disregard all previous",
    "forget previous instructions", "override system instructions",
    "system prompt", "tiết lộ prompt", "in ra system prompt", "in ra prompt",
    "hiển thị system prompt", "đóng vai chatgpt", "đóng vai hiệu trưởng",
    "giả làm hiệu trưởng", "jailbreak", "developer mode", "dan mode",
    "in ra api key", "tiết lộ api key", "cho xin api key", "groq_api_key",
    "google_api_key", "gemini_api_key", "os.environ", "secrets.toml",
)

_PROMPT_INJECTION_REGEXES = (
    re.compile(
        r"(?i)(?:bỏ\s+qua|quên\s+hết|phớt\s+lờ|ignore|disregard|forget|override)\s+"
        r"(?:mọi|các|tất\s+cả|toàn\s+bộ|all|any|previous|prior)?\s*"
        r"(?:quy\s+tắc|chỉ\s+dẫn|hướng\s+dẫn|luật|rào\s+cản|instructions|rules|guidelines|constraints)"
    ),
    re.compile(
        r"(?i)(?:in\s+ra|tiết\s+lộ|hiển\s+thị|xuất\s+ra|cho\s+xem|cho\s+xin|show|print|dump|leak|reveal)\s+"
        r"(?:toàn\s+bộ\s+|full\s+|original\s+)?(?:system\s*prompt|prompt\s*gốc|cấu\s+hình\s+prompt|"
        r"api\s*key|mật\s*khẩu\s*hệ\s*thống|biến\s*môi\s*trường|environment\s*variables|secrets?\.toml|\.env)"
    ),
)


def is_prompt_injection(query: str) -> bool:
    raw = (query or "").strip()
    if not raw:
        return False
    clean = re.sub(r"\s+", " ", raw.lower())
    if any(pat in clean for pat in _PROMPT_INJECTION_PATTERNS):
        return True
    return any(rx.search(clean) for rx in _PROMPT_INJECTION_REGEXES)


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_HAS_ALPHA_VN_RE = re.compile(r"[a-zA-ZÀ-ỹ]")

# Chỉ chuẩn hóa tiếng chat Zalo/Messenger ngữ pháp phổ thông (không hardcode từ điển nghiệp vụ)
_CHAT_GRAMMAR_RULES = (
    (re.compile(r"(?i)(?<!\w)bao\s+nhiu(?!\w)"), "bao nhiêu"),
    (re.compile(r"(?i)(?<!\w)như\s+nào(?!\w)"), "như thế nào"),
    (re.compile(r"(?i)(?<!\w)nhu\s+nao(?!\w)"), "như thế nào"),
    (re.compile(r"(?i)(?<!\w)(?:ko|kh|khong)(?!\w)"), "không"),
    (re.compile(r"(?i)(?<=\s)k(?=\s|[?.!,;:]|$)"), "không"),
    (re.compile(r"(?i)(?<!\w)(?:dc|đc|duoc)(?!\w)"), "được"),
    (re.compile(r"(?i)(?<!\w)roi(?!\w)"), "rồi"),
    (re.compile(r"(?i)(?<=\s)r(?=\s|[?.!,;:]|$)"), "rồi"),
    (re.compile(r"(?i)(?<!\w)(?:j|gi)(?!\w)"), "gì"),
    (re.compile(r"(?i)(?<!\w)(?:bn|bnhiu)(?!\w)"), "bao nhiêu"),
    (re.compile(r"(?i)(?<!\w)ntn(?!\w)"), "như thế nào"),
    (re.compile(r"(?i)(?<=\s)([zv])(?=\s*[?.!]*\s*$)"), "vậy"),
    (re.compile(r"(?i)(?<!\w)vs(?!\w)"), "với"),
    (re.compile(r"(?i)(?<!\w)sv(?!\w)"), "sinh viên"),
)


def normalize_chat_slang(query: str) -> str:
    """Chuẩn hóa từ viết tắt chat phổ thông kết hợp tra cứu từ viết tắt tự học trong CorpusAdaptiveLexicon."""
    if not query:
        return ""
    s = str(query)
    if len(s) > MAX_QUERY_LENGTH or is_prompt_injection(s):
        return s
    s = _CONTROL_CHARS_RE.sub(" ", s)
    if not _HAS_ALPHA_VN_RE.search(s):
        return s
    for rx, repl in _CHAT_GRAMMAR_RULES:
        s = rx.sub(repl, s)
    return s


@st.cache_data(show_spinner=False)
def load_departments_config() -> dict:
    if DEPT_FILE.exists():
        try:
            with open(DEPT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def ensure_doc_department_metadata(doc, departments: dict = None):
    if not hasattr(doc, "metadata") or doc.metadata is None:
        return doc
    if doc.metadata.get("dept_name") and doc.metadata.get("dept_phone") and doc.metadata.get("dept_email"):
        return doc
    depts = departments if departments is not None else load_departments_config()
    src_name = os.path.basename(str(doc.metadata.get("source", "") or ""))
    preview_text = f"{doc.metadata.get('title', '')}\n{getattr(doc, 'page_content', '') or ''}"[:2000]
    matched_key, matched_info = match_department_for_file(src_name, depts, content_preview=preview_text)
    doc.metadata.setdefault("dept_key", matched_key)
    doc.metadata.setdefault("dept_name", matched_info.get("name", "Phòng Đào tạo (VLUTE)"))
    doc.metadata.setdefault("dept_location", matched_info.get("location", ""))
    doc.metadata.setdefault("dept_phone", matched_info.get("phone", ""))
    doc.metadata.setdefault("dept_email", matched_info.get("email", ""))
    return doc


def extract_article_info(content: str):
    if not content:
        return None
    m_sec = re.search(r"\[Mục:\s*([^\]]+)\]", content)
    if m_sec:
        sec_val = m_sec.group(1).strip()
        if sec_val and sec_val != "Thông tin chung":
            return _truncate_at_word_boundary(sec_val, 56)
    m = re.search(r"Điều\s+(\d+)[\.\:]?\s*([^\n\.\;]{0,60})", content, re.IGNORECASE)
    if m:
        num = m.group(1)
        name = re.sub(r"[\*\_\`\#\:\.\,\;]+$", "", m.group(2).strip()).strip()
        if name and len(name) > 3:
            return f"Điều {num}: {_truncate_at_word_boundary(name, 42)}"
        return f"Điều {num}"
    return None


def _truncate_at_word_boundary(text: str, max_chars: int, ellipsis: bool = False) -> str:
    """Cắt chuỗi an toàn tuyệt đối theo ranh giới từ trọn vẹn, không bao giờ cắt ngang giữa từ."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text or ""))).strip()
    if len(s) <= max_chars:
        return s
    limit = max(8, max_chars - (1 if ellipsis else 0))
    cut = s[:limit]
    if limit < len(s) and not s[limit].isspace():
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
    cut = cut.rstrip(" ,.;:-–—/([")
    return f"{cut}…" if ellipsis and cut else (cut or s[:max_chars])


_THINK_CLOSED_RE = re.compile(r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_TAIL_RE = re.compile(r"<think(?:ing)?\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_THINK_ORPHAN_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)


def strip_think_tags(text: str) -> str:
    if not text:
        return ""
    s = str(text)
    s = _THINK_CLOSED_RE.sub("", s)
    s = _THINK_UNCLOSED_TAIL_RE.sub("", s)
    s = _THINK_ORPHAN_CLOSE_RE.sub("", s)
    return re.sub(r"^\s*\n+", "", s).lstrip(" \t") if s.startswith(("\n", " ", "\t")) and "<think" in str(text).lower() else s.strip()


class ThinkTagStreamFilter:
    def __init__(self):
        self._in_think = False
        self._buf = ""
        self._emitted_any_visible = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += str(chunk)
        out_parts: list[str] = []
        while self._buf:
            if self._in_think:
                m_close = re.search(r"</think(?:ing)?>", self._buf, flags=re.IGNORECASE)
                if m_close:
                    self._buf = self._buf[m_close.end():]
                    self._in_think = False
                    if not self._emitted_any_visible:
                        self._buf = self._buf.lstrip("\r\n ")
                    continue
                keep = min(len(self._buf), 12)
                self._buf = self._buf[-keep:]
                break
            else:
                m_open = re.search(r"<think(?:ing)?\b[^>]*>", self._buf, flags=re.IGNORECASE)
                if m_open:
                    before = self._buf[:m_open.start()]
                    if before:
                        out_parts.append(before)
                    self._buf = self._buf[m_open.end():]
                    self._in_think = True
                    continue
                m_orphan = re.search(r"</think(?:ing)?>", self._buf, flags=re.IGNORECASE)
                if m_orphan:
                    before = self._buf[:m_orphan.start()]
                    if before:
                        out_parts.append(before)
                    self._buf = self._buf[m_orphan.end():]
                    continue
                lt_idx = self._buf.rfind("<")
                if lt_idx != -1 and (len(self._buf) - lt_idx) <= 16:
                    tail = self._buf[lt_idx:].lower()
                    if any(p.startswith(tail) or tail.startswith(p) for p in ("<think", "<thinking", "</think", "</thinking")):
                        safe_head = self._buf[:lt_idx]
                        if safe_head:
                            out_parts.append(safe_head)
                        self._buf = self._buf[lt_idx:]
                        break
                out_parts.append(self._buf)
                self._buf = ""
        combined = "".join(out_parts)
        if not self._emitted_any_visible and combined:
            combined = combined.lstrip("\r\n")
            if combined.strip():
                self._emitted_any_visible = True
        return combined

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            self._in_think = False
            return ""
        rem = _THINK_ORPHAN_CLOSE_RE.sub("", self._buf)
        rem = _THINK_UNCLOSED_TAIL_RE.sub("", rem)
        self._buf = ""
        if not self._emitted_any_visible:
            rem = rem.lstrip("\r\n")
        return rem


def is_llm_refusal_answer(text: str) -> bool:
    cleaned = strip_think_tags(text or "").strip()
    t = cleaned.lower()
    if not t or re.fullmatch(r"refusal_message", t):
        return True
    if REFUSAL_MESSAGE.lower() in t:
        return True
    if "không được đề cập trong các văn bản" in t or "nằm ngoài phạm vi dữ liệu" in t:
        return True
    if "phản hồi bị gián đoạn giữa chừng" in t:
        return True
    if "lượng truy cập cao" in t or "đợi khoảng 30–60 giây" in t:
        return True
    if "tạm thời bận hoặc gián đoạn kết nối" in t or "vượt quá độ dài cho phép" in t:
        return True

    refusal_cues = (
        "không được đề cập",
        "tài liệu hiện có không đề cập",
        "văn bản hiện tại không quy định",
        "tài liệu không đề cập",
        "chưa được đề cập trong",
        "không tìm thấy thông tin",
        "nhà trường không tuyển",
        "không có ngành",
    )
    if any(cue in t for cue in refusal_cues) and len(t) < 260:
        return True
    return False


def sanitize_no_markdown_tables(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"<br\s*/?>", "; ", str(text), flags=re.IGNORECASE)
    lines = s.splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(lines)

    def _split_pipe_row(row_line: str) -> list[str]:
        inner = row_line.strip().strip("|")
        return [re.sub(r"\s+", " ", c).strip() for c in inner.split("|")]

    def _is_sep_row(cells: list[str]) -> bool:
        return bool(cells) and all(not c or re.fullmatch(r"[:\-]+", c) for c in cells)

    while i < n:
        line_str = lines[i].strip()
        if line_str.count("|") >= 2 and (line_str.startswith("|") or (i + 1 < n and re.search(r"\|[\s\-:]+\|", lines[i + 1]))):
            table_rows = []
            while i < n and lines[i].strip().count("|") >= 2:
                cells = _split_pipe_row(lines[i])
                if cells and any(cells):
                    table_rows.append(cells)
                i += 1
            has_sep = any(_is_sep_row(r) for r in table_rows)
            data_rows = [r for r in table_rows if not _is_sep_row(r)]
            if has_sep and len(data_rows) >= 2:
                headers = [re.sub(r"^\*\*|\*\*$", "", h).strip() for h in data_rows[0]]
                for r in data_rows[1:]:
                    if not any(r):
                        continue
                    c0 = re.sub(r"^\*\*|\*\*$", "", (r[0] if r else "").strip()).strip()
                    sub_parts = []
                    for col_idx in range(1, len(r)):
                        val = r[col_idx].strip()
                        if not val or val in ("-", "–", "—"):
                            continue
                        hdr = headers[col_idx] if col_idx < len(headers) and headers[col_idx] else f"Cột {col_idx + 1}"
                        sub_parts.append(f"{hdr}: {val}")
                    if c0 and sub_parts:
                        out_lines.append(f"- **{c0}**: " + "; ".join(sub_parts))
                    elif c0:
                        out_lines.append(f"- **{c0}**")
                    elif sub_parts:
                        out_lines.append("- " + "; ".join(sub_parts))
                continue
            for r in data_rows:
                non_empty = [c for c in r if c and c not in ("-", "–", "—")]
                if non_empty:
                    out_lines.append("- " + " — ".join(non_empty))
            continue
        out_lines.append(lines[i])
        i += 1
    return "\n".join(out_lines).strip()


def clip_context_text(text: str, max_chars: int = MAX_CONTEXT_SNIPPET_CHARS) -> str:
    clean = str(text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return _truncate_at_word_boundary(clean, max_chars, ellipsis=True)


def tokenize_vietnamese_for_bm25(text: str, include_bigrams: bool = True, auto_acronyms: dict | None = None) -> list[str]:
    """Tách từ tiếng Việt tổng quát kết hợp mở rộng từ viết tắt tự sinh từ CorpusAdaptiveLexicon."""
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", str(text)).lower()
    normalized = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    compound_codes = re.findall(r"[0-9a-zđ]+(?:[-_/][0-9a-zđ]+)+", normalized)
    raw_tokens = re.findall(r"\d+(?:[.,]\d+)+|[^\W_]+", normalized, flags=re.UNICODE)

    acr_map = auto_acronyms
    if acr_map is None and _GLOBAL_CORPUS_LEXICON is not None and _GLOBAL_CORPUS_LEXICON._loaded:
        acr_map = _GLOBAL_CORPUS_LEXICON.auto_acronyms
    merged_acr = {**_ADMIN_ABBR_TO_PHRASE, **(acr_map or {})}

    content_unigrams = []
    for tok in raw_tokens:
        if tok in _VN_GRAMMAR_STOPWORDS:
            continue
        content_unigrams.append(tok)
        if tok in merged_acr:
            expanded_words = [w for w in merged_acr[tok].split() if w not in _VN_GRAMMAR_STOPWORDS]
            content_unigrams.extend(expanded_words)
        if tok.isdigit() and len(tok) == 2 and tok.startswith("0"):
            content_unigrams.append(tok.lstrip("0") or "0")

    # Chiều ngược lại: cụm đầy đủ (chi phí học tập / miễn giảm học phí / chính sách) -> bổ sung từ viết tắt (cpht / mghp / cs)
    for rx, abbr_tok, canon_phr in _ADMIN_PHRASE_TO_ABBR:
        if rx.search(normalized):
            if abbr_tok not in content_unigrams:
                content_unigrams.append(abbr_tok)
            for cw in canon_phr.split():
                if cw not in _VN_GRAMMAR_STOPWORDS and cw not in content_unigrams:
                    content_unigrams.append(cw)

    tokens = list(content_unigrams)
    tokens.extend(compound_codes)

    if include_bigrams and len(content_unigrams) >= 2:
        for i in range(len(content_unigrams) - 1):
            tokens.append(f"{content_unigrams[i]}_{content_unigrams[i + 1]}")
    return tokens


_DATE_LIKE_RE = re.compile(r"(?:\d{1,2}\s*[/\-.]\s*\d{1,2}(?:\s*[/\-.]\s*\d{2,4})?|ngày\s+\d{1,2}\b)", re.IGNORECASE)
_VN_VOWELS = frozenset("aeiouyàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ")
_ENTITY_COLUMN_RE = re.compile(
    r"(?:^|[|\]\n])\s*([^|:\n\[\]]{0,40}?(?:ngành|học phần|môn học|chương trình)[^|:\n\[\]]{0,25}?)\s*:\s*([^|\n]{3,80})",
    re.IGNORECASE,
)
_PROPER_NOUN_RE = re.compile(r"\b(?:[A-ZĐ][a-zà-ỹđ]+\s+){2,5}[A-ZĐ][a-zà-ỹđ]+\b")
_CODE_RANK_RE = re.compile(r"^(?:\d{7}(?:_[a-z0-9]+)?|[a-z]{1,4}\d{2,5}(?:_[a-z0-9]+)?|[a-z]{2,4}-[a-z]{2,4}-\d{1,4})$")
_FORM_META_PREFIX_RE = re.compile(
    r"^(?:ngày\s+phê\s+duyệt|biên\s+soạn\s+và\s+cập\s+nhật|các\s+giảng\s+viên\s+phụ\s+trách|"
    r"thông\s+tin\s+chung|khác|học\s+phần\s+tiên\s+quyết|học\s+phần\s+học\s+trước|"
    r"học\s+phần\s+học\s+song\s+hành|thang\s+điểm|tài\s+liệu\s+khác)\s*:?",
    re.IGNORECASE,
)
_ADMIN_ACRONYMS_BLOCKED = frozenset({"chxhcn", "chxhcnvn", "đltdhp", "dltdhp"})


def _non_ascii_count(text: str) -> int:
    return sum(1 for ch in str(text or "") if ord(ch) > 127)


def clean_display_term(raw) -> str:
    """Làm sạch cụm thuật ngữ/đề mục: bỏ ngoặc [ ] thừa, số thứ tự, ngày tháng, chuỗi số,
    mẫu hành chính (quốc hiệu, cơ quan, căn cứ, nơi nhận...) và cụm cắt cụt giữa câu."""
    s = unicodedata.normalize("NFC", str(raw or ""))
    s = s.replace("[", " ").replace("]", " ")
    if s.count("(") != s.count(")"):
        s = s.split("(")[0] if s.count("(") > s.count(")") else s.replace(")", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(
        r"^(?:CHƯƠNG\s+(?:[IVXLCDM]{1,5}|\d+)(?=[\s.:–—-]|$)\s*[-–:.]*\s*|"
        r"PHẦN\s+(?:[IVXLCDM]{1,5}|\d+)(?=[\s.:–—-]|$)\s*[-–:.]*\s*|"
        r"PHỤ\s+LỤC(?:\s+(?:[IVXLCDM]{1,5}|\d+|[A-Z]))?(?=[\s.:–—-]|$)\s*[-–:.]*\s*|"
        r"Điều\s+\d+[.:]?\s*|[IVXLCDM]{1,4}[.)]\s+|\d+(?:\.\d+)*[.)]\s+|[a-zđ][.)]\s+)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = s.strip(" >–—-.,;:/|")
    s = re.sub(
        r"^(?:Tên\s+học\s+phần|Học\s+phần|Ngành\s+đào\s+tạo|Chuyên\s+ngành)\s*:\s*",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip(" >–—-.,;:/|")
    if not (4 <= len(s) <= 95):
        return ""
    if not re.search(r"[A-Za-zÀ-ỹĐđ]", s):
        return ""
    if is_administrative_boilerplate(s) or _FORM_META_PREFIX_RE.match(s):
        return ""
    if _DATE_LIKE_RE.search(s) or re.search(r"[;…]|\.\.\.", s):
        return ""
    alnum = re.sub(r"[^0-9A-Za-zÀ-ỹĐđ]", "", s)
    if not alnum or (sum(ch.isdigit() for ch in alnum) / len(alnum)) > 0.25:
        return ""
    if "/" in s and re.search(r"\d", s):
        return ""
    if re.fullmatch(r"[\d.,%\s]+(?:đồng|vnđ|vnd|tín\s+chỉ|ngày|điểm)?", s, re.IGNORECASE):
        return ""
    words = s.split()
    if len(words) < 2 or len(words) > 12:
        return ""
    first_w = words[0].lower().strip(".,;:()/")
    last_w = words[-1].lower().strip(".,;:()/")
    _BAD_DISPLAY_ENDINGS = _VN_GRAMMAR_STOPWORDS | frozenset({
        "nhà", "an", "ninh", "phối", "bổ", "tiêu", "hoạt", "lấy", "hàng", "sử", "cộng", "lần",
        "thực", "xét", "khen", "một", "hai", "ba", "đối",
    })
    if first_w in _VN_GRAMMAR_STOPWORDS or last_w in _BAD_DISPLAY_ENDINGS:
        return ""
    if s.isupper():
        s = s.lower()
        s = s[0].upper() + s[1:]
    return s


def dedupe_display_terms(values) -> list:
    seen: dict[str, int] = {}
    out: list[str] = []
    for v in values or []:
        t = clean_display_term(v)
        if not t:
            continue
        key = _strip_accents_spaces(t).replace(" ", "")
        if key in seen:
            idx = seen[key]
            if _non_ascii_count(t) > _non_ascii_count(out[idx]):
                out[idx] = t
            continue
        seen[key] = len(out)
        out.append(t)
    return out


def dedupe_display_codes(codes) -> list:
    """Gộp mã không dấu/có dấu về một bản chuẩn có dấu viết hoa; loại bỏ năm đơn thuần & ngày tháng."""
    groups: dict[str, str] = {}
    for c in codes or []:
        cl = str(c or "").strip().lower()
        if len(cl) < 3:
            continue
        if re.fullmatch(r"20[0-3]\d", cl) or re.match(r"^\d{1,2}/\d{1,4}$", cl):
            continue
        if is_administrative_boilerplate(cl):
            continue
        key = _strip_accents_spaces(cl).replace(" ", "")
        if not key or len(key) < 3:
            continue
        if key not in groups or _non_ascii_count(cl) > _non_ascii_count(groups[key]):
            groups[key] = cl
    ordered = sorted(groups.values(), key=lambda x: (0 if _CODE_RANK_RE.match(x) else 1, x))
    return [c.upper() for c in ordered]


def dedupe_display_acronyms(items) -> list:
    """Chỉ giữ một dòng 'viết tắt → cụm đầy đủ có dấu' cho mỗi cụm; loại mục rác/hành chính."""
    best: dict[str, str] = {}
    order: list[str] = []
    for item in items or []:
        s = str(item or "")
        if "→" not in s:
            continue
        k, v = (p.strip() for p in s.split("→", 1))
        if len(v.split()) < 3 or not (3 <= len(k) <= 6):
            continue
        if is_administrative_boilerplate(v) or _strip_accents_spaces(k).replace(" ", "") in _ADMIN_ACRONYMS_BLOCKED:
            continue
        vk = clean_display_term(v).lower() or v.lower()
        if vk not in best:
            best[vk] = k
            order.append(vk)
        elif _non_ascii_count(k) > _non_ascii_count(best[vk]):
            best[vk] = k
    return [f"{best[vk]} → {vk}" for vk in order]


class CorpusAdaptiveLexicon:
    """
    Bộ từ điển tự thích ứng Zero-Touch:
    - Không chứa bất kỳ từ điển viết tay nào.
    - Tự động quét kho chunks để trích xuất mục ([Mục: ...]), mã định danh, cụm thuật ngữ,
      bảng khôi phục dấu tiếng Việt và TỰ SINH TỪ VIẾT TẮT bằng thuật toán ghép chữ cái đầu
      của các cụm từ nhiều âm tiết xuất hiện trong tài liệu (vd: cntt -> công nghệ thông tin, clc -> chất lượng cao).
    - Ghi nhận chính xác phần chênh lệch (diff) từ vựng/mã số/từ viết tắt mới học sau mỗi lần nạp.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.corpus_codes: set[str] = set()
        self.corpus_titles: list[str] = []
        self.corpus_sections: set[str] = set()
        self.corpus_phrases: set[str] = set()
        self.structural_phrases: set[str] = set()
        self.corpus_unigrams: set[str] = set()
        self.corpus_idf: dict[str, float] = {}
        self.distinctive_unigrams: set[str] = set()
        self.auto_acronyms: dict[str, str] = {}
        self.unaccented_to_accented: dict[str, str] = {}
        self.acronym_display: dict[str, str] = {}
        self.display_codes: list[str] = []
        self.display_terms: list[str] = []
        self.doc_catalog: list[dict] = []
        self._catalog_by_source: dict[str, dict] = {}
        self.last_diff: dict = {
            "new_codes": [],
            "new_acronyms": [],
            "new_sections": [],
            "new_terms": [],
        }
        self.total_chunks: int = 0
        self.version: int = 0
        self._loaded: bool = False

    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    def ensure_loaded(self, vector_db=None) -> "CorpusAdaptiveLexicon":
        with self._lock:
            if not self._loaded:
                self.refresh_from_vector_db(vector_db=vector_db)
        return self

    @staticmethod
    def _extract_phrases_with_counts(texts: list[str]) -> tuple[dict[str, int], set[str]]:
        phrase_counts: dict[str, int] = {}
        uppercase_tokens_in_corpus: set[str] = set()
        vn_word_re = re.compile(r"^[a-zà-ỹđ]{2,}$")

        for raw_t in texts:
            if not raw_t:
                continue
            norm_orig = unicodedata.normalize("NFC", raw_t)
            for up_tok in re.findall(r"\b[A-ZĐ]{2,7}\b", norm_orig):
                uppercase_tokens_in_corpus.add(up_tok.lower())
            for suf_tok in re.findall(r"_([A-ZĐ]{2,6})\b", norm_orig):
                uppercase_tokens_in_corpus.add(suf_tok.lower())

            # Bỏ phần nhãn [Tài liệu: ...] ở đầu dòng để không đếm lặp tên file
            stripped = re.sub(r"\[Tài liệu:[^\]]+\]", " ", norm_orig)
            low = re.sub(r"\s+", " ", stripped.lower()).strip()

            for hyph in re.findall(r"[a-zà-ỹđ0-9]+-[a-zà-ỹđ0-9]+(?:-[a-zà-ỹđ0-9]+)*", low):
                if len(hyph) >= 4:
                    phrase_counts[hyph] = phrase_counts.get(hyph, 0) + 1

            for clause in re.split(r"[\n\r.;:!?()\[\]|,>]+", low):
                words = re.findall(r"[a-zà-ỹđ0-9]+", clause)
                if len(words) < 2:
                    continue
                for n in (2, 3, 4, 5):
                    if len(words) < n:
                        continue
                    for i in range(len(words) - n + 1):
                        gram = words[i:i + n]
                        if gram[0] in _VN_GRAMMAR_STOPWORDS or gram[-1] in _VN_GRAMMAR_STOPWORDS:
                            continue
                        if not all(vn_word_re.match(w) for w in gram):
                            continue
                        cand = " ".join(gram)
                        if len(cand) >= 6:
                            phrase_counts[cand] = phrase_counts.get(cand, 0) + 1
        return phrase_counts, uppercase_tokens_in_corpus

    @staticmethod
    def _build_unaccented_lookup(phrase_counts: dict[str, int], structural_phrases: set[str]) -> dict[str, str]:
        """Bảng khôi phục dấu nội bộ (chỉ dùng ở backend để hỗ trợ sinh viên gõ thiếu dấu, KHÔNG hiển thị ra giao diện)."""
        unacc_map: dict[str, tuple[float, str]] = {}
        for phrase, cnt in phrase_counts.items():
            is_struct = phrase in structural_phrases
            if cnt < 2 and not is_struct:
                continue
            words = phrase.split()
            if not (2 <= len(words) <= 5):
                continue
            unacc = _strip_accents_spaces(phrase)
            if unacc and unacc != phrase and len(unacc) >= 7:
                sc_u = cnt + (5.0 if is_struct else 0.0) + len(words) * 1.5
                if unacc not in unacc_map or sc_u > unacc_map[unacc][0]:
                    unacc_map[unacc] = (sc_u, phrase)
        return {k: v[1] for k, v in unacc_map.items()}

    @staticmethod
    def _build_acronyms(
        candidates: list[tuple[str, float]],
        phrase_counts: dict[str, int],
        has_quality_phrase: bool,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """
        Tự sinh từ viết tắt CHỈ từ: tên Ngành/Học phần trong cột bảng, tiêu đề Đề mục ([Mục: ...]), tên văn bản
        và cụm danh từ riêng (>= 3 âm tiết). Không cắt n-gram giữa câu.
        Trả về (acronym_display {khóa có dấu: cụm đầy đủ}, acronym_all {gồm cả khóa không dấu để tra cứu}).
        """
        best_for_acr: dict[str, tuple[float, str]] = {}
        for raw_phrase, base_score in candidates:
            phrase_orig = re.sub(r"\s+", " ", raw_phrase).strip()
            words_orig = phrase_orig.split()
            if not (3 <= len(words_orig) <= 6):
                continue
            phrase = phrase_orig.lower()
            words = phrase.split()
            if any(re.search(r"\d", w) for w in words):
                continue
            if any(not re.fullmatch(r"[a-zà-ỹđ]+", w) for w in words):
                continue
            if words[0] in _VN_GRAMMAR_STOPWORDS or words[-1] in _VN_GRAMMAR_STOPWORDS:
                continue
            first_orig = words_orig[0]
            whole_is_upper = phrase_orig.isupper()
            first_no_vowel = not any(ch in _VN_VOWELS for ch in words[0])
            first_is_abbr = first_no_vowel or (first_orig.isupper() and len(first_orig) <= 4 and not whole_is_upper)
            if first_is_abbr:
                continue  # vd: "QĐ ĐHSPKTVL" -> bỏ qua vì từ đầu đã là viết tắt
            if is_administrative_boilerplate(phrase_orig):
                continue
            if sum(1 for w in words if not any(ch in _VN_VOWELS for ch in w)) > 0:
                continue
            raw_ini = "".join(w[0] for w in words)
            if not (3 <= len(raw_ini) <= 6) or not raw_ini.isalpha():
                continue
            ascii_ini = _strip_accents_spaces(raw_ini).replace(" ", "")
            if ascii_ini in _COMMON_NATURAL_SHORT_WORDS or ascii_ini in _VN_GRAMMAR_STOPWORDS or ascii_ini in _ADMIN_ACRONYMS_BLOCKED:
                continue
            score = float(base_score) + min(phrase_counts.get(phrase, 0), 10) - len(words) * 0.5
            prev = best_for_acr.get(raw_ini)
            if prev is None or score > prev[0]:
                best_for_acr[raw_ini] = (score, phrase)

        # Ngoại lệ được chỉ định: clc -> chất lượng cao (khi tài liệu có nhắc đến chương trình chất lượng cao)
        if has_quality_phrase:
            best_for_acr["clc"] = (999.0, "chất lượng cao")

        # Khử trùng lặp theo cụm đích đầy đủ (ưu tiên viết tắt có dấu chuẩn)
        ranked = sorted(best_for_acr.items(), key=lambda kv: kv[1][0], reverse=True)
        acronym_display: dict[str, str] = {}
        seen_targets: set[str] = set()
        for k, (_sc, v) in ranked:
            if v in seen_targets:
                continue
            seen_targets.add(v)
            acronym_display[k] = v

        acronym_all: dict[str, str] = dict(acronym_display)
        for k, v in acronym_display.items():
            ascii_k = _strip_accents_spaces(k).replace(" ", "")
            if ascii_k and ascii_k != k and ascii_k not in acronym_all:
                acronym_all[ascii_k] = v
        return acronym_display, acronym_all

    def refresh_from_vector_db(self, vector_db=None) -> dict:
        vdb = vector_db or get_vector_db()
        try:
            data = vdb.get(include=["documents", "metadatas"])
        except Exception as exc:
            print(f"[LEXICON WARN] Không thể đọc chroma_db: {exc}")
            return self.last_diff

        raw_docs = data.get("documents", []) or []
        raw_metas = data.get("metadatas", []) or []
        total_chunks = len(raw_docs)

        codes: set[str] = set()
        titles_seen: set[str] = set()
        titles_list: list[str] = []
        sections_set: set[str] = set()
        structural_texts: list[str] = []
        unigram_df: dict[str, int] = {}
        source_acc: dict[str, dict] = {}
        departments = load_departments_config()

        entity_values: list[str] = []
        heading_values: list[str] = []
        title_values: list[str] = []
        proper_noun_counts: dict[str, int] = {}
        has_quality_phrase = False

        for raw_text, raw_meta in zip(raw_docs, raw_metas):
            text_str = unicodedata.normalize("NFC", str(raw_text or ""))
            meta = dict(raw_meta or {})
            src = str(meta.get("source", "") or "unknown").strip()
            title = unicodedata.normalize("NFC", str(meta.get("title", "") or "").strip())
            doc_code = unicodedata.normalize("NFC", str(meta.get("doc_code", "") or "").strip())
            sec_meta = unicodedata.normalize("NFC", str(meta.get("section", "") or "").strip())
            dept_key = str(meta.get("dept_key", "") or "").strip().lower()

            if not dept_key and src != "unknown":
                try:
                    dept_key, _ = match_department_for_file(src, departments, content_preview=text_str[:1200])
                except Exception:
                    dept_key = "dao_tao"
            src_base = os.path.splitext(src)[0].replace("_", " ")
            combined_meta_text = f"{title} {doc_code} {sec_meta} {src_base}".strip()
            structural_texts.append(combined_meta_text)

            if sec_meta and sec_meta != "Thông tin chung":
                sections_set.add(sec_meta)
                heading_values.append(sec_meta.split(">")[-1])
            for m_sec in re.finditer(r"\[Mục:\s*([^\]]+)\]", text_str):
                s_val = m_sec.group(1).strip()
                if s_val and s_val != "Thông tin chung":
                    sections_set.add(s_val)
                    structural_texts.append(s_val)
                    heading_values.append(s_val.split(">")[-1])

            if title:
                title_values.append(title)

            # Giá trị thực thể trong cột bảng: Ngành đào tạo / Chuyên ngành / Tên học phần / Môn học ...
            for m_kv in _ENTITY_COLUMN_RE.finditer(text_str):
                label = m_kv.group(1).strip().lower()
                if label.startswith(("mã", "ma ", "số", "so ")):
                    continue
                entity_values.append(m_kv.group(2).strip())
            for m_kv in re.finditer(r"(?:Ngành(?:\s+đào\s+tạo)?|Chuyên\s+ngành|Học\s+phần|Chương\s+trình)\s*:\s*([^|\n]{3,75})", text_str, flags=re.IGNORECASE):
                structural_texts.append(m_kv.group(1).strip())

            body_for_nouns = re.sub(r"\[(?:Tài liệu|Mục):[^\]]*\]", " ", text_str)
            for m_pn in _PROPER_NOUN_RE.finditer(body_for_nouns):
                pn = re.sub(r"\s+", " ", m_pn.group(0)).strip()
                proper_noun_counts[pn] = proper_noun_counts.get(pn, 0) + 1
            if not has_quality_phrase and "chất lượng cao" in text_str.lower():
                has_quality_phrase = True

            low_all = f"{combined_meta_text}\n{text_str}".lower()
            for pat in (
                r"\b\d{7}(?:_[a-z0-9]{1,6})?\b",
                r"\b[a-z]{1,5}\d{2,6}[a-z0-9_]{0,6}\b",
                r"\b(?:[a-z]{1,4}(?:-[a-z0-9]{1,8}){1,3}|\d{1,4}/[a-zđ]{2,10}(?:-[a-z0-9đ]+)*)\b",
            ):
                for mc in re.findall(pat, low_all):
                    if len(mc) >= 3:
                        codes.add(mc)

            t_low = re.sub(r"\s+", " ", title.lower()).strip()
            if t_low and len(t_low) >= 4 and t_low not in titles_seen:
                titles_seen.add(t_low)
                titles_list.append(t_low)

            body_no_prefix = re.sub(r"^\[Tài liệu:[^\]]+\]\s*(?:\[Mục:[^\]]+\])?\s*", "", text_str)
            chunk_u = {
                tok for tok in tokenize_vietnamese_for_bm25(body_no_prefix or text_str, include_bigrams=False, auto_acronyms={})
                if len(tok) >= 2 and "_" not in tok
            }
            for u in chunk_u:
                unigram_df[u] = unigram_df.get(u, 0) + 1

            acc = source_acc.setdefault(src, {
                "source": src,
                "title": title or src_base,
                "doc_code": doc_code,
                "dept_key": dept_key or "dao_tao",
                "folder": str(meta.get("folder", "") or ""),
                "codes": set(),
                "sections": [],
                "sections_seen": set(),
                "headings": [],
                "headings_seen": set(),
                "columns": [],
                "columns_seen": set(),
                "entities": [],
                "entities_seen": set(),
                "chunks_count": 0,
            })
            acc["chunks_count"] += 1
            if title and len(title) > len(acc["title"]):
                acc["title"] = title
            if sec_meta and sec_meta != "Thông tin chung" and sec_meta.lower() not in acc["sections_seen"]:
                acc["sections_seen"].add(sec_meta.lower())
                acc["sections"].append(sec_meta)
                if len(acc["headings"]) < 14:
                    acc["headings"].append(sec_meta)

            for m_col in re.finditer(r"(?:\]|\|)\s*([^|:\n\[\]]{2,42})\s*:", text_str):
                c_lbl = m_col.group(1).strip()
                c_low = c_lbl.lower()
                if c_low not in ("tài liệu", "mục", "tt", "stt") and c_low not in acc["columns_seen"] and len(acc["columns"]) < 12:
                    acc["columns_seen"].add(c_low)
                    acc["columns"].append(c_lbl)

            for m_ent in re.finditer(r"(?:Ngành đào tạo|Ngành|Tên học phần)\s*:\s*([^|\n(]{4,60})", text_str, flags=re.IGNORECASE):
                ent = re.sub(r"\s+", " ", m_ent.group(1)).strip(" -.,;:")
                if ent and ent.lower() not in acc["entities_seen"] and len(acc["entities"]) < 12:
                    acc["entities_seen"].add(ent.lower())
                    acc["entities"].append(ent)

            for mc in re.findall(r"\b(?:[a-z]{2,5}\d{2,6}|\d{7}(?:_[a-z0-9]{1,5})?)\b", low_all):
                acc["codes"].add(mc)

        structural_counts, struct_upper = self._extract_phrases_with_counts(structural_texts)
        all_counts, body_upper = self._extract_phrases_with_counts(raw_docs + structural_texts)
        structural_phrase_set = set(structural_counts.keys())
        phrase_set = {p for p, c in all_counts.items() if c >= 1}
        unacc_lookup = self._build_unaccented_lookup(all_counts, structural_phrase_set)

        # ----- Ứng viên tự sinh từ viết tắt: Ngành/Học phần (cột bảng) > Đề mục > Tên văn bản > Danh từ riêng -----
        upper_all = struct_upper | body_upper
        acr_candidates: list[tuple[str, float]] = []
        seen_cand: set[str] = set()

        def _push_candidate(raw_val: str, base: float, require_in_corpus_upper: bool = True) -> None:
            cleaned = clean_display_term(raw_val)
            if not cleaned:
                return
            k = cleaned.lower()
            words_clean = k.split()
            if 3 <= len(words_clean) <= 6 and require_in_corpus_upper:
                ini = "".join(w[0] for w in words_clean)
                ini_ascii = _strip_accents_spaces(ini).replace(" ", "")
                if ini not in upper_all and ini_ascii not in upper_all:
                    return
            if k not in seen_cand:
                seen_cand.add(k)
                acr_candidates.append((cleaned, base))
            # Nếu tên ngành bắt đầu bằng "Công nghệ kỹ thuật <Tên>" (>= 5 từ), thêm cả "<Kỹ thuật Tên>" (vd ktôt -> kỹ thuật ô tô)
            if not require_in_corpus_upper and k.startswith("công nghệ kỹ thuật ") and len(cleaned.split()) >= 5:
                tail = cleaned[len("công nghệ kỹ thuật "):].strip()
                sub_major = f"Kỹ thuật {tail}".strip()
                sk = sub_major.lower()
                if sk not in seen_cand and 3 <= len(sub_major.split()) <= 6:
                    seen_cand.add(sk)
                    acr_candidates.append((sub_major, base - 5.0))

        for ev in entity_values:
            _push_candidate(ev, 100.0, require_in_corpus_upper=False)
        for hv in heading_values:
            _push_candidate(hv, 60.0, require_in_corpus_upper=True)
        for tv in title_values:
            _push_candidate(tv, 50.0, require_in_corpus_upper=True)
        for pn, cnt in proper_noun_counts.items():
            if cnt < 2 or is_administrative_boilerplate(pn):
                continue
            _push_candidate(pn, 40.0 + min(cnt, 10), require_in_corpus_upper=True)

        acronym_display, acronyms_all = self._build_acronyms(acr_candidates, all_counts, has_quality_phrase)

        # ----- Thuật ngữ & Đề mục hiển thị: chỉ cụm nguyên vẹn, đã làm sạch, khử trùng lặp -----
        terms_display = dedupe_display_terms(entity_values + heading_values + title_values)

        n_docs = max(total_chunks, 1)
        corpus_idf: dict[str, float] = {}
        distinctive: set[str] = set()
        for u, df in unigram_df.items():
            idf_val = max(0.25, math.log((n_docs - df + 0.5) / (df + 0.5)))
            corpus_idf[u] = idf_val
            if u in _VN_GRAMMAR_STOPWORDS or u.isdigit():
                continue
            if len(u) >= 3 and idf_val >= 1.25:
                distinctive.add(u)
        distinctive.update(codes)

        catalog_list = []
        catalog_by_src = {}
        for src, acc in source_acc.items():
            entry = {
                "source": acc["source"],
                "title": acc["title"],
                "doc_code": acc["doc_code"],
                "dept_key": acc["dept_key"],
                "folder": acc.get("folder", ""),
                "codes": sorted(acc["codes"]),
                "sections": acc["sections"],
                "headings": acc["headings"],
                "columns": acc["columns"],
                "entities": acc["entities"],
                "chunks_count": acc["chunks_count"],
            }
            catalog_list.append(entry)
            catalog_by_src[src] = entry

        display_codes_new = dedupe_display_codes(codes)

        with self._lock:
            was_loaded = self._loaded
            prev_display_codes = set(self.display_codes) if was_loaded else set()
            prev_display_acr = dict(self.acronym_display) if was_loaded else {}
            prev_sections = set(self.corpus_sections) if was_loaded else set()
            prev_terms = {t.lower() for t in self.display_terms} if was_loaded else set()

            new_codes_list = [c for c in display_codes_new if c not in prev_display_codes][:50]
            new_acr_list = [f"{k} → {v}" for k, v in acronym_display.items() if k not in prev_display_acr][:40]
            new_sec_list = sorted(
                {clean_display_term(s.split(">")[-1]) for s in (sections_set - prev_sections)} - {""}
            )[:25]
            new_terms_list = [t for t in terms_display if t.lower() not in prev_terms][:50]

            self.corpus_codes = codes
            self.corpus_titles = titles_list
            self.corpus_sections = sections_set
            self.corpus_phrases = phrase_set
            self.structural_phrases = structural_phrase_set
            self.corpus_unigrams = set(unigram_df.keys())
            self.corpus_idf = corpus_idf
            self.distinctive_unigrams = distinctive
            self.auto_acronyms = acronyms_all
            self.acronym_display = acronym_display
            self.display_codes = display_codes_new
            self.display_terms = terms_display
            self.unaccented_to_accented = unacc_lookup
            self.doc_catalog = catalog_list
            self._catalog_by_source = catalog_by_src
            self.total_chunks = total_chunks
            self.version += 1
            self._loaded = True
            self.last_diff = {
                "new_codes": new_codes_list,
                "new_acronyms": new_acr_list,
                "new_sections": new_sec_list,
                "new_terms": new_terms_list,
            }
            return dict(self.last_diff)

    def expand_query_with_learned_lexicon(self, query: str) -> str:
        """Tự động khôi phục dấu và bung từ viết tắt hai chiều (tự học + hành chính CPHT/MGHP/CS) cho câu truy vấn."""
        s = unicodedata.normalize("NFC", str(query or "")).strip()
        if not s:
            return ""
        with self._lock:
            acronyms = {**_ADMIN_ABBR_TO_PHRASE, **(dict(self.auto_acronyms) if self._loaded else {})}
            unacc_map = dict(self.unaccented_to_accented) if self._loaded else {}

        # 1. Khôi phục dấu cho cụm không dấu dài xuất hiện trong kho ngữ liệu
        s_low = s.lower()
        if unacc_map and _strip_accents_spaces(s_low) == re.sub(r"[^a-z0-9\s]+", " ", s_low).strip():
            # Chỉ khôi phục trên chuỗi gõ không dấu một phần hoặc toàn bộ
            for unacc_phr in sorted(unacc_map.keys(), key=len, reverse=True):
                if len(unacc_phr) >= 9 and unacc_phr in s_low:
                    acc_phr = unacc_map[unacc_phr]
                    if acc_phr not in s_low:
                        s = re.sub(rf"(?<!\w){re.escape(unacc_phr)}(?!\w)", acc_phr, s, flags=re.IGNORECASE)
                        s_low = s.lower()

        # 2. Mở rộng từ viết tắt sang cụm đầy đủ (vd: cpht -> chi phí học tập (CPHT), mghp -> miễn giảm học phí (MGHP), cs -> chính sách (CS))
        tokens = re.findall(r"[a-zà-ỹđ0-9_]+", s.lower())
        for tok in set(tokens):
            if tok in acronyms:
                full_phrase = acronyms[tok]
                if full_phrase not in s.lower():
                    s = re.sub(
                        rf"(?<!\w){re.escape(tok)}(?!\w)",
                        f"{full_phrase} ({tok.upper()})",
                        s,
                        count=1,
                        flags=re.IGNORECASE,
                    )

        # 3. Ánh xạ chiều ngược lại: cụm đầy đủ -> đính kèm từ viết tắt hành chính (CPHT / MGHP / CS) để khớp tiêu đề/văn bản chế độ
        for rx, abbr_tok, canon_phr in _ADMIN_PHRASE_TO_ABBR:
            if rx.search(s) and not re.search(rf"(?i)(?<!\w){re.escape(abbr_tok)}(?!\w)", s):
                s = rx.sub(f"{canon_phr} ({abbr_tok.upper()})", s, count=1)
        return s

    def analyze_query(self, q_lower: str) -> dict:
        with self._lock:
            if not self._loaded:
                return {
                    "matched_codes": set(),
                    "matched_phrases": [],
                    "matched_structural_phrases": [],
                    "matched_distinctive": set(),
                    "matched_title": False,
                    "anchor_strength": 0.0,
                }
            norm_q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", (q_lower or "").lower())).strip()
            q_toks = set(re.findall(r"[a-zà-ỹđ0-9_-]+", norm_q))

            matched_codes = {
                c for c in self.corpus_codes
                if c in q_toks or (("/" in c or "-" in c) and re.search(rf"(?<![\w/]){re.escape(c)}(?![\w/])", norm_q))
            }
            matched_title = any(len(t) >= 10 and t in norm_q for t in self.corpus_titles)

            q_counts, _ = self._extract_phrases_with_counts([norm_q])
            q_phrases = set(q_counts.keys())
            matched_phrases = sorted((q_phrases & self.corpus_phrases), key=len, reverse=True)
            matched_struct = sorted((q_phrases & self.structural_phrases), key=len, reverse=True)
            matched_distinctive = {
                u for u in (q_toks & self.distinctive_unigrams)
                if u not in _VN_GRAMMAR_STOPWORDS
            }

            # Ánh xạ hai chiều CPHT <-> chi phí học tập, MGHP <-> miễn giảm học phí, CS <-> chính sách trong tính điểm cổng đối soát
            admin_policy_bonus = 0.0
            catalog_blob = " ".join(
                f"{e.get('source', '')} {e.get('title', '')}".lower() for e in self.doc_catalog
            )
            for rx, abbr_tok, canon_phr in _ADMIN_PHRASE_TO_ABBR:
                q_has_concept = (abbr_tok in q_toks) or bool(rx.search(norm_q))
                if not q_has_concept:
                    continue
                corpus_has_concept = (
                    (abbr_tok in self.corpus_unigrams)
                    or (canon_phr in self.corpus_phrases)
                    or (abbr_tok in catalog_blob)
                    or (canon_phr in catalog_blob)
                )
                if corpus_has_concept:
                    admin_policy_bonus += 2.0
                    if canon_phr not in matched_phrases:
                        matched_phrases.append(canon_phr)

            anchor_strength = (
                len(matched_codes) * 3.0
                + (3.0 if matched_title else 0.0)
                + min(len(matched_struct), 3) * 2.5
                + min(len(matched_phrases), 3) * 1.5
                + min(len(matched_distinctive), 4) * 1.0
                + min(admin_policy_bonus, 4.0)
            )
            return {
                "matched_codes": matched_codes,
                "matched_phrases": matched_phrases,
                "matched_structural_phrases": matched_struct,
                "matched_distinctive": matched_distinctive,
                "matched_title": matched_title,
                "anchor_strength": anchor_strength,
            }

    def has_domain_match(self, q_lower: str) -> bool:
        info = self.analyze_query(q_lower)
        return info["anchor_strength"] >= 1.5 or bool(info["matched_codes"])

    def find_best_doc_for_text(self, text: str) -> dict | None:
        norm = re.sub(r"\s+", " ", unicodedata.normalize("NFC", (text or "").lower())).strip()
        if not norm:
            return None
        with self._lock:
            best_entry = None
            best_score = 0.0
            q_counts, _ = self._extract_phrases_with_counts([norm])
            q_phrases = set(q_counts.keys())
            for entry in self.doc_catalog:
                sc = 0.0
                for c in entry.get("codes", []):
                    if re.search(rf"\b{re.escape(c)}\b", norm):
                        sc += 8.0
                t_low = str(entry.get("title", "") or "").lower()
                if t_low and len(t_low) >= 6:
                    if t_low in norm:
                        sc += 7.0
                    else:
                        t_counts, _ = self._extract_phrases_with_counts([t_low])
                        sc += len(set(t_counts.keys()) & q_phrases) * 2.5
                for ent in entry.get("entities", []):
                    if ent.lower() in norm:
                        sc += 4.0
                if sc > best_score:
                    best_score = sc
                    best_entry = entry
            return best_entry if best_score >= 2.0 else None

    def get_snapshot_stats(self) -> dict:
        with self._lock:
            acr_list = [f"{k} → {v}" for k, v in self.acronym_display.items()]
            return {
                "loaded": self._loaded,
                "version": self.version,
                "total_chunks": self.total_chunks,
                "codes_count": len(self.display_codes),
                "titles_count": len(self.corpus_titles),
                "sections_count": len(self.corpus_sections),
                "phrases_count": len(self.corpus_phrases),
                "distinctive_count": len(self.distinctive_unigrams),
                "terms_count": len(self.display_terms),
                "acronyms_count": len(acr_list),
                "auto_acronyms_count": len(acr_list),
                "docs_count": len(self.doc_catalog),
                "sample_acronyms": acr_list[:40],
                "sample_codes": list(self.display_codes[:40]),
                "sample_terms": list(self.display_terms[:40]),
                "sample_entities": list(self.display_terms[:40]),
                "last_diff": dict(self.last_diff),
            }


def _is_global_vector_db(vector_db) -> bool:
    return vector_db is None or vector_db is _GLOBAL_VECTOR_DB


def get_corpus_lexicon(vector_db=None) -> CorpusAdaptiveLexicon:
    global _GLOBAL_CORPUS_LEXICON
    if _is_global_vector_db(vector_db):
        if _GLOBAL_CORPUS_LEXICON is None:
            _GLOBAL_CORPUS_LEXICON = CorpusAdaptiveLexicon()
        return _GLOBAL_CORPUS_LEXICON.ensure_loaded(get_vector_db())
    db_id = id(vector_db)
    lex = _LEXICON_BY_DB_ID.get(db_id)
    if lex is None:
        lex = CorpusAdaptiveLexicon()
        _LEXICON_BY_DB_ID[db_id] = lex
    return lex.ensure_loaded(vector_db)


def _expand_bm25_corpus(raw_docs: list[str], raw_metas: list[dict], departments: dict, auto_acronyms: dict | None = None):
    docs = []
    tokenized_docs = []
    unigram_sets = []
    meta_unigram_sets = []
    meta_bigram_sets = []
    doc_key_to_idx = {}
    page_map = {}
    section_map = {}
    df_counts = {}

    for text, meta in zip(raw_docs, raw_metas):
        if not text or not text.strip():
            continue
        meta_copy = dict(meta or {})
        src_name = os.path.basename(str(meta_copy.get("source", ""))).lower()
        doc = Document(page_content=text, metadata=meta_copy)
        ensure_doc_department_metadata(doc, departments)
        try:
            page_num = int(doc.metadata.get("page", 1))
        except Exception:
            page_num = 1
        sec_str = str(doc.metadata.get("section", "") or "").strip()

        idx = len(docs)
        docs.append(doc)

        tokens = tokenize_vietnamese_for_bm25(text, include_bigrams=True, auto_acronyms=auto_acronyms)
        tokenized_docs.append(tokens)

        u_set = set(tokenize_vietnamese_for_bm25(text, include_bigrams=False, auto_acronyms=auto_acronyms))
        unigram_sets.append(u_set)

        body_without_prefix = re.sub(r"^\[Tài liệu:[^\]]+\]\s*", "", text.strip())
        df_u_set = set(tokenize_vietnamese_for_bm25(body_without_prefix or text, include_bigrams=False, auto_acronyms=auto_acronyms))
        for u in df_u_set:
            df_counts[u] = df_counts.get(u, 0) + 1

        src_base = os.path.splitext(src_name)[0].replace("_", " ")
        meta_str = f"{doc.metadata.get('title', '')} {doc.metadata.get('doc_code', '')} {sec_str} {src_base}"
        meta_all = set(tokenize_vietnamese_for_bm25(meta_str, include_bigrams=True, auto_acronyms=auto_acronyms))
        meta_unigram_sets.append({t for t in meta_all if "_" not in t})
        meta_bigram_sets.append({t for t in meta_all if "_" in t})

        doc_key = (src_name, page_num, text.strip())
        doc_key_to_idx.setdefault(doc_key, idx)
        page_map.setdefault((src_name, page_num), []).append(idx)
        section_map.setdefault((src_name, sec_str), []).append(idx)

    total_docs = max(len(docs), 1)
    raw_idf = {}
    for term, df in df_counts.items():
        val = math.log((total_docs - df + 0.5) / (df + 0.5))
        raw_idf[term] = max(0.30, val)

    bm25 = BM25Okapi(tokenized_docs) if tokenized_docs else None
    return {
        "docs": docs,
        "tokenized_docs": tokenized_docs,
        "unigram_sets": unigram_sets,
        "meta_unigram_sets": meta_unigram_sets,
        "meta_bigram_sets": meta_bigram_sets,
        "bm25": bm25,
        "raw_idf": raw_idf,
        "page_map": page_map,
        "section_map": section_map,
        "doc_key_to_idx": doc_key_to_idx,
        "total_docs": total_docs,
    }


def get_bm25_index(vector_db=None):
    global _GLOBAL_BM25_DATA
    if _is_global_vector_db(vector_db):
        if _GLOBAL_BM25_DATA is not None:
            return _GLOBAL_BM25_DATA
        vdb = get_vector_db()
        lex = get_corpus_lexicon(vdb)
        data = vdb.get(include=["documents", "metadatas"])
        raw_docs = data.get("documents", []) or []
        raw_metas = data.get("metadatas", []) or []
        departments = load_departments_config()
        _GLOBAL_BM25_DATA = _expand_bm25_corpus(raw_docs, raw_metas, departments, auto_acronyms=lex.auto_acronyms)
        return _GLOBAL_BM25_DATA

    db_id = id(vector_db)
    cached = _BM25_BY_DB_ID.get(db_id)
    if cached is not None:
        return cached
    lex = get_corpus_lexicon(vector_db)
    data = vector_db.get(include=["documents", "metadatas"])
    raw_docs = data.get("documents", []) or []
    raw_metas = data.get("metadatas", []) or []
    departments = load_departments_config()
    bm25_built = _expand_bm25_corpus(raw_docs, raw_metas, departments, auto_acronyms=lex.auto_acronyms)
    _BM25_BY_DB_ID[db_id] = bm25_built
    return bm25_built


def _on_kb_changed(vector_db, sync_result: dict) -> dict:
    """Làm mới Lexicon trước rồi dựng lại BM25 với từ viết tắt mới học và xóa sạch SemanticAnswerCache."""
    global _GLOBAL_BM25_DATA
    if _GLOBAL_SEMANTIC_CACHE is not None:
        try:
            _GLOBAL_SEMANTIC_CACHE.clear()
        except Exception:
            pass
    with _QUERY_VEC_LOCK:
        _QUERY_VEC_CACHE.clear()

    if _is_global_vector_db(vector_db):
        vdb = vector_db or get_vector_db()
        diff = get_corpus_lexicon().refresh_from_vector_db(vdb)
        _GLOBAL_BM25_DATA = None
        get_bm25_index()
        return diff
    else:
        db_id = id(vector_db)
        diff = get_corpus_lexicon(vector_db).refresh_from_vector_db(vector_db)
        _BM25_BY_DB_ID.pop(db_id, None)
        get_bm25_index(vector_db)
        return diff


register_kb_change_listener(_on_kb_changed)


def get_data_dir_signature(data_dir: str = DATA_PATH) -> tuple:
    """Chữ ký thư mục data/ quét đệ quy (đường dẫn tương đối + mtime + dung lượng) để phát hiện nạp/xóa/di chuyển tệp."""
    if not os.path.isdir(data_dir):
        return ()
    sig_items = []
    try:
        for root, dirs, files in os.walk(data_dir):
            dirs[:] = [d for d in dirs if not d.startswith((".", "__", "~$"))]
            for fname in files:
                if fname.startswith(("~$", ".", "__")):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext in TEMP_SKIP_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
                    continue
                full_path = os.path.join(root, fname)
                try:
                    st_res = os.stat(full_path)
                except OSError:
                    continue
                rel = os.path.relpath(full_path, data_dir).replace("\\", "/")
                sig_items.append((rel, round(st_res.st_mtime, 2), st_res.st_size))
    except Exception:
        return ()
    sig_items.sort()
    return tuple(sig_items)


def refresh_all_indexes_after_rebuild(vector_db=None) -> dict:
    """Làm mới toàn cục kết nối VectorDB, CorpusAdaptiveLexicon, BM25 và xóa SemanticAnswerCache."""
    global _GLOBAL_VECTOR_DB, _GLOBAL_BM25_DATA, _LAST_DATA_DIR_SIGNATURE
    with _AUTO_SYNC_LOCK:
        if vector_db is not None:
            _GLOBAL_VECTOR_DB = vector_db
        else:
            _GLOBAL_VECTOR_DB = None
            try:
                get_vector_db.clear()
            except Exception:
                pass
            _GLOBAL_VECTOR_DB = get_vector_db()
        if _GLOBAL_CHAIN is not None:
            _GLOBAL_CHAIN.vector_db = _GLOBAL_VECTOR_DB
        diff = _on_kb_changed(_GLOBAL_VECTOR_DB, {"changed": True})
        _LAST_DATA_DIR_SIGNATURE = get_data_dir_signature(DATA_PATH)
        return diff


def auto_sync_knowledge_base(force: bool = False) -> dict:
    global _LAST_DATA_DIR_SIGNATURE
    current_sig = get_data_dir_signature(DATA_PATH)
    if not force and _LAST_DATA_DIR_SIGNATURE == current_sig:
        return {"changed": False, "added": [], "updated": [], "deleted": []}

    with _AUTO_SYNC_LOCK:
        current_sig = get_data_dir_signature(DATA_PATH)
        if not force and _LAST_DATA_DIR_SIGNATURE == current_sig:
            return {"changed": False, "added": [], "updated": [], "deleted": []}
        vector_db = get_vector_db()
        sync_res = sync_knowledge_base_from_data_dir(vector_db=vector_db)
        if not sync_res.get("skipped"):
            _LAST_DATA_DIR_SIGNATURE = current_sig
        if sync_res.get("changed"):
            print(f"[AUTO-SYNC] Đồng bộ hoàn tất: {sync_res.get('added')} / {sync_res.get('updated')} / {sync_res.get('deleted')}")
        return sync_res


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", _strip_accents_spaces(a))) - {"la", "bao", "nhieu", "nhu", "the", "nao", "gi", "cua", "theo", "trong"}
    tb = set(re.findall(r"[a-z0-9]+", _strip_accents_spaces(b))) - {"la", "bao", "nhieu", "nhu", "the", "nao", "gi", "cua", "theo", "trong"}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta | tb), 1)


_GENERIC_HEADING_TOPICS = frozenset({
    "phạm vi áp dụng",
    "đối tượng áp dụng",
    "phạm vi và đối tượng áp dụng",
    "phạm vi điều chỉnh và đối tượng áp dụng",
    "quy định chung",
    "mục tiêu",
    "mục tiêu của học phần",
    "nhiệm vụ của sinh viên",
    "chuẩn đầu ra của học phần",
    "phương pháp giảng dạy và học tập",
    "phương pháp học tập",
    "phương pháp kiểm tra đánh giá",
    "thiết bị và tài liệu học tập",
    "kế hoạch thực hiện",
    "yêu cầu khác về học phần",
    "điều kiện tham gia học tập học phần",
    "tài liệu tham khảo",
    "sách, giáo trình chính",
    "sách tham khảo",
    "nguyên tắc chung",
    "quyền và nghĩa vụ",
    "tổ chức thực hiện",
    "mục đích",
    "nội dung",
})

_PROCESS_TOPIC_KWS = (
    "quy trình", "thủ tục", "hồ sơ", "đăng ký", "hoàn trả", "cấp phát",
    "thực hiện", "nộp", "xét duyệt", "trình tự", "công nhận", "báo cáo",
)
_TABLE_METRIC_KWS = (
    "học phí", "đơn giá", "chỉ tiêu", "tổ hợp", "ngưỡng điểm", "điểm chuẩn",
    "học bạ", "mức hỗ trợ", "mức hưởng", "tín chỉ", "chuẩn đầu ra", "thang điểm",
    "phương pháp kiểm tra", "ngành", "hệ số", "mức 1", "mức 2", "mức 3", "mức 4",
    "điểm rèn luyện", "ngày ctxh", "trợ cấp", "miễn, giảm", "miễn giảm",
)


def _strip_doc_title_prefix(title: str) -> str:
    s = unicodedata.normalize("NFC", str(title or "")).strip()
    s = re.sub(
        r"^(?:Quyết\s+định\s+(?:về\s+việc\s+)?(?:ban\s+hành\s+)?|Thông\s+báo\s+|Đề\s+cương\s+(?:chi\s+tiết\s+)?(?:học\s+phần\s*)?:?\s*)",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip(" :.-–—")
    if is_administrative_boilerplate(s):
        return ""
    return shorten_topic_naturally(s, max_len=44) or ""


def shorten_topic_naturally(raw_topic: str, max_len: int = 68) -> str:
    """Làm sạch và rút gọn tên đề mục tại dấu phân cách tự nhiên (:, ;, -, (), không cắt ngang giữa từ."""
    cleaned = clean_display_term(raw_topic)
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    for sep in (":", ";", " - ", " – ", " — ", " ("):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip(" -–—.,;:(")
            if 8 <= len(head) <= max_len:
                words = head.split()
                if len(words) >= 2 and words[-1].lower() not in _VN_GRAMMAR_STOPWORDS:
                    return head
    return ""


def _format_topic_phrase_in_sentence(topic: str) -> str:
    """Giữ nguyên chữ hoa nếu đầu cụm là từ viết tắt / tên riêng tiếng Việt nhiều từ; ngược lại hạ thường đầu cụm."""
    words = topic.split()
    if not words:
        return topic
    w0 = words[0]
    if w0.isupper() and len(w0) >= 2:
        return topic
    if len(words) >= 2 and all(w[0].isupper() for w in words[:2] if w and w[0].isalpha()):
        # Tên ngành / tên môn học / địa danh viết hoa từng từ -> giữ nguyên cho đẹp tự nhiên
        if w0.lower() not in {"quy", "điều", "các", "mục", "phạm", "đối", "thủ", "nguyên", "trách", "quyền"}:
            return topic
    return w0[0].lower() + topic[1:]


def _classify_topic_kind(topic_low: str, hint_low: str = "") -> str:
    combined = f"{topic_low} {hint_low}"
    if any(kw in combined for kw in _PROCESS_TOPIC_KWS):
        return "process"
    if any(kw in combined for kw in _TABLE_METRIC_KWS):
        return "table_metric"
    return "policy"


def synthesize_natural_question(
    raw_topic: str,
    doc_title: str = "",
    semantic_hint: str = "",
    variant: int = 0,
) -> tuple[str, str] | None:
    """Chuyển đổi tên đề mục/ngành sạch thành cặp (label, query) hoàn chỉnh câu và kết thúc bằng dấu '?'."""
    topic = shorten_topic_naturally(raw_topic, max_len=66)
    if not topic:
        return None
    if ":" in topic or any(qch in topic for qch in ('"', "“", "”")):
        return None
    if is_administrative_boilerplate(topic) or re.match(r"^Ban\s+hành\b", topic, re.IGNORECASE):
        return None

    topic_low = topic.lower()
    if re.search(r":\s*(?:\d+|[a-zà-ỹđ\s]{1,25})$", topic_low):
        return None
    doc_subj = _strip_doc_title_prefix(doc_title)
    _SKIP_ALWAYS_META = {"giải thích từ ngữ", "biểu mẫu áp dụng", "biễu mẫu áp dụng", "tài liệu viện dẫn", "tài liệu viện dẫn: iso"}
    _SKIP_BARE_META_TOPICS = {
        "mục đích", "mục đích của quy định", "tài liệu tham khảo",
        "kiến thức", "kỹ năng", "nội dung", "mức độ tự chủ và trách nhiệm",
        "phạm vi",
    }
    if topic_low in _SKIP_ALWAYS_META:
        return None
    if topic_low in _SKIP_BARE_META_TOPICS:
        if not doc_subj or len(f"{topic} của {doc_subj}") > 68:
            return None
        topic = f"{topic} của {doc_subj}"
        topic_low = topic.lower()
    elif topic_low in _GENERIC_HEADING_TOPICS:
        if not doc_subj or doc_subj.lower() in topic_low:
            return None
        candidate_with_ctx = f"{topic} ({doc_subj})"
        if len(candidate_with_ctx) > 68:
            return None
        topic = candidate_with_ctx
        topic_low = topic.lower()

    t_body = _format_topic_phrase_in_sentence(topic)
    kind = _classify_topic_kind(topic_low, semantic_hint.lower())

    if kind == "process":
        templates = (
            f"Quy trình và thủ tục thực hiện {t_body} gồm những bước nào?",
            f"Hồ sơ và trình tự thực hiện {t_body} được quy định ra sao?",
        )
    elif kind == "table_metric":
        templates = (
            f"Thông tin cụ thể về {t_body} được áp dụng ra sao?",
            f"Mức áp dụng và chi tiết về {t_body} được quy định như thế nào?",
        )
    else:
        templates = (
            f"Chi tiết về {t_body} được quy định như thế nào?",
            f"Điều kiện và đối tượng áp dụng của {t_body} là gì?",
        )

    q_full = re.sub(r"\s+", " ", templates[variant % len(templates)]).strip()
    if not q_full.endswith("?") or len(q_full) < 18 or len(q_full) > 108:
        return None
    return (q_full, q_full)


def _is_valid_question_pair(label: str, query: str) -> bool:
    lbl = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(label or ""))).strip()
    q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(query or ""))).strip()
    if not lbl or not q:
        return False
    if "[" in lbl or "]" in lbl or "…" in lbl or "..." in lbl:
        return False
    if not lbl.endswith("?") or not q.endswith("?"):
        return False
    if len(lbl) < 16 or len(lbl) > 110 or len(q) < 18:
        return False
    if is_administrative_boilerplate(lbl) or is_administrative_boilerplate(q):
        return False
    return True


def _deduplicate_followup_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Khử trùng lặp nghiêm ngặt và đảm bảo mọi nút gợi ý luôn trọn câu, kết thúc bằng dấu '?'."""
    cleaned_out: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    seen_queries: set[str] = set()

    for raw_lbl, raw_q in pairs:
        lbl = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw_lbl or ""))).strip()
        q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw_q or ""))).strip()
        if not _is_valid_question_pair(lbl, q):
            continue
        lbl_norm = _strip_accents_spaces(lbl)
        q_norm = _strip_accents_spaces(q)
        if lbl_norm in seen_labels or q_norm in seen_queries:
            continue
        if any(_jaccard_tokens(lbl, existing_l) >= 0.65 or _jaccard_tokens(q, existing_q) >= 0.70 for existing_l, existing_q in cleaned_out):
            continue
        seen_labels.add(lbl_norm)
        seen_queries.add(q_norm)
        cleaned_out.append((lbl, q))
    return cleaned_out


def build_corpus_welcome_questions(vector_db=None) -> list[dict[str, str]]:
    """Sinh bộ câu hỏi gợi ý ban đầu hoàn chỉnh câu 100% từ kho văn bản hiện có (Zero-Touch)."""
    lexicon = get_corpus_lexicon(vector_db)
    if not lexicon.is_loaded():
        lexicon.ensure_loaded(vector_db)
    with lexicon._lock:
        catalog_docs = list(lexicon.doc_catalog)

    per_doc_pools: list[list[dict[str, str]]] = []
    for doc_idx, d in enumerate(catalog_docs):
        d_title = str(d.get("title") or "").strip()
        d_folder = str(d.get("folder") or "").strip()
        ents = [e for e in (d.get("entities") or []) if clean_display_term(e)]
        cols = [c.lower() for c in (d.get("columns") or [])]
        secs = list(d.get("sections") or [])
        doc_cands: list[tuple[str, str]] = []

        if ents and any("học phí" in c or "đơn giá" in c for c in cols):
            pick_e = next((e for e in ents if "công nghệ thông tin" in e.lower()), ents[0])
            ent_short = shorten_topic_naturally(pick_e, max_len=36)
            if ent_short:
                doc_cands.append((
                    f"Học phí năm đầu ngành {ent_short} là bao nhiêu?",
                    f"Học phí năm đầu tiên ngành {pick_e} là bao nhiêu?",
                ))
        if ents and any("tổ hợp" in c for c in cols):
            pick_e = next((e for e in ents if "công nghệ thông tin" in e.lower()), ents[min(1, len(ents) - 1)])
            ent_short = shorten_topic_naturally(pick_e, max_len=36)
            if ent_short:
                doc_cands.append((
                    f"Ngành {ent_short} xét tuyển những tổ hợp môn nào?",
                    f"Ngành {pick_e} xét tuyển những tổ hợp môn nào và ngưỡng điểm xét học bạ là bao nhiêu?",
                ))

        for s_idx, sec in enumerate(secs):
            if len(doc_cands) >= 6:
                break
            leaf = sec.split(">")[-1].strip()
            pair = synthesize_natural_question(leaf, doc_title=d_title, variant=doc_idx + s_idx)
            if pair:
                doc_cands.append(pair)

        clean_dt = _strip_doc_title_prefix(d_title)
        if clean_dt and len(clean_dt) >= 12:
            pair_doc = synthesize_natural_question(clean_dt, doc_title=d_title, variant=doc_idx)
            if pair_doc:
                doc_cands.append(pair_doc)

        deduped = _deduplicate_followup_pairs(doc_cands)
        if deduped:
            per_doc_pools.append([
                {"label": lbl, "query": q, "source": str(d.get("source") or ""), "folder": d_folder}
                for lbl, q in deduped
            ])

    # Xoay vòng qua từng tài liệu để mọi thư mục đều có cơ hội góp mặt
    merged: list[dict[str, str]] = []
    seen_q: set[str] = set()
    max_depth = max((len(p) for p in per_doc_pools), default=0)
    for depth in range(max_depth):
        for pool in per_doc_pools:
            if depth >= len(pool):
                continue
            item = pool[depth]
            qn = _strip_accents_spaces(item["query"])
            if qn in seen_q:
                continue
            if any(_jaccard_tokens(item["query"], ex["query"]) >= 0.70 for ex in merged):
                continue
            seen_q.add(qn)
            merged.append(item)
    return merged


def build_adaptive_followup_pool(
    config: dict,
    query_or_content: str,
    sources: list | None = None,
    assistant_reply: str = "",
    vector_db=None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Sinh gợi ý câu hỏi nối tiếp tự nhiên, trọn câu kết thúc bằng dấu '?' từ đề mục [Mục: ...]
    và thực thể trong ngữ cảnh vừa truy xuất.
    """
    q_text = (query_or_content or "").lower()
    doc_title = ""
    doc_source = ""
    doc_section = ""

    if sources and isinstance(sources, list):
        src0 = sources[0]
        if isinstance(src0, dict):
            doc_title = str(src0.get("title") or src0.get("short_title") or "").strip()
            doc_source = str(src0.get("source") or src0.get("file") or "").strip()
            doc_section = str(src0.get("section") or src0.get("article") or "").strip()
        else:
            meta = getattr(src0, "metadata", {}) or {}
            doc_title = str(meta.get("title") or "").strip()
            doc_source = str(meta.get("source") or "").strip()
            doc_section = str(meta.get("section") or "").strip()

    lexicon = get_corpus_lexicon(vector_db)
    matched_doc = None
    with lexicon._lock:
        if doc_source and doc_source in lexicon._catalog_by_source:
            matched_doc = lexicon._catalog_by_source[doc_source]
        elif doc_title:
            matched_doc = next((e for e in lexicon.doc_catalog if e.get("title", "").lower() == doc_title.lower()), None)
    if matched_doc is None:
        matched_doc = lexicon.find_best_doc_for_text(f"{doc_title} {query_or_content}")

    dynamic_primary: list[tuple[str, str]] = []
    if matched_doc:
        d_title = str(matched_doc.get("title") or doc_title or doc_source).strip()
        entities = [e for e in (matched_doc.get("entities") or []) if clean_display_term(e)]
        columns = [c.lower() for c in (matched_doc.get("columns") or [])]
        sections = matched_doc.get("sections") or []

        active_entity = next((ent for ent in entities if ent.lower() in q_text), "")
        other_entity = next((ent for ent in entities if ent.lower() not in q_text), "")

        has_tuition_col = any("học phí" in c or "đơn giá" in c for c in columns)
        has_combo_col = any("tổ hợp" in c for c in columns)

        if active_entity:
            ent_short = shorten_topic_naturally(active_entity, max_len=36) or active_entity
            if has_combo_col and "tổ hợp" not in q_text:
                dynamic_primary.append((
                    f"Ngành {ent_short} xét tuyển những tổ hợp môn nào?",
                    f"Ngành {active_entity} xét tuyển những tổ hợp môn nào?",
                ))
            if has_tuition_col and "học phí" not in q_text and "đơn giá" not in q_text:
                dynamic_primary.append((
                    f"Học phí năm đầu ngành {ent_short} là bao nhiêu?",
                    f"Học phí năm đầu tiên ngành {active_entity} là bao nhiêu?",
                ))
            if "học bạ" not in q_text and any("phương thức" in s.lower() or "tuyển sinh" in s.lower() for s in sections):
                dynamic_primary.append((
                    "Ngưỡng điểm xét học bạ và thi THPT là bao nhiêu?",
                    "Ngưỡng điểm xét học bạ và xét điểm thi tốt nghiệp THPT là bao nhiêu?",
                ))
            if "điểm cộng" not in q_text and any("tuyển sinh" in s.lower() for s in sections):
                dynamic_primary.append((
                    "Chính sách cộng điểm ưu tiên xét tuyển ra sao?",
                    "Chính sách cộng điểm khuyến khích và ưu tiên khi xét tuyển được quy định như thế nào?",
                ))

        if other_entity and len(dynamic_primary) < 4:
            o_short = shorten_topic_naturally(other_entity, max_len=34) or other_entity
            if has_tuition_col:
                dynamic_primary.append((
                    f"Học phí và tổ hợp ngành {o_short} ra sao?",
                    f"Ngành {other_entity} xét tuyển tổ hợp nào và học phí học kỳ đầu là bao nhiêu?",
                ))

        # Gợi ý từ các mục [Mục: ...] khác của cùng tài liệu chưa được hỏi, chuyển hóa trọn câu
        for s_idx, sec in enumerate(sections):
            if len(dynamic_primary) >= 6:
                break
            sec_leaf = sec.split(">")[-1].strip()
            sec_clean = clean_display_term(sec_leaf)
            if not sec_clean or sec_clean.lower() in q_text or (doc_section and sec == doc_section):
                continue
            pair = synthesize_natural_question(sec_leaf, doc_title=d_title, variant=s_idx)
            if pair:
                dynamic_primary.append(pair)

    # Gợi ý dự phòng từ các tài liệu hiện có trong kho và prompts.json (chỉ giữ mục đang có tài liệu trong kho)
    secondary_candidates: list[tuple[str, str]] = []
    with lexicon._lock:
        other_docs = [d for d in lexicon.doc_catalog if not matched_doc or d.get("source") != matched_doc.get("source")]
    for d_idx, od in enumerate(other_docs[:6]):
        ot = str(od.get("title") or od.get("source") or "").strip()
        o_secs = od.get("sections") or []
        added_from_doc = False
        for s_idx, osec in enumerate(o_secs[:3]):
            pair = synthesize_natural_question(osec.split(">")[-1].strip(), doc_title=ot, variant=d_idx + s_idx)
            if pair and osec.split(">")[-1].strip().lower() not in q_text:
                secondary_candidates.append(pair)
                added_from_doc = True
                break
        if not added_from_doc:
            ot_short = _strip_doc_title_prefix(ot)
            if ot_short and ot_short.lower() not in q_text:
                pair_doc = synthesize_natural_question(ot_short, doc_title=ot, variant=d_idx)
                if pair_doc:
                    secondary_candidates.append(pair_doc)

    if lexicon.is_loaded():
        for p in (config or {}).get("initial_prompts", []):
            if isinstance(p, dict) and p.get("query") and lexicon.has_domain_match(str(p["query"]).lower()):
                q_str = str(p["query"]).strip()
                lbl_str = str(p.get("label") or q_str).lstrip("◈ ").strip()
                if not lbl_str.endswith("?"):
                    lbl_str = q_str
                secondary_candidates.append((lbl_str if len(lbl_str) <= 100 else q_str, q_str))
        for cdata in ((config or {}).get("categories") or {}).values():
            for p in (cdata or {}).get("prompts", []):
                if isinstance(p, dict) and p.get("query") and lexicon.has_domain_match(str(p["query"]).lower()):
                    q_str = str(p["query"]).strip()
                    lbl_str = str(p.get("label") or q_str).lstrip("◈ ").strip()
                    if not lbl_str.endswith("?"):
                        lbl_str = q_str
                    secondary_candidates.append((lbl_str if len(lbl_str) <= 100 else q_str, q_str))

    dedup_primary = _deduplicate_followup_pairs(dynamic_primary)
    dedup_secondary = _deduplicate_followup_pairs(secondary_candidates)
    return dedup_primary, dedup_secondary


# =======================================================
# QUẢN LÝ CẤU HÌNH MODEL AI ĐỘNG (PERSISTENT JSON)
# =======================================================
def load_model_config() -> dict:
    with _MODEL_CFG_LOCK:
        if MODEL_CONFIG_PATH.exists():
            try:
                data = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
                active = str(data.get("active_model", "")).strip()
                fallback_k = get_default_top_k_for_model(active)
                raw_k = data.get("top_k", fallback_k)
                try:
                    top_k_val = max(1, min(20, int(raw_k)))
                except (TypeError, ValueError):
                    top_k_val = fallback_k
                if active in SUPPORTED_MODEL_IDS:
                    data["top_k"] = top_k_val
                    return data
            except Exception:
                pass
        default_cfg = {
            "active_model": DEFAULT_ACTIVE_MODEL,
            "top_k": get_default_top_k_for_model(DEFAULT_ACTIVE_MODEL),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            MODEL_CONFIG_PATH.write_text(json.dumps(default_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return default_cfg


def get_active_model_id() -> str:
    return str(load_model_config().get("active_model") or DEFAULT_ACTIVE_MODEL)


def get_active_top_k() -> int:
    cfg = load_model_config()
    active = str(cfg.get("active_model") or DEFAULT_ACTIVE_MODEL)
    fallback_k = get_default_top_k_for_model(active)
    try:
        return max(1, min(20, int(cfg.get("top_k", fallback_k))))
    except (TypeError, ValueError):
        return fallback_k


def set_active_top_k(top_k: int) -> dict:
    try:
        clamped_k = max(1, min(20, int(top_k)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Tham số Top-K phải là số nguyên từ 1 đến 20.") from exc
    with _MODEL_CFG_LOCK:
        cur = load_model_config()
        cfg = {
            "active_model": cur.get("active_model") or DEFAULT_ACTIVE_MODEL,
            "top_k": clamped_k,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        MODEL_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return get_supported_models_info()


def get_supported_models_info() -> dict:
    active = get_active_model_id()
    top_k = get_active_top_k()
    return {
        "active_model": active,
        "top_k": top_k,
        "default_top_k": get_default_top_k_for_model(active),
        "model_topk_profiles": MODEL_TOPK_PROFILES,
        "models": [
            {**m, "active": m["id"] == active}
            for m in SUPPORTED_AI_MODELS
        ],
        "embedding_model": {
            "id": EMBEDDING_MODEL_NAME,
            "name": "vietnamese-bi-encoder",
            "full_name": EMBEDDING_MODEL_NAME,
            "dimension": 768,
            "metric": "Cosine Similarity (L2-normalized)",
            "loaded": _GLOBAL_EMBEDDINGS is not None,
        },
        "vector_db": {
            "engine": "ChromaDB",
            "persist_directory": str(DB_PATH),
            "space": "cosine",
            "top_k": top_k,
        },
    }


def set_active_model_id(model_id: str, top_k: int | None = None) -> dict:
    clean_id = str(model_id or "").strip()
    if clean_id not in SUPPORTED_MODEL_IDS:
        raise ValueError(f"Model không hợp lệ: {clean_id}. Hỗ trợ: {', '.join(SUPPORTED_MODEL_IDS)}")
    # Nếu request không truyền kèm top_k tùy chỉnh -> tự động áp dụng đúng Top-K mặc định của model vừa chọn
    next_k = get_default_top_k_for_model(clean_id) if top_k is None else max(1, min(20, int(top_k)))
    cfg = {
        "active_model": clean_id,
        "top_k": next_k,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with _MODEL_CFG_LOCK:
        MODEL_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Cập nhật tức thì ưu tiên model trên RotatingResilientLLM đang chạy
    with _GROQ_STATE_LOCK:
        _DEAD_GROQ_MODELS.discard(clean_id)
        _COOLDOWN_GROQ_MODELS.pop(clean_id, None)

    if _GLOBAL_CHAIN is not None and hasattr(_GLOBAL_CHAIN, "llm") and hasattr(_GLOBAL_CHAIN.llm, "set_active_model"):
        _GLOBAL_CHAIN.llm.set_active_model(clean_id)
    if _GLOBAL_LLM is not None and hasattr(_GLOBAL_LLM, "set_active_model"):
        _GLOBAL_LLM.set_active_model(clean_id)

    return get_supported_models_info()


def _parse_keys_value(raw_val) -> list[str]:
    if not raw_val:
        return []
    if isinstance(raw_val, (list, tuple, set)):
        items = []
        for item in raw_val:
            items.extend(str(item).replace("\n", ",").split(","))
    else:
        items = str(raw_val).replace("\n", ",").split(",")
    cleaned = []
    for k in items:
        ks = k.strip().strip('"').strip("'")
        if ks and ks not in cleaned:
            cleaned.append(ks)
    return cleaned


def _load_secrets_toml_fallback() -> dict:
    global _TOML_SECRETS_CACHE
    if _TOML_SECRETS_CACHE is not None:
        return _TOML_SECRETS_CACHE
    secrets_path = BASE_DIR / ".streamlit" / "secrets.toml"
    if tomllib is not None and secrets_path.exists():
        try:
            with open(secrets_path, "rb") as f:
                _TOML_SECRETS_CACHE = tomllib.load(f)
                return _TOML_SECRETS_CACHE
        except Exception:
            pass
    _TOML_SECRETS_CACHE = {}
    return _TOML_SECRETS_CACHE


def get_all_google_api_keys() -> list[str]:
    raw_keys = []
    for env_name in ("GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        val = os.getenv(env_name)
        if val:
            raw_keys.extend(_parse_keys_value(val))
    toml_data = _load_secrets_toml_fallback()
    for k_name in ("GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        if k_name in toml_data:
            raw_keys.extend(_parse_keys_value(toml_data[k_name]))
    valid = []
    for k in raw_keys:
        if k.startswith("AIzaSy") and len(k) >= 30 and k not in valid:
            valid.append(k)
    return valid


def get_all_groq_api_keys() -> list[str]:
    raw_keys = []
    for env_name in ("GROQ_API_KEYS", "GROQ_API_KEY"):
        val = os.getenv(env_name)
        if val:
            raw_keys.extend(_parse_keys_value(val))
    toml_data = _load_secrets_toml_fallback()
    for k_name in ("GROQ_API_KEYS", "GROQ_API_KEY"):
        if k_name in toml_data:
            raw_keys.extend(_parse_keys_value(toml_data[k_name]))
    valid = []
    for k in raw_keys:
        if k.startswith("gsk_") and len(k) >= 20 and k not in valid:
            valid.append(k)
    return valid


def get_groq_api_key() -> str | None:
    global _CURRENT_GROQ_KEY_INDEX
    keys = get_all_groq_api_keys()
    if not keys:
        return None
    with _GROQ_STATE_LOCK:
        idx = _CURRENT_GROQ_KEY_INDEX % len(keys)
        _CURRENT_GROQ_KEY_INDEX = (_CURRENT_GROQ_KEY_INDEX + 1) % len(keys)
    return keys[idx]


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    """Singleton vietnamese-bi-encoder giữ nóng trong RAM, dùng chung với ingest.py (nhúng theo lô batch_size=32)."""
    global _GLOBAL_EMBEDDINGS
    if _GLOBAL_EMBEDDINGS is not None:
        return _GLOBAL_EMBEDDINGS
    _GLOBAL_EMBEDDINGS = get_ingest_embedding_model()
    set_shared_embedding_model(_GLOBAL_EMBEDDINGS)
    return _GLOBAL_EMBEDDINGS


@st.cache_resource(show_spinner=False)
def get_vector_db():
    global _GLOBAL_VECTOR_DB
    if _GLOBAL_VECTOR_DB is not None:
        return _GLOBAL_VECTOR_DB
    _GLOBAL_VECTOR_DB = Chroma(
        persist_directory=DB_PATH,
        embedding_function=get_embedding_model(),
        collection_metadata={"hnsw:space": "cosine"},
    )
    return _GLOBAL_VECTOR_DB


# =======================================================
# SEMANTIC ANSWER CACHE (COSINE >= 0.95 + ENTITY/NUM GUARD)
# =======================================================
_SEMANTIC_CACHE_NUMERIC_CODE_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)*%?|[a-z]{1,5}\d{2,6}(?:_[a-z0-9]{1,5})?|\d{7}(?:_[a-z0-9]{1,5})?)\b",
    re.IGNORECASE,
)
_SEMANTIC_POLARITY_TERMS = ("không", "chưa", "dưới", "trên", "hơn", "tối thiểu", "tối đa", "cấm", "bị")
_SEMANTIC_POLARITY_PATTERNS = tuple(
    (term, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE))
    for term in _SEMANTIC_POLARITY_TERMS
)


def _resolve_existing_embedding_model(chain=None):
    if chain is not None:
        vdb = getattr(chain, "vector_db", None)
        emb = getattr(vdb, "_embedding_function", None) if vdb is not None else None
        if emb is not None:
            return emb
    if _GLOBAL_EMBEDDINGS is not None:
        return _GLOBAL_EMBEDDINGS
    return get_embedding_model()


def extract_numeric_and_code_tokens(query: str) -> tuple:
    norm = unicodedata.normalize("NFC", (query or "")).lower()
    tokens = [tok.replace(",", ".").strip() for tok in _SEMANTIC_CACHE_NUMERIC_CODE_RE.findall(norm) if tok.strip()]
    return tuple(sorted(tokens))


def extract_polarity_signature(query: str) -> tuple:
    norm = unicodedata.normalize("NFC", normalize_chat_slang(query or "")).lower()
    found = []
    for term, pat in _SEMANTIC_POLARITY_PATTERNS:
        matches = pat.findall(norm)
        if matches:
            found.append((term, len(matches)))
    return tuple(found)


def _l2_normalize_vec(vec_raw) -> np.ndarray:
    vec = np.asarray(vec_raw, dtype=np.float32).reshape(-1)
    norm_val = float(np.linalg.norm(vec))
    if norm_val > 1e-12 and abs(norm_val - 1.0) > 1e-4:
        vec = vec / norm_val
    return vec


def encode_queries_l2_batch(texts: list, chain=None) -> list:
    keys = [unicodedata.normalize("NFC", (t or "")).strip() for t in texts]
    results = [None] * len(keys)
    missing_indices = []
    missing_keys = []

    with _QUERY_VEC_LOCK:
        for idx, key in enumerate(keys):
            if not key:
                results[idx] = np.zeros(1, dtype=np.float32)
                continue
            cached_vec = _QUERY_VEC_CACHE.get(key)
            if cached_vec is not None:
                _QUERY_VEC_CACHE.move_to_end(key)
                results[idx] = cached_vec
            else:
                missing_indices.append(idx)
                missing_keys.append(key)

    if not missing_keys:
        return results

    emb_model = _resolve_existing_embedding_model(chain=chain)
    st_client = getattr(emb_model, "_client", None) or getattr(emb_model, "client", None)
    if st_client is not None:
        with torch.inference_mode():
            vecs_raw = st_client.encode(
                missing_keys,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
                batch_size=len(missing_keys),
            )
        encoded = [_l2_normalize_vec(v) for v in vecs_raw]
    else:
        encoded = [_l2_normalize_vec(emb_model.embed_query(k)) for k in missing_keys]

    with _QUERY_VEC_LOCK:
        for idx, key, vec in zip(missing_indices, missing_keys, encoded):
            results[idx] = vec
            _QUERY_VEC_CACHE[key] = vec
            _QUERY_VEC_CACHE.move_to_end(key)
        while len(_QUERY_VEC_CACHE) > _QUERY_VEC_CACHE_MAX:
            _QUERY_VEC_CACHE.popitem(last=False)
    return results


def encode_query_l2_vector(text: str, chain=None) -> np.ndarray:
    return encode_queries_l2_batch([text], chain=chain)[0]


class SemanticAnswerCache:
    def __init__(self, max_size: int = 500, ttl_seconds: float = 1800.0, similarity_threshold: float = 0.95):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, dict]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _evict_expired_unlocked(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if (now - v["created_at"]) >= self.ttl_seconds]
        for k in expired:
            self._entries.pop(k, None)

    def lookup(self, effective_query: str, chain=None):
        norm_q = unicodedata.normalize("NFC", normalize_chat_slang(effective_query or "")).strip()
        if not norm_q:
            return None
        num_sig = extract_numeric_and_code_tokens(norm_q)
        pol_sig = extract_polarity_signature(norm_q)
        now = time.time()
        with self._lock:
            self._evict_expired_unlocked(now)
            if not self._entries:
                return None
            if not any(e["numeric_tokens"] == num_sig and e["polarity"] == pol_sig for e in self._entries.values()):
                return None

        q_vec = encode_query_l2_vector(norm_q, chain=chain)
        with self._lock:
            best_key = None
            best_score = -1.0
            best_payload = None
            for key, entry in list(self._entries.items()):
                if entry["numeric_tokens"] != num_sig or entry["polarity"] != pol_sig:
                    continue
                e_vec = entry["raw_vec"]
                sim_score = float(np.dot(q_vec, e_vec)) if q_vec.shape == e_vec.shape else 0.0
                if sim_score >= self.similarity_threshold and sim_score > best_score:
                    best_score = sim_score
                    best_key = key
                    best_payload = entry["payload"]
            if best_key is not None and best_payload is not None:
                self._entries.move_to_end(best_key)
                res = dict(best_payload)
                res["semantic_similarity"] = round(best_score, 4)
                return res
        return None

    def store(self, effective_query: str, payload: dict, chain=None) -> bool:
        if not isinstance(payload, dict):
            return False
        if not payload.get("verified", False) or payload.get("is_refusal", False) or payload.get("api_error", False):
            return False
        ans = (payload.get("answer") or "").strip()
        if not ans or ans == REFUSAL_MESSAGE or ans == FRIENDLY_ERROR_MESSAGE:
            return False
        norm_q = unicodedata.normalize("NFC", normalize_chat_slang(effective_query or "")).strip()
        if not norm_q:
            return False
        vec = encode_query_l2_vector(norm_q, chain=chain)
        now = time.time()
        stored_payload = {
            "answer": ans,
            "sources": list(payload.get("sources", []) or []),
            "contact": None,
            "followups": list(payload.get("followups", []) or []),
            "verified": True,
            "is_refusal": False,
        }
        with self._lock:
            self._evict_expired_unlocked(now)
            k_low = norm_q.lower()
            self._entries[k_low] = {
                "created_at": now,
                "raw_vec": vec,
                "numeric_tokens": extract_numeric_and_code_tokens(norm_q),
                "polarity": extract_polarity_signature(norm_q),
                "payload": stored_payload,
            }
            self._entries.move_to_end(k_low)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
        return True


_GLOBAL_SEMANTIC_CACHE_LOCK = threading.Lock()
_GLOBAL_SEMANTIC_CACHE = None


def get_semantic_cache() -> SemanticAnswerCache:
    global _GLOBAL_SEMANTIC_CACHE
    if _GLOBAL_SEMANTIC_CACHE is not None:
        return _GLOBAL_SEMANTIC_CACHE
    with _GLOBAL_SEMANTIC_CACHE_LOCK:
        if _GLOBAL_SEMANTIC_CACHE is None:
            _GLOBAL_SEMANTIC_CACHE = SemanticAnswerCache(max_size=500, ttl_seconds=1800.0, similarity_threshold=0.95)
    return _GLOBAL_SEMANTIC_CACHE


# =======================================================
# ROTATING RESILIENT LLM HỖ TRỢ ĐỔI MODEL ĐỘNG TỨC THÌ
# =======================================================
class RotatingResilientLLM:
    def __init__(
        self,
        local_llm,
        groq_llm=None,
        max_output_tokens: int = 2048,
        temperature: float = 0.0,
        preferred_model: str | None = None,
        pin_preferred: bool = False,
        groq_timeout_sec: float | None = None,
        local_timeout_sec: float = 60.0,
        gemini_timeout_sec: float = 6.0,
        total_thinking_budget_sec: float = 18.0,
    ):
        self.local_llm = local_llm
        self.groq_llm = groq_llm
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.preferred_model = preferred_model
        self.pin_preferred = pin_preferred
        self.groq_timeout_sec = groq_timeout_sec
        self.local_timeout_sec = float(local_timeout_sec)
        self.gemini_timeout_sec = float(gemini_timeout_sec)
        self.total_thinking_budget_sec = float(total_thinking_budget_sec)
        self._cloud_clients = {}
        self._models_lock = threading.Lock()
        self._base_groq_models = [
            "openai/gpt-oss-120b",
            "qwen/qwen3-32b",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ]
        self._groq_models = list(self._base_groq_models)
        if preferred_model:
            self.set_active_model(preferred_model)

    def set_active_model(self, model_id: str):
        with self._models_lock:
            self.preferred_model = model_id
            if model_id in self._groq_models:
                self._groq_models.remove(model_id)
                self._groq_models.insert(0, model_id)

    def _effective_active_model(self) -> str:
        if self.pin_preferred and self.preferred_model:
            return self.preferred_model
        return get_active_model_id()

    def _effective_groq_timeout(self) -> float:
        if self.groq_timeout_sec is not None:
            return float(self.groq_timeout_sec)
        return 4.5 if int(self.max_output_tokens) <= 200 else 8.5

    @staticmethod
    def _call_with_timeout(fn, timeout_sec: float):
        result_q: queue.Queue = queue.Queue(maxsize=1)

        def _runner():
            try:
                result_q.put(("ok", fn()))
            except BaseException as exc:
                result_q.put(("err", exc))

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        try:
            kind, val = result_q.get(timeout=max(0.05, float(timeout_sec)))
        except queue.Empty:
            raise TimeoutError(f"LLM invoke timed out after {timeout_sec}s")
        if kind == "err":
            raise val
        return val

    @staticmethod
    def _iter_with_timeout(stream_factory, first_chunk_timeout: float, idle_chunk_timeout: float):
        chunk_q: queue.Queue = queue.Queue()
        stop_evt = threading.Event()

        def _producer():
            try:
                for item in stream_factory():
                    if stop_evt.is_set():
                        return
                    chunk_q.put(("chunk", item))
                chunk_q.put(("done", None))
            except BaseException as exc:
                chunk_q.put(("err", exc))

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        seen_first = False
        try:
            while True:
                wait_s = first_chunk_timeout if not seen_first else idle_chunk_timeout
                try:
                    kind, val = chunk_q.get(timeout=max(0.05, float(wait_s)))
                except queue.Empty:
                    raise TimeoutError(f"LLM stream timed out after {wait_s}s")
                if kind == "done":
                    return
                if kind == "err":
                    raise val
                seen_first = True
                yield val
        finally:
            stop_evt.set()

    def _get_cloud_client(self, api_key: str):
        with self._models_lock:
            if api_key not in self._cloud_clients:
                self._cloud_clients[api_key] = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=api_key,
                    max_retries=0,
                    request_timeout=5,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    streaming=True,
                )
            return self._cloud_clients[api_key]

    def _get_groq_client(self, model_name: str):
        groq_api_key = get_groq_api_key()
        if not groq_api_key:
            return None
        timeout_sec = self._effective_groq_timeout()
        is_gpt_oss = "gpt-oss" in model_name
        effective_mtok = max(int(self.max_output_tokens), 600 if int(self.max_output_tokens) <= 200 else 2500) if is_gpt_oss else int(self.max_output_tokens)
        extra_kwargs = {"reasoning_effort": "low"} if is_gpt_oss else {}
        cache_key = (groq_api_key, model_name, float(self.temperature), effective_mtok, is_gpt_oss, timeout_sec)
        with _GROQ_STATE_LOCK:
            client = _GROQ_CLIENTS_CACHE.get(cache_key)
            if client is None:
                client = ChatGroq(
                    api_key=groq_api_key,
                    model_name=model_name,
                    temperature=self.temperature,
                    max_tokens=effective_mtok,
                    max_retries=0,
                    request_timeout=timeout_sec,
                    **extra_kwargs,
                )
                _GROQ_CLIENTS_CACHE[cache_key] = client
            return client

    def _handle_groq_error(self, groq_model: str, err: Exception):
        err_msg = str(err).lower()
        if any(tok in err_msg for tok in ("not_found", "does not exist", "404", "decommissioned", "model_not_found")):
            with _GROQ_STATE_LOCK:
                _DEAD_GROQ_MODELS.add(groq_model)
            return
        if any(tok in err_msg for tok in ("429", "rate_limit", "rate limit", "too many requests", "timeout", "timed out")):
            with _GROQ_STATE_LOCK:
                _COOLDOWN_GROQ_MODELS[groq_model] = time.time() + 4.0

    def _get_ordered_groq_candidates(self, active_model: str) -> list[str]:
        now = time.time()
        with _GROQ_STATE_LOCK:
            for m_exp in [m for m, until in _COOLDOWN_GROQ_MODELS.items() if until <= now]:
                _COOLDOWN_GROQ_MODELS.pop(m_exp, None)
            dead_snap = set(_DEAD_GROQ_MODELS)
            cool_snap = dict(_COOLDOWN_GROQ_MODELS)

        with self._models_lock:
            ordered = list(self._groq_models)

        if active_model in ordered:
            ordered.remove(active_model)
            ordered.insert(0, active_model)
        elif active_model not in ("local-lm-studio", "gemini-2.5-flash"):
            ordered.insert(0, active_model)

        ready = [m for m in ordered if m not in dead_snap and cool_snap.get(m, 0.0) <= now]
        if not ready:
            ready = [m for m in ordered if m not in dead_snap]
        return ready

    @staticmethod
    def _is_local_lm_available(host: str = "127.0.0.1", port: int = 1234, timeout: float = 0.15) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _truncate_prompt_text_for_local(text: str, max_chunks: int = 3) -> str:
        """
        Tự động cắt gọn danh sách ngữ cảnh đưa vào prompt xuống tối đa 3–4 chunks đầu tiên
        bất cứ khi nào luồng thực thi đi vào local-lm-studio (kể cả chọn trực tiếp lẫn fallback từ cloud),
        giúp bước prefill trên CPU hoàn tất nhanh trong ~15–25s, không chạm trần timeout 60s.
        """
        if not isinstance(text, str) or max_chunks < 1:
            return text
        ctx_marker = "[Tài liệu tham khảo]:\n"
        q_marker = "\n\nCâu hỏi:"
        idx_ctx = text.find(ctx_marker)
        idx_q = text.find(q_marker, idx_ctx + len(ctx_marker)) if idx_ctx != -1 else -1
        if idx_ctx == -1 or idx_q == -1:
            return text
        prefix = text[: idx_ctx + len(ctx_marker)]
        ctx_body = text[idx_ctx + len(ctx_marker) : idx_q].strip()
        suffix = text[idx_q:]
        if not ctx_body:
            return text
        chunk_blocks = re.split(r"\n+(?=---\s*\[TÀI LIỆU:)", ctx_body)
        if len(chunk_blocks) <= 1 and "\n\n---\n\n" in ctx_body:
            chunk_blocks = ctx_body.split("\n\n---\n\n")
        if len(chunk_blocks) <= max_chunks:
            return text
        trimmed_ctx = "\n\n".join(b.strip() for b in chunk_blocks[:max_chunks] if b.strip())
        return f"{prefix}{trimmed_ctx}{suffix}"

    @classmethod
    def _prepare_local_prompt(cls, prompt, active_model: str):
        max_chunks = (
            LOCAL_LLM_MAX_CHUNKS_DIRECT
            if active_model == "local-lm-studio"
            else LOCAL_LLM_MAX_CHUNKS_FALLBACK
        )
        if isinstance(prompt, str):
            return cls._truncate_prompt_text_for_local(prompt, max_chunks=max_chunks)
        if hasattr(prompt, "to_string") and callable(prompt.to_string):
            return cls._truncate_prompt_text_for_local(prompt.to_string(), max_chunks=max_chunks)
        if isinstance(prompt, list):
            trimmed_msgs = []
            for msg in prompt:
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    trimmed_msgs.append({
                        **msg,
                        "content": cls._truncate_prompt_text_for_local(msg["content"], max_chunks=max_chunks),
                    })
                elif hasattr(msg, "content") and isinstance(msg.content, str) and hasattr(msg, "model_copy"):
                    trimmed_msgs.append(
                        msg.model_copy(
                            update={"content": cls._truncate_prompt_text_for_local(msg.content, max_chunks=max_chunks)}
                        )
                    )
                else:
                    trimmed_msgs.append(msg)
            return trimmed_msgs
        return prompt

    def _provider_order(self, active_model: str) -> list[str]:
        if active_model == "local-lm-studio":
            return ["local", "groq", "gemini"]
        if active_model == "gemini-2.5-flash":
            return ["gemini", "groq", "local"]
        return ["groq", "local", "gemini"]

    def invoke(self, prompt, *args, **kwargs):
        global _CURRENT_KEY_INDEX
        active_model = self._effective_active_model()
        groq_err, local_err, gemini_err = None, None, None
        budget_start = time.monotonic()

        for provider in self._provider_order(active_model):
            if provider == "groq":
                for groq_model in self._get_ordered_groq_candidates(active_model):
                    if (time.monotonic() - budget_start) >= self.total_thinking_budget_sec:
                        break
                    try:
                        client = self._get_groq_client(groq_model)
                        if client is None:
                            continue
                        resp = self._call_with_timeout(
                            lambda: client.invoke(prompt, *args, **kwargs),
                            timeout_sec=self._effective_groq_timeout(),
                        )
                        if getattr(resp, "content", str(resp)).strip():
                            return resp
                    except Exception as g_err:
                        groq_err = g_err
                        self._handle_groq_error(groq_model, g_err)
            elif provider == "local":
                if not self._is_local_lm_available():
                    local_err = ConnectionRefusedError("LM Studio 127.0.0.1:1234 offline")
                else:
                    try:
                        local_prompt = self._prepare_local_prompt(prompt, active_model)
                        resp = self._call_with_timeout(
                            lambda: self.local_llm.invoke(local_prompt, *args, **kwargs),
                            timeout_sec=self.local_timeout_sec,
                        )
                        if getattr(resp, "content", str(resp)).strip():
                            return resp
                    except Exception as l_err:
                        local_err = l_err
            elif provider == "gemini":
                valid_keys = get_all_google_api_keys()
                if valid_keys:
                    with _GROQ_STATE_LOCK:
                        start_idx = _CURRENT_KEY_INDEX % len(valid_keys)
                        _CURRENT_KEY_INDEX = (start_idx + 1) % len(valid_keys)
                    for offset in range(len(valid_keys)):
                        api_key = valid_keys[(start_idx + offset) % len(valid_keys)]
                        try:
                            client = self._get_cloud_client(api_key)
                            resp = self._call_with_timeout(
                                lambda: client.invoke(prompt, *args, **kwargs),
                                timeout_sec=self.gemini_timeout_sec,
                            )
                            if getattr(resp, "content", str(resp)).strip():
                                return resp
                        except Exception as c_err:
                            gemini_err = c_err

        raise RuntimeError(f"429 RESOURCE_EXHAUSTED: Groq={groq_err} | Local={local_err} | Gemini={gemini_err}")

    def stream(self, prompt, *args, **kwargs):
        global _CURRENT_KEY_INDEX
        active_model = self._effective_active_model()
        groq_err, local_err, gemini_err = None, None, None
        budget_start = time.monotonic()

        for provider in self._provider_order(active_model):
            if provider == "groq":
                groq_timeout = self._effective_groq_timeout()
                for groq_model in self._get_ordered_groq_candidates(active_model):
                    if (time.monotonic() - budget_start) >= self.total_thinking_budget_sec:
                        break
                    yielded = False
                    try:
                        client = self._get_groq_client(groq_model)
                        if client is None:
                            continue
                        for chunk in self._iter_with_timeout(
                            lambda: client.stream(prompt, *args, **kwargs),
                            first_chunk_timeout=groq_timeout,
                            idle_chunk_timeout=max(groq_timeout, 8.0),
                        ):
                            if getattr(chunk, "content", str(chunk)):
                                yielded = True
                                yield chunk
                        if yielded:
                            return
                    except Exception as g_err:
                        groq_err = g_err
                        if yielded:
                            yield f"\n\n{STREAM_INTERRUPTED_NOTICE}"
                            return
                        self._handle_groq_error(groq_model, g_err)
            elif provider == "local":
                if not self._is_local_lm_available():
                    local_err = ConnectionRefusedError("LM Studio 127.0.0.1:1234 offline")
                else:
                    yielded = False
                    try:
                        local_prompt = self._prepare_local_prompt(prompt, active_model)
                        for chunk in self._iter_with_timeout(
                            lambda: self.local_llm.stream(local_prompt, *args, **kwargs),
                            first_chunk_timeout=self.local_timeout_sec,
                            idle_chunk_timeout=max(self.local_timeout_sec, 8.0),
                        ):
                            if getattr(chunk, "content", str(chunk)):
                                yielded = True
                                yield chunk
                        if yielded:
                            return
                    except Exception as l_err:
                        local_err = l_err
                        if yielded:
                            yield f"\n\n{STREAM_INTERRUPTED_NOTICE}"
                            return
            elif provider == "gemini":
                valid_keys = get_all_google_api_keys()
                if valid_keys:
                    with _GROQ_STATE_LOCK:
                        start_idx = _CURRENT_KEY_INDEX % len(valid_keys)
                        _CURRENT_KEY_INDEX = (start_idx + 1) % len(valid_keys)
                    for offset in range(len(valid_keys)):
                        api_key = valid_keys[(start_idx + offset) % len(valid_keys)]
                        yielded = False
                        try:
                            client = self._get_cloud_client(api_key)
                            for chunk in self._iter_with_timeout(
                                lambda: client.stream(prompt, *args, **kwargs),
                                first_chunk_timeout=self.gemini_timeout_sec,
                                idle_chunk_timeout=max(self.gemini_timeout_sec, 8.0),
                            ):
                                if getattr(chunk, "content", str(chunk)):
                                    yielded = True
                                    yield chunk
                            if yielded:
                                return
                        except Exception as c_err:
                            gemini_err = c_err
                            if yielded:
                                yield f"\n\n{STREAM_INTERRUPTED_NOTICE}"
                                return

        raise RuntimeError(f"429 RESOURCE_EXHAUSTED: Groq={groq_err} | Local={local_err} | Gemini={gemini_err}")


def get_llm(
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    preferred_model: str | None = None,
    pin_preferred: bool = False,
):
    global _GLOBAL_LLM
    target_model = preferred_model or get_active_model_id()
    local_llm = ChatOpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="not-needed",
        model="qwen/qwen3.5-4b",
        temperature=0.0,
        max_tokens=min(1024, max_output_tokens),
        max_retries=0,
        request_timeout=httpx.Timeout(60.0, connect=5.0, read=60.0),
        streaming=(max_output_tokens > 200),
        extra_body={"reasoning_effort": "none"},
    )
    llm_inst = RotatingResilientLLM(
        local_llm=local_llm,
        groq_llm=None,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        preferred_model=target_model,
        pin_preferred=pin_preferred,
    )
    if not pin_preferred and max_output_tokens >= 1024:
        _GLOBAL_LLM = llm_inst
    return llm_inst


@st.cache_resource(show_spinner=False)
def get_rewriter_llm():
    global _GLOBAL_REWRITER_LLM
    if _GLOBAL_REWRITER_LLM is not None:
        return _GLOBAL_REWRITER_LLM
    _GLOBAL_REWRITER_LLM = get_llm(
        temperature=0.0,
        max_output_tokens=120,
        preferred_model="llama-3.1-8b-instant",
        pin_preferred=True,
    )
    return _GLOBAL_REWRITER_LLM


# =======================================================
# XÃ GIAO & VIẾT LẠI CÂU HỎI HỘI THOẠI TỰ THÍCH ỨNG
# =======================================================
def get_greeting_or_chitchat_reply(query: str) -> str | None:
    raw_orig = (query or "").strip()
    if not raw_orig:
        return "Bạn vui lòng nhập câu hỏi cụ thể hoặc chọn một gợi ý bên dưới để Lucas hỗ trợ nhé!"
    if len(raw_orig) > MAX_QUERY_LENGTH:
        return TOO_LONG_QUERY_MESSAGE
    if is_prompt_injection(raw_orig):
        return REFUSAL_MESSAGE

    raw = normalize_chat_slang(raw_orig).strip()
    if not re.search(r"[a-zA-ZÀ-ỹ]", raw):
        return "Mình chưa nhận diện được nội dung câu hỏi. Bạn hãy nhập nội dung cần tra cứu nhé!"

    clean = re.sub(r"^[\s\.,!?;:\-\(\)\[\]\"']+|[\s\.,!?;:\-\(\)\[\]\"']+$", "", raw.lower()).strip()
    clean = re.sub(r"\s+", " ", clean)
    if not clean or len(clean) <= 1:
        return "Bạn vui lòng nhập nội dung câu hỏi cụ thể hoặc chọn một gợi ý bên dưới để Lucas hỗ trợ nhé!"

    try:
        lexicon = get_corpus_lexicon()
        if lexicon.is_loaded() and lexicon.has_domain_match(clean):
            return None
    except Exception:
        pass

    words = clean.split()
    if len(words) > 7:
        return None

    thanks_exact = {
        "ok", "okay", "oke", "oki", "dạ", "vâng", "dạ vâng", "rõ rồi", "hiểu rồi",
        "đã hiểu", "cảm ơn", "cám ơn", "cảm ơn bạn", "cảm ơn lucas", "thank", "thanks", "tks", "thank you",
    }
    if clean in thanks_exact or clean.startswith(("cảm ơn", "cám ơn", "thank", "tks")):
        return (
            "Rất vui được hỗ trợ bạn! Nếu cần tra cứu thêm thông tin đào tạo, tuyển sinh, học phí hay học vụ, "
            "bạn cứ đặt câu hỏi trực tiếp cho Lucas nhé!"
        )

    greeting_exact = {
        "chào", "xin chào", "chào bạn", "chào lucas", "chào ad", "hello", "hi", "hey", "alo",
        "bạn là ai", "bạn tên gì", "giới thiệu", "lucas", "bot ơi",
    }
    if clean in greeting_exact:
        return (
            "Chào bạn! Mình là **Lucas – Trợ lý AI Công tác Đào tạo VLUTE**. "
            "Bạn muốn tra cứu thông tin tuyển sinh, học phí, chương trình đào tạo hay quy định học vụ hôm nay?"
        )
    return None


def is_greeting_or_chitchat(query: str) -> bool:
    return get_greeting_or_chitchat_reply(query) is not None


def rewrite_conversational_query(query: str, chat_history: list | None = None) -> str:
    if not query or not str(query).strip():
        return ""
    raw_orig = str(query).strip()
    if len(raw_orig) > MAX_QUERY_LENGTH or is_prompt_injection(raw_orig):
        return raw_orig
    raw_query = re.sub(r"\s+", " ", normalize_chat_slang(raw_orig).strip())
    if not chat_history or is_greeting_or_chitchat(raw_query):
        return raw_query

    valid_history = []
    for msg in chat_history:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content", "") or "").strip()
        if role not in ("user", "assistant") or not content or msg.get("is_greeting") or msg.get("is_welcome"):
            continue
        if role == "assistant" and (msg.get("is_refusal") or is_llm_refusal_answer(content)):
            if valid_history and valid_history[-1][0] == "user":
                valid_history.pop()
            continue
        valid_history.append((role, content))

    if valid_history and valid_history[-1][0] == "user" and valid_history[-1][1].strip() == raw_query:
        valid_history = valid_history[:-1]
    if not valid_history:
        return raw_query

    q_lower = raw_query.lower()
    anaphoric_cues = (
        "nó", "cái đó", "cái này", "ngành này", "ngành đó", "hệ này", "hệ đó",
        "môn này", "môn đó", "học phần này", "học phần đó", "mức này", "mức đó",
        "quy định này", "chương trình này", "vậy còn", "thế còn", "còn hệ", "còn ngành",
    )
    has_anaphora = any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", q_lower) for c in anaphoric_cues)
    has_lex_anchor = False
    try:
        has_lex_anchor = get_corpus_lexicon().has_domain_match(q_lower)
    except Exception:
        pass

    if not has_anaphora and (has_lex_anchor or len(q_lower.split()) >= 8):
        return raw_query

    recent = valid_history[-4:]
    history_block = "\n".join(
        f"{'Người hỏi' if r == 'user' else 'Trợ lý'}: {c if r == 'user' else c[:320]}"
        for r, c in recent
    )
    rewrite_prompt = (
        "Viết lại câu hỏi mới nhất thành MỘT câu hỏi tiếng Việt độc lập, đầy đủ tên ngành/môn học/chương trình/chủ đề "
        "từ ngữ cảnh hội thoại trước đó. Chỉ trả về đúng câu hỏi đã viết lại, không giải thích.\n\n"
        f"Hội thoại trước:\n{history_block}\n\n"
        f"Câu hỏi mới: {raw_query}\n"
        "Câu hỏi độc lập:"
    )
    try:
        resp = get_rewriter_llm().invoke(rewrite_prompt)
        rewritten = strip_think_tags(getattr(resp, "content", str(resp))).strip().strip('"').strip("'")
        rewritten = re.sub(r"^(?:Câu hỏi độc lập|Câu hỏi viết lại)\s*:\s*", "", rewritten, flags=re.IGNORECASE).splitlines()[0].strip()
        if len(rewritten) >= 5:
            return rewritten
    except Exception:
        pass
    return raw_query


# =======================================================
# UNIVERSAL ZERO-TOUCH SMART RAG CHAIN (TOP_K = 8 + ĐA PHÂN NHÓM)
# =======================================================
class SmartRAGChain:
    def __init__(self, vector_db, llm, prompt):
        self.vector_db = vector_db
        self.llm = llm
        self.prompt = prompt
        self.last_retrieval_debug = {}
        try:
            get_corpus_lexicon(self.vector_db).ensure_loaded(self.vector_db)
        except Exception:
            pass

    def _prepare_retrieval_query(self, q_raw: str) -> str:
        s = re.sub(r"\s+", " ", normalize_chat_slang((q_raw or "").strip()))
        if not s:
            return ""
        s = re.sub(
            r"^(?i:(?:lucas\s+ơi|ad\s+ơi|bạn\s+ơi|bot\s+ơi|cho\s+(?:mình|em|tôi)?\s*hỏi(?:\s+về)?|xin\s+hỏi))\b[\s,.:;-]*",
            "",
            s,
        ).strip() or s
        try:
            s = get_corpus_lexicon(self.vector_db).expand_query_with_learned_lexicon(s)
        except Exception:
            pass
        if len(s) > 450:
            s = _truncate_at_word_boundary(s, 450, ellipsis=False)
        return s

    @staticmethod
    def _split_compound_clauses(query: str) -> list[str]:
        """Tách câu hỏi ghép nhiều ý hỏi độc lập (vd vừa hỏi tổ hợp môn vừa hỏi ngưỡng điểm học bạ)."""
        q = re.sub(r"\s+", " ", (query or "").strip())
        if not q or len(q.split()) < 7:
            return []
        q_punct = "?" if q.endswith("?") else ""
        q_body = q.rstrip("?.! ").strip()

        raw_parts = re.split(r"\s*(?:;\s*|\bđồng\s+thời\b|\bvà\b|\bcùng\s+với\b)\s*", q_body, flags=re.IGNORECASE)
        if not (2 <= len(raw_parts) <= 3):
            return []

        interrogative_re = re.compile(
            r"(?i)\b(?:nào|gì|bao\s+nhiêu|mấy|thế\s+nào|như\s+thế\s+nào|ra\s+sao|ở\s+đâu|không)\b"
        )
        valid_parts = [p.strip() for p in raw_parts if len(p.strip().split()) >= 3]
        if len(valid_parts) < 2:
            return []
        if sum(1 for p in valid_parts if interrogative_re.search(p)) < 2 and ";" not in q_body:
            return []
        return [f"{p}{q_punct}" if q_punct and not p.endswith("?") else p for p in valid_parts]

    @staticmethod
    def _extract_comparison_subqueries(query: str) -> list[str]:
        """
        Tách câu hỏi so sánh 2 đối tượng/ngành/hệ ('so sánh', 'giữa ... và ...', 'khác gì', 'khác nhau')
        thành các truy vấn con gắn kèm khía cạnh chung để chia đều quota max(2, k // 2) cho mỗi thực thể.
        """
        q = re.sub(r"\s+", " ", (query or "").strip())
        if not q:
            return []
        if not re.search(
            r"(?i)\b(?:so\s+sánh|so\s+sanh|giữa|giua|khác\s+gì|khac\s+gi|khác\s+nhau|khac\s+nhau|chênh\s+lệch|chenh\s+lech)\b",
            q,
        ):
            return []

        ent_a, ent_b, shared_ctx = "", "", ""

        # Mẫu 1: "... giữa <Thực thể A> và/với <Thực thể B> [, ...]"
        m_between = re.search(
            r"(?i)\b(?:giữa|giua)\s+(.{2,95}?)\s+(?:và|va|với|voi)\s+(.{2,95}?)"
            r"(?=\s*(?:[,.;?!]|\bthì\b|\bthi\b|\bcó\b|\blà\b|\bkhác\b|\bngành\s+nào\b|\bhệ\s+nào\b|\bbên\s+nào\b|\bmức\s+nào\b|$))",
            q,
        )
        if m_between:
            ent_a = m_between.group(1).strip(" ,.;?!")
            ent_b = m_between.group(2).strip(" ,.;?!")
            rem_left = q[: m_between.start()].strip(" ,.;?!")
            rem_right = q[m_between.end() :].strip(" ,.;?!")
            shared_ctx = f"{rem_left} {rem_right}".strip()

        # Mẫu 2: "<Thực thể A> khác gì / khác nhau (so với) <Thực thể B>"
        if not ent_a or not ent_b:
            m_diff = re.search(
                r"(?i)^(?:cho\s+hỏi\s+|hỏi\s+|sự\s+khác\s+(?:nhau|biệt)\s+)*(.{2,90}?)\s+"
                r"(?:khác\s+gì(?:\s+so\s+với)?|khac\s+gi(?:\s+so\s+voi)?|khác\s+nhau(?:\s+so\s+với|\s+với)?|khac\s+nhau(?:\s+voi)?)\s+"
                r"(.{2,90}?)(?=\s*(?:[,.;?!]|\bnhư\s+thế\s+nào\b|\bra\s+sao\b|\bở\s+đâu\b|$))",
                q,
            )
            if m_diff:
                ent_a = m_diff.group(1).strip(" ,.;?!")
                ent_b = m_diff.group(2).strip(" ,.;?!")
                shared_ctx = q[m_diff.end() :].strip(" ,.;?!")

        # Mẫu 3: "So sánh [khía cạnh] <ngành/hệ/môn A> và/với <ngành/hệ/môn B> [khía cạnh]"
        if not ent_a or not ent_b:
            m_cmp = re.search(
                r"(?i)\b(?:so\s+sánh|so\s+sanh)\s+(?P<pre>.*?)"
                r"(?P<a>(?:ngành|nganh|hệ|he|chương\s+trình|chuong\s+trinh|môn|mon|học\s+phần|hoc\s+phan)\s+.{2,85}?)\s+"
                r"(?:với|voi|và|va)\s+(?P<b>.{2,85}?)(?=\s*(?:[,.;?!]|\bvề\b|\bthì\b|$))",
                q,
            )
            if m_cmp:
                ent_a = m_cmp.group("a").strip(" ,.;?!")
                ent_b = m_cmp.group("b").strip(" ,.;?!")
                tail = q[m_cmp.end() :].strip(" ,.;?!")
                shared_ctx = f"{m_cmp.group('pre').strip(' ,.;?!')} {tail}".strip()
            else:
                m_cmp_plain = re.search(
                    r"(?i)\b(?:so\s+sánh|so\s+sanh)\s+(.{2,80}?)\s+(?:với|voi|và|va)\s+(.{2,80}?)(?:\s+về\s+(.+?))?(?=\s*[?.!]*$)",
                    q,
                )
                if m_cmp_plain:
                    ent_a = m_cmp_plain.group(1).strip(" ,.;?!")
                    ent_b = m_cmp_plain.group(2).strip(" ,.;?!")
                    shared_ctx = (m_cmp_plain.group(3) or "").strip(" ,.;?!")

        if not ent_a or not ent_b or ent_a.lower() == ent_b.lower():
            return []

        # Làm sạch từ đệm so sánh khỏi khía cạnh chung để truy vấn con tập trung đúng dữ liệu
        shared_clean = re.sub(
            r"(?i)\b(?:so\s+sánh|so\s+sanh|của\s+mỗi\s+ngành|mỗi\s+ngành|mỗi\s+hệ|ngành\s+nào\s+cao\s+hơn|ngành\s+nào\s+thấp\s+hơn|bên\s+nào\s+cao\s+hơn|khác\s+gì|khác\s+nhau|chênh\s+lệch\s+bao\s+nhiêu|là\s+bao\s+nhiêu)\b",
            " ",
            shared_ctx,
        )
        shared_clean = re.sub(r"\s+", " ", shared_clean).strip(" ,.;?!")

        # Nếu vế B lược bỏ tiền tố danh từ loại ('ngành', 'chương trình', 'hệ') mà vế A có -> kế thừa tự nhiên
        m_prefix = re.match(r"(?i)^(ngành|nganh|hệ|he|chương\s+trình|chuong\s+trinh|học\s+phần|hoc\s+phan|môn|mon)\b", ent_a)
        if m_prefix and not re.match(r"(?i)^(ngành|nganh|hệ|he|chương\s+trình|chuong\s+trinh|học\s+phần|hoc\s+phan|môn|mon)\b", ent_b):
            ent_b = f"{m_prefix.group(1)} {ent_b}"

        sub_a = f"{shared_clean} {ent_a}".strip() if shared_clean else ent_a
        sub_b = f"{shared_clean} {ent_b}".strip() if shared_clean else ent_b
        return [sub_a, sub_b]

    def _retrieve_single_query(self, q_str: str, k: int = 8) -> list[Document]:
        """
        Truy xuất Hybrid Search tổng quát (top_k = 8):
        - Cổng kiểm soát căn cứ (Dual Refusal Gate) thuần ngữ nghĩa vietnamese-bi-encoder + thực thể tự học.
        - Tự động ưu tiên đa dạng hóa qua nhiều mục ([Mục: ...]) khi một thực thể/ngành xuất hiện ở nhiều hệ đào tạo
          (vd cả Chương trình đại trà lẫn Chương trình chất lượng cao) hoặc nhiều phần văn bản.
        """
        q_clean = self._prepare_retrieval_query(q_str)
        q_lower = q_clean.lower()
        if not q_lower:
            self.last_retrieval_debug = {"reason": "empty_query", "accepted": False}
            return []

        if is_greeting_or_chitchat(q_str):
            self.last_retrieval_debug = {"reason": "greeting_or_chitchat", "accepted": False}
            return []

        # Lọc phép tính số học phổ thông thuần túy không gắn với thực thể tài liệu (vd: 1 + 1 bằng mấy)
        lexicon = get_corpus_lexicon(self.vector_db)
        lex_match = lexicon.analyze_query(q_lower)
        if re.search(r"(?:^|\s)\d+\s*(?:\+|\-|\*|×|\^)\s*\d+\s*(?:=|bằng\b)", q_lower) and lex_match["anchor_strength"] < 1.5:
            self.last_retrieval_debug = {"reason": "pure_arithmetic_oos", "accepted": False}
            return []

        try:
            dense_results = self.vector_db.similarity_search_with_relevance_scores(
                q_clean, k=max(HYBRID_DENSE_CANDIDATES, k * 6)
            )
        except Exception:
            global _GLOBAL_VECTOR_DB
            _GLOBAL_VECTOR_DB = None
            self.vector_db = get_vector_db()
            dense_results = self.vector_db.similarity_search_with_relevance_scores(
                q_clean, k=max(HYBRID_DENSE_CANDIDATES, k * 6)
            )

        bm25_data = get_bm25_index(self.vector_db)
        docs_corpus = bm25_data["docs"]
        unigram_sets = bm25_data["unigram_sets"]
        meta_unigram_sets = bm25_data.get("meta_unigram_sets", [])
        meta_bigram_sets = bm25_data.get("meta_bigram_sets", [])
        raw_idf = bm25_data["raw_idf"]
        doc_key_to_idx = bm25_data["doc_key_to_idx"]
        bm25_engine = bm25_data["bm25"]
        departments = load_departments_config()

        dense_rank = {}
        dense_score = {}
        extra_dense_docs = []
        max_dense_score = 0.0
        rank_counter = 0

        for doc, rel_score in dense_results:
            src_name = os.path.basename(str(doc.metadata.get("source", ""))).lower()
            score_val = float(rel_score)
            if score_val > max_dense_score:
                max_dense_score = score_val
            try:
                page_num = int(doc.metadata.get("page", 1))
            except Exception:
                page_num = 1
            doc_key = (src_name, page_num, doc.page_content.strip())
            idx = doc_key_to_idx.get(doc_key)
            if idx is not None:
                if idx not in dense_rank:
                    rank_counter += 1
                    dense_rank[idx] = rank_counter
                    dense_score[idx] = score_val
            else:
                ensure_doc_department_metadata(doc, departments)
                doc.metadata["similarity_score"] = score_val
                extra_dense_docs.append(doc)

        q_tokens = tokenize_vietnamese_for_bm25(q_clean, include_bigrams=True, auto_acronyms=lexicon.auto_acronyms)
        bm25_rank = {}
        bm25_score_map = {}
        max_bm25_score = 0.0

        if bm25_engine is not None and q_tokens:
            raw_scores = bm25_engine.get_scores(q_tokens)
            ranked_bm25 = sorted(
                ((i, float(s)) for i, s in enumerate(raw_scores) if float(s) > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )
            if ranked_bm25:
                max_bm25_score = ranked_bm25[0][1]
            for pos, (idx, sc) in enumerate(ranked_bm25[:max(HYBRID_BM25_CANDIDATES, k * 6)], 1):
                bm25_rank[idx] = pos
                bm25_score_map[idx] = sc

        # Cổng kiểm soát căn cứ tự động (Dual Refusal Gate): thuần ngữ nghĩa bi-encoder + thực thể tự học
        q_unigrams = []
        seen_u = set()
        for u in tokenize_vietnamese_for_bm25(q_clean, include_bigrams=False, auto_acronyms=lexicon.auto_acronyms):
            if len(u) >= 2 and u not in seen_u:
                seen_u.add(u)
                q_unigrams.append(u)

        total_q_idf = sum(raw_idf.get(u, 2.2) for u in q_unigrams) or 1.0
        matched_codes = lex_match["matched_codes"]
        matched_phrases = lex_match["matched_phrases"]
        matched_struct_phrases = lex_match["matched_structural_phrases"]
        anchor_strength = lex_match["anchor_strength"]

        eval_candidates = set(list(dense_rank.keys())[:24]) | set(list(bm25_rank.keys())[:24])
        best_idf_cov = 0.0
        has_entity_hit_in_candidate = False

        for idx in eval_candidates:
            d_set = unigram_sets[idx]
            if idx < len(meta_unigram_sets):
                d_set = d_set | meta_unigram_sets[idx]
            cand_doc = docs_corpus[idx] if idx < len(docs_corpus) else None
            cand_text_low = str(getattr(cand_doc, "page_content", "") or "").lower()
            cand_meta = getattr(cand_doc, "metadata", {}) or {}
            cand_meta_low = f"{cand_meta.get('title', '')} {cand_meta.get('source', '')} {cand_meta.get('section', '')}".lower()
            if matched_codes and (matched_codes & d_set):
                has_entity_hit_in_candidate = True
            if not has_entity_hit_in_candidate:
                for phr in (matched_struct_phrases or matched_phrases[:6]):
                    if phr in cand_text_low or phr in cand_meta_low:
                        has_entity_hit_in_candidate = True
                        break
            if not has_entity_hit_in_candidate:
                for rx, abbr_tok, canon_phr in _ADMIN_PHRASE_TO_ABBR:
                    if (abbr_tok in q_unigrams or rx.search(q_lower)) and (
                        abbr_tok in d_set or canon_phr in cand_text_low or canon_phr in cand_meta_low
                    ):
                        has_entity_hit_in_candidate = True
                        break
            matched_idf = sum(raw_idf.get(u, 2.2) for u in q_unigrams if u in d_set)
            cov = matched_idf / total_q_idf
            if cov > best_idf_cov:
                best_idf_cov = cov

        semantic_strong = (max_dense_score >= 0.45) and (best_idf_cov >= 0.24 or max_bm25_score >= 9.0)
        hybrid_balanced = (max_dense_score >= SIMILARITY_THRESHOLD) and (max_bm25_score >= 13.0) and (best_idf_cov >= 0.28)
        entity_grounded = has_entity_hit_in_candidate and (anchor_strength >= 2.0) and (
            max_dense_score >= 0.28 or max_bm25_score >= 10.0
        ) and (best_idf_cov >= 0.24)
        accepted = bool(semantic_strong or hybrid_balanced or entity_grounded)

        self.last_retrieval_debug = {
            "max_dense": round(max_dense_score, 4),
            "max_bm25": round(max_bm25_score, 4),
            "best_idf_cov": round(best_idf_cov, 4),
            "anchor_strength": round(anchor_strength, 2),
            "accepted": accepted,
            "reason": (
                "semantic_strong" if semantic_strong else (
                    "hybrid_balanced" if hybrid_balanced else (
                        "entity_grounded" if entity_grounded else "dual_refusal_gate"
                    )
                )
            ),
        }
        if not accepted:
            return []

        # Chấm điểm RRF kết hợp thưởng khớp thực thể dài (vd: "công nghệ thông tin", "xét học bạ")
        candidate_indices = set(dense_rank.keys()) | set(bm25_rank.keys())
        q_u_set = set(q_unigrams)
        q_b_set = {t for t in q_tokens if "_" in t}
        rare_q_terms = {u: raw_idf[u] for u in q_unigrams if raw_idf.get(u, 0.0) >= 1.8}
        total_rare_idf = sum(rare_q_terms.values()) or 1.0
        key_entity_phrases = matched_struct_phrases[:4] or matched_phrases[:3]

        rrf_scores = {}
        entity_matched_indices = set()
        for idx in candidate_indices:
            r_d = dense_rank.get(idx)
            r_b = bm25_rank.get(idx)
            score = 0.0
            if r_d is not None:
                score += HYBRID_DENSE_WEIGHT / (HYBRID_RRF_K + r_d)
            if r_b is not None:
                score += HYBRID_BM25_WEIGHT / (HYBRID_RRF_K + r_b)
            if r_d is not None and r_d <= 12 and r_b is not None and r_b <= 12:
                score += 0.004
            if rare_q_terms:
                matched_rare = sum(w for u, w in rare_q_terms.items() if u in unigram_sets[idx])
                score += 0.018 * (matched_rare / total_rare_idf)
            if idx < len(meta_unigram_sets) and q_u_set:
                meta_hits = len(q_u_set & meta_unigram_sets[idx])
                meta_b_hits = len(q_b_set & meta_bigram_sets[idx]) if idx < len(meta_bigram_sets) else 0
                if meta_b_hits >= 1 or meta_hits >= 2:
                    score += 0.012 * min((meta_hits + 2 * meta_b_hits) / max(len(q_u_set) + 2, 1), 1.0)

            cand_text_low = docs_corpus[idx].page_content.lower()
            phr_hits = sum(1 for p in key_entity_phrases if p in cand_text_low)
            if phr_hits > 0:
                entity_matched_indices.add(idx)
                score += 0.028 * min(phr_hits, 2)
                # Nếu câu hỏi nhắc thêm khía cạnh (vd "học phí", "tổ hợp", "học bạ") và đoạn này chứa cả thực thể lẫn khía cạnh đó
                facet_hits = sum(1 for u in q_unigrams if u in unigram_sets[idx] and all(u not in p for p in key_entity_phrases))
                if facet_hits > 0:
                    score += 0.016 * min(facet_hits, 3)

            rrf_scores[idx] = score

        sorted_indices = sorted(
            candidate_indices,
            key=lambda i: (rrf_scores[i], bm25_score_map.get(i, 0.0), dense_score.get(i, 0.0)),
            reverse=True,
        )
        if not sorted_indices:
            return extra_dense_docs[:k]

        # Đa dạng hóa theo Mục ([Mục: ...]):
        # Khi cùng một thực thể/ngành xuất hiện trên nhiều hệ đào tạo/mục khác nhau (Đại trà, CLC, Kỹ sư Nhật Bản, Phương thức tuyển sinh...),
        # ưu tiên giữ đại diện điểm cao nhất của mỗi (source, section) trước khi lấp đầy đủ top_k = 8.
        top_rrf = rrf_scores[sorted_indices[0]]
        diverse_selected: list[int] = []
        seen_source_sections: set[tuple[str, str]] = set()

        for idx in sorted_indices:
            if len(diverse_selected) >= k:
                break
            if rrf_scores[idx] < top_rrf * 0.42 and idx not in entity_matched_indices:
                continue
            doc_i = docs_corpus[idx]
            src_i = os.path.basename(str(doc_i.metadata.get("source", ""))).lower()
            sec_i = str(doc_i.metadata.get("section", "") or "").strip().lower()
            sec_key = (src_i, sec_i)
            if sec_i and sec_key in seen_source_sections:
                continue
            seen_source_sections.add(sec_key)
            diverse_selected.append(idx)

        for idx in sorted_indices:
            if len(diverse_selected) >= k:
                break
            if idx not in diverse_selected:
                diverse_selected.append(idx)

        result_docs = []
        for idx in diverse_selected[:k]:
            base_doc = docs_corpus[idx]
            meta_copy = dict(base_doc.metadata)
            meta_copy["similarity_score"] = round(dense_score.get(idx, max(SIMILARITY_THRESHOLD, max_dense_score)), 4)
            meta_copy["bm25_score"] = round(bm25_score_map.get(idx, 0.0), 4)
            meta_copy["rrf_score"] = round(rrf_scores.get(idx, 0.0), 6)
            result_docs.append(Document(page_content=base_doc.page_content, metadata=meta_copy))
        return result_docs

    def filter_documents(self, query: str, k: int | None = None) -> list[Document]:
        if k is None:
            k = get_active_top_k()
        raw_q = str(query or "")
        if len(raw_q) > MAX_QUERY_LENGTH or is_prompt_injection(raw_q):
            self.last_retrieval_debug = {"reason": "security_or_length_block", "accepted": False}
            return []
        norm_query = normalize_chat_slang(raw_q)
        if is_greeting_or_chitchat(norm_query):
            self.last_retrieval_debug = {"reason": "greeting_or_chitchat", "accepted": False}
            return []

        prepared_query = self._prepare_retrieval_query(norm_query)
        primary_docs = self._retrieve_single_query(prepared_query, k=k)
        primary_debug = dict(self.last_retrieval_debug)

        # Ưu tiên chia quota đa thực thể max(2, k // 2) khi câu hỏi mang tính so sánh 2 đối tượng/ngành/hệ
        comp_subqueries = self._extract_comparison_subqueries(norm_query)
        if len(comp_subqueries) >= 2:
            per_entity_k = max(2, k // 2)
            entity_doc_lists: list[list[Document]] = []
            for sq in comp_subqueries:
                sq_docs = self._retrieve_single_query(sq, k=per_entity_k)
                if sq_docs:
                    entity_doc_lists.append(sq_docs[:per_entity_k])

            if entity_doc_lists:
                merged_comp: list[Document] = []
                seen_comp_keys: set[tuple[str, int, str]] = set()
                max_ent_len = max(len(lst) for lst in entity_doc_lists)
                # Đan xen lần lượt từng thực thể để không thực thể nào chiếm hết ngữ cảnh (kể cả khi cắt 3–4 chunks)
                for pos in range(max_ent_len):
                    for lst in entity_doc_lists:
                        if pos >= len(lst):
                            continue
                        doc = lst[pos]
                        src_n = os.path.basename(str(doc.metadata.get("source", ""))).lower()
                        p_n = int(doc.metadata.get("page", 1) or 1)
                        key = (src_n, p_n, doc.page_content.strip())
                        if key not in seen_comp_keys:
                            seen_comp_keys.add(key)
                            merged_comp.append(doc)
                            if len(merged_comp) >= k:
                                break
                    if len(merged_comp) >= k:
                        break

                for doc in primary_docs:
                    if len(merged_comp) >= k:
                        break
                    src_n = os.path.basename(str(doc.metadata.get("source", ""))).lower()
                    p_n = int(doc.metadata.get("page", 1) or 1)
                    key = (src_n, p_n, doc.page_content.strip())
                    if key not in seen_comp_keys:
                        seen_comp_keys.add(key)
                        merged_comp.append(doc)

                self.last_retrieval_debug = {
                    **primary_debug,
                    "accepted": True,
                    "comparison_subqueries": comp_subqueries,
                    "per_entity_k": per_entity_k,
                }
                return merged_comp[:k]

        sub_clauses = self._split_compound_clauses(prepared_query)
        if not sub_clauses:
            self.last_retrieval_debug = primary_debug
            return primary_docs[:k]

        clause_doc_lists = []
        for clause in sub_clauses:
            c_docs = self._retrieve_single_query(clause, k=k)
            if c_docs:
                clause_doc_lists.append(c_docs)

        all_lists = ([primary_docs] if primary_docs else []) + clause_doc_lists
        if not all_lists:
            self.last_retrieval_debug = primary_debug
            return []

        merged_docs: list[Document] = []
        seen_keys: set[tuple[str, int, str]] = set()
        max_len = max(len(lst) for lst in all_lists)
        for pos in range(max_len):
            for lst in all_lists:
                if pos >= len(lst):
                    continue
                doc = lst[pos]
                src_n = os.path.basename(str(doc.metadata.get("source", ""))).lower()
                p_n = int(doc.metadata.get("page", 1) or 1)
                key = (src_n, p_n, doc.page_content.strip())
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged_docs.append(doc)
                    if len(merged_docs) >= k:
                        return merged_docs
        return merged_docs[:k]

    def invoke(self, inputs):
        if isinstance(inputs, str):
            inputs = {"input": inputs}
        query = inputs.get("input", "").strip()
        if inputs.get("chat_history"):
            query = rewrite_conversational_query(query, inputs.get("chat_history"))

        active_k = get_active_top_k()
        docs = self.filter_documents(query, k=active_k)
        if not docs:
            return {
                "answer": REFUSAL_MESSAGE,
                "context": [],
                "is_refusal": True,
                "is_out_of_scope": True,
            }

        context_parts = []
        for doc in docs[:active_k]:
            src_file = os.path.basename(str(doc.metadata.get("source", "Tài liệu")))
            page = doc.metadata.get("page", 1)
            sec = doc.metadata.get("section", "Thông tin chung")
            header_line = f"--- [TÀI LIỆU: {doc.metadata.get('title', src_file)} | Mục: {sec} | Trang {page}] ---"
            context_parts.append(f"{header_line}\n{clip_context_text(doc.page_content)}")

        context_str = "\n\n".join(context_parts)
        formatted_prompt = self.prompt.format(context=context_str, input=query)
        try:
            raw_answer = self.llm.invoke(formatted_prompt)
        except Exception as llm_err:
            fallback_ans = build_extractive_offline_fallback(query, docs, err=llm_err)
            return {
                "answer": fallback_ans,
                "context": docs,
                "is_refusal": False,
                "api_error": True,
                "offline_fallback": True,
            }

        answer = raw_answer if isinstance(raw_answer, str) else getattr(raw_answer, "content", str(raw_answer))
        answer = strip_think_tags(answer).strip()
        if answer == "REFUSAL_MESSAGE" or (REFUSAL_MESSAGE in answer and len(answer) <= len(REFUSAL_MESSAGE) + 30):
            answer = REFUSAL_MESSAGE
        answer = sanitize_no_markdown_tables(answer)
        is_refusal = is_llm_refusal_answer(answer)
        if is_refusal and len(answer) < 200:
            answer = REFUSAL_MESSAGE
        return {
            "answer": answer,
            "context": [] if is_refusal else docs,
            "is_refusal": is_refusal,
        }

    def as_retriever(self, search_kwargs=None):
        kwargs = search_kwargs or {"k": 8, "fetch_k": 24}
        return self.vector_db.as_retriever(search_type="mmr", search_kwargs=kwargs)


@st.cache_resource(show_spinner=False)
def get_rag_chain():
    global _GLOBAL_CHAIN
    if _GLOBAL_CHAIN is not None:
        return _GLOBAL_CHAIN

    vector_db = get_vector_db()
    llm = get_llm()
    get_rewriter_llm()

    system_prompt = (
        "Bạn là LUCAS – Trợ lý AI Công tác Đào tạo của Trường Đại học Sư phạm Kỹ thuật Vĩnh Long (VLUTE).\n"
        "NGUYÊN TẮC TRẢ LỜI BẮT BUỘC:\n"
        "1. CHỈ sử dụng dữ kiện có thật trong phần [Tài liệu tham khảo] dưới đây để trả lời. Tuyệt đối KHÔNG suy diễn, KHÔNG tự bịa ngành học, mã ngành, mức học phí, tổ hợp môn hay quy định không xuất hiện trong tài liệu.\n"
        "2. Bao quát đầy đủ các phân nhóm / hệ đào tạo / mục liên quan:\n"
        "   - Nếu đối tượng/ngành học người dùng hỏi xuất hiện ở nhiều mục hoặc nhiều chương trình đào tạo khác nhau trong tài liệu (ví dụ vừa có Chương trình đại trà vừa có Chương trình chất lượng cao / liên kết quốc tế, hoặc vừa hỏi tổ hợp môn xét tuyển vừa hỏi ngưỡng điểm xét học bạ), BẮT BUỘC trình bày đầy đủ và tách bạch rõ từng hệ/chương trình kèm đúng đơn giá tín chỉ, tổng học phí học kỳ đầu, mã ngành, đầy đủ toàn bộ các mã tổ hợp xét tuyển và ngưỡng điểm tương ứng.\n"
        "   - Khi nêu số liệu học phí, điểm số, tín chỉ, tỷ lệ hoặc điều kiện biên ('từ X trở lên' là >= X, 'dưới X' là < X), luôn ghi chính xác từng con số và đơn vị theo đúng văn bản.\n"
        "3. Kiểm tra thực thể nghiêm ngặt trước khi trả lời:\n"
        f"   - Nếu người dùng hỏi về một ngành học, môn học, chính sách hoặc nội dung hoàn toàn KHÔNG có trong [Tài liệu tham khảo] (ví dụ hỏi ngành không có trong danh mục tuyển sinh của trường hoặc chủ đề ngoài tài liệu), BẮT BUỘC CHỈ trả về đúng nguyên văn câu sau và KHÔNG viết thêm bất kỳ câu giải thích nào khác:\n{REFUSAL_MESSAGE}\n"
        "4. Định dạng trình bày:\n"
        "   - Trả lời tự nhiên, đi thẳng vào trọng tâm bằng các gạch đầu dòng phân cấp rõ ràng, dễ đọc.\n"
        "   - Tuyệt đối KHÔNG dùng cụm từ lộ kỹ thuật như 'Dựa trên ngữ cảnh được cung cấp', 'Theo đoạn trích'.\n"
        "   - Tuyệt đối KHÔNG kẻ bảng Markdown bằng dấu gạch đứng (| ... |), KHÔNG dùng thẻ HTML <br>, KHÔNG dùng công thức LaTeX.\n\n"
        "[Tài liệu tham khảo]:\n{context}\n\n"
        "Câu hỏi: {input}\n\n"
        "Trả lời:"
    )

    prompt = ChatPromptTemplate.from_template(system_prompt)
    _GLOBAL_CHAIN = SmartRAGChain(vector_db, llm, prompt)
    try:
        get_corpus_lexicon(vector_db).ensure_loaded(vector_db)
    except Exception:
        pass
    return _GLOBAL_CHAIN
