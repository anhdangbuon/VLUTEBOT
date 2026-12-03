import csv
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import uuid
import warnings
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import fitz  # PyMuPDF ưu tiên tốc độ cao
except ImportError:
    fitz = None

import torch
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).parent
DATA_PATH = str(BASE_DIR / "data")
DB_PATH = str(BASE_DIR / "chroma_db")
DEPT_FILE = BASE_DIR / "departments.json"
DEPARTMENTS_PATH = str(DEPT_FILE)
ROOT_FOLDER_SENTINEL = "__root__"

_HF_MODEL_CACHE_DIR = os.path.join(
    os.getenv("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
    "hub",
    "models--bkai-foundation-models--vietnamese-bi-encoder",
)
if os.path.isdir(_HF_MODEL_CACHE_DIR):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".xlsx", ".csv"}
TEMP_SKIP_EXTENSIONS = {".tmp", ".temp", ".part", ".crdownload", ".lock", ".bak", ".swp"}

MAX_CHUNK_CHARS = 1000
CHUNK_OVERLAP_CHARS = 150
OVERLAP_LINES = 1
MAX_OCR_PAGES_PER_FILE = 30
MIN_PDF_PAGE_CHARS = 30

_VIETNAMESE_OCR_READER = None
_OCR_INIT_FAILED = False
_SHARED_INGEST_EMBEDDINGS = None
_EMBEDDING_QUANTIZED_READY = False
_EMBEDDING_INIT_LOCK = threading.Lock()
_KB_CHANGE_LISTENERS = []


def _embedding_thread_count() -> int:
    try:
        forced = int(os.getenv("VLUTE_EMBED_THREADS", "0") or 0)
    except ValueError:
        forced = 0
    if forced > 0:
        return forced
    return min(8, max(4, (os.cpu_count() or 4) // 2 + 2))


def _optimize_sentence_transformer_backend(emb_wrapper, use_cuda: bool) -> None:
    """Tối ưu mô hình nhúng: dùng FP16 trên CUDA GPU hoặc Dynamic Quantization INT8 trên CPU."""
    global _EMBEDDING_QUANTIZED_READY
    if _EMBEDDING_QUANTIZED_READY or emb_wrapper is None:
        return
    client = getattr(emb_wrapper, "_client", None) or getattr(emb_wrapper, "client", None)
    if client is None:
        return
    try:
        if use_cuda:
            client.half()
            _EMBEDDING_QUANTIZED_READY = True
            return
        first_mod = client[0] if len(client) > 0 else None
        auto_model = getattr(first_mod, "auto_model", None) if first_mod is not None else None
        if auto_model is not None:
            auto_model.eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                first_mod.auto_model = torch.ao.quantization.quantize_dynamic(
                    auto_model,
                    {torch.nn.Linear},
                    dtype=torch.qint8,
                )
            _EMBEDDING_QUANTIZED_READY = True
    except Exception as quant_err:
        print(f"[EMBED-OPT] Giữ chế độ FP32 tiêu chuẩn ({quant_err})")


def set_shared_embedding_model(model) -> None:
    """Đăng ký bản vietnamese-bi-encoder duy nhất đang giữ nóng trong RAM để dùng chung cho cả nạp tệp và truy vấn."""
    global _SHARED_INGEST_EMBEDDINGS
    if model is not None:
        _SHARED_INGEST_EMBEDDINGS = model
        _optimize_sentence_transformer_backend(model, use_cuda=torch.cuda.is_available())


def get_ingest_embedding_model():
    """Singleton vietnamese-bi-encoder giữ nóng trong RAM (CPU INT8 dynamic quantization / GPU FP16)."""
    global _SHARED_INGEST_EMBEDDINGS
    if _SHARED_INGEST_EMBEDDINGS is not None:
        return _SHARED_INGEST_EMBEDDINGS
    with _EMBEDDING_INIT_LOCK:
        if _SHARED_INGEST_EMBEDDINGS is not None:
            return _SHARED_INGEST_EMBEDDINGS
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            try:
                torch.set_num_threads(_embedding_thread_count())
            except Exception:
                pass
        has_local_cache = os.path.isdir(os.path.join(_HF_MODEL_CACHE_DIR, "snapshots"))
        model_kwargs = {"device": "cuda" if use_cuda else "cpu"}
        if has_local_cache:
            model_kwargs["local_files_only"] = True
        emb = HuggingFaceEmbeddings(
            model_name="bkai-foundation-models/vietnamese-bi-encoder",
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
        _optimize_sentence_transformer_backend(emb, use_cuda=use_cuda)
        _SHARED_INGEST_EMBEDDINGS = emb
    return _SHARED_INGEST_EMBEDDINGS


def encode_texts_batched(
    texts: list[str],
    batch_size: int = 32,
    embeddings_model=None,
    progress_callback=None,
) -> list[list[float]]:
    """
    Nhúng danh sách văn bản theo lô batch_size=32 trong torch.inference_mode():
    - Sắp xếp tạm theo độ dài chuỗi để giảm padding thừa rồi khôi phục đúng thứ tự gốc.
    - Gọi progress_callback(done_chunks, total_chunks) sau mỗi lô để cập nhật thanh % thực tế.
    """
    total_inputs = len(texts)
    if total_inputs == 0:
        return []
    if not torch.cuda.is_available():
        try:
            torch.set_num_threads(_embedding_thread_count())
        except Exception:
            pass
    model = embeddings_model or get_ingest_embedding_model()
    client = getattr(model, "_client", None) or getattr(model, "client", None)
    if client is None:
        out_vecs: list[list[float]] = []
        for start in range(0, total_inputs, batch_size):
            sub = texts[start : start + batch_size]
            out_vecs.extend(list(map(float, v)) for v in model.embed_documents(sub))
            if callable(progress_callback):
                progress_callback(min(start + len(sub), total_inputs), total_inputs)
        return out_vecs

    unique_texts: list[str] = []
    uniq_idx_map: dict[str, int] = {}
    back_indices: list[int] = []
    for txt in texts:
        idx = uniq_idx_map.get(txt)
        if idx is None:
            idx = len(unique_texts)
            uniq_idx_map[txt] = idx
            unique_texts.append(txt)
        back_indices.append(idx)

    total_unique = len(unique_texts)
    length_order = sorted(range(total_unique), key=lambda i: len(unique_texts[i]))
    sorted_unique = [unique_texts[i] for i in length_order]

    sorted_rows: list[list[float]] = []
    eff_batch = max(1, int(batch_size or 32))
    with torch.inference_mode():
        for b_start in range(0, total_unique, eff_batch):
            batch_slice = sorted_unique[b_start : b_start + eff_batch]
            batch_vecs = client.encode(
                batch_slice,
                batch_size=eff_batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            sorted_rows.extend(batch_vecs.tolist())
            if callable(progress_callback):
                done_u = min(b_start + len(batch_slice), total_unique)
                scaled_done = round(done_u * total_inputs / max(total_unique, 1))
                progress_callback(scaled_done, total_inputs)

    unsorted_rows: list[list[float]] = [None] * total_unique  # type: ignore[list-item]
    for sorted_pos, orig_idx in enumerate(length_order):
        unsorted_rows[orig_idx] = sorted_rows[sorted_pos]
    return [unsorted_rows[i] for i in back_indices]


def embed_and_add_chunks(
    vector_db,
    chunks: list,
    batch_size: int = 32,
    add_batch: int = 200,
    progress_callback=None,
) -> float:
    """Nhúng vector theo lô batch_size=32 và bulk upsert vào ChromaDB theo lô lớn (200 chunks/lần)."""
    if not chunks:
        return 0.0
    t0 = time.perf_counter()
    model = getattr(vector_db, "_embedding_function", None) or get_ingest_embedding_model()
    texts = [c.page_content for c in chunks]
    vectors = encode_texts_batched(
        texts,
        batch_size=batch_size,
        embeddings_model=model,
        progress_callback=progress_callback,
    )
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [dict(c.metadata or {}) for c in chunks]
    upsert_fn = getattr(vector_db._collection, "upsert", None) or vector_db._collection.add
    step = max(128, min(256, int(add_batch or 200)))
    for i in range(0, len(chunks), step):
        upsert_fn(
            ids=ids[i : i + step],
            embeddings=vectors[i : i + step],
            documents=texts[i : i + step],
            metadatas=metadatas[i : i + step],
        )
    return round(time.perf_counter() - t0, 4)


def load_departments(json_path: str = DEPARTMENTS_PATH) -> dict:
    """Đọc cấu hình đơn vị từ departments.json (nếu có)."""
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    s = str(text).lower().replace("đ", "d")
    s = "".join(
        ch for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def match_department_for_file(filename: str, departments: dict = None, content_preview: str = ""):
    """Định tuyến siêu dữ liệu đơn vị tự động từ patterns trong departments.json (không chặn văn bản)."""
    if not departments:
        departments = load_departments(DEPARTMENTS_PATH)
    fname_norm = unicodedata.normalize("NFC", str(filename or "")).lower()
    fname_slug = _strip_accents(fname_norm)
    preview_norm = unicodedata.normalize("NFC", str(content_preview or "")[:2500]).lower()
    preview_slug = _strip_accents(preview_norm)

    best_key = None
    best_score = 0
    for dept_key, dept_info in (departments or {}).items():
        score = 0
        dept_name_low = str(dept_info.get("name", "")).lower()
        if dept_name_low and dept_name_low.replace("(vlute)", "").strip() in preview_norm:
            score += 6
        for pat in dept_info.get("patterns", []):
            pat_s = str(pat).lower().strip()
            if not pat_s:
                continue
            if pat_s in fname_norm or pat_s in fname_slug:
                score += 4
            if preview_norm and (pat_s in preview_slug or pat_s.replace("_", " ") in preview_norm):
                score += 2
        if score > best_score:
            best_score = score
            best_key = dept_key

    if best_key and best_key in departments:
        return best_key, departments[best_key]

    fallback_key = "dao_tao" if "dao_tao" in (departments or {}) else next(iter(departments or {}), "dao_tao")
    fallback_info = (departments or {}).get(fallback_key, {
        "name": "Phòng Đào tạo (VLUTE)",
        "location": "Tòa nhà A (Tầng 1)",
        "phone": "(0270) 3822 140",
        "email": "daotao@vlute.edu.vn",
    })
    return fallback_key, fallback_info


_TOC_DOT_LEADER_LINE_RE = re.compile(r"^.{2,130}?(?:(?:\.\s*){5,}|…{2,}|_{5,})\s*\d{1,4}\s*$")
_INLINE_DOT_LEADER_RE = re.compile(r"(?:(?:\.\s*){4,}|…{3,})")


def clean_text(text: str) -> str:
    """Làm sạch tổng quát văn bản Unicode NFC, loại bỏ chuỗi dấu chấm mục lục dài, nối từ gãy dòng và chuẩn hóa khoảng trắng."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"(\w+)\s*-\s*\n\s*(\w+)", r"\1\2", text)
    cleaned_lines = []
    for raw_ln in text.splitlines():
        ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
        if not ln:
            cleaned_lines.append("")
            continue
        if _TOC_DOT_LEADER_LINE_RE.match(ln):
            continue
        ln = _INLINE_DOT_LEADER_RE.sub(" ", ln)
        ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        if ln:
            cleaned_lines.append(ln)
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _clean_cell_text(val) -> str:
    """Chuẩn hóa giá trị từng ô bảng biểu, khử ký tự gạch dưới kẻ khung thừa ở hai đầu."""
    if val is None:
        return ""
    s = unicodedata.normalize("NFC", str(val))
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^_+\s*|\s*_+$", "", s).strip()
    s = re.sub(r"\s+_+\s+", " ", s)
    s = re.sub(r"(\d)\s+_(?=[A-Za-z])", r"\1_", s)
    s = re.sub(r"(?<=[0-9A-Za-z])\s+_(?=[0-9A-Za-z])", "_", s)
    return s.strip()


_ADMIN_BOILERPLATE_PATTERNS = (
    re.compile(r"CỘNG\s+HÒA\s+XÃ\s+HỘI(?:\s+CHỦ\s+NGHĨA\s+VIỆT\s+NAM)?", re.IGNORECASE),
    re.compile(r"Độc\s+lập\s*[-–—]\s*Tự\s+do\s*[-–—]\s*Hạnh\s+phúc", re.IGNORECASE),
    re.compile(r"(?:NAM\s+Độc\s+lập|Tự\s+do\s*[-–—]\s*Hạnh\s+phúc)", re.IGNORECASE),
    re.compile(
        r"^(?:BỘ\s+(?:GIÁO\s+DỤC|LAO\s+ĐỘNG|TÀI\s+CHÍNH|NỘI\s+VỤ|Y\s+TẾ|CÔNG\s+THƯƠNG|KHOA\s+HỌC)\b.*|"
        r"BINH\s+VÀ\s+XÃ\s+HỘI\b.*|ỦY\s+BAN\s+NHÂN\s+DÂN\b.*|UBND\s+.*|"
        r"HỘI\s+ĐỒNG\s+(?:TRƯỜNG|TUYỂN\s+SINH|XÉT)\b.*|BAN\s+GIÁM\s+HIỆU)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:TRƯỜNG\s+)?ĐẠI\s+HỌC\s+(?:SƯ\s+PHẠM\s+KỸ\s+THUẬT|SPKT|CÔNG\s+NGHỆ\s+KỸ\s+THUẬT|CNKT)\b.*$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:VĨNH\s+)?LONG\b(?:\s*$|.*(?:/\s*QĐ|QĐ-|QD-))", re.IGNORECASE),
    re.compile(r"^(?:S[ốó]\s*:?[\d\w\s/-]*|/QĐ[-–\w]*|\d+/(?:QĐ|QD)[-–\w]*)$", re.IGNORECASE),
    re.compile(r"^(?:Vĩnh\s+Long|TP\.?\s*[\w\s]+),\s*ngày", re.IGNORECASE),
    re.compile(r"^(?:QUYẾT\s+ĐỊNH|QUYẾT|ĐỊNH|THÔNG\s+BÁO|KẾ\s+HOẠCH|QUY\s+CHẾ|QUY\s+ĐỊNH|HƯỚNG\s+DẪN|TỜ\s+TRÌNH|BÁO\s+CÁO|CÔNG\s+VĂN)$", re.IGNORECASE),
    re.compile(r"^(?:Căn\s+cứ|Theo\s+đề\s+nghị\s+của|Xét\s+đề\s+nghị\s+của)\b", re.IGNORECASE),
    re.compile(r"^Ban\s+hành\s+(?:kèm\s+theo|Quyết\s+định\s+này)\b", re.IGNORECASE),
    re.compile(r"^(?:Quyết\s+định|Quy\s+chế|Quy\s+định|Văn\s+bản|Thông\s+báo)\s+này\s+có\s+hiệu\s+lực\b", re.IGNORECASE),
    re.compile(r"chịu\s+trách\s+nhiệm\s+thi\s+hành\b", re.IGNORECASE),
    re.compile(r"^(?:Hiệu\s+lực\s+thi\s+hành|Tổ\s+chức\s+thực\s+hiện|Điều\s+khoản\s+thi\s+hành)$", re.IGNORECASE),
    re.compile(r"^Nơi\s+nhận\s*:?", re.IGNORECASE),
    re.compile(r"^(?:KT\.|TM\.|TL\.|Q\.)\s*(?:HIỆU\s+TRƯỞNG|CHỦ\s+TỊCH|TRƯỞNG\s+PHÒNG|PHÓ\s+HIỆU\s+TRƯỞNG)", re.IGNORECASE),
    re.compile(r"^(?:HIỆU\s+TRƯỞNG|PHÓ\s+HIỆU\s+TRƯỞNG|CHỦ\s+TỊCH\s+HỘI\s+ĐỒNG\s+TRƯỜNG)$", re.IGNORECASE),
    re.compile(r"^Lưu\s*:\s*VT\b", re.IGNORECASE),
)


def is_administrative_boilerplate(text: str) -> bool:
    """Bộ lọc cấu trúc hành chính tổng quát (áp dụng cho mọi văn bản mới nạp, không hardcode theo tên file)."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text or ""))).strip()
    if not s:
        return True
    s_no_prefix = re.sub(r"^(?:Điều\s+\d+[.:]?\s*|[IVXLCDM]+\.\s*|\d+(?:\.\d+)*[.)]\s*)", "", s, flags=re.IGNORECASE).strip()
    for target in (s, s_no_prefix):
        if not target:
            continue
        for pat in _ADMIN_BOILERPLATE_PATTERNS:
            if pat.search(target):
                return True
    if re.match(r"^(?:PHÒNG|KHOA|TRUNG\s+TÂM|BAN)\s+[A-ZÀ-ỸĐ\s&-]{3,55}$", s):
        return True
    if re.match(r"^(?:truong_)?dai_hoc_(?:su_?pham|spkt|cong_nghe|cnkt)\b", _strip_accents(s)):
        return True
    return False


def extract_doc_title(text: str, filename: str) -> str:
    """Trích xuất tiêu đề nội dung thực sự của văn bản, nối các dòng quấn trang và loại bỏ quốc hiệu/cơ quan."""
    norm_text = unicodedata.normalize("NFC", text or "").strip()
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in norm_text.splitlines() if ln.strip()]

    def _is_stamp_noise(line_s: str) -> bool:
        if len(line_s) <= 4:
            return True
        if re.fullmatch(r"[A-ZÀ-ỸĐ\W]{1,12}", line_s) and len(line_s.split()) <= 2 and line_s.lower() not in {"quy", "đề"}:
            return line_s in {"ĐỘNG", "THƯỜNG", "BINH", "CHIẾN", "SĨ", "PHẦN", "TRƯỜNG", "CỘNG", "HÒA", "ĐỘC", "LẬP", "HỌC"}
        return False

    collected: list[str] = []
    started = False
    for ln in lines[:45]:
        if ln.startswith("[Tài liệu:") or "|" in ln:
            continue
        if re.match(r"^(?:BM-\w+|Mã\s*số\s*:|Số\s*tín\s*chỉ|Thời\s*gian\s*:|Ngày\s+hiệu\s+lực|Lần\s+soát\s+xét|Trang\s*:|SOẠN\s+THẢO|CHỮ\s+KÝ|HỌ\s+TÊN|XEM\s+XÉT|\d+/\d+)", ln, re.IGNORECASE):
            if started:
                break
            continue
        if re.match(r"^(?:HIỆU\s+TRƯỞNG\b|CHỦ\s+TỊCH\b|[IVXLCDM]+\.\s|\d+\.\s|Điều\s+1\b|Chương\s+[IVX\d]+\b|Căn\s+cứ\b|TT\s+Ngành\b)", ln, re.IGNORECASE):
            if started:
                break
            continue
        if is_administrative_boilerplate(ln) or _is_stamp_noise(ln):
            if started and not collected[-1].endswith((",", "của", "cho", "về", "đối", "và", "học", "các")):
                break
            continue
        clean_ln = re.sub(
            r"^(?:(?:Về\s+việc|V/v)\s+(?:ban\s+hành\s+)?|Ban\s+hành\s+(?=(?:Quy\s+|Thông\s+|Kế\s+|Chế\s+)))",
            "",
            ln,
            flags=re.IGNORECASE,
        ).strip(" :.-–—")
        if len(clean_ln) < 3:
            continue
        started = True
        collected.append(clean_ln)
        joined_so_far = " ".join(collected)
        if len(collected) >= 4 or len(joined_so_far) >= 135:
            break

    if collected:
        combined = re.sub(r"\s+", " ", " ".join(collected)).strip(" ,.-–—")
        if len(combined) > 145:
            # Rút gọn tại ranh giới từ nếu tiêu đề quá dài
            cut = combined[:145].rsplit(" ", 1)[0].strip(" ,.-–—")
            if len(cut) >= 12:
                return cut
        return combined

    return os.path.splitext(filename)[0].replace("_", " ").strip()


def extract_doc_year(text: str, filepath: str) -> str:
    norm = unicodedata.normalize("NFC", text or "")
    m = re.search(r"\b(20[1-3]\d)\b", norm[:3000])
    if m:
        return m.group(1)
    m_fn = re.search(r"\b(20[1-3]\d)\b", os.path.basename(filepath))
    if m_fn:
        return m_fn.group(1)
    try:
        return str(datetime.fromtimestamp(os.path.getmtime(filepath)).year)
    except Exception:
        return str(datetime.now().year)


def extract_doc_code(text: str, filename: str = "") -> str:
    norm = unicodedata.normalize("NFC", text or "")[:3000]
    for pat in (
        r"\b([A-Z]{2,5}\d{3,6})\b",
        r"\b(\d{1,4}/[A-ZĐ]{2,8}(?:-[A-Z0-9Đ]+)+)\b",
        r"\b([A-Z]{2,4}-[A-Z]{2,4}-\d{1,4}[A-Z]?)\b",
    ):
        m = re.search(pat, f"{filename}\n{norm}")
        if m:
            return m.group(1).strip()
    return "N/A"


def _build_doc_display_label(filename: str, doc_title: str) -> str:
    """Tạo nhãn tài liệu giàu ngữ cảnh cho đầu mỗi dòng bảng & đoạn văn."""
    fname = os.path.basename(filename)
    stem_clean = re.sub(r"\s+", " ", os.path.splitext(fname)[0].replace("_", " ")).strip().lower()
    title_clean = re.sub(r"\s+", " ", str(doc_title or "")).strip()
    if title_clean and title_clean.lower() != stem_clean and _strip_accents(title_clean) != _strip_accents(stem_clean):
        short_t = title_clean[:95].rsplit(" ", 1)[0] if len(title_clean) > 95 else title_clean
        return f"{fname} - {short_t}"
    return fname


def _is_file_ready_for_reading(filepath: str, wait_sec: float = 0.2) -> bool:
    try:
        if not os.path.isfile(filepath):
            return False
        size_1 = os.path.getsize(filepath)
        if size_1 <= 0:
            return False
        if wait_sec > 0:
            time.sleep(wait_sec)
        if not os.path.isfile(filepath):
            return False
        size_2 = os.path.getsize(filepath)
        if size_1 != size_2 or size_2 <= 0:
            return False
        with open(filepath, "rb") as f:
            _ = f.read(16)
        return True
    except (PermissionError, OSError):
        return False


def _get_vietnamese_ocr_reader():
    global _VIETNAMESE_OCR_READER, _OCR_INIT_FAILED
    if _VIETNAMESE_OCR_READER is not None:
        return _VIETNAMESE_OCR_READER
    if _OCR_INIT_FAILED:
        return None
    try:
        import easyocr
        _VIETNAMESE_OCR_READER = easyocr.Reader(["vi", "en"], gpu=False, verbose=False)
        return _VIETNAMESE_OCR_READER
    except Exception as ocr_err:
        _OCR_INIT_FAILED = True
        print(f"⚠️ [OCR] Không thể khởi tạo EasyOCR: {ocr_err}")
        return None


def _page_needs_ocr(raw_text: str) -> bool:
    """Phát hiện tự động trang scan ảnh hoặc lỗi bảng mã font (mật độ ký tự tiếng Việt/chữ số hợp lệ thấp)."""
    cleaned = clean_text(raw_text)
    non_ws = re.sub(r"\s+", "", cleaned)
    if len(non_ws) <= 25:
        return True
    if cleaned.count("\ufffd") / max(len(non_ws), 1) > 0.08:
        return True
    valid_chars = re.findall(r"[0-9a-zA-ZÀ-ỹđĐ.,;:!?()\[\]\"'%/+\-–—_₫&*=<>@#]", non_ws)
    valid_ratio = len(valid_chars) / max(len(non_ws), 1)
    if valid_ratio < 0.65:
        return True
    alpha_chars = re.findall(r"[a-zA-ZÀ-ỹđĐ]", non_ws)
    if len(non_ws) >= 60 and len(alpha_chars) / len(non_ws) < 0.18:
        return True
    return False


def _ocr_pdf_page(page) -> str:
    reader = _get_vietnamese_ocr_reader()
    if reader is None:
        return ""
    try:
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        segments = reader.readtext(img_bytes, detail=0, paragraph=True)
        if not segments:
            return ""
        lines = [str(seg or "").strip() for seg in segments if str(seg or "").strip()]
        return clean_text("\n\n".join(lines))
    except Exception as err:
        print(f"⚠️ [OCR] Lỗi nhận diện trang PDF: {err}")
        return ""


_HEADING_END_STOPWORDS = frozenset({
    "của", "từ", "trở", "với", "cho", "tại", "và", "hoặc", "theo", "trong", "về", "là", "có", "để", "học",
    "các", "những", "này", "được", "nêu", "sau", "trước", "bằng", "như", "nếu", "khi",
    "nhà", "an", "phối", "bổ", "tiêu", "hoạt", "lấy", "hàng", "sử", "cộng", "lần", "một", "hai",
})


def _classify_heading_level(line_str: str, current_sub_section: str = "") -> int:
    """
    Phân loại dòng tiêu đề mục động theo cấu trúc trình bày tự nhiên:
    - Trả về 1 cho mục lớn (PHẦN, CHƯƠNG, PHỤ LỤC, số La Mã I., II., III., IV....)
    - Trả về 2 cho mục con (Điều X, 1. ..., 1.1. ..., A. ...)
    - Trả về 0 nếu là dòng văn bản thông thường hoặc mẫu hành chính.
    """
    s = re.sub(r"\s+", " ", (line_str or "")).strip()
    if not s or len(s) > 135 or "|" in s or ";" in s:
        return 0
    if s.startswith(("-", "•", "*", "+")):
        return 0
    if is_administrative_boilerplate(s):
        return 0
    # Tránh nhầm câu văn dài kết thúc bằng dấu chấm đơn
    if len(s) > 95 and s.endswith("."):
        return 0

    if re.match(
        r"^(?:PHẦN\s+[IVXLCDM\d]+|CHƯƠNG\s+[IVXLCDM\d]+|PHỤ\s+LỤC(?:\s+[A-Z0-9IVX]+)?|[IVXLCDM]{1,5}\.\s+\S)",
        s,
        re.IGNORECASE,
    ):
        last_word = s.split()[-1].lower().strip(".,;:()")
        if last_word in _HEADING_END_STOPWORDS:
            return 0
        return 1

    if re.match(r"^Điều\s+\d+[.:]?(?:\s+\S|$)", s, re.IGNORECASE):
        last_word = s.split()[-1].lower().strip(".,;:()")
        if last_word in _HEADING_END_STOPWORDS:
            return 0
        return 2

    m_num = re.match(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.\s+(\S.*)$", s)
    if m_num:
        num_part = m_num.group(1)
        rest = m_num.group(2).strip()
        # Đề mục đánh số luôn bắt đầu bằng chữ hoa hoặc số, không bắt đầu bằng chữ thường giữa bảng/câu
        if rest and rest[0].isalpha() and not rest[0].isupper():
            return 0
        # Bên trong một Điều luật, các dòng "1. ...", "2. ..." không có dấu chấm phụ là Khoản nội dung, không ghi đè Điều
        if "." not in num_part and re.match(r"^Điều\s+\d+\b", (current_sub_section or "").strip(), re.IGNORECASE):
            return 0
        # Loại trừ dòng dữ liệu kiểu số tiền / mã số đơn thuần hoặc câu văn dài / cắt cụt giữa chừng
        if len(rest) > 85 or len(rest.split()) > 15 or rest.endswith(","):
            return 0
        if re.match(r"^\d[\d.,]*$", rest):
            return 0
        if re.match(r"^(?:Văn\s+bản\s+này|Quyết\s+định\s+này|Quy\s+chế\s+này|Quy\s+định\s+này|Sinh\s+viên\s+(?:là|phải|thuộc|được|có))\b", rest, re.IGNORECASE):
            return 0
        last_word = rest.split()[-1].lower().strip(".,;:()")
        if last_word in _HEADING_END_STOPWORDS:
            return 0
        return 2

    if re.match(r"^[A-ZĐ]\.\s+[A-ZÀ-ỸĐ]", s) and len(s) <= 85:
        return 2

    return 0


def _compose_section_label(major_sec: str, sub_sec: str) -> str:
    if major_sec and sub_sec:
        if major_sec.lower() in sub_sec.lower():
            return sub_sec
        return f"{major_sec} > {sub_sec}"
    return sub_sec or major_sec or "Thông tin chung"


def _is_index_header(h: str) -> bool:
    h_low = re.sub(r"[^a-zà-ỹđ0-9]", "", (h or "").lower())
    return h_low in {"tt", "stt", "sốtt", "sott", "no", "thứtự", "thutu"}


def _looks_like_index_value(val: str) -> bool:
    v = (val or "").strip()
    return bool(re.fullmatch(r"\d{1,3}\.?", v))


def _is_likely_header_row(cells: list[str]) -> bool:
    non_empty = [c for c in cells if c]
    if len(non_empty) < 2:
        return False
    c0 = (cells[0] or "").strip()
    if _looks_like_index_value(c0):
        return False
    if max(len(c) for c in non_empty) > 75:
        return False
    # Không phải dòng toàn số liệu tiền/điểm
    numeric_cells = sum(1 for c in non_empty if re.fullmatch(r"[\d.,%/-]+", c))
    if numeric_cells >= max(2, len(non_empty) - 1):
        return False
    if _is_index_header(c0):
        return True
    # Ít nhất một nửa số ô không rỗng bắt đầu bằng chữ cái in hoa và không chứa dấu hai chấm kết câu
    cap_cells = sum(1 for c in non_empty if re.match(r"^[A-ZÀ-ỸĐ]", c))
    return cap_cells >= max(2, (len(non_empty) + 1) // 2)


def _collapse_span_columns(header_row: list[str], subheader_row: list[str] | None = None) -> tuple[list[str], list[int]]:
    """
    Gộp các cột phụ trống sinh ra do ô gộp ngang (merged cells trong PDF/Excel)
    về đúng nhóm cột tiêu đề thực sự.
    """
    n_cols = len(header_row)
    col_to_group: list[int] = []
    headers: list[str] = []

    for c in range(n_cols):
        h0 = (header_row[c] or "").strip()
        h1 = (subheader_row[c] or "").strip() if subheader_row and c < len(subheader_row) else ""
        if h0:
            label = f"{h0} ({h1})" if (h1 and h1.lower() != h0.lower()) else h0
            headers.append(label)
            col_to_group.append(len(headers) - 1)
        elif h1:
            parent = headers[-1] if headers else ""
            label = f"{parent} - {h1}" if parent else h1
            headers.append(label)
            col_to_group.append(len(headers) - 1)
        else:
            if headers:
                col_to_group.append(len(headers) - 1)
            else:
                headers.append("Cột 1")
                col_to_group.append(0)
    return headers, col_to_group


def _project_row_to_groups(raw_cells: list[str], col_to_group: list[int], num_groups: int) -> list[str]:
    grouped: list[list[str]] = [[] for _ in range(num_groups)]
    for c_idx, val in enumerate(raw_cells):
        if not val:
            continue
        g_idx = col_to_group[c_idx] if c_idx < len(col_to_group) else (num_groups - 1)
        if not grouped[g_idx] or grouped[g_idx][-1] != val:
            grouped[g_idx].append(val)
    return [" ".join(parts).strip() for parts in grouped]


def _merge_cell_continuation(prev_val: str, extra_val: str) -> str:
    p = (prev_val or "").strip()
    e = (extra_val or "").strip()
    if not p:
        return e
    if not e or e == p:
        return p
    return re.sub(r"\s+", " ", f"{p} {e}").strip()


class _UniversalDocumentState:
    """
    Máy trạng thái duyệt tuần tự giữ nguyên ngữ cảnh mục (current_section),
    kế thừa tiêu đề bảng (active_table_headers) và tự động nối dòng bị cắt qua ranh giới 2 trang.
    """

    def __init__(self, doc_label: str):
        self.doc_label = doc_label
        self.major_section = ""
        self.sub_section = ""
        self.active_headers: list[str] = []
        self.active_col_groups: list[int] = []
        self.active_raw_ncols: int = 0
        self.pending_row: dict | None = None
        self.units: list[dict] = []  # [{"page": int, "section": str, "text": str, "is_table_row": bool}]

    @property
    def current_section(self) -> str:
        return _compose_section_label(self.major_section, self.sub_section)

    def flush_pending_row(self):
        if self.pending_row is None:
            return
        row = self.pending_row
        self.pending_row = None
        headers = row["headers"]
        vals = row["values"]
        pairs = []
        for idx, val in enumerate(vals):
            v = (val or "").strip()
            if not v:
                continue
            hdr = headers[idx] if idx < len(headers) and headers[idx] else f"Cột {idx + 1}"
            pairs.append(f"{hdr}: {v}")
        if not pairs:
            return
        serialized = f"[Tài liệu: {self.doc_label}] [Mục: {row['section']}] " + " | ".join(pairs)
        self.units.append({
            "page": row["page"],
            "section": row["section"],
            "text": serialized,
            "is_table_row": True,
        })

    def feed_text_line(self, line_str: str, page_num: int):
        s = clean_text(line_str)
        if not s:
            return
        # Gộp các dòng tiêu đề mục bị ngắt xuống dòng giữa chừng bên trong cùng một khối PDF
        raw_sub_lines = [x.strip() for x in s.splitlines() if x.strip()]
        merged_lines: list[str] = []
        idx = 0
        while idx < len(raw_sub_lines):
            cur = raw_sub_lines[idx]
            while (
                idx + 1 < len(raw_sub_lines)
                and re.match(r"^(?:Điều\s+\d+|CHƯƠNG\s+[IVXLCDM\d]+|[IVXLCDM]{1,4}\.|\d+(?:\.\d+)*\.)\s+\S", cur, re.IGNORECASE)
                and not cur.endswith((".", ":", "?", "!"))
                and len(cur) <= 90
            ):
                nxt = raw_sub_lines[idx + 1]
                if (
                    nxt
                    and nxt[0].islower()
                    and not re.match(r"^(?:[-•*+]|Điều\s+\d+|\d+\.|[a-zđ]\))", nxt, re.IGNORECASE)
                    and len(cur) + len(nxt) <= 130
                ):
                    cur = f"{cur} {nxt}".strip()
                    idx += 1
                    continue
                break
            merged_lines.append(cur)
            idx += 1

        for sub_ln in merged_lines:
            # Nếu dòng trước vừa mở "CHƯƠNG I." / "PHỤ LỤC" chưa có tên và dòng này là tên chương viết hoa
            if (
                self.major_section
                and not self.sub_section
                and re.fullmatch(r"(?:CHƯƠNG|PHẦN|PHỤ\s+LỤC)\s+[IVXLCDM\d]+\.?", self.major_section.strip(), re.IGNORECASE)
                and 4 <= len(sub_ln) <= 85
                and not re.match(r"^Điều\s+\d+\b", sub_ln, re.IGNORECASE)
                and not is_administrative_boilerplate(sub_ln)
                and sub_ln.upper() == sub_ln
            ):
                self.major_section = f"{self.major_section.rstrip('. ')} - {sub_ln}"
                self.units.append({
                    "page": page_num,
                    "section": self.current_section,
                    "text": sub_ln,
                    "is_table_row": False,
                })
                continue

            lvl = _classify_heading_level(sub_ln, current_sub_section=self.sub_section)
            if lvl == 1:
                self.flush_pending_row()
                self.major_section = sub_ln
                self.sub_section = ""
                self.active_headers = []
                self.active_col_groups = []
                self.active_raw_ncols = 0
                self.units.append({
                    "page": page_num,
                    "section": self.current_section,
                    "text": sub_ln,
                    "is_table_row": False,
                })
            elif lvl == 2:
                self.flush_pending_row()
                self.sub_section = sub_ln
                self.units.append({
                    "page": page_num,
                    "section": self.current_section,
                    "text": sub_ln,
                    "is_table_row": False,
                })
            else:
                self.units.append({
                    "page": page_num,
                    "section": self.current_section,
                    "text": sub_ln,
                    "is_table_row": False,
                })

    def _emit_or_merge_data_row(self, headers: list[str], values: list[str], page_num: int):
        non_empty = [v for v in values if v]
        if not non_empty:
            return

        # Dòng tiêu đề nhóm nằm ngay bên trong bảng (chỉ có 1 ô chữ duy nhất và không phải số thứ tự)
        if len(non_empty) == 1 and not _looks_like_index_value(non_empty[0]):
            only_val = non_empty[0]
            first_non_empty_col = next((i for i, v in enumerate(values) if v), 0)
            # Nếu đang có dòng trước đó và cột 0 trống -> đây là phần văn bản nối tiếp của cột giữa (vd mô tả CTĐT trang sau)
            if (
                self.pending_row is not None
                and self.pending_row["section"] == self.current_section
                and len(self.pending_row["headers"]) == len(headers)
                and first_non_empty_col > 0
                and (_is_index_header(headers[0]) or _looks_like_index_value(self.pending_row["values"][0]))
            ):
                self.pending_row["values"][first_non_empty_col] = _merge_cell_continuation(
                    self.pending_row["values"][first_non_empty_col], only_val
                )
                return

            lvl = _classify_heading_level(only_val)
            if lvl in (1, 2):
                self.feed_text_line(only_val, page_num)
                return

        # Kiểm tra dòng dữ liệu bị ngắt đôi qua ranh giới 2 trang (không có số thứ tự ở cột đầu)
        is_split_continuation = False
        if (
            self.pending_row is not None
            and self.pending_row["section"] == self.current_section
            and [h.lower() for h in self.pending_row["headers"]] == [h.lower() for h in headers]
            and len(values) == len(self.pending_row["values"])
        ):
            c0 = (values[0] or "").strip()
            prev_c0 = (self.pending_row["values"][0] or "").strip()
            if not c0 and (_is_index_header(headers[0]) or _looks_like_index_value(prev_c0)):
                is_split_continuation = True

        if is_split_continuation:
            for c_idx in range(len(values)):
                if values[c_idx]:
                    self.pending_row["values"][c_idx] = _merge_cell_continuation(
                        self.pending_row["values"][c_idx], values[c_idx]
                    )
            return

        self.flush_pending_row()
        self.pending_row = {
            "page": page_num,
            "section": self.current_section,
            "headers": list(headers),
            "values": list(values),
        }

    def feed_table_grid(self, raw_grid: list[list[str]], page_num: int):
        cleaned_rows = []
        max_cols = max((len(r) for r in raw_grid), default=0)
        if max_cols == 0:
            return
        for r in raw_grid:
            padded = [_clean_cell_text(r[c]) if c < len(r) else "" for c in range(max_cols)]
            if any(padded):
                cleaned_rows.append(padded)
        if not cleaned_rows:
            return

        row0 = cleaned_rows[0]
        has_header = _is_likely_header_row(row0)

        if has_header:
            data_start = 1
            sub_row = None
            has_empty_span = any(not c for c in row0[1:])
            if len(cleaned_rows) >= 3 and has_empty_span and _is_likely_header_row(cleaned_rows[1]):
                sub_row = cleaned_rows[1]
                data_start = 2

            collapsed_headers, col_groups = _collapse_span_columns(row0, sub_row)
            is_repeated_same_header = (
                bool(self.active_headers)
                and [h.lower() for h in collapsed_headers] == [h.lower() for h in self.active_headers]
            )
            if not is_repeated_same_header:
                self.flush_pending_row()
            self.active_headers = collapsed_headers
            self.active_col_groups = col_groups
            self.active_raw_ncols = max_cols
            data_rows = cleaned_rows[data_start:]
        elif self.active_headers:
            # Kế thừa active_table_headers từ trang trước khi bảng nối tiếp không lặp lại tiêu đề
            if max_cols == self.active_raw_ncols and self.active_col_groups:
                col_groups = self.active_col_groups
            elif max_cols == len(self.active_headers):
                col_groups = list(range(max_cols))
            else:
                _, col_groups = _collapse_span_columns(
                    [self.active_headers[c] if c < len(self.active_headers) else "" for c in range(max_cols)]
                )
            collapsed_headers = self.active_headers
            data_rows = cleaned_rows
        else:
            # Bảng bố cục không có tiêu đề cột (vd quốc hiệu / chữ ký)
            for r in cleaned_rows:
                line_joined = " | ".join(c for c in r if c)
                if line_joined:
                    self.feed_text_line(line_joined, page_num)
            return

        # Phát hiện bảng ghép đôi 2 nửa ngang giống hệt tiêu đề (vd: TT | Mã tổ hợp | Tổ hợp môn | TT | Mã tổ hợp | Tổ hợp môn)
        n_hdrs = len(collapsed_headers)
        half = n_hdrs // 2
        is_side_by_side_twin = (
            n_hdrs >= 4
            and n_hdrs % 2 == 0
            and [h.lower() for h in collapsed_headers[:half]] == [h.lower() for h in collapsed_headers[half:]]
        )

        if is_side_by_side_twin:
            self.flush_pending_row()
            half_headers = collapsed_headers[:half]
            left_rows = []
            right_rows = []
            for r in data_rows:
                proj = _project_row_to_groups(r, col_groups, n_hdrs)
                if any(proj[:half]):
                    left_rows.append(proj[:half])
                if any(proj[half:]):
                    right_rows.append(proj[half:])
            for lr in left_rows + right_rows:
                self._emit_or_merge_data_row(half_headers, lr, page_num)
            self.flush_pending_row()
            return

        for r in data_rows:
            proj = _project_row_to_groups(r, col_groups, n_hdrs)
            self._emit_or_merge_data_row(collapsed_headers, proj, page_num)


def _extract_pdf_lines_outside_tables(page, table_bboxes: list[tuple[float, float, float, float]]) -> list[tuple[float, str]]:
    """Trích xuất từng dòng văn bản ngoài vùng bảng theo tọa độ Y chính xác từ trên xuống dưới."""
    raw_dict = page.get_text("dict")
    raw_lines: list[tuple[float, float, str]] = []

    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            bbox = ln.get("bbox", (0, 0, 0, 0))
            lx0, ly0, lx1, ly1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            xm = (lx0 + lx1) / 2.0
            ym = (ly0 + ly1) / 2.0
            inside_table = any(
                (tb[0] - 6.0 <= xm <= tb[2] + 6.0) and (tb[1] - 3.0 <= ym <= tb[3] + 3.0)
                for tb in table_bboxes
            )
            if inside_table:
                continue
            txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            if txt:
                raw_lines.append((ly0, lx0, txt))

    if not raw_lines:
        return []

    raw_lines.sort(key=lambda item: (round(item[0], 1), item[1]))
    merged_lines: list[tuple[float, str]] = []
    cur_y, _, cur_txt = raw_lines[0]
    cur_parts = [cur_txt]

    for ly0, _lx0, txt in raw_lines[1:]:
        if abs(ly0 - cur_y) <= 3.2:
            cur_parts.append(txt)
        else:
            merged_lines.append((cur_y, " ".join(cur_parts)))
            cur_y = ly0
            cur_parts = [txt]
    merged_lines.append((cur_y, " ".join(cur_parts)))
    return merged_lines


def _units_to_logical_chunks(
    units: list[dict],
    doc_label: str,
    base_meta: dict,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[Document]:
    """
    Gom các phần tử cùng trang/mục thành các Document hoàn chỉnh theo đúng ranh giới câu/dòng bảng,
    tuyệt đối không cắt ngang giữa một dòng dữ liệu bảng.
    """
    chunks: list[Document] = []
    buf_lines: list[str] = []
    buf_len = 0
    buf_page = 1
    buf_section = "Thông tin chung"
    buf_has_table = False

    def _flush():
        nonlocal buf_lines, buf_len, buf_has_table
        if not buf_lines:
            return
        body = "\n".join(buf_lines).strip()
        buf_lines = []
        buf_len = 0
        has_tbl = buf_has_table
        buf_has_table = False
        if len(body) <= 15:
            return
        if not body.startswith("[Tài liệu:"):
            header_prefix = f"[Tài liệu: {doc_label}] [Mục: {buf_section}]"
            full_content = f"{header_prefix}\n{body}"
        else:
            full_content = body
        meta = dict(base_meta)
        meta["page"] = buf_page
        meta["section"] = buf_section
        meta["has_table"] = bool(has_tbl)
        chunks.append(Document(page_content=full_content, metadata=meta))

    for u in units:
        u_text = str(u.get("text", "") or "").strip()
        if not u_text:
            continue
        u_page = int(u.get("page", 1) or 1)
        u_sec = str(u.get("section", "") or "Thông tin chung")
        is_tbl = bool(u.get("is_table_row", False))

        # Tách đoạn văn xuôi quá dài theo ranh giới câu hoàn chỉnh (không bao giờ áp dụng cho dòng bảng)
        sub_pieces = [u_text]
        if not is_tbl and len(u_text) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", u_text)
            sub_pieces = []
            cur_s = []
            cur_sl = 0
            for sent in sentences:
                if cur_s and cur_sl + len(sent) + 1 > max_chars:
                    sub_pieces.append(" ".join(cur_s))
                    cur_s = [sent]
                    cur_sl = len(sent)
                else:
                    cur_s.append(sent)
                    cur_sl += len(sent) + 1
            if cur_s:
                sub_pieces.append(" ".join(cur_s))

        for piece in sub_pieces:
            section_changed = bool(buf_lines and u_sec != buf_section)
            mode_changed = bool(buf_lines and is_tbl != buf_has_table)
            size_exceeded = bool(buf_lines and (buf_len + len(piece) + 1 > max_chars))

            if section_changed or mode_changed or size_exceeded:
                overlap_seed: list[str] = []
                if not section_changed and not is_tbl and not buf_has_table and CHUNK_OVERLAP_CHARS > 0 and buf_lines:
                    acc_len = 0
                    rev_seed: list[str] = []
                    for prev_ln in reversed(buf_lines):
                        if acc_len + len(prev_ln) <= CHUNK_OVERLAP_CHARS or (not rev_seed and len(prev_ln) <= 240):
                            rev_seed.append(prev_ln)
                            acc_len += len(prev_ln) + 1
                            if acc_len >= CHUNK_OVERLAP_CHARS:
                                break
                        else:
                            break
                    overlap_seed = list(reversed(rev_seed))
                _flush()
                buf_page = u_page
                buf_section = u_sec
                buf_has_table = is_tbl
                seed_total = sum(len(x) + 1 for x in overlap_seed)
                if overlap_seed and (seed_total + len(piece) <= max_chars):
                    buf_lines.extend(overlap_seed)
                    buf_len = seed_total

            if not buf_lines:
                buf_page = u_page
                buf_section = u_sec
                buf_has_table = is_tbl

            buf_lines.append(piece)
            buf_len += len(piece) + 1

    _flush()
    return chunks


def _extract_docx_table_grid(table: Table) -> list[list[str]]:
    """Chuyển bảng Word (.docx) thành lưới ô 2 chiều đã khôi phục ô gộp dọc & ngang."""
    rows = list(table.rows)
    if not rows:
        return []
    num_cols = max((len(r.cells) for r in rows), default=0)
    if num_cols == 0:
        return []

    grid: list[list[str]] = []
    top_val_by_col: dict[int, str] = {}

    for row in rows:
        row_cells = list(row.cells)
        out_row: list[str] = []
        prev_tc_id = None
        for c_idx in range(num_cols):
            if c_idx >= len(row_cells):
                out_row.append("")
                continue
            cell = row_cells[c_idx]
            tc = cell._tc
            tc_id = id(tc)
            txt = _clean_cell_text(cell.text)
            tcPr = tc.tcPr
            vMerge = tcPr.vMerge if tcPr is not None else None
            is_vmerge_cont = vMerge is not None and getattr(vMerge, "val", None) in (None, "continue")

            if not txt and is_vmerge_cont and c_idx in top_val_by_col:
                txt = top_val_by_col[c_idx]
            elif txt:
                top_val_by_col[c_idx] = txt

            if prev_tc_id is not None and tc_id == prev_tc_id:
                out_row.append("")
            else:
                out_row.append(txt)
            prev_tc_id = tc_id
        grid.append(out_row)
    return grid


def _read_xlsx_sheets(xlsx_path: str) -> list[tuple[str, list[list[str]]]]:
    """Đọc mọi sheet từ tệp Excel (.xlsx) qua openpyxl hoặc fallback giải nén XML chuẩn."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=False)
        sheets_out: list[tuple[str, list[list[str]]]] = []
        for ws in wb.worksheets:
            # Khôi phục giá trị ô gộp trong bộ nhớ để giữ tiêu đề/nhóm
            merged_Lookup: dict[tuple[int, int], str] = {}
            for m_range in ws.merged_cells.ranges:
                top_val = _clean_cell_text(ws.cell(m_range.min_row, m_range.min_col).value)
                if top_val:
                    for r_i in range(m_range.min_row, m_range.max_row + 1):
                        merged_Lookup[(r_i, m_range.min_col)] = top_val
            rows_grid: list[list[str]] = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                vals = [
                    _clean_cell_text(v) if v is not None else merged_Lookup.get((r_idx, c_idx), "")
                    for c_idx, v in enumerate(row, start=1)
                ]
                if any(vals):
                    rows_grid.append(vals)
            if rows_grid:
                sheets_out.append((ws.title, rows_grid))
        wb.close()
        return sheets_out
    except Exception:
        # Fallback giải nén XML trực tiếp nếu thiếu openpyxl
        sheets_out = []
        with zipfile.ZipFile(xlsx_path, "r") as zf:
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in root_ss.iter():
                    if si.tag.endswith("}si") or si.tag == "si":
                        txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                        shared_strings.append(_clean_cell_text(txt))
            sheet_files = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            for idx, sf in enumerate(sheet_files, start=1):
                root_ws = ET.fromstring(zf.read(sf))
                rows_grid = []
                for row_el in root_ws.iter():
                    if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                        continue
                    row_vals = []
                    for c_el in row_el:
                        if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                            continue
                        c_type = c_el.attrib.get("t", "")
                        v_text = ""
                        for child in c_el:
                            if child.tag.endswith("}v") or child.tag == "v":
                                v_text = child.text or ""
                            elif child.tag.endswith("}is") or child.tag == "is":
                                v_text = "".join(t.text or "" for t in child.iter() if t.tag.endswith("}t") or t.tag == "t")
                        if c_type == "s" and v_text.isdigit() and int(v_text) < len(shared_strings):
                            v_text = shared_strings[int(v_text)]
                        row_vals.append(_clean_cell_text(v_text))
                    if any(row_vals):
                        rows_grid.append(row_vals)
                if rows_grid:
                    sheets_out.append((f"Sheet {idx}", rows_grid))
        return sheets_out


def extract_structured_units_from_file(file_path: str) -> tuple[list[dict], dict, bool]:
    """
    Trích xuất tuần tự các đơn vị nội dung (đoạn văn & dòng bảng kế thừa ngữ cảnh) cho
    .pdf, .docx, .txt, .xlsx, .csv.
    Trả về: (units, doc_meta_info, used_ocr)
    """
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    used_ocr = False

    if ext == ".pdf":
        if fitz is None:
            # Fallback an toàn nếu môi trường thiếu PyMuPDF
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(file_path)
                raw_pages = [(idx + 1, clean_text(pg.extract_text() or "")) for idx, pg in enumerate(reader.pages)]
                raw_pages = [(p_num, txt) for p_num, txt in raw_pages if len(re.sub(r"\s+", "", txt)) >= MIN_PDF_PAGE_CHARS]
                head_text = "\n".join(txt for _, txt in raw_pages[:2])
                doc_title = extract_doc_title(head_text, filename)
                doc_year = extract_doc_year(head_text, file_path)
                doc_code = extract_doc_code(head_text, filename)
                doc_label = _build_doc_display_label(filename, doc_title)
                state = _UniversalDocumentState(doc_label=doc_label)
                for p_num, txt in raw_pages:
                    for ln in txt.splitlines():
                        if ln.strip():
                            state.feed_text_line(ln, p_num)
                state.flush_pending_row()
                return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": head_text}, False
            except Exception as fb_err:
                raise RuntimeError(f"Không thể đọc PDF '{filename}': {fb_err}") from fb_err

        doc = fitz.open(file_path)
        raw_head_pages = []
        ocr_pages_count = 0

        page_payloads = []
        for pno in range(len(doc)):
            page = doc[pno]
            raw_txt = page.get_text("text") or ""
            non_ws_len = len(re.sub(r"\s+", "", raw_txt))

            # Bỏ qua ngay trang trống hoặc trang quá ít ký tự (< 30 ký tự) không chứa ảnh scan
            if non_ws_len < MIN_PDF_PAGE_CHARS and not page.get_images(full=False):
                continue

            if _page_needs_ocr(raw_txt):
                if ocr_pages_count < MAX_OCR_PAGES_PER_FILE:
                    ocr_pages_count += 1
                    used_ocr = True
                    print(f"[OCR] Nhận diện tự động trang {pno + 1} của {filename} (200 DPI)...")
                    ocr_txt = _ocr_pdf_page(page)
                    if len(re.sub(r"\s+", "", ocr_txt)) >= MIN_PDF_PAGE_CHARS:
                        page_payloads.append(("ocr", pno + 1, ocr_txt, []))
                        if pno < 2:
                            raw_head_pages.append(ocr_txt)
                continue

            cleaned_page_txt = clean_text(raw_txt)
            if len(re.sub(r"\s+", "", cleaned_page_txt)) < MIN_PDF_PAGE_CHARS:
                continue

            if pno < 2 and cleaned_page_txt:
                raw_head_pages.append(cleaned_page_txt)

            table_items = []
            table_bboxes = []
            # Chỉ quét find_tables() khi trang có nét kẻ bảng/khung hình học để tăng tốc 5-10x trên giáo trình dài
            try:
                has_rulings = len(page.get_drawings()) >= 4
                if has_rulings:
                    found_tabs = page.find_tables()
                    for t in found_tabs.tables:
                        ex = t.extract()
                        if ex and len(ex) >= 1 and max((len(r) for r in ex), default=0) >= 2:
                            tb = tuple(float(v) for v in t.bbox)
                            table_bboxes.append(tb)
                            table_items.append(("table", tb[1], ex))
            except Exception:
                table_items = []
                table_bboxes = []

            if table_bboxes:
                line_items = [("line", ly0, ltxt) for ly0, ltxt in _extract_pdf_lines_outside_tables(page, table_bboxes)]
                combined_items = sorted(line_items + table_items, key=lambda x: x[1])
            else:
                # Đường dẫn siêu tốc cho trang văn xuôi thuần: đọc trực tiếp theo block tọa độ Y
                blocks = page.get_text("blocks") or []
                text_blocks = [b for b in blocks if len(b) >= 5 and (len(b) < 7 or b[6] == 0) and str(b[4]).strip()]
                text_blocks.sort(key=lambda b: (round(float(b[1]), 1), float(b[0])))
                combined_items = [("line", float(b[1]), str(b[4])) for b in text_blocks]

            page_payloads.append(("native", pno + 1, cleaned_page_txt, combined_items))

        doc.close()

        head_text = clean_text("\n".join(raw_head_pages))
        doc_title = extract_doc_title(head_text, filename)
        doc_year = extract_doc_year(head_text, file_path)
        doc_code = extract_doc_code(head_text, filename)
        doc_label = _build_doc_display_label(filename, doc_title)

        state = _UniversalDocumentState(doc_label=doc_label)
        for mode, p_num, ocr_or_raw, items in page_payloads:
            if mode == "ocr":
                for ln in (ocr_or_raw or "").splitlines():
                    if ln.strip():
                        state.feed_text_line(ln, p_num)
            else:
                for kind, _y, payload in items:
                    if kind == "line":
                        state.feed_text_line(payload, p_num)
                    elif kind == "table":
                        state.feed_table_grid(payload, p_num)
        state.flush_pending_row()
        preview_text = head_text or "\n".join(u["text"] for u in state.units[:12])
        return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": preview_text}, used_ocr

    if ext == ".docx":
        # Duyệt ĐÚNG 1 LƯỢT duy nhất qua doc.element.body để lấy tuần tự đoạn văn & bảng biểu tốc độ cao
        word_doc = DocxDocument(file_path)
        temp_label = os.path.splitext(filename)[0].replace("_", " ").strip()
        state = _UniversalDocumentState(doc_label=temp_label)
        head_paras: list[str] = []
        approx_chars = 0
        logical_page = 1

        for child in word_doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                raw_p = "".join(child.itertext())
                txt = clean_text(raw_p)
                if not txt:
                    continue
                if len(head_paras) < 20:
                    head_paras.append(txt)
                state.feed_text_line(txt, logical_page)
                approx_chars += len(txt)
            elif isinstance(child, CT_Tbl):
                grid = _extract_docx_table_grid(Table(child, word_doc))
                if not grid:
                    continue
                if len(head_paras) < 10:
                    for r in grid[:3]:
                        head_paras.append(" ".join(c for c in r if c))
                state.feed_table_grid(grid, logical_page)
                approx_chars += sum(len(" ".join(r)) for r in grid)

            if approx_chars >= 2400:
                logical_page += 1
                approx_chars = 0

        state.flush_pending_row()
        head_text = clean_text("\n".join(head_paras))
        doc_title = extract_doc_title(head_text, filename)
        doc_year = extract_doc_year(head_text, file_path)
        doc_code = extract_doc_code(head_text, filename)
        doc_label = _build_doc_display_label(filename, doc_title)

        if doc_label != temp_label:
            old_prefix = f"[Tài liệu: {temp_label}]"
            new_prefix = f"[Tài liệu: {doc_label}]"
            for u in state.units:
                if u.get("is_table_row") and str(u.get("text", "")).startswith(old_prefix):
                    u["text"] = new_prefix + u["text"][len(old_prefix) :]

        return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": head_text}, False

    if ext == ".xlsx":
        sheets = _read_xlsx_sheets(file_path)
        first_lines = []
        for s_title, s_grid in sheets[:2]:
            first_lines.append(s_title)
            for r in s_grid[:5]:
                first_lines.append(" ".join(c for c in r if c))
        head_text = clean_text("\n".join(first_lines))
        doc_title = extract_doc_title(head_text, filename)
        doc_year = extract_doc_year(head_text, file_path)
        doc_code = extract_doc_code(head_text, filename)
        doc_label = _build_doc_display_label(filename, doc_title)

        state = _UniversalDocumentState(doc_label=doc_label)
        for s_idx, (s_title, s_grid) in enumerate(sheets, start=1):
            state.flush_pending_row()
            state.major_section = s_title
            state.sub_section = ""
            state.active_headers = []
            # Tách bảng theo các dòng tiêu đề mục (chỉ có 1 ô có chữ) nếu có trong sheet
            cur_table_buf: list[list[str]] = []
            for r in s_grid:
                non_empty = [c for c in r if c]
                if len(non_empty) == 1 and not _looks_like_index_value(non_empty[0]) and len(non_empty[0]) <= 120:
                    if cur_table_buf:
                        state.feed_table_grid(cur_table_buf, s_idx)
                        state.flush_pending_row()
                        cur_table_buf = []
                    state.feed_text_line(non_empty[0], s_idx)
                else:
                    cur_table_buf.append(r)
            if cur_table_buf:
                state.feed_table_grid(cur_table_buf, s_idx)
                state.flush_pending_row()
        return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": head_text}, False

    if ext == ".csv":
        raw_bytes = Path(file_path).read_bytes()
        decoded = ""
        for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
            try:
                decoded = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        sample = decoded[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delim = dialect.delimiter
        except Exception:
            delim = ","
        reader = csv.reader(io.StringIO(decoded), delimiter=delim)
        rows = [[_clean_cell_text(c) for c in r] for r in reader]
        rows = [r for r in rows if any(r)]
        head_text = "\n".join(" ".join(c for c in r if c) for r in rows[:6])
        doc_title = extract_doc_title(head_text, filename)
        doc_year = extract_doc_year(head_text, file_path)
        doc_code = extract_doc_code(head_text, filename)
        doc_label = _build_doc_display_label(filename, doc_title)

        state = _UniversalDocumentState(doc_label=doc_label)
        state.feed_table_grid(rows, 1)
        state.flush_pending_row()
        return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": head_text}, False

    if ext == ".txt":
        raw_text = ""
        for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    raw_text = f.read()
                break
            except UnicodeDecodeError:
                continue
        cleaned = clean_text(raw_text)
        doc_title = extract_doc_title(cleaned[:3000], filename)
        doc_year = extract_doc_year(cleaned[:3000], file_path)
        doc_code = extract_doc_code(cleaned[:3000], filename)
        doc_label = _build_doc_display_label(filename, doc_title)

        state = _UniversalDocumentState(doc_label=doc_label)
        approx_chars = 0
        logical_page = 1
        for ln in cleaned.splitlines():
            if ln.strip():
                state.feed_text_line(ln, logical_page)
                approx_chars += len(ln)
                if approx_chars >= 2400:
                    logical_page += 1
                    approx_chars = 0
        state.flush_pending_row()
        return state.units, {"title": doc_title, "year": doc_year, "doc_code": doc_code, "doc_label": doc_label, "preview": cleaned[:2500]}, False

    return [], {}, False


def extract_clean_text_from_file(file_path: str) -> list[dict]:
    """API tương thích ngược trả về danh sách trang logic từ bộ trích xuất tổng quát."""
    units, info, _ = extract_structured_units_from_file(file_path)
    if not units:
        return []
    pages_map: dict[int, list[str]] = {}
    for u in units:
        p = int(u.get("page", 1) or 1)
        pages_map.setdefault(p, []).append(u["text"])
    return [
        {
            "page": p,
            "text": "\n".join(lines),
            "title": info.get("title", os.path.basename(file_path)),
            "year": str(info.get("year", "")),
            "doc_code": info.get("doc_code", "N/A"),
        }
        for p, lines in sorted(pages_map.items())
    ]


DEFAULT_FOLDERS: dict[str, str] = {
    "Tuyen_sinh_Hoc_phi": "Tuyển sinh & Học phí",
    "Quy_che_Dao_tao": "Quy chế & Đào tạo",
    "De_cuong_Hoc_phan": "Đề cương Học phần",
    "Cong_tac_SV_Hoc_bong": "Công tác Sinh viên & Học bổng",
    "Van_ban_khac": "Văn bản khác",
}
FALLBACK_FOLDER = "Van_ban_khac"
INCOMING_DIR_NAME = "__incoming__"

# Bộ từ khóa phân loại thư mục nghiệp vụ (đã bỏ dấu, so khớp theo ranh giới từ).
# Trọng số: tên tệp x3, tiêu đề văn bản x2, nội dung đầu tệp x1 (tối đa 4 lần xuất hiện).
_FOLDER_KEYWORD_RULES: dict[str, list[tuple[str, int]]] = {
    "Tuyen_sinh_Hoc_phi": [
        ("tuyen sinh", 4), ("xet tuyen", 4), ("to hop mon", 3), ("to hop xet tuyen", 3), ("chi tieu", 3),
        ("hoc phi", 3), ("don gia", 2), ("hoan tra", 3), ("hoc ba", 2), ("diem chuan", 3),
        ("hoc phi du kien", 3), ("muc thu", 2),
    ],
    "Quy_che_Dao_tao": [
        ("quy che", 4), ("quy che dao tao", 5), ("dao tao", 2), ("hoc vu", 3), ("chuong trinh dao tao", 2),
        ("tot nghiep", 3), ("dang ky hoc phan", 3), ("thi cu", 2), ("kiem tra danh gia", 2),
    ],
    "De_cuong_Hoc_phan": [
        ("de cuong", 5), ("hoc phan", 3), ("chuan dau ra", 3), ("ma hoc phan", 4), ("muc tieu hoc phan", 4),
        ("noi dung hoc phan", 3), ("danh gia hoc phan", 3), ("tai lieu tham khao", 2), ("cdr", 2), ("bm dt", 3),
    ],
    "Cong_tac_SV_Hoc_bong": [
        ("hoc bong", 5), ("cong tac sinh vien", 5), ("ctsv", 6), ("ren luyen", 4), ("ky luat", 3),
        ("mien giam", 4), ("mghp", 4), ("ho tro chi phi", 3), ("cong tac xa hoi", 4), ("ctxh", 4),
        ("thi dua khen thuong", 4), ("khen thuong", 3), ("quy tac ung xu", 3), ("ung xu", 3),
    ],
    "Van_ban_khac": [
        ("an toan thong tin", 6), ("an ninh mang", 5), ("bao mat", 2),
    ],
}


def _ascii_words(text: str) -> str:
    return " " + _strip_accents(text or "").replace("_", " ").strip() + " "


def sanitize_folder_name(raw_name: str) -> str:
    """Chuẩn hóa tên thư mục an toàn cho ổ đĩa: bỏ dấu tiếng Việt, chỉ giữ chữ-số, gạch dưới và gạch nối."""
    s = unicodedata.normalize("NFC", str(raw_name or "")).strip()
    s = s.replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_-")
    return s[:60]


def sanitize_folder_path(raw_path: str) -> str:
    """Chuẩn hóa đường dẫn thư mục nhiều cấp (ví dụ: De_cuong_Hoc_phan/Khoa_CNTT/Nganh_KHMT)."""
    normalized = str(raw_path or "").replace("\\", "/").strip("/")
    if not normalized:
        return ""
    segments: list[str] = []
    for part in normalized.split("/"):
        p = part.strip()
        if not p or p in (".", "..") or p.startswith((".", "__")):
            continue
        clean_seg = sanitize_folder_name(p)
        if clean_seg and not clean_seg.startswith("__"):
            segments.append(clean_seg)
        if len(segments) >= 8:
            break
    return "/".join(segments)


def folder_display_label(folder_name: str) -> str:
    norm = str(folder_name or "").replace("\\", "/").strip("/")
    if not norm or norm.lower() == ROOT_FOLDER_SENTINEL:
        return "Ngoài thư mục (Gốc)"
    leaf = norm.split("/")[-1]
    return DEFAULT_FOLDERS.get(leaf) or leaf.replace("_", " ")


def _is_hidden_name(name: str) -> bool:
    return name.startswith((".", "__", "~$"))


def ensure_default_folders(data_dir: str = DATA_PATH, only_if_empty: bool = False) -> list[str]:
    os.makedirs(data_dir, exist_ok=True)
    if only_if_empty and list_data_folders(data_dir):
        return []
    created = []
    for fname in DEFAULT_FOLDERS:
        fp = os.path.join(data_dir, fname)
        if not os.path.isdir(fp):
            os.makedirs(fp, exist_ok=True)
            created.append(fname)
    return created


def list_all_folder_paths(data_dir: str = DATA_PATH) -> list[str]:
    """Quét đệ quy toàn bộ đường dẫn tương đối các thư mục nghiệp vụ đa cấp trong data/."""
    if not os.path.isdir(data_dir):
        return []
    found: list[str] = []
    for root, dirs, _files in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not _is_hidden_name(d))
        for d in dirs:
            full_dir = os.path.join(root, d)
            try:
                rel = os.path.relpath(full_dir, data_dir).replace("\\", "/").strip("/")
            except ValueError:
                continue
            if rel and rel != "." and not rel.startswith(".."):
                found.append(rel)

    default_order = list(DEFAULT_FOLDERS.keys())

    def _sort_key(path_str: str):
        root_seg = path_str.split("/")[0]
        if root_seg in DEFAULT_FOLDERS:
            return (0, default_order.index(root_seg), path_str.lower())
        return (1, 0, path_str.lower())

    found.sort(key=_sort_key)
    return found


def list_data_folders(data_dir: str = DATA_PATH, parent: str = "") -> list[str]:
    """Danh sách thư mục con trực tiếp trong data/ (nếu parent rỗng: trả về các thư mục gốc; ngược lại: trả về đường dẫn đầy đủ con trực tiếp)."""
    if not os.path.isdir(data_dir):
        return []
    parent_clean = sanitize_folder_path(parent) if parent else ""
    base_dir = os.path.join(data_dir, *parent_clean.split("/")) if parent_clean else data_dir
    if not os.path.isdir(base_dir):
        return []
    found = []
    for name in os.listdir(base_dir):
        if _is_hidden_name(name):
            continue
        if os.path.isdir(os.path.join(base_dir, name)):
            found.append(f"{parent_clean}/{name}" if parent_clean else name)
    if not parent_clean:
        default_order = list(DEFAULT_FOLDERS.keys())
        defaults = [n for n in default_order if n in found]
        customs = sorted((n for n in found if n not in DEFAULT_FOLDERS), key=lambda x: x.lower())
        return defaults + customs
    return sorted(found, key=lambda x: x.lower())


def get_file_folder(file_path: str, data_dir: str = DATA_PATH) -> str:
    """Đường dẫn thư mục tương đối đầy đủ (POSIX) chứa tệp trong data/ (VD: De_cuong_Hoc_phan/Khoa_CNTT/Nganh_KHMT); rỗng nếu ở gốc data/."""
    try:
        rel_dir = os.path.relpath(os.path.dirname(os.path.abspath(file_path)), os.path.abspath(data_dir))
    except ValueError:
        return ""
    if rel_dir in (".", ""):
        return ""
    norm = rel_dir.replace("\\", "/").strip("/")
    return "" if norm.startswith("..") else norm


def find_data_file_path(filename: str, data_dir: str = DATA_PATH) -> str | None:
    """Tìm đường dẫn vật lý của tệp theo tên (tên tệp là duy nhất toàn kho tri thức)."""
    if not filename:
        return None
    target = os.path.basename(filename)
    for p in _iter_valid_data_files(data_dir):
        if os.path.basename(p) == target:
            return p
    low_target = target.lower()
    for p in _iter_valid_data_files(data_dir):
        if os.path.basename(p).lower() == low_target:
            return p
    return None


def classify_document_folder(
    filename: str,
    title: str = "",
    preview: str = "",
    available_folders: list[str] | None = None,
    return_score: bool = False,
):
    """Tự động nhận diện nội dung và chọn thư mục phù hợp; mặc định đưa vào Van_ban_khac khi không đủ căn cứ."""
    fname_w = _ascii_words(os.path.splitext(os.path.basename(filename or ""))[0])
    title_w = _ascii_words(title)
    prev_w = _ascii_words((preview or "")[:6000])
    folders = list(available_folders or DEFAULT_FOLDERS.keys())

    scores: dict[str, float] = {}
    for folder, rules in _FOLDER_KEYWORD_RULES.items():
        if folder not in folders:
            continue
        total = 0.0
        for kw, weight in rules:
            needle = f" {kw} "
            in_f = 1 if needle in fname_w else 0
            in_t = 1 if needle in title_w else 0
            cnt_p = min(prev_w.count(needle), 4)
            total += weight * (3 * in_f + 2 * in_t + cnt_p)
        scores[folder] = total

    # Thư mục do Admin tự tạo: khớp theo các từ trong tên thư mục
    for folder in folders:
        if folder in DEFAULT_FOLDERS:
            continue
        toks = [t for t in _strip_accents(folder).split("_") if len(t) >= 4]
        total = 0.0
        for t in toks:
            needle = f" {t} "
            total += 5 * (3 * (needle in fname_w) + 2 * (needle in title_w) + min(prev_w.count(needle), 4))
        scores[folder] = total

    if not scores:
        return (FALLBACK_FOLDER, 0.0) if return_score else FALLBACK_FOLDER
    order = list(DEFAULT_FOLDERS.keys()) + [f for f in folders if f not in DEFAULT_FOLDERS]
    best = max(scores.items(), key=lambda kv: (kv[1], -order.index(kv[0]) if kv[0] in order else -999))
    chosen = best[0] if best[1] >= 6 else FALLBACK_FOLDER
    return (chosen, float(best[1])) if return_score else chosen


def _iter_valid_data_files(data_dir: str = DATA_PATH) -> list[str]:
    """Quét ĐỆ QUY toàn bộ tệp hợp lệ (.pdf, .docx, .txt, .xlsx, .csv) trong data/ và các thư mục con;
    tự động bỏ qua tệp khóa tạm (~$*, .tmp) và thư mục tạm (__*, .*)."""
    if not os.path.isdir(data_dir):
        return []
    valid_paths: list[str] = []
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not _is_hidden_name(d))
        for fname in sorted(files):
            if _is_hidden_name(fname):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in TEMP_SKIP_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
                continue
            full_path = os.path.join(root, fname)
            if os.path.isfile(full_path):
                valid_paths.append(full_path)
    return valid_paths


def organize_root_files_into_folders(data_dir: str = DATA_PATH) -> list[dict]:
    """Chuyển các tệp nằm trực tiếp ở gốc data/ vào đúng thư mục nghiệp vụ (chỉ tạo 5 thư mục mặc định nếu kho đang trống thư mục)."""
    ensure_default_folders(data_dir, only_if_empty=True)
    moved: list[dict] = []
    folders = list_data_folders(data_dir)
    if not folders:
        return moved
    try:
        root_entries = sorted(os.listdir(data_dir))
    except Exception:
        return moved
    for fname in root_entries:
        if _is_hidden_name(fname):
            continue
        src_path = os.path.join(data_dir, fname)
        ext = os.path.splitext(fname)[1].lower()
        if not os.path.isfile(src_path) or ext in TEMP_SKIP_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
            continue
        if not _is_file_ready_for_reading(src_path, wait_sec=0.15):
            continue
        # Bước 1: phân loại nhanh theo tên tệp; chỉ đọc nội dung (có thể OCR) khi tên tệp chưa đủ căn cứ
        target_folder, name_score = classify_document_folder(
            fname, available_folders=folders, return_score=True
        )
        if name_score < 12:
            title, preview = "", ""
            try:
                units, info, _used_ocr = extract_structured_units_from_file(src_path)
                title = str(info.get("title", "") or "")
                preview = str(info.get("preview", "") or "")
                if not preview and units:
                    preview = " ".join(str(u.get("text", "")) for u in units[:8])
            except Exception as exc:
                print(f"[ORGANIZE] Không đọc được nội dung '{fname}' để phân loại, dùng tên tệp: {exc}")
            target_folder = classify_document_folder(fname, title=title, preview=preview, available_folders=folders)
        if target_folder not in folders:
            target_folder = FALLBACK_FOLDER if FALLBACK_FOLDER in folders else folders[0]
        dest_dir = os.path.join(data_dir, target_folder)
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, fname)
        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.replace(src_path, dest_path)
        moved.append({"filename": fname, "folder": target_folder})
        print(f"[ORGANIZE] {fname} -> {target_folder}/")
    return moved


def build_chunks_for_file_timed(
    file_path: str,
    departments: dict = None,
    folder_override: str | None = None,
) -> tuple[list[Document], dict]:
    """
    Trích xuất cấu trúc + phân mảnh bảo toàn dòng bảng/đoạn văn và đo thời gian xử lý chi tiết.
    Trả về: (chunks, metrics_dict)
    """
    t0 = time.perf_counter()
    filename = os.path.basename(file_path)
    if departments is None:
        departments = load_departments(DEPARTMENTS_PATH)

    units, info, used_ocr = extract_structured_units_from_file(file_path)
    parse_ocr_sec = round(time.perf_counter() - t0, 4)
    if not units:
        return [], {
            "filename": filename,
            "chunks_count": 0,
            "parse_ocr_sec": parse_ocr_sec,
            "used_ocr": used_ocr,
        }

    dept_key, dept_info = match_department_for_file(filename, departments, content_preview=info.get("preview", ""))
    file_mtime = round(os.path.getmtime(file_path), 2)
    folder_name = folder_override if folder_override is not None else get_file_folder(file_path)
    base_meta = {
        "source": filename,
        "folder": folder_name,
        "category": folder_name,
        "title": info.get("title", filename),
        "year": str(info.get("year", "")),
        "doc_code": info.get("doc_code", "N/A"),
        "file_mtime": file_mtime,
        "dept_key": dept_key,
        "dept_name": dept_info.get("name", "Phòng Đào tạo (VLUTE)"),
        "dept_location": dept_info.get("location", ""),
        "dept_phone": dept_info.get("phone", ""),
        "dept_email": dept_info.get("email", ""),
    }

    chunks = _units_to_logical_chunks(
        units=units,
        doc_label=info.get("doc_label", filename),
        base_meta=base_meta,
        max_chars=MAX_CHUNK_CHARS,
    )
    total_parse_sec = round(time.perf_counter() - t0, 4)
    print(f"📖 Đã bóc tách cấu trúc tự động: {filename} -> {len(chunks)} chunks ({total_parse_sec:.2f}s)")
    print(f"   ↳ Tiêu đề: {base_meta['title']} | Mã: {base_meta['doc_code']} | Năm: {base_meta['year']}")

    return chunks, {
        "filename": filename,
        "title": base_meta["title"],
        "chunks_count": len(chunks),
        "parse_ocr_sec": total_parse_sec,
        "used_ocr": used_ocr,
    }


def build_chunks_for_file(file_path: str, departments: dict = None) -> list[Document]:
    chunks, _ = build_chunks_for_file_timed(file_path, departments=departments)
    return chunks


def build_page_documents_for_file(file_path: str, departments: dict = None) -> list[Document]:
    return build_chunks_for_file(file_path, departments=departments)


def register_kb_change_listener(listener) -> None:
    """Đăng ký callback tự động làm mới lexicon/BM25/cache khi kho tri thức có thay đổi."""
    if callable(listener) and listener not in _KB_CHANGE_LISTENERS:
        _KB_CHANGE_LISTENERS.append(listener)


def create_vector_db() -> dict:
    """Xây dựng sạch toàn bộ chỉ mục ChromaDB từ thư mục data/ (quét đệ quy theo thư mục nghiệp vụ)."""
    t_all = time.perf_counter()
    temp_db_path = str(BASE_DIR / "chroma_db_temp")
    backup_db_path = str(BASE_DIR / "chroma_db_old")

    if os.path.exists(temp_db_path):
        shutil.rmtree(temp_db_path, ignore_errors=True)

    ensure_default_folders(DATA_PATH, only_if_empty=True)

    departments = load_departments(DEPARTMENTS_PATH)
    chunks: list[Document] = []
    per_file_metrics: dict[str, dict] = {}
    parse_total = 0.0

    for file_path in _iter_valid_data_files(DATA_PATH):
        fname = os.path.basename(file_path)
        try:
            if not _is_file_ready_for_reading(file_path, wait_sec=0.1):
                continue
            file_chunks, f_meta = build_chunks_for_file_timed(file_path, departments)
            parse_total += float(f_meta.get("parse_ocr_sec", 0.0))
            f_meta["folder"] = get_file_folder(file_path)
            per_file_metrics[fname] = f_meta
            if file_chunks:
                chunks.extend(file_chunks)
        except Exception as exc:
            print(f"⚠️ Lỗi xử lý tệp {fname}: {exc}")

    print(f"🧩 Tổng số chunks tạo thành từ {len(per_file_metrics)} tài liệu: {len(chunks)}.")
    embedding_model = get_ingest_embedding_model()

    t_emb0 = time.perf_counter()
    try:
        vector_db = Chroma(
            persist_directory=temp_db_path,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
        )
        embed_and_add_chunks(vector_db, chunks)
        del vector_db
    except Exception as build_err:
        if os.path.exists(temp_db_path):
            shutil.rmtree(temp_db_path, ignore_errors=True)
        raise build_err
    embed_total = round(time.perf_counter() - t_emb0, 4)

    total_chunk_count = max(len(chunks), 1)
    for fname, f_meta in per_file_metrics.items():
        share = float(f_meta.get("chunks_count", 0)) / total_chunk_count
        f_emb = round(embed_total * share, 4)
        f_meta["embed_sec"] = f_emb
        f_meta["lexicon_sec"] = 0.0
        f_meta["total_sec"] = round(float(f_meta.get("parse_ocr_sec", 0.0)) + f_emb, 2)

    if os.path.exists(backup_db_path):
        shutil.rmtree(backup_db_path, ignore_errors=True)

    try:
        if os.path.exists(DB_PATH):
            os.replace(DB_PATH, backup_db_path)
        os.replace(temp_db_path, DB_PATH)
        if os.path.exists(backup_db_path):
            shutil.rmtree(backup_db_path, ignore_errors=True)
    except PermissionError:
        shutil.copytree(temp_db_path, DB_PATH, dirs_exist_ok=True)
        shutil.rmtree(temp_db_path, ignore_errors=True)

    total_sec = round(time.perf_counter() - t_all, 2)
    print(f"✅ Đã khởi tạo sạch ChromaDB ({len(chunks)} chunks) trong {total_sec:.2f}s (nhúng vector {embed_total:.2f}s)!")
    return {
        "total_documents": len(per_file_metrics),
        "total_chunks": len(chunks),
        "parse_ocr_sec": round(parse_total, 2),
        "embed_sec": round(embed_total, 2),
        "total_sec": total_sec,
        "files": per_file_metrics,
        "file_timings": per_file_metrics,
    }


def sync_knowledge_base_from_data_dir(vector_db=None, data_dir: str | None = None) -> dict:
    """
    Đồng bộ tăng cường kho tri thức từ data/ (quét đệ quy các thư mục nghiệp vụ) vào chroma_db:
    - Tệp mới / tệp đã sửa  -> đọc + OCR, nhúng vector theo lô (batch=32).
    - Tệp bị xóa            -> xóa vector tương ứng.
    - Tệp đổi thư mục       -> chỉ cập nhật metadata folder/category (KHÔNG nhúng lại).
    """
    target_data_dir = data_dir or DATA_PATH
    if vector_db is None:
        vector_db = Chroma(
            persist_directory=DB_PATH,
            embedding_function=get_ingest_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )

    # Bảo toàn nguyên vẹn các tệp lưu trực tiếp ở thư mục gốc data/ (folder == "") — không tự đẩy vào Van_ban_khac
    moved_root: list[dict] = []

    departments = load_departments(DEPARTMENTS_PATH)
    disk_files: dict[str, tuple[str, float, str]] = {}
    duplicates: list[str] = []
    for full_path in _iter_valid_data_files(target_data_dir):
        fname = os.path.basename(full_path)
        if fname in disk_files:
            duplicates.append(fname)
            continue
        disk_files[fname] = (
            full_path,
            round(os.path.getmtime(full_path), 2),
            get_file_folder(full_path, target_data_dir),
        )
    if duplicates:
        print(f"[AUTO-SYNC] Cảnh báo trùng tên tệp ở nhiều thư mục (bỏ qua bản sau): {duplicates}")

    existing = vector_db.get(include=["metadatas"])
    existing_ids = existing.get("ids") or []
    existing_metas = existing.get("metadatas") or []

    ids_by_src: dict[str, list] = {}
    metas_by_src: dict[str, list] = {}
    mtime_by_src: dict[str, float] = {}
    folder_by_src: dict[str, str | None] = {}
    for cid, meta in zip(existing_ids, existing_metas):
        meta_dict = dict(meta or {})
        src = os.path.basename(str(meta_dict.get("source", "") or ""))
        if not src:
            continue
        ids_by_src.setdefault(src, []).append(cid)
        metas_by_src.setdefault(src, []).append(meta_dict)
        if src not in mtime_by_src and meta_dict.get("file_mtime") is not None:
            try:
                mtime_by_src[src] = float(meta_dict.get("file_mtime"))
            except (TypeError, ValueError):
                pass
        if src not in folder_by_src:
            raw_fld = meta_dict.get("folder") if "folder" in meta_dict else meta_dict.get("category")
            folder_by_src[src] = str(raw_fld or "")

    added, updated, deleted, skipped, folder_synced = [], [], [], [], []
    file_timings: dict[str, dict] = {}
    total_parse_sec = 0.0
    total_embed_sec = 0.0

    # 1. Xóa chunk của tệp đã bị gỡ khỏi data/
    for src in list(ids_by_src.keys()):
        if src not in disk_files:
            vector_db.delete(where={"source": src})
            deleted.append(src)
            print(f"[AUTO-SYNC] Đã xóa khỏi ChromaDB: {src}")

    # 2. Kiểm tra tệp cập nhật / đổi thư mục
    for src, (full_path, disk_mtime, disk_folder) in disk_files.items():
        if src not in ids_by_src or src in deleted:
            continue
        stored_mtime = mtime_by_src.get(src)
        stored_folder = folder_by_src.get(src)
        if stored_mtime is not None and abs(disk_mtime - stored_mtime) > 1.0:
            if not _is_file_ready_for_reading(full_path, wait_sec=0.15):
                skipped.append(src)
                continue
            try:
                new_chunks, f_meta = build_chunks_for_file_timed(full_path, departments)
            except Exception as file_err:
                print(f"[WARN] Bỏ qua tệp lỗi '{src}': {file_err}")
                skipped.append(src)
                continue
            vector_db.delete(where={"source": src})
            emb_s = embed_and_add_chunks(vector_db, new_chunks)
            f_meta["embed_sec"] = emb_s
            f_meta["total_sec"] = round(float(f_meta["parse_ocr_sec"]) + emb_s, 2)
            f_meta["folder"] = disk_folder
            file_timings[src] = f_meta
            total_parse_sec += float(f_meta["parse_ocr_sec"])
            total_embed_sec += emb_s
            updated.append(src)
            print(f"[AUTO-SYNC] Đã cập nhật ({len(new_chunks)} chunks, {f_meta['total_sec']:.2f}s): {src}")
            continue

        need_meta_update = stored_mtime is None or stored_folder != disk_folder
        if need_meta_update:
            src_ids = ids_by_src[src]
            if src_ids:
                new_metas = []
                for m in metas_by_src[src]:
                    nm = dict(m)
                    if stored_mtime is None:
                        nm["file_mtime"] = disk_mtime
                    nm["folder"] = disk_folder
                    nm["category"] = disk_folder
                    new_metas.append(nm)
                vector_db._collection.update(ids=src_ids, metadatas=new_metas)
                if stored_folder != disk_folder:
                    folder_synced.append(src)

    # 3. Nạp tệp mới
    for src, (full_path, _disk_mtime, disk_folder) in disk_files.items():
        if src not in ids_by_src:
            if not _is_file_ready_for_reading(full_path, wait_sec=0.15):
                skipped.append(src)
                continue
            try:
                new_chunks, f_meta = build_chunks_for_file_timed(full_path, departments)
            except Exception as file_err:
                print(f"[WARN] Bỏ qua tệp lỗi '{src}': {file_err}")
                skipped.append(src)
                continue
            if new_chunks:
                emb_s = embed_and_add_chunks(vector_db, new_chunks)
                f_meta["embed_sec"] = emb_s
                f_meta["total_sec"] = round(float(f_meta["parse_ocr_sec"]) + emb_s, 2)
                f_meta["folder"] = disk_folder
                file_timings[src] = f_meta
                total_parse_sec += float(f_meta["parse_ocr_sec"])
                total_embed_sec += emb_s
                added.append(src)
                print(f"[AUTO-SYNC] Đã nạp mới ({len(new_chunks)} chunks, {f_meta['total_sec']:.2f}s): {src}")

    result = {
        "changed": bool(added or updated or deleted),
        "added": added,
        "updated": updated,
        "deleted": deleted,
        "skipped": skipped,
        "folder_synced": folder_synced,
        "moved_root": moved_root,
        "duplicates": duplicates,
        "parse_ocr_sec": round(total_parse_sec, 4),
        "embed_sec": round(total_embed_sec, 4),
        "lexicon_sec": 0.0,
        "file_timings": file_timings,
        "lexicon_diff": {},
    }
    if result["changed"]:
        t_lex0 = time.perf_counter()
        for listener in list(_KB_CHANGE_LISTENERS):
            try:
                cb_out = listener(vector_db, result)
                if isinstance(cb_out, dict) and cb_out:
                    result["lexicon_diff"] = cb_out
            except Exception as cb_err:
                print(f"[WARN] KB change listener error: {cb_err}")
        lex_s = round(time.perf_counter() - t_lex0, 4)
        result["lexicon_sec"] = lex_s
        if file_timings:
            per_f_lex = round(lex_s / len(file_timings), 4)
            for fm in file_timings.values():
                fm["lexicon_sec"] = per_f_lex
                fm["total_sec"] = round(
                    float(fm.get("parse_ocr_sec", 0.0)) + float(fm.get("embed_sec", 0.0)) + per_f_lex,
                    2,
                )
    return result


if __name__ == "__main__":
    create_vector_db()
