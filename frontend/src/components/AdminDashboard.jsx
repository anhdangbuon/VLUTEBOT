import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronRight,
  Clock,
  Cpu,
  Database,
  Edit3,
  Eye,
  EyeOff,
  FileSpreadsheet,
  Folder,
  FolderOpen,
  FolderPlus,
  HardDrive,
  KeyRound,
  Layers,
  Lock,
  LogOut,
  MoreVertical,
  MoveRight,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  UploadCloud,
  User,
  X,
} from "lucide-react";

const FM_EASE_OUT = [0.22, 1, 0.36, 1];
const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".xlsx", ".csv"];
const SESSION_TOKEN_KEY = "vlute_admin_token";

const MODEL_PURPOSE_NOTES = {
  "openai/gpt-oss-120b":
    "Khuyên dùng mặc định — Cân bằng tốt nhất giữa tốc độ phản hồi và độ chính xác khi suy luận quy chế.",
  "qwen/qwen3-32b":
    "Tối ưu tiếng Việt, đọc hiểu tốt bảng biểu học phí, mã ngành và thuật ngữ hành chính.",
  "llama-3.3-70b-versatile":
    "Tốc độ phản hồi cực nhanh, phù hợp các câu hỏi tra cứu ngắn gọn.",
  "gemini-2.5-flash":
    "Ngữ cảnh lớn, xử lý tốt các câu hỏi tổng hợp từ nhiều văn bản dài.",
  "local-lm-studio":
    "Chạy mô hình nội bộ (Offline), đảm bảo bảo mật dữ liệu tuyệt đối.",
};

const MODEL_TOPK_CONFIG = {
  "local-lm-studio": {
    defaultTopK: 3,
    range: "2–4",
    advice: "giữ ngữ cảnh gọn để chạy Offline trên CPU/GPU nhanh, tránh nghẽn prefill.",
  },
  "qwen/qwen3-32b": {
    defaultTopK: 6,
    range: "5–8",
    advice: "cân bằng tốc độ và độ chính xác.",
  },
  "llama-3.3-70b-versatile": {
    defaultTopK: 7,
    range: "5–8",
    advice: "trả lời nhanh, bám sát quy định.",
  },
  "openai/gpt-oss-120b": {
    defaultTopK: 8,
    range: "6–10",
    advice: "tổng hợp tốt các câu hỏi so sánh nhiều bảng biểu.",
  },
  "gemini-2.5-flash": {
    defaultTopK: 10,
    range: "8–12",
    advice: "cửa sổ ngữ cảnh lớn, tổng hợp tốt văn bản quy chế dài.",
  },
};

// Đồng bộ thứ tự 1-1 với dropdown "1. LLM Sinh Câu Trả Lời"
const MODEL_TOPK_REFERENCE_LIST = [
  { id: "openai/gpt-oss-120b", defaultTopK: 8, range: "6–10", summary: "So sánh nhiều bảng biểu" },
  { id: "qwen/qwen3-32b", defaultTopK: 6, range: "5–8", summary: "Cân bằng tốc độ & độ chính xác" },
  { id: "llama-3.3-70b-versatile", defaultTopK: 7, range: "5–8", summary: "Trả lời nhanh, bám sát quy định" },
  { id: "local-lm-studio", defaultTopK: 3, range: "2–4", summary: "Offline nhanh, tránh nghẽn prefill" },
  { id: "gemini-2.5-flash", defaultTopK: 10, range: "8–12", summary: "Ngữ cảnh lớn, văn bản quy chế dài" },
];

function buildKeepBothPreviewName(rawName, takenLowerSet) {
  const dotIdx = rawName.lastIndexOf(".");
  const stem = dotIdx > 0 ? rawName.slice(0, dotIdx) : rawName;
  const ext = dotIdx > 0 ? rawName.slice(dotIdx) : "";
  if (!takenLowerSet.has(rawName.toLowerCase())) {
    return rawName;
  }
  let idx = 1;
  while (idx < 1000) {
    const candidate = `${stem} (${idx})${ext}`;
    if (!takenLowerSet.has(candidate.toLowerCase())) {
      return candidate;
    }
    idx += 1;
  }
  return `${stem} (${Date.now()})${ext}`;
}

function formatSec(val) {
  const num = Number(val);
  if (!Number.isFinite(num) || num < 0) return "0.00";
  return num.toFixed(2);
}

export default function AdminDashboard({ branding, onOpenChat }) {
  const [token, setToken] = useState(() => {
    try {
      return sessionStorage.getItem(SESSION_TOKEN_KEY) || "";
    } catch {
      return "";
    }
  });

  // Login form states
  const [usernameInput, setUsernameInput] = useState("");
  const [passwordInput, setPasswordInput] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [isLoggingIn, setIsLoggingIn] = useState(false);
  const [loginError, setLoginError] = useState("");

  // Core overview, folders & documents states
  const [kpis, setKpis] = useState({
    total_documents: 0,
    total_chunks: 0,
    active_model: "openai/gpt-oss-120b",
    active_model_label: "OpenAI GPT-OSS 120B (Groq LPU)",
    avg_ingest_time_sec: 0,
    latest_ingest_time_sec: 0,
    top_k: 8,
  });
  const [folders, setFolders] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [activeFolder, setActiveFolder] = useState(null); // null => Tất cả tệp; string => inside folder
  const [docSearchQuery, setDocSearchQuery] = useState("");

  // Folder CRUD UI states
  const [showCreateFolderBox, setShowCreateFolderBox] = useState(false);
  const [newFolderName, setNewFolderName] = useState("");
  const [isCreatingFolder, setIsCreatingFolder] = useState(false);

  const [renamingFolder, setRenamingFolder] = useState(null); // { name, label }
  const [renameFolderValue, setRenameFolderValue] = useState("");
  const [isRenamingFolder, setIsRenamingFolder] = useState(false);

  const [deletingFolderTarget, setDeletingFolderTarget] = useState(null); // folder obj
  const [isDeletingFolder, setIsDeletingFolder] = useState(false);
  const [selectedFolders, setSelectedFolders] = useState(() => new Set());
  const [confirmBatchDeleteFoldersModal, setConfirmBatchDeleteFoldersModal] = useState(false);
  const [isBatchDeletingFolders, setIsBatchDeletingFolders] = useState(false);
  const [folderNotice, setFolderNotice] = useState(null);
  const [openFolderMenu, setOpenFolderMenu] = useState(null);

  // Batch checkbox selection & row processing spinner states
  const [selectedFiles, setSelectedFiles] = useState(() => new Set());
  const [processingFiles, setProcessingFiles] = useState(() => new Set());
  const [batchMoveTarget, setBatchMoveTarget] = useState("");
  const [confirmBatchDelete, setConfirmBatchDelete] = useState(false);
  const [confirmSingleDelete, setConfirmSingleDelete] = useState(null);

  // Core AI Models / VectorDB config
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("openai/gpt-oss-120b");
  const [topKInput, setTopKInput] = useState(8);
  const [vectorDbInfo, setVectorDbInfo] = useState({
    connected: true,
    total_chunks: 0,
  });
  const [isSavingModel, setIsSavingModel] = useState(false);
  const [isSavingTopK, setIsSavingTopK] = useState(false);
  const [configNotice, setConfigNotice] = useState(null);

  // Sequential Queue Upload state + collapsible panel + duplicate modal
  const [uploadTargetMode, setUploadTargetMode] = useState("__auto__"); // "__auto__" or folder.name
  const [showUploadPanel, setShowUploadPanel] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [duplicateUploadPrompt, setDuplicateUploadPrompt] = useState(null);
  const [uploadQueue, setUploadQueue] = useState({
    active: false,
    currentIdx: 0,
    total: 0,
    completed: 0,
    currentName: "",
    stageLabel: "",
  });
  const [fileProgress, setFileProgress] = useState(0);
  const [liveElapsedSec, setLiveElapsedSec] = useState(0);
  const [lastUploadSummary, setLastUploadSummary] = useState(null);
  const [uploadError, setUploadError] = useState(null);

  // Loading states
  const [isLoading, setIsLoading] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);

  // Chunk Explorer Modal
  const [chunkModalOpen, setChunkModalOpen] = useState(false);
  const [chunkModalDoc, setChunkModalDoc] = useState(null);
  const [chunkModalLoading, setChunkModalLoading] = useState(false);
  const [chunkModalFilter, setChunkModalFilter] = useState("");
  const [chunkModalError, setChunkModalError] = useState("");

  // Fast Test Retrieval states
  const [testQuery, setTestQuery] = useState("");
  const [isTestingRetrieval, setIsTestingRetrieval] = useState(false);
  const [retrievalResult, setRetrievalResult] = useState(null);
  const [retrievalError, setRetrievalError] = useState("");

  const fileInputRef = useRef(null);
  const timerIntervalRef = useRef(null);
  const progressPollRef = useRef(null);
  const fileAnimIntervalRef = useRef(null);
  const fileStartPerfRef = useRef(0);
  const dragDepthRef = useRef(0);

  const logoUrl = branding?.logo_url || "/assets/logo_vlute.png";
  const avatarUrl = branding?.avatar_url || "/assets/lucas_avatar.png";

  const clearAuthAndReturnToLogin = useCallback((msg = "") => {
    try {
      sessionStorage.removeItem(SESSION_TOKEN_KEY);
    } catch {
      // ignore storage error
    }
    setToken("");
    setChunkModalOpen(false);
    if (msg) {
      setLoginError(msg);
    }
  }, []);

  const adminFetch = useCallback(
    async (url, options = {}) => {
      const currentToken = token || sessionStorage.getItem(SESSION_TOKEN_KEY) || "";
      const headers = new Headers(options.headers || {});
      if (currentToken) {
        headers.set("Authorization", `Bearer ${currentToken}`);
      }
      const res = await fetch(url, { ...options, headers });
      if (res.status === 401) {
        clearAuthAndReturnToLogin("Phiên đăng nhập đã hết hạn hoặc không hợp lệ. Vui lòng đăng nhập lại.");
        const unauthErr = new Error("Unauthorized");
        unauthErr.isUnauthorized = true;
        throw unauthErr;
      }
      return res;
    },
    [clearAuthAndReturnToLogin, token]
  );

  const applyOverviewPayload = useCallback((data) => {
    if (!data) return;
    if (data.kpis) {
      setKpis(data.kpis);
      if (data.kpis.top_k != null) {
        setTopKInput(data.kpis.top_k);
      }
      setVectorDbInfo((prev) => ({
        ...prev,
        total_chunks: data.kpis.total_chunks ?? prev.total_chunks,
      }));
    }
    if (Array.isArray(data.folders)) {
      setFolders(data.folders);
      const validFolders = new Set(data.folders.map((f) => f.name).filter(Boolean));
      setSelectedFolders((prev) => {
        const next = new Set();
        prev.forEach((n) => {
          if (validFolders.has(n)) next.add(n);
        });
        return next;
      });
      setBatchMoveTarget((prev) => {
        if (prev === "__root__" || (prev && data.folders.some((f) => f.name === prev))) return prev;
        const firstReal = data.folders.find((f) => f.name);
        return firstReal ? firstReal.name : "__root__";
      });
    }
    if (Array.isArray(data.documents)) {
      setDocuments(data.documents);
      const validNames = new Set(data.documents.map((d) => d.filename));
      setSelectedFiles((prev) => {
        const next = new Set();
        prev.forEach((n) => {
          if (validNames.has(n)) next.add(n);
        });
        return next;
      });
    }
  }, []);

  const fetchAllAdminData = useCallback(
    async (silent = false) => {
      if (!token) return;
      if (!silent) setIsRefreshing(true);
      try {
        const [docsRes, modelsRes] = await Promise.all([
          adminFetch("/api/admin/documents"),
          adminFetch("/api/admin/models"),
        ]);

        if (docsRes.ok) {
          applyOverviewPayload(await docsRes.json());
        }

        if (modelsRes.ok) {
          const modelsData = await modelsRes.json();
          if (Array.isArray(modelsData.models)) setModels(modelsData.models);
          if (modelsData.active_model) setSelectedModel(modelsData.active_model);
          if (modelsData.top_k != null) setTopKInput(modelsData.top_k);
          if (modelsData.vector_db) setVectorDbInfo(modelsData.vector_db);
        }
      } catch (err) {
        if (!err.isUnauthorized) {
          console.error("Failed to fetch admin portal data:", err);
        }
      } finally {
        setIsLoading(false);
        setIsRefreshing(false);
      }
    },
    [adminFetch, applyOverviewPayload, token]
  );

  useEffect(() => {
    if (token) {
      setIsLoading(true);
      fetchAllAdminData(false);
    }
    return () => {
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
      if (progressPollRef.current) clearInterval(progressPollRef.current);
      if (fileAnimIntervalRef.current) clearInterval(fileAnimIntervalRef.current);
    };
  }, [token, fetchAllAdminData]);

  // Đóng menu 3 chấm của thẻ thư mục khi click ra ngoài hoặc nhấn Escape
  useEffect(() => {
    if (!openFolderMenu) return undefined;
    const handleOutsideClick = () => setOpenFolderMenu(null);
    const handleEscKey = (e) => {
      if (e.key === "Escape") setOpenFolderMenu(null);
    };
    document.addEventListener("click", handleOutsideClick);
    document.addEventListener("keydown", handleEscKey);
    return () => {
      document.removeEventListener("click", handleOutsideClick);
      document.removeEventListener("keydown", handleEscKey);
    };
  }, [openFolderMenu]);

  // Tự động tắt các thanh thông báo xanh phản hồi thao tác sau 3.5 giây
  useEffect(() => {
    if (configNotice?.type !== "success") return undefined;
    const timer = setTimeout(() => setConfigNotice(null), 3500);
    return () => clearTimeout(timer);
  }, [configNotice]);

  useEffect(() => {
    if (folderNotice?.type !== "success") return undefined;
    const timer = setTimeout(() => setFolderNotice(null), 3500);
    return () => clearTimeout(timer);
  }, [folderNotice]);

  useEffect(() => {
    if (uploadQueue.active || !lastUploadSummary) return undefined;
    const timer = setTimeout(() => setLastUploadSummary(null), 3500);
    return () => clearTimeout(timer);
  }, [uploadQueue.active, lastUploadSummary]);

  // =========================================================
  // AUTH HANDLERS
  // =========================================================
  const handleLoginSubmit = async (e) => {
    e.preventDefault();
    if (isLoggingIn) return;
    const trimmedUser = usernameInput.trim();
    if (!trimmedUser || !passwordInput) {
      setLoginError("Vui lòng nhập đầy đủ Tên đăng nhập và Mật khẩu.");
      return;
    }

    setIsLoggingIn(true);
    setLoginError("");
    try {
      const res = await fetch("/api/admin/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: trimmedUser,
          password: passwordInput,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setLoginError(data.detail || "Tên đăng nhập hoặc mật khẩu quản trị không chính xác.");
        return;
      }
      const receivedToken = data.access_token || "";
      sessionStorage.setItem(SESSION_TOKEN_KEY, receivedToken);
      setPasswordInput("");
      setLoginError("");
      setToken(receivedToken);
    } catch (err) {
      setLoginError(`Không thể kết nối máy chủ xác thực (${err.message}).`);
    } finally {
      setIsLoggingIn(false);
    }
  };

  const handleLogout = async () => {
    try {
      if (token) {
        await fetch("/api/admin/logout", {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
        });
      }
    } catch {
      // ignore network error on logout
    } finally {
      clearAuthAndReturnToLogin("");
    }
  };

  // =========================================================
  // CORE SYSTEM CONFIG HANDLERS
  // =========================================================
  const handleModelDropdownChange = (e) => {
    const nextModel = e.target.value;
    setSelectedModel(nextModel);
    const serverProfile = models.find((m) => m.id === nextModel);
    const defaultK =
      serverProfile?.default_top_k ??
      MODEL_TOPK_CONFIG[nextModel]?.defaultTopK ??
      8;
    setTopKInput(defaultK);
  };

  const handleSaveModel = async () => {
    if (!selectedModel || isSavingModel) return;
    const fallbackDefaultK = MODEL_TOPK_CONFIG[selectedModel]?.defaultTopK ?? 8;
    const syncedTopK = Math.max(1, Math.min(20, Number(topKInput) || fallbackDefaultK));
    setTopKInput(syncedTopK);
    setIsSavingModel(true);
    setConfigNotice(null);
    try {
      const res = await adminFetch("/api/admin/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: selectedModel, top_k: syncedTopK }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Không thể cập nhật model AI.");
      }
      if (data.top_k != null) {
        setTopKInput(data.top_k);
      }
      setKpis((prev) => ({
        ...prev,
        active_model: data.active_model,
        top_k: data.top_k ?? prev.top_k,
      }));
      if (data.vector_db) setVectorDbInfo(data.vector_db);
      setConfigNotice({
        type: "success",
        text: `Đã lưu đồng bộ model "${data.active_model}" và Top-K = ${data.top_k} vào hệ thống!`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setConfigNotice({ type: "error", text: err.message || "Lỗi khi lưu cấu hình model AI." });
      }
    } finally {
      setIsSavingModel(false);
    }
  };

  const handleSaveTopK = async () => {
    if (isSavingTopK) return;
    const parsedK = Math.max(1, Math.min(20, Number(topKInput) || 8));
    setTopKInput(parsedK);
    setIsSavingTopK(true);
    setConfigNotice(null);
    try {
      const res = await adminFetch("/api/admin/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ top_k: parsedK }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Không thể cập nhật tham số Top-K.");
      }
      setKpis((prev) => ({ ...prev, top_k: data.top_k }));
      if (data.vector_db) setVectorDbInfo(data.vector_db);
      setConfigNotice({
        type: "success",
        text: `Đã cập nhật tham số truy xuất Top-K = ${data.top_k} cho ChromaDB & chuỗi RAG!`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setConfigNotice({ type: "error", text: err.message || "Lỗi khi lưu tham số Top-K." });
      }
    } finally {
      setIsSavingTopK(false);
    }
  };

  // =========================================================
  // SEQUENTIAL QUEUE UPLOAD + DUPLICATE CHECK MODAL
  // =========================================================
  const executeUploadBatch = async (rawFiles, conflictMode = "overwrite") => {
    if (!rawFiles || rawFiles.length === 0 || uploadQueue.active) return;

    setShowUploadPanel(false);
    setUploadError(null);
    setFolderNotice(null);
    setLastUploadSummary(null);
    setLiveElapsedSec(0);
    setFileProgress(0);

    const totalFiles = rawFiles.length;
    const explicitDest =
      activeFolder !== null
        ? activeFolder
        : uploadTargetMode === "__root__"
          ? "__root__"
          : uploadTargetMode !== "__auto__"
            ? uploadTargetMode
            : "";
    const autoClassify = activeFolder === null && uploadTargetMode === "__auto__";

    const batchStartPerf = performance.now();
    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      setLiveElapsedSec((performance.now() - batchStartPerf) / 1000);
    }, 50);

    // Chạy interval 100ms nội bộ mượt từ 5% -> 92% qua 2 pha: Đọc & tách bảng -> Nhúng vector
    if (fileAnimIntervalRef.current) clearInterval(fileAnimIntervalRef.current);
    fileAnimIntervalRef.current = setInterval(() => {
      const startedAt = fileStartPerfRef.current;
      if (!startedAt) return;
      const elapsed = (performance.now() - startedAt) / 1000;
      const target =
        elapsed < 1.2
          ? 5 + 35 * (1 - Math.exp(-elapsed / 0.65))
          : 40 + 52 * (1 - Math.exp(-(elapsed - 1.2) / 3.8));
      const clamped = Math.min(92, Math.max(5, Math.round(target)));
      setFileProgress((prev) => (prev >= 100 ? prev : Math.max(prev, clamped)));
      if (elapsed >= 1.2) {
        setUploadQueue((prev) =>
          prev.active && prev.stageLabel === "Đang đọc & tách bảng"
            ? { ...prev, stageLabel: "Đang nhúng vector" }
            : prev
        );
      }
    }, 100);

    if (progressPollRef.current) clearInterval(progressPollRef.current);
    progressPollRef.current = setInterval(async () => {
      try {
        const pRes = await adminFetch("/api/admin/upload-progress");
        if (pRes.ok) {
          const pData = await pRes.json();
          if (pData.active) {
            if (pData.stage_label) {
              setUploadQueue((prev) => (prev.active ? { ...prev, stageLabel: pData.stage_label } : prev));
            }
            if (typeof pData.percent === "number" && pData.percent > 0) {
              setFileProgress((prev) => (prev >= 100 ? prev : Math.max(prev, Math.min(98, pData.percent))));
            }
          }
        }
      } catch {
        // ignore transient poll errors
      }
    }, 240);

    let totalAddedChunks = 0;
    let succeededCount = 0;
    const uploadedNames = [];
    const failedMessages = [];

    try {
      for (let i = 0; i < totalFiles; i += 1) {
        const file = rawFiles[i];
        const isLast = i === totalFiles - 1;
        fileStartPerfRef.current = performance.now();
        setFileProgress(5);
        setUploadQueue({
          active: true,
          currentIdx: i + 1,
          total: totalFiles,
          completed: i,
          currentName: file.name,
          stageLabel: "Đang đọc & tách bảng",
        });

        try {
          const formData = new FormData();
          formData.append("files", file);
          formData.append("folder", explicitDest);
          formData.append("auto_classify", autoClassify ? "true" : "false");
          formData.append("defer_rebuild", !isLast ? "true" : "false");
          formData.append("conflict_mode", conflictMode);

          const res = await adminFetch("/api/admin/documents/upload", {
            method: "POST",
            body: formData,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) {
            throw new Error(data.detail || `Lỗi nạp ${file.name} (HTTP ${res.status})`);
          }

          succeededCount += 1;
          const actualSavedName = data.uploaded_files?.[0]?.filename || file.name;
          uploadedNames.push(actualSavedName);
          totalAddedChunks += Number(data.telemetry_event?.chunks_count ?? 0);
          applyOverviewPayload(data);
          fileStartPerfRef.current = 0;
          setFileProgress(100);
          setUploadQueue((prev) => ({ ...prev, completed: i + 1 }));
        } catch (fileErr) {
          if (fileErr.isUnauthorized) throw fileErr;
          failedMessages.push(`${file.name}: ${fileErr.message}`);
          fileStartPerfRef.current = 0;
          setFileProgress(100);
          setUploadQueue((prev) => ({ ...prev, completed: i + 1 }));
          // Nếu tệp cuối lỗi sau khi các tệp đầu đã defer_rebuild=true -> chốt cập nhật BM25/từ điển/gợi ý 1 lần
          if (isLast && succeededCount > 0) {
            try {
              const finRes = await adminFetch("/api/admin/documents/finalize", { method: "POST" });
              if (finRes.ok) applyOverviewPayload(await finRes.json());
            } catch {
              // ignore finalize error
            }
          }
        }
      }

      const finalTotalSec = Number(((performance.now() - batchStartPerf) / 1000).toFixed(2));
      setLiveElapsedSec(finalTotalSec);

      if (succeededCount > 0) {
        setLastUploadSummary({
          count: succeededCount,
          total: totalFiles,
          filenames: uploadedNames,
          chunksCount: totalAddedChunks,
          totalSec: finalTotalSec,
        });
      }
      if (failedMessages.length > 0) {
        setUploadError(`Một số tệp không thể xử lý: ${failedMessages.join(" | ")}`);
      }
    } catch (err) {
      if (!err.isUnauthorized) {
        setUploadError(err.message || "Có lỗi xảy ra khi tải lên và nhúng vector.");
      }
    } finally {
      fileStartPerfRef.current = 0;
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      if (progressPollRef.current) {
        clearInterval(progressPollRef.current);
        progressPollRef.current = null;
      }
      if (fileAnimIntervalRef.current) {
        clearInterval(fileAnimIntervalRef.current);
        fileAnimIntervalRef.current = null;
      }
      setFileProgress(100);
      setUploadQueue((prev) => ({ ...prev, active: false }));
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleFilesSelected = (fileList) => {
    const rawFiles = Array.from(fileList || []);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    if (rawFiles.length === 0 || uploadQueue.active) return;

    const invalid = rawFiles.filter((f) => {
      const lower = f.name.toLowerCase();
      return !ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    });
    if (invalid.length > 0) {
      setUploadError(
        `Định dạng không hỗ trợ (${invalid.map((f) => f.name).join(", ")}). Chỉ nhận: .pdf, .docx, .txt, .xlsx, .csv.`
      );
      return;
    }

    const explicitDest =
      activeFolder !== null
        ? activeFolder
        : uploadTargetMode === "__root__"
          ? "__root__"
          : uploadTargetMode !== "__auto__"
            ? uploadTargetMode
            : "";

    const targetLookupFolder = explicitDest === "__root__" ? "" : explicitDest;
    const takenLower = new Set(documents.map((d) => String(d.filename || "").toLowerCase()));
    const conflicts = [];
    for (const f of rawFiles) {
      const lowerName = f.name.toLowerCase();
      const matchedDoc =
        (explicitDest
          ? documents.find(
              (d) =>
                (d.folder || "") === targetLookupFolder &&
                String(d.filename || "").toLowerCase() === lowerName
            )
          : null) ||
        documents.find((d) => String(d.filename || "").toLowerCase() === lowerName);
      if (matchedDoc) {
        const renamedPreview = buildKeepBothPreviewName(f.name, takenLower);
        takenLower.add(renamedPreview.toLowerCase());
        conflicts.push({
          originalName: f.name,
          renamedPreview,
          existingFolderLabel: matchedDoc.folder_label || "Kho tri thức (Ngoài cùng)",
        });
      } else {
        takenLower.add(lowerName);
      }
    }

    if (conflicts.length > 0) {
      setDuplicateUploadPrompt({
        files: rawFiles,
        conflicts,
        destLabel:
          explicitDest === "__root__"
            ? "Kho tri thức (Lưu ở ngoài cùng)"
            : explicitDest
              ? folders.find((fld) => fld.name === explicitDest)?.full_label || explicitDest
              : "Tự động phân loại",
      });
      return;
    }

    executeUploadBatch(rawFiles, "overwrite");
  };

  const handleSectionDragEnter = (e) => {
    const hasFiles = Array.from(e.dataTransfer?.types || []).includes("Files");
    if (!hasFiles) return;
    e.preventDefault();
    dragDepthRef.current += 1;
    setIsDragging(true);
    setShowUploadPanel(true);
  };

  const handleSectionDragOver = (e) => {
    const hasFiles = Array.from(e.dataTransfer?.types || []).includes("Files");
    if (!hasFiles) return;
    e.preventDefault();
  };

  const handleSectionDragLeave = (e) => {
    const hasFiles = Array.from(e.dataTransfer?.types || []).includes("Files");
    if (!hasFiles) return;
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragging(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = 0;
    setIsDragging(false);
    if (e.dataTransfer?.files?.length) {
      handleFilesSelected(e.dataTransfer.files);
    }
  };

  // =========================================================
  // WINDOWS EXPLORER FOLDER CRUD HANDLERS (Requirement 3)
  // =========================================================
  const navigateToFolder = useCallback((nextFolder) => {
    setActiveFolder(nextFolder);
    setSelectedFiles(new Set());
    setSelectedFolders(new Set());
    setShowCreateFolderBox(false);
    setRenamingFolder(null);
    setOpenFolderMenu(null);
  }, []);

  const handleCreateFolder = async (e) => {
    e.preventDefault();
    const trimmed = newFolderName.trim();
    if (!trimmed || isCreatingFolder) return;
    setIsCreatingFolder(true);
    setFolderNotice(null);
    try {
      const res = await adminFetch("/api/admin/folders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: trimmed,
          parent: activeFolder || "",
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể tạo thư mục mới.");
      }
      applyOverviewPayload(data);
      setNewFolderName("");
      setShowCreateFolderBox(false);
      setFolderNotice({ type: "success", text: `Đã tạo thư mục "${trimmed}" (${data.created}).` });
    } catch (err) {
      if (!err.isUnauthorized) {
        setFolderNotice({ type: "error", text: err.message || "Lỗi khi tạo thư mục." });
      }
    } finally {
      setIsCreatingFolder(false);
    }
  };

  const handleRenameFolderSubmit = async (e) => {
    e.preventDefault();
    if (!renamingFolder || !renameFolderValue.trim() || isRenamingFolder) return;
    setIsRenamingFolder(true);
    setFolderNotice(null);
    const oldPath = renamingFolder.name;
    try {
      const res = await adminFetch("/api/admin/folders/rename", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          old_name: oldPath,
          new_name: renameFolderValue.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể đổi tên thư mục.");
      }
      applyOverviewPayload(data);
      if (activeFolder === oldPath) {
        setActiveFolder(data.new_name);
      } else if (activeFolder && activeFolder.startsWith(`${oldPath}/`)) {
        setActiveFolder(data.new_name + activeFolder.slice(oldPath.length));
      }
      setRenamingFolder(null);
      setRenameFolderValue("");
      setFolderNotice({
        type: "success",
        text: `Đã đổi tên thư mục thành "${renameFolderValue.trim()}" (cập nhật tức thì ${data.updated_chunks ?? 0} chunks không cần nhúng lại).`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setFolderNotice({ type: "error", text: err.message || "Lỗi khi đổi tên thư mục." });
      }
    } finally {
      setIsRenamingFolder(false);
    }
  };

  const handleConfirmDeleteFolder = async () => {
    if (!deletingFolderTarget || isDeletingFolder) return;
    setIsDeletingFolder(true);
    setFolderNotice(null);
    try {
      const targetName = deletingFolderTarget.name;
      const encodedPath = targetName.split("/").map(encodeURIComponent).join("/");
      const res = await adminFetch(
        `/api/admin/folders/${encodedPath}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể xóa thư mục.");
      }
      applyOverviewPayload(data);
      if (activeFolder === targetName || (activeFolder && activeFolder.startsWith(`${targetName}/`))) {
        const parentBack = targetName.includes("/") ? targetName.split("/").slice(0, -1).join("/") : null;
        setActiveFolder(parentBack || null);
      }
      setDeletingFolderTarget(null);
      setFolderNotice({
        type: "success",
        text: `Đã xóa thư mục "${deletingFolderTarget.label}" và làm sạch ${(data.deleted_files || []).length} tệp trong ${data.elapsed_ms ?? 0}ms.`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setFolderNotice({ type: "error", text: err.message || "Lỗi khi xóa thư mục." });
      }
    } finally {
      setIsDeletingFolder(false);
    }
  };

  const handleConfirmBatchDeleteFolders = async () => {
    const targets = Array.from(selectedFolders);
    if (targets.length === 0 || isBatchDeletingFolders) return;
    setIsBatchDeletingFolders(true);
    setFolderNotice(null);
    try {
      const res = await adminFetch("/api/admin/folders/batch-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder_names: targets }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể xóa hàng loạt thư mục đã chọn.");
      }
      applyOverviewPayload(data);
      setSelectedFolders(new Set());
      setConfirmBatchDeleteFoldersModal(false);
      if (
        activeFolder &&
        targets.some((t) => activeFolder === t || activeFolder.startsWith(`${t}/`))
      ) {
        setActiveFolder(null);
      }
      setFolderNotice({
        type: "success",
        text: `Đã xóa tức thì ${(data.deleted_folders || targets).length} thư mục (${(data.deleted_files || []).length} tệp, ${data.deleted_chunks_count ?? 0} chunks) trong ${data.elapsed_ms ?? 0}ms.`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setFolderNotice({ type: "error", text: err.message || "Lỗi khi xóa hàng loạt thư mục." });
      }
    } finally {
      setIsBatchDeletingFolders(false);
    }
  };

  // =========================================================
  // DOCUMENT SINGLE/BATCH DELETE & MOVE (Requirement 4)
  // =========================================================
  const addProcessingFiles = (names) => {
    setProcessingFiles((prev) => {
      const next = new Set(prev);
      names.forEach((n) => next.add(n));
      return next;
    });
  };

  const removeProcessingFiles = (names) => {
    setProcessingFiles((prev) => {
      const next = new Set(prev);
      names.forEach((n) => next.delete(n));
      return next;
    });
  };

  const handleDeleteDocument = async (filename) => {
    if (!filename || processingFiles.has(filename)) return;
    addProcessingFiles([filename]);
    setConfirmSingleDelete(null);
    try {
      const res = await adminFetch(
        `/api/admin/documents/${encodeURIComponent(filename)}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể xóa văn bản.");
      }
      applyOverviewPayload(data);
      setSelectedFiles((prev) => {
        const next = new Set(prev);
        next.delete(filename);
        return next;
      });
      setFolderNotice({
        type: "success",
        text: `Đã xóa văn bản "${filename}" khỏi kho tri thức.`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setUploadError(err.message || "Lỗi khi xóa tệp tài liệu.");
      }
    } finally {
      removeProcessingFiles([filename]);
    }
  };

  const handleBatchDelete = async () => {
    const targets = Array.from(selectedFiles);
    if (targets.length === 0) return;
    setConfirmBatchDelete(false);
    addProcessingFiles(targets);
    setUploadError(null);
    try {
      const res = await adminFetch("/api/admin/documents/batch-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filenames: targets }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể xóa hàng loạt tệp đã chọn.");
      }
      applyOverviewPayload(data);
      setSelectedFiles(new Set());
      setFolderNotice({
        type: "success",
        text: `Đã xóa ${(data.deleted || []).length} tệp và cập nhật lại chỉ mục 1 lần duy nhất.`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setUploadError(err.message || "Lỗi khi xóa hàng loạt tệp.");
      }
    } finally {
      removeProcessingFiles(targets);
    }
  };

  const handleBatchMove = async () => {
    const targets = Array.from(selectedFiles);
    if (targets.length === 0 || !batchMoveTarget) return;
    addProcessingFiles(targets);
    setUploadError(null);
    try {
      const res = await adminFetch("/api/admin/documents/move", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filenames: targets,
          target_folder: batchMoveTarget,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Không thể di chuyển các tệp đã chọn.");
      }
      applyOverviewPayload(data);
      setSelectedFiles(new Set());
      const destLabel =
        batchMoveTarget === "__root__"
          ? "Ngoài thư mục (Gốc)"
          : folders.find((f) => f.name === batchMoveTarget)?.label || batchMoveTarget;
      setFolderNotice({
        type: "success",
        text: `Đã di chuyển ${(data.moved || []).length} tệp sang "${destLabel}" (${data.updated_chunks ?? 0} chunks cập nhật tức thì).`,
      });
    } catch (err) {
      if (!err.isUnauthorized) {
        setUploadError(err.message || "Lỗi khi di chuyển tệp.");
      }
    } finally {
      removeProcessingFiles(targets);
    }
  };

  // =========================================================
  // CHUNK EXPLORER & FAST RETRIEVAL HANDLERS
  // =========================================================
  const handleOpenChunkExplorer = async (filename) => {
    setChunkModalOpen(true);
    setChunkModalLoading(true);
    setChunkModalError("");
    setChunkModalFilter("");
    setChunkModalDoc({ filename, title: filename, total_chunks: 0, chunks: [] });
    try {
      const res = await adminFetch(
        `/api/admin/documents/${encodeURIComponent(filename)}/chunks`
      );
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Không thể tải chi tiết các phân mảnh chunks.");
      }
      setChunkModalDoc(data);
    } catch (err) {
      if (!err.isUnauthorized) {
        setChunkModalError(err.message || "Lỗi tải danh sách chunks.");
      }
    } finally {
      setChunkModalLoading(false);
    }
  };

  const handleRunTestRetrieval = async (e) => {
    if (e) e.preventDefault();
    const q = testQuery.trim();
    if (!q || isTestingRetrieval) return;
    setIsTestingRetrieval(true);
    setRetrievalError("");
    try {
      const res = await adminFetch("/api/admin/test-retrieval", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          top_k: Number(topKInput) || 8,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Lỗi khi thực thi kiểm thử truy xuất.");
      }
      setRetrievalResult(data);
    } catch (err) {
      if (!err.isUnauthorized) {
        setRetrievalError(err.message || "Lỗi khi kiểm thử truy xuất.");
      }
    } finally {
      setIsTestingRetrieval(false);
    }
  };

  const visibleDocuments = useMemo(() => {
    const kw = docSearchQuery.trim().toLowerCase();
    return documents.filter((d) => {
      const docFolder = d.folder || "";
      if (activeFolder === null) {
        // Ở màn hình gốc "Tất cả thư mục": chỉ hiện các tệp nằm lẻ trực tiếp ở gốc (nếu có)
        if (docFolder !== "") return false;
      } else if (docFolder !== activeFolder) {
        return false;
      }
      if (kw) {
        return (
          d.filename.toLowerCase().includes(kw) ||
          String(d.title || "").toLowerCase().includes(kw) ||
          String(d.folder_label || "").toLowerCase().includes(kw)
        );
      }
      return true;
    });
  }, [documents, activeFolder, docSearchQuery]);

  const allVisibleSelected = useMemo(() => {
    if (visibleDocuments.length === 0) return false;
    return visibleDocuments.every((d) => selectedFiles.has(d.filename));
  }, [visibleDocuments, selectedFiles]);

  const toggleSelectAllVisible = () => {
    setSelectedFiles((prev) => {
      const next = new Set(prev);
      if (allVisibleSelected) {
        visibleDocuments.forEach((d) => next.delete(d.filename));
      } else {
        visibleDocuments.forEach((d) => next.add(d.filename));
      }
      return next;
    });
  };

  const toggleSelectOne = (filename) => {
    setSelectedFiles((prev) => {
      const next = new Set(prev);
      if (next.has(filename)) next.delete(filename);
      else next.add(filename);
      return next;
    });
  };

  const filteredModalChunks = useMemo(() => {
    const all = chunkModalDoc?.chunks || [];
    const kw = chunkModalFilter.trim().toLowerCase();
    if (!kw) return all;
    return all.filter(
      (c) =>
        c.content.toLowerCase().includes(kw) ||
        String(c.section || "").toLowerCase().includes(kw) ||
        `trang ${c.page}`.includes(kw)
    );
  }, [chunkModalDoc, chunkModalFilter]);

  const activeFolderObj = useMemo(
    () => (activeFolder !== null ? folders.find((f) => f.name === activeFolder) : null),
    [activeFolder, folders]
  );

  const visibleFolders = useMemo(() => {
    const kw = docSearchQuery.trim().toLowerCase();
    const realFolders = folders.filter((f) => Boolean(f.name));
    if (activeFolder === null) {
      if (kw) {
        return realFolders.filter(
          (f) =>
            String(f.label || "").toLowerCase().includes(kw) ||
            String(f.full_label || "").toLowerCase().includes(kw) ||
            String(f.name || "").toLowerCase().includes(kw)
        );
      }
      return realFolders.filter((f) => !f.parent);
    }
    const children = realFolders.filter((f) => f.parent === activeFolder);
    if (!kw) return children;
    return children.filter(
      (f) =>
        String(f.label || "").toLowerCase().includes(kw) ||
        String(f.full_label || "").toLowerCase().includes(kw) ||
        String(f.name || "").toLowerCase().includes(kw)
    );
  }, [folders, activeFolder, docSearchQuery]);

  const showDocumentsTable = activeFolder !== null || visibleDocuments.length > 0;
  const showFolderColumn = activeFolder === null;

  const selectableVisibleFolders = useMemo(
    () => visibleFolders.filter((f) => Boolean(f.name)),
    [visibleFolders]
  );

  const allVisibleFoldersSelected = useMemo(() => {
    if (selectableVisibleFolders.length === 0) return false;
    return selectableVisibleFolders.every((f) => selectedFolders.has(f.name));
  }, [selectableVisibleFolders, selectedFolders]);

  const toggleSelectFolder = (folderPath) => {
    if (!folderPath) return;
    setSelectedFolders((prev) => {
      const next = new Set(prev);
      if (next.has(folderPath)) next.delete(folderPath);
      else next.add(folderPath);
      return next;
    });
  };

  const toggleSelectAllVisibleFolders = () => {
    setSelectedFolders((prev) => {
      const next = new Set(prev);
      if (allVisibleFoldersSelected) {
        selectableVisibleFolders.forEach((f) => next.delete(f.name));
      } else {
        selectableVisibleFolders.forEach((f) => next.add(f.name));
      }
      return next;
    });
  };

  const breadcrumbSegments = useMemo(() => {
    if (activeFolder === null) return [];
    if (activeFolder === "") {
      return [{ path: "", label: "Chưa phân loại" }];
    }
    const parts = activeFolder.split("/").filter(Boolean);
    const segs = [];
    let cur = "";
    for (const p of parts) {
      cur = cur ? `${cur}/${p}` : p;
      const match = folders.find((f) => f.name === cur);
      segs.push({ path: cur, label: match?.label || p.replace(/_/g, " ") });
    }
    return segs;
  }, [activeFolder, folders]);

  const batchDeleteFolderStats = useMemo(() => {
    const selectedList = Array.from(selectedFolders);
    const rootSelected = selectedList.filter(
      (p) => !selectedList.some((other) => other !== p && p.startsWith(`${other}/`))
    );
    let totalFiles = 0;
    let totalChunks = 0;
    for (const rp of rootSelected) {
      const fo = folders.find((f) => f.name === rp);
      if (fo) {
        totalFiles += Number(fo.files_count || 0);
        totalChunks += Number(fo.chunks_count || 0);
      }
    }
    return { count: selectedList.length, totalFiles, totalChunks };
  }, [selectedFolders, folders]);

  // =========================================================
  // RENDER LOGIN SCREEN IF NOT AUTHENTICATED
  // =========================================================
  if (!token) {
    return (
      <div
        data-testid="admin-login-screen"
        className="min-h-screen w-full flex flex-col items-center justify-center px-4 py-8 vlute-page-bg text-[#1e293b]"
      >
        <motion.div
          initial={{ opacity: 0, y: 12, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          transition={{ duration: 0.28, ease: FM_EASE_OUT }}
          className="w-full max-w-[440px] bg-white rounded-[16px] border-[1.5px] border-[#cbd5e1] shadow-[0_12px_36px_rgba(0,90,48,0.14)] overflow-hidden"
        >
          <div
            className="px-6 py-5 text-center text-white border-b-[3px] border-[#00a65a]"
            style={{
              background: "linear-gradient(135deg, #005a30 0%, #00733c 100%)",
            }}
          >
            <div className="flex items-center justify-center gap-3 mb-2.5">
              <img
                src={logoUrl}
                alt="Logo VLUTE"
                className="w-[54px] h-[54px] object-contain"
                style={{ filter: "drop-shadow(0 2px 6px rgba(0,0,0,0.3))" }}
              />
              <img
                src={avatarUrl}
                alt="Lucas AI"
                className="w-[46px] h-[46px] rounded-full object-cover border-2 border-white/40 shadow-md"
              />
            </div>
            <h1 className="text-[1.08rem] font-extrabold tracking-[0.3px] text-white leading-snug">
              ĐĂNG NHẬP QUẢN TRỊ HỆ THỐNG VLUTE AI
            </h1>
            <p className="text-[0.78rem] text-[#ecfdf5] mt-1 font-medium">
              Phân hệ Quản lý Kho văn bản & Cấu hình RAG Công tác Đào tạo
            </p>
          </div>

          <form onSubmit={handleLoginSubmit} className="p-6 space-y-4">
            {loginError && (
              <div
                data-testid="admin-login-error"
                className="flex items-start gap-2 px-3.5 py-2.5 rounded-[10px] bg-red-50 border border-red-200 text-red-700 text-[0.83rem] font-semibold"
              >
                <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                <span>{loginError}</span>
              </div>
            )}

            <div>
              <label
                htmlFor="admin-username"
                className="block text-[0.82rem] font-bold text-[#005a30] mb-1.5"
              >
                Tên đăng nhập
              </label>
              <div className="relative flex items-center">
                <User className="w-4 h-4 text-slate-400 absolute left-3.5 pointer-events-none" />
                <input
                  id="admin-username"
                  type="text"
                  autoComplete="username"
                  data-testid="admin-username-input"
                  value={usernameInput}
                  onChange={(e) => setUsernameInput(e.target.value)}
                  placeholder="Nhập tài khoản quản trị..."
                  className="w-full pl-10 pr-3.5 py-2.5 rounded-[10px] border-[1.5px] border-[#cbd5e1] focus:border-[#00703c] focus:shadow-[0_0_0_3px_rgba(0,112,60,0.12)] bg-[#f8fafc] focus:bg-white text-[0.9rem] font-medium text-[#1e293b] outline-none transition-all"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="admin-password"
                className="block text-[0.82rem] font-bold text-[#005a30] mb-1.5"
              >
                Mật khẩu
              </label>
              <div className="relative flex items-center">
                <KeyRound className="w-4 h-4 text-slate-400 absolute left-3.5 pointer-events-none" />
                <input
                  id="admin-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  data-testid="admin-password-input"
                  value={passwordInput}
                  onChange={(e) => setPasswordInput(e.target.value)}
                  placeholder="Nhập mật khẩu quản trị..."
                  className="w-full pl-10 pr-10 py-2.5 rounded-[10px] border-[1.5px] border-[#cbd5e1] focus:border-[#00703c] focus:shadow-[0_0_0_3px_rgba(0,112,60,0.12)] bg-[#f8fafc] focus:bg-white text-[0.9rem] font-medium text-[#1e293b] outline-none transition-all"
                />
                <button
                  type="button"
                  data-testid="toggle-password-visibility"
                  aria-label={showPassword ? "Ẩn mật khẩu" : "Hiện mật khẩu"}
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 p-1.5 rounded-[6px] text-slate-500 hover:text-[#00703c] hover:bg-slate-100 transition-colors cursor-pointer"
                >
                  {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              data-testid="admin-login-btn"
              disabled={isLoggingIn}
              className="w-full py-2.5 px-4 rounded-[10px] bg-[#00703c] hover:bg-[#005a30] text-white font-bold text-[0.92rem] shadow-[0_4px_12px_rgba(0,112,60,0.25)] transition-all flex items-center justify-center gap-2 cursor-pointer disabled:opacity-60"
            >
              <Lock className="w-4 h-4" strokeWidth={2.2} />
              <span>{isLoggingIn ? "Đang xác thực..." : "Đăng nhập"}</span>
            </button>

            <div className="pt-2 border-t border-slate-100 flex items-center justify-center">
              <button
                type="button"
                onClick={onOpenChat}
                className="inline-flex items-center gap-1.5 text-[0.82rem] font-semibold text-[#00703c] hover:text-[#005a30] hover:underline cursor-pointer"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                <span>Mở trang Chat người dùng</span>
              </button>
            </div>
          </form>
        </motion.div>
      </div>
    );
  }

  // =========================================================
  // RENDER AUTHENTICATED ADMIN DASHBOARD (/admin)
  // =========================================================
  const queuePercent =
    uploadQueue.total > 0
      ? Math.min(
          100,
          Math.round(
            ((uploadQueue.completed +
              (uploadQueue.completed < uploadQueue.total ? fileProgress / 100 : 0)) /
              uploadQueue.total) *
              100
          )
        )
      : 100;

  return (
    <div
      data-testid="admin-portal-root"
      className="min-h-screen h-screen w-full overflow-y-auto main-scroll vlute-page-bg text-[#1e293b]"
    >
      <div className="max-w-[1260px] mx-auto w-full px-3.5 sm:px-6 py-5 pb-16">
        {/* TOP NAVIGATION BAR */}
        <motion.header
          initial={{ opacity: 0.92, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.26, ease: FM_EASE_OUT }}
          className="flex flex-wrap items-center justify-between gap-3 rounded-[12px] px-4 py-3 md:px-6 md:py-3.5 mb-5 text-white border-b-[3px] border-[#00a65a] shadow-[0_4px_14px_rgba(0,104,55,0.22)]"
          style={{
            background: "linear-gradient(135deg, #005a30 0%, #00733c 100%)",
          }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <img
              src={logoUrl}
              alt="Logo VLUTE"
              width={54}
              height={54}
              className="w-[46px] h-[46px] md:w-[54px] md:h-[54px] object-contain shrink-0"
              style={{ filter: "drop-shadow(0 2px 6px rgba(0,0,0,0.3))" }}
            />
            <img
              src={avatarUrl}
              alt="Lucas Avatar"
              width={44}
              height={44}
              className="hidden sm:block w-[42px] h-[42px] rounded-full object-cover shrink-0 shadow-[0_2px_6px_rgba(0,0,0,0.25)]"
            />
            <div className="min-w-0">
              <h1 className="text-[0.98rem] md:text-[1.18rem] font-extrabold tracking-[0.3px] leading-snug text-white">
                TRANG QUẢN TRỊ HỆ THỐNG VLUTE AI
              </h1>
              <p className="text-[0.75rem] md:text-[0.83rem] text-[#ecfdf5] font-medium">
                Quản trị Kho văn bản theo Thư mục, Cấu hình RAG Lõi & Kiểm thử Truy xuất
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0 ml-auto">
            <button
              type="button"
              data-testid="admin-refresh-btn"
              title="Làm mới dữ liệu"
              onClick={() => fetchAllAdminData(false)}
              disabled={isRefreshing}
              className="inline-flex items-center justify-center w-9 h-9 rounded-[9px] bg-white/15 hover:bg-white/25 border border-white/30 text-white transition-colors cursor-pointer disabled:opacity-60"
            >
              <RefreshCw
                className={`w-4 h-4 ${isRefreshing ? "animate-spin" : ""}`}
                strokeWidth={2.2}
              />
            </button>
            <button
              type="button"
              data-testid="open-chat-btn"
              onClick={onOpenChat}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-[9px] bg-white text-[#005a30] hover:bg-[#ecfdf5] font-bold text-[0.82rem] shadow-sm transition-all cursor-pointer whitespace-nowrap"
            >
              <span>← Mở trang Chat</span>
            </button>
            <button
              type="button"
              data-testid="admin-logout-btn"
              onClick={handleLogout}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-[9px] bg-red-600/90 hover:bg-red-700 border border-white/25 text-white font-bold text-[0.82rem] shadow-sm transition-all cursor-pointer whitespace-nowrap"
            >
              <LogOut className="w-4 h-4 shrink-0" strokeWidth={2.2} />
              <span>Đăng xuất</span>
            </button>
          </div>
        </motion.header>

        {/* ===================================================================== */}
        {/* AREA 1: KPI BAR (3 CARDS) & STREAMLINED CORE SYSTEM ARCHITECTURE      */}
        {/* ===================================================================== */}
        <section data-testid="admin-kpi-and-core-section" className="mb-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
            <div
              data-testid="kpi-total-documents"
              className="bg-white border-[1.5px] border-[#cbd5e1] border-t-4 border-t-[#00703c] rounded-[12px] p-4 shadow-sm flex flex-col items-center justify-center text-center"
            >
              <p className="text-[0.75rem] font-bold uppercase tracking-[0.4px] text-slate-500">
                Tổng số tài liệu
              </p>
              <p className="text-[1.6rem] font-extrabold text-[#005a30] mt-1.5 leading-none">
                {kpis.total_documents}
                <span className="text-[0.84rem] font-semibold text-slate-500 ml-1.5">
                  văn bản
                </span>
              </p>
            </div>

            <div
              data-testid="kpi-total-chunks"
              className="bg-white border-[1.5px] border-[#cbd5e1] border-t-4 border-t-[#00a65a] rounded-[12px] p-4 shadow-sm flex flex-col items-center justify-center text-center"
            >
              <p className="text-[0.75rem] font-bold uppercase tracking-[0.4px] text-slate-500">
                Tổng số phân mảnh (Chunks)
              </p>
              <p className="text-[1.6rem] font-extrabold text-[#00703c] mt-1.5 leading-none">
                {kpis.total_chunks}
                <span className="text-[0.84rem] font-semibold text-slate-500 ml-1.5">
                  chunks
                </span>
              </p>
            </div>

            <div
              data-testid="kpi-active-model"
              className="bg-white border-[1.5px] border-[#cbd5e1] border-t-4 border-t-[#0073b7] rounded-[12px] p-4 shadow-sm flex flex-col items-center justify-center text-center"
            >
              <p className="text-[0.75rem] font-bold uppercase tracking-[0.4px] text-slate-500">
                Model AI đang kích hoạt
              </p>
              <p
                title={kpis.active_model}
                className="w-full px-2 text-[1.02rem] font-extrabold text-[#005587] mt-2 truncate"
              >
                {kpis.active_model}
              </p>
            </div>
          </div>

          {/* 2 Core System Architecture Cards */}
          <div className="bg-white border-[1.5px] border-[#cbd5e1] rounded-[12px] p-4 md:p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3.5">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-5 h-5 text-[#00703c]" strokeWidth={2.2} />
                <h2 className="text-[1rem] font-extrabold text-[#005a30]">
                  Trạng thái Hệ thống Lõi & Cấu hình Kiến trúc RAG
                </h2>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {/* Card 1: LLM */}
              <div
                data-testid="arch-llm-card"
                className="rounded-[10px] border border-[#cbd5e1] bg-[#f8fafc] p-3.5 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="inline-flex items-center gap-1.5 text-[0.83rem] font-extrabold text-[#005a30]">
                      <Cpu className="w-4 h-4 text-[#00703c]" />
                      1. LLM Sinh Câu Trả Lời
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[#ecfdf5] text-[#00703c] border border-[#a7f3d0] text-[0.7rem] font-bold">
                      Active
                    </span>
                  </div>
                  <select
                    data-testid="model-select-dropdown"
                    value={selectedModel}
                    onChange={handleModelDropdownChange}
                    className="w-full rounded-[8px] border border-[#cbd5e1] focus:border-[#00703c] bg-white px-3 py-2 text-[0.84rem] font-semibold text-[#1e293b] outline-none mt-1"
                  >
                    {(models.length > 0
                      ? models
                      : [
                          { id: "openai/gpt-oss-120b", label: "OpenAI GPT-OSS 120B", default_top_k: 8 },
                          { id: "qwen/qwen3-32b", label: "Qwen 3 32B", default_top_k: 6 },
                          { id: "llama-3.3-70b-versatile", label: "Llama 3.3 70B", default_top_k: 7 },
                          { id: "local-lm-studio", label: "Local LM Studio", default_top_k: 3 },
                          { id: "gemini-2.5-flash", label: "Gemini 2.5 Flash", default_top_k: 10 },
                        ]
                    ).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id} — {m.label}
                      </option>
                    ))}
                  </select>
                  <p
                    data-testid="model-purpose-note"
                    className="mt-2 text-[0.76rem] leading-relaxed text-slate-600 bg-white rounded-[7px] px-2.5 py-1.5 border border-slate-200"
                  >
                    {MODEL_PURPOSE_NOTES[selectedModel] ||
                      "Mô hình ngôn ngữ lớn phục vụ tổng hợp và sinh câu trả lời từ văn bản."}
                  </p>
                </div>
                <button
                  type="button"
                  data-testid="save-model-btn"
                  onClick={handleSaveModel}
                  disabled={isSavingModel}
                  className="mt-3 w-full inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-[8px] bg-[#00703c] hover:bg-[#005a30] text-white font-bold text-[0.82rem] transition-colors cursor-pointer disabled:opacity-60"
                >
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  <span>{isSavingModel ? "Đang lưu..." : "Lưu cấu hình LLM"}</span>
                </button>
              </div>

              {/* Card 2: Vector DB & Top-K */}
              <div
                data-testid="arch-vectordb-card"
                className="rounded-[10px] border border-[#cbd5e1] bg-[#f8fafc] p-3.5 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="inline-flex items-center gap-1.5 text-[0.83rem] font-extrabold text-[#005a30]">
                      <HardDrive className="w-4 h-4 text-[#00703c]" />
                      2. Vector DB & Tham số Top-K
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[0.7rem] font-bold ${
                        vectorDbInfo.connected
                          ? "bg-[#ecfdf5] text-[#00703c] border border-[#a7f3d0]"
                          : "bg-red-50 text-red-700 border border-red-200"
                      }`}
                    >
                      {vectorDbInfo.connected ? "Connected" : "Disconnected"}
                    </span>
                  </div>
                  <p className="text-[0.78rem] text-slate-600 mb-3">
                    Chỉ mục <code>chroma_db/</code> •{" "}
                    <strong className="text-[#005a30]">{kpis.total_chunks}</strong> chunks
                  </p>
                </div>

                <div>
                  <div className="flex items-center gap-2">
                    <label
                      htmlFor="topk-input"
                      className="text-[0.8rem] font-bold text-[#005a30] whitespace-nowrap"
                    >
                      Tham số Top-K:
                    </label>
                    <input
                      id="topk-input"
                      type="number"
                      min={1}
                      max={20}
                      data-testid="topk-input"
                      value={topKInput}
                      onChange={(e) => setTopKInput(e.target.value)}
                      className="w-20 rounded-[7px] border border-[#cbd5e1] focus:border-[#00703c] bg-white px-2.5 py-1.5 text-[0.84rem] font-bold text-center text-[#1e293b] outline-none"
                    />
                    <button
                      type="button"
                      data-testid="save-topk-btn"
                      onClick={handleSaveTopK}
                      disabled={isSavingTopK}
                      className="flex-1 px-3 py-1.5 rounded-[7px] bg-[#00a65a] hover:bg-[#00703c] text-white text-[0.8rem] font-bold transition-colors cursor-pointer disabled:opacity-60"
                    >
                      {isSavingTopK ? "Lưu..." : "Áp dụng"}
                    </button>
                  </div>
                  <p
                    data-testid="topk-guidance-note"
                    className="mt-2 text-[0.75rem] leading-relaxed text-[#005a30] bg-white rounded-[7px] px-2.5 py-1.5 border border-[#a7f3d0]"
                  >
                    {(() => {
                      const cfg = MODEL_TOPK_CONFIG[selectedModel] || {
                        defaultTopK: 8,
                        range: "6–10",
                        advice: "cân bằng tốc độ và độ bao phủ ngữ cảnh.",
                      };
                      return (
                        <>
                          <strong>Gợi ý cho {selectedModel}:</strong> Top-K ={" "}
                          <strong>{cfg.defaultTopK}</strong> (khoảng khuyên dùng{" "}
                          <strong>{cfg.range}</strong>) để {cfg.advice}
                        </>
                      );
                    })()}
                  </p>

                  <div
                    data-testid="topk-reference-summary"
                    className="mt-2 rounded-[7px] border border-slate-200 bg-white px-2.5 py-2 text-[0.71rem]"
                  >
                    <p className="font-bold text-slate-600 mb-1">
                      Bảng tham chiếu nhanh Top-K theo từng Model AI:
                    </p>
                    <div className="divide-y divide-slate-100">
                      {MODEL_TOPK_REFERENCE_LIST.map((item) => {
                        const isCurrent = item.id === selectedModel;
                        return (
                          <div
                            key={item.id}
                            className={`py-1 px-1.5 rounded flex flex-wrap items-center justify-between gap-1.5 ${
                              isCurrent ? "bg-[#ecfdf5] text-[#005a30] font-bold" : "text-slate-600"
                            }`}
                          >
                            <span className="font-mono text-[0.7rem]">{item.id}</span>
                            <span className="whitespace-nowrap">
                              Mặc định <strong>{item.defaultTopK}</strong> ({item.range}) •{" "}
                              <span className="text-slate-500 font-normal">{item.summary}</span>
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {configNotice && (
              <div
                data-testid="model-save-notice"
                className={`mt-3.5 flex items-center justify-between gap-2 px-3.5 py-2 rounded-[8px] text-[0.83rem] font-semibold ${
                  configNotice.type === "success"
                    ? "bg-[#ecfdf5] text-[#005a30] border border-[#a7f3d0]"
                    : "bg-red-50 text-red-700 border border-red-200"
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  {configNotice.type === "success" ? (
                    <CheckCircle2 className="w-4 h-4 text-[#00703c] shrink-0" />
                  ) : (
                    <AlertCircle className="w-4 h-4 text-red-600 shrink-0" />
                  )}
                  <span>{configNotice.text}</span>
                </div>
                <button
                  type="button"
                  data-testid="close-config-notice-btn"
                  aria-label="Đóng thông báo"
                  onClick={() => setConfigNotice(null)}
                  className="p-0.5 rounded hover:bg-black/5 shrink-0 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            )}
          </div>
        </section>

        {/* ===================================================================== */}
        {/* AREA 2: SEAMLESS WINDOWS EXPLORER (Folders -> Files, + Tải tệp lên)   */}
        {/* ===================================================================== */}
        <section
          data-testid="admin-documents-section"
          onDragEnter={handleSectionDragEnter}
          onDragOver={handleSectionDragOver}
          onDragLeave={handleSectionDragLeave}
          onDrop={handleDrop}
          className="bg-white border-[1.5px] border-[#cbd5e1] rounded-[12px] p-4 md:p-5 mb-5 shadow-sm"
        >
          {/* Hidden always-mounted file input so file picker works seamlessly */}
          <input
            ref={fileInputRef}
            type="file"
            data-testid="upload-file-input"
            multiple
            accept=".pdf,.docx,.txt,.xlsx,.csv"
            className="hidden"
            onChange={(e) => handleFilesSelected(e.target.files)}
          />

          {/* Explorer Top Header */}
          <div className="flex flex-wrap items-center justify-between gap-2.5 mb-3.5">
            <div className="flex items-center gap-2">
              <Database className="w-5 h-5 text-[#00703c]" strokeWidth={2.2} />
              <h2 className="text-[1rem] font-extrabold text-[#005a30]">
                Quản lý Kho Văn bản Theo Thư mục
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2 ml-auto">
              <button
                type="button"
                data-testid="tab-all-files"
                onClick={() => {
                  navigateToFolder(null);
                  setDocSearchQuery("");
                }}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[8px] text-[0.8rem] font-bold border transition-colors cursor-pointer whitespace-nowrap ${
                  activeFolder === null
                    ? "bg-[#00703c] text-white border-[#00703c]"
                    : "bg-[#f8fafc] text-[#005a30] border-[#cbd5e1] hover:bg-[#ecfdf5]"
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Tất cả thư mục</span>
              </button>

              <button
                type="button"
                data-testid="toggle-upload-panel-btn"
                onClick={() => {
                  setShowUploadPanel((v) => !v);
                  setShowCreateFolderBox(false);
                }}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[8px] text-[0.8rem] font-bold border transition-colors cursor-pointer whitespace-nowrap ${
                  showUploadPanel || isDragging
                    ? "bg-[#00703c] text-white border-[#00703c]"
                    : "bg-[#00a65a] hover:bg-[#00703c] text-white border-[#00a65a]"
                }`}
              >
                <UploadCloud className="w-4 h-4" />
                <span>+ Tải tệp lên</span>
              </button>

              <div className="relative w-full sm:w-[245px]">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  data-testid="doc-search-input"
                  value={docSearchQuery}
                  onChange={(e) => setDocSearchQuery(e.target.value)}
                  placeholder="Tìm nhanh thư mục hoặc tệp..."
                  className="w-full pl-9 pr-8 py-1.5 rounded-[8px] border border-[#cbd5e1] focus:border-[#00703c] bg-[#f8fafc] focus:bg-white text-[0.8rem] font-medium outline-none transition-colors"
                />
                {docSearchQuery && (
                  <button
                    type="button"
                    aria-label="Xóa từ khóa tìm kiếm"
                    onClick={() => setDocSearchQuery("")}
                    className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded text-slate-400 hover:text-slate-600 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Collapsible Upload Dropzone Panel (Expanded via "+ Tải tệp lên" button or file drag) */}
          {(showUploadPanel || isDragging) && (
            <div
              data-testid="upload-panel-collapsible"
              className="mb-3.5 p-3.5 rounded-[11px] bg-[#f8fafc] border border-[#a7f3d0]"
            >
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 text-[0.8rem]">
                  <span className="font-bold text-[#005a30]">Thư mục tiếp nhận khi tải lên:</span>
                  {activeFolder !== null ? (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[7px] bg-[#ecfdf5] text-[#005a30] border border-[#a7f3d0] font-bold">
                      <FolderOpen className="w-3.5 h-3.5 text-amber-500" />
                      <span>Lưu thẳng vào: {activeFolderObj?.full_label || activeFolderObj?.label || activeFolder}</span>
                    </span>
                  ) : (
                    <select
                      data-testid="upload-destination-select"
                      value={uploadTargetMode}
                      onChange={(e) => setUploadTargetMode(e.target.value)}
                      className="rounded-[7px] border border-[#cbd5e1] focus:border-[#00703c] bg-white px-2.5 py-1 text-[0.8rem] font-bold text-[#005a30] outline-none"
                    >
                      <option value="__auto__">✨ Tự động phân loại theo nội dung</option>
                      <option value="__root__">📂 Không chọn thư mục (Lưu ở ngoài cùng)</option>
                      {folders
                        .filter((f) => f.name)
                        .map((f) => (
                          <option key={f.name} value={f.name}>
                            📁 Lưu vào: {f.full_label || f.label}
                          </option>
                        ))}
                    </select>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[0.75rem] font-semibold text-[#00703c] bg-[#ecfdf5] px-2.5 py-1 rounded-full border border-[#a7f3d0]">
                    <FileSpreadsheet className="w-3.5 h-3.5" />
                    Hỗ trợ: .pdf, .docx, .txt, .xlsx, .csv
                  </span>
                  <button
                    type="button"
                    data-testid="close-upload-panel-btn"
                    onClick={() => {
                      setShowUploadPanel(false);
                      setIsDragging(false);
                      dragDepthRef.current = 0;
                    }}
                    title="Thu gọn khung tải tệp"
                    className="p-1 rounded-[6px] text-slate-500 hover:text-slate-700 hover:bg-slate-200/70 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <div
                data-testid="upload-dropzone"
                onClick={() => !uploadQueue.active && fileInputRef.current?.click()}
                className={`w-full rounded-[10px] border-2 border-dashed p-4 text-center transition-all cursor-pointer ${
                  isDragging
                    ? "border-[#00a65a] bg-[#ecfdf5]"
                    : "border-[#94a3b8] bg-white hover:border-[#00703c] hover:bg-[#f0fdf4]"
                }`}
              >
                <div className="flex flex-col items-center justify-center gap-1">
                  <div className="w-10 h-10 rounded-full bg-[#ecfdf5] text-[#00703c] flex items-center justify-center">
                    <UploadCloud className="w-5 h-5" strokeWidth={2.2} />
                  </div>
                  <p className="text-[0.9rem] font-bold text-[#005a30]">
                    Kéo thả nhiều tệp văn bản vào đây, hoặc nhấn để chọn tệp tải lên
                  </p>
                  <p className="text-[0.77rem] text-slate-500">
                    Xử lý tuần tự từng tệp theo tiến độ thực • Batch embedding tốc độ cao • Hỏi xác nhận khi trùng tên
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Auto-visible Queue Upload Real-Time Progress Bar */}
          {(uploadQueue.active || lastUploadSummary) && (
            <div
              data-testid="upload-progress-container"
              className="mb-3.5 rounded-[10px] border border-[#a7f3d0] bg-[#ecfdf5]/85 p-3.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <div className="flex items-center gap-2 min-w-0">
                  {uploadQueue.active ? (
                    <RefreshCw className="w-4 h-4 text-[#00703c] animate-spin shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-[#00703c] shrink-0" />
                  )}
                  <span
                    data-testid="upload-queue-status-text"
                    className="text-[0.85rem] font-extrabold text-[#005a30] truncate"
                  >
                    {uploadQueue.active
                      ? `Đang xử lý tệp ${uploadQueue.currentIdx}/${uploadQueue.total}: ${uploadQueue.currentName}`
                      : `Hoàn tất ${lastUploadSummary.count}/${lastUploadSummary.total} tệp (+${lastUploadSummary.chunksCount} chunks)`}
                  </span>
                  {uploadQueue.active && uploadQueue.stageLabel && (
                    <span className="px-2 py-0.5 rounded-full bg-white border border-[#a7f3d0] text-[#00703c] text-[0.72rem] font-bold whitespace-nowrap">
                      {uploadQueue.stageLabel}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <span
                    data-testid="upload-progress-percent"
                    className="text-[0.82rem] font-extrabold text-[#005a30] tabular-nums"
                  >
                    {uploadQueue.active ? queuePercent : 100}%
                  </span>
                  <span
                    data-testid="upload-live-seconds"
                    className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#00703c] text-white text-[0.8rem] font-extrabold tabular-nums"
                  >
                    <Clock className="w-3.5 h-3.5" />
                    {formatSec(uploadQueue.active ? liveElapsedSec : lastUploadSummary?.totalSec)}s
                  </span>
                  {!uploadQueue.active && lastUploadSummary && (
                    <button
                      type="button"
                      data-testid="close-upload-summary-btn"
                      aria-label="Đóng thông báo tải tệp"
                      onClick={() => setLastUploadSummary(null)}
                      className="p-0.5 rounded text-[#005a30] hover:bg-black/5 cursor-pointer"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  )}
                </div>
              </div>

              <div className="w-full h-2.5 bg-[#d1fae5] rounded-full overflow-hidden">
                <div
                  data-testid="upload-progress-bar"
                  className="h-full rounded-full bg-gradient-to-r from-[#00703c] to-[#00a65a] transition-all duration-300 ease-out"
                  style={{ width: `${uploadQueue.active ? Math.max(4, queuePercent) : 100}%` }}
                />
              </div>
            </div>
          )}

          {uploadError && (
            <div className="mb-3.5 flex items-center justify-between gap-2 px-3.5 py-2.5 rounded-[8px] bg-red-50 border border-red-200 text-red-700 text-[0.83rem] font-semibold">
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{uploadError}</span>
              </div>
              <button
                type="button"
                aria-label="Đóng thông báo lỗi"
                onClick={() => setUploadError(null)}
                className="p-0.5 rounded hover:bg-black/5 shrink-0 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Multi-Level Clickable Breadcrumb Bar */}
          {activeFolder !== null && (
            <div
              data-testid="folder-breadcrumb"
              className="mb-3.5 px-3.5 py-2 rounded-[9px] bg-[#f8fafc] border border-[#cbd5e1] flex flex-wrap items-center justify-between gap-2"
            >
              <div className="flex flex-wrap items-center gap-1.5 text-[0.84rem] font-bold">
                <button
                  type="button"
                  data-testid="breadcrumb-root-btn"
                  onClick={() => navigateToFolder(null)}
                  className="text-[#00703c] hover:underline cursor-pointer"
                >
                  Kho tri thức
                </button>
                {breadcrumbSegments.map((seg, segIdx) => {
                  const isLastSeg = segIdx === breadcrumbSegments.length - 1;
                  return (
                    <React.Fragment key={seg.path || "__uncat__"}>
                      <ChevronRight className="w-4 h-4 text-slate-400 shrink-0" />
                      {isLastSeg ? (
                        <span className="inline-flex items-center gap-1.5 text-[#1e293b]">
                          <FolderOpen className="w-4 h-4 text-amber-500 fill-amber-300/70 shrink-0" />
                          <span>{seg.label}</span>
                        </span>
                      ) : (
                        <button
                          type="button"
                          data-testid={`breadcrumb-seg-${seg.path}`}
                          onClick={() => navigateToFolder(seg.path)}
                          className="text-[#00703c] hover:underline cursor-pointer"
                        >
                          {seg.label}
                        </button>
                      )}
                    </React.Fragment>
                  );
                })}
              </div>
              <button
                type="button"
                onClick={() => {
                  if (activeFolder && activeFolder.includes("/")) {
                    navigateToFolder(activeFolder.split("/").slice(0, -1).join("/"));
                  } else {
                    navigateToFolder(null);
                  }
                }}
                className="text-[0.76rem] font-bold text-[#00703c] hover:underline cursor-pointer"
              >
                ← Quay lại cấp trên
              </button>
            </div>
          )}

          {folderNotice && (
            <div
              data-testid="folder-notice"
              className={`mb-3.5 flex items-center justify-between gap-2 px-3.5 py-2 rounded-[8px] text-[0.82rem] font-semibold ${
                folderNotice.type === "success"
                  ? "bg-[#ecfdf5] text-[#005a30] border border-[#a7f3d0]"
                  : "bg-red-50 text-red-700 border border-red-200"
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                {folderNotice.type === "success" ? (
                  <CheckCircle2 className="w-4 h-4 text-[#00703c] shrink-0" />
                ) : (
                  <AlertCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
                <span>{folderNotice.text}</span>
              </div>
              <button
                type="button"
                aria-label="Đóng thông báo"
                onClick={() => setFolderNotice(null)}
                className="p-0.5 rounded hover:bg-black/5 shrink-0 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Floating Batch Action Bar for Selected Folders */}
          {selectedFolders.size > 0 && (
            <div
              data-testid="folder-batch-action-bar"
              className="mb-3 flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-[10px] bg-[#ecfdf5] border-[1.5px] border-[#00a65a] shadow-sm"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[0.82rem] font-extrabold text-[#005a30]">
                  Đã chọn {selectedFolders.size} thư mục
                </span>
                <button
                  type="button"
                  data-testid="select-all-folders-btn"
                  onClick={toggleSelectAllVisibleFolders}
                  className="px-2.5 py-1 rounded-[7px] bg-white hover:bg-[#f0fdf4] border border-[#00703c]/40 text-[#00703c] text-[0.78rem] font-bold transition-colors cursor-pointer"
                >
                  {allVisibleFoldersSelected ? "Bỏ chọn tất cả thư mục" : "Chọn tất cả thư mục"}
                </button>
              </div>
              <button
                type="button"
                data-testid="batch-delete-folders-btn"
                disabled={isBatchDeletingFolders}
                onClick={() => setConfirmBatchDeleteFoldersModal(true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[8px] bg-red-600 hover:bg-red-700 text-white text-[0.8rem] font-bold transition-colors cursor-pointer disabled:opacity-60"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Xóa đã chọn ({selectedFolders.size} thư mục)</span>
              </button>
            </div>
          )}

          {/* Explorer Flat 4-Column Folder Cards Grid (Root AND inside any Folder) */}
          {activeFolder !== "" && (
            <div
              data-testid="folders-grid"
              className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5 mb-4"
            >
              {visibleFolders.map((fld) => {
                const isRenamingThis = renamingFolder?.name === fld.name;
                const isFolderChecked = Boolean(fld.name) && selectedFolders.has(fld.name);
                const isMenuOpen = openFolderMenu === fld.name;
                return (
                  <div
                    key={fld.name || "__root__"}
                    data-testid={`folder-card-${fld.name || "root"}`}
                    onClick={() => {
                      if (!isRenamingThis) {
                        navigateToFolder(fld.name);
                      }
                    }}
                    className={`relative group min-h-[104px] rounded-[11px] border-[1.5px] p-3.5 shadow-sm transition-all flex flex-col justify-between cursor-pointer ${
                      isMenuOpen ? "z-30" : ""
                    } ${
                      isFolderChecked
                        ? "border-[#00703c] bg-[#f0fdf4]"
                        : "border-[#cbd5e1] hover:border-[#00703c] bg-[#fcfdfd] hover:bg-[#f0fdf4]/70"
                    }`}
                  >
                    {/* Top row: Checkbox + Folder icon on left | ⋮ menu on right */}
                    <div className="flex items-start justify-between gap-2 mb-2.5">
                      <div className="flex items-center gap-2">
                        {fld.name && (
                          <span
                            onClick={(e) => e.stopPropagation()}
                            className="inline-flex items-center justify-center p-0.5 rounded hover:bg-emerald-100/80"
                          >
                            <input
                              type="checkbox"
                              data-testid={`folder-checkbox-${fld.name}`}
                              checked={isFolderChecked}
                              onClick={(e) => e.stopPropagation()}
                              onChange={() => toggleSelectFolder(fld.name)}
                              aria-label={`Chọn thư mục ${fld.label}`}
                              className="w-4 h-4 accent-[#00703c] cursor-pointer rounded"
                            />
                          </span>
                        )}
                        <Folder
                          className="w-7 h-7 text-amber-500 fill-amber-400/85 shrink-0 transition-transform group-hover:scale-105"
                          strokeWidth={1.7}
                        />
                      </div>

                      {fld.name && !isRenamingThis && (
                        <div
                          className="relative"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            data-testid={`folder-menu-btn-${fld.name}`}
                            aria-label={`Tùy chọn thư mục ${fld.label}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              setOpenFolderMenu((prev) => (prev === fld.name ? null : fld.name));
                            }}
                            className={`p-1 rounded-[7px] transition-colors cursor-pointer ${
                              isMenuOpen
                                ? "bg-[#ecfdf5] text-[#00703c]"
                                : "text-slate-400 hover:text-[#00703c] hover:bg-[#ecfdf5]"
                            }`}
                          >
                            <MoreVertical className="w-4 h-4" />
                          </button>

                          {isMenuOpen && (
                            <div
                              data-testid={`folder-menu-dropdown-${fld.name}`}
                              className="absolute right-0 top-full mt-1 w-36 rounded-[9px] bg-white border border-[#cbd5e1] shadow-lg py-1 z-40"
                            >
                              <button
                                type="button"
                                data-testid="rename-folder-btn"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setOpenFolderMenu(null);
                                  setRenamingFolder(fld);
                                  setRenameFolderValue(fld.label);
                                }}
                                className="w-full px-3 py-1.5 text-left text-[0.79rem] font-semibold text-slate-700 hover:bg-[#ecfdf5] hover:text-[#00703c] flex items-center gap-2 cursor-pointer"
                              >
                                <Edit3 className="w-3.5 h-3.5" />
                                <span>Đổi tên</span>
                              </button>
                              <button
                                type="button"
                                data-testid="delete-folder-btn"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setOpenFolderMenu(null);
                                  setDeletingFolderTarget(fld);
                                }}
                                className="w-full px-3 py-1.5 text-left text-[0.79rem] font-semibold text-red-600 hover:bg-red-50 flex items-center gap-2 cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                <span>Xóa</span>
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Body: Rename form OR full folder name + compact stats + navigation › */}
                    {isRenamingThis ? (
                      <form
                        onSubmit={handleRenameFolderSubmit}
                        onClick={(e) => e.stopPropagation()}
                        className="space-y-1.5"
                      >
                        <input
                          type="text"
                          data-testid="rename-folder-input"
                          value={renameFolderValue}
                          onChange={(e) => setRenameFolderValue(e.target.value)}
                          className="w-full rounded-[6px] border border-[#00703c] bg-white px-2 py-1 text-[0.8rem] font-bold outline-none"
                          autoFocus
                        />
                        <div className="flex items-center gap-1">
                          <button
                            type="submit"
                            data-testid="confirm-rename-folder-btn"
                            disabled={isRenamingFolder}
                            className="px-2 py-0.5 rounded bg-[#00703c] text-white text-[0.72rem] font-bold cursor-pointer"
                          >
                            {isRenamingFolder ? "..." : "Lưu"}
                          </button>
                          <button
                            type="button"
                            onClick={() => setRenamingFolder(null)}
                            className="px-2 py-0.5 rounded bg-slate-200 text-slate-700 text-[0.72rem] font-semibold cursor-pointer"
                          >
                            Hủy
                          </button>
                        </div>
                      </form>
                    ) : (
                      <div className="flex items-end justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <h3
                            title={fld.full_label || fld.label}
                            className="text-[0.88rem] font-extrabold text-[#1e293b] group-hover:text-[#005a30] break-words leading-snug"
                          >
                            {fld.label}
                          </h3>
                          {activeFolder === null && docSearchQuery.trim() && fld.parent && (
                            <p className="text-[0.7rem] text-[#00703c] font-semibold mt-0.5 break-words">
                              {fld.full_label}
                            </p>
                          )}
                          <p className="text-[0.73rem] text-slate-500 mt-1">
                            {fld.files_count} tệp
                            {fld.subfolders_count > 0 ? ` • ${fld.subfolders_count} mục con` : ""}
                            {` • ${fld.chunks_count} chunks`}
                          </p>
                        </div>
                        <ChevronRight className="w-4 h-4 text-slate-400 group-hover:text-[#00703c] shrink-0 mb-0.5 transition-transform group-hover:translate-x-0.5" />
                      </div>
                    )}
                  </div>
                );
              })}

              {/* Last Card in Grid: Dashed "+ Thêm thư mục mới" Card / Inline Create Form */}
              {showCreateFolderBox ? (
                <form
                  data-testid="create-folder-form"
                  onSubmit={handleCreateFolder}
                  className="min-h-[104px] rounded-[11px] border-2 border-dashed border-[#00703c] bg-[#ecfdf5]/75 p-3 flex flex-col justify-between gap-2"
                >
                  <div className="flex items-center gap-1.5 text-[0.76rem] font-extrabold text-[#005a30]">
                    <FolderPlus className="w-4 h-4 text-[#00703c] shrink-0" />
                    <span className="truncate">
                      {activeFolder
                        ? `Tạo mục con trong ${activeFolderObj?.label || activeFolder}`
                        : "Tạo thư mục mới"}
                    </span>
                  </div>
                  <input
                    type="text"
                    data-testid="create-folder-input"
                    value={newFolderName}
                    onChange={(e) => setNewFolderName(e.target.value)}
                    placeholder={activeFolder ? "Tên thư mục con..." : "Tên thư mục mới..."}
                    className="w-full rounded-[7px] border border-[#cbd5e1] focus:border-[#00703c] bg-white px-2.5 py-1 text-[0.8rem] font-semibold outline-none"
                    autoFocus
                  />
                  <div className="flex items-center justify-end gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setShowCreateFolderBox(false);
                        setNewFolderName("");
                      }}
                      className="px-2.5 py-1 rounded-[6px] bg-white border border-slate-300 text-slate-600 text-[0.74rem] font-semibold cursor-pointer"
                    >
                      Hủy
                    </button>
                    <button
                      type="submit"
                      data-testid="confirm-create-folder-btn"
                      disabled={isCreatingFolder || !newFolderName.trim()}
                      className="px-2.5 py-1 rounded-[6px] bg-[#00703c] hover:bg-[#005a30] text-white text-[0.74rem] font-bold cursor-pointer disabled:opacity-50"
                    >
                      {isCreatingFolder ? "Đang tạo..." : "Tạo mới"}
                    </button>
                  </div>
                </form>
              ) : (
                <button
                  type="button"
                  data-testid="create-folder-btn"
                  onClick={() => {
                    setShowCreateFolderBox(true);
                    setShowUploadPanel(false);
                    setNewFolderName("");
                    setOpenFolderMenu(null);
                  }}
                  className="min-h-[104px] rounded-[11px] border-2 border-dashed border-[#94a3b8] hover:border-[#00703c] bg-[#f8fafc] hover:bg-[#f0fdf4] p-3.5 transition-all flex flex-col items-center justify-center gap-2 text-center cursor-pointer group"
                >
                  <span className="w-9 h-9 rounded-full bg-[#ecfdf5] group-hover:bg-[#00703c] text-[#00703c] group-hover:text-white border border-[#a7f3d0] flex items-center justify-center transition-colors">
                    <Plus className="w-4 h-4" strokeWidth={2.5} />
                  </span>
                  <span className="text-[0.82rem] font-extrabold text-[#005a30]">
                    + Thêm thư mục mới
                  </span>
                </button>
              )}
            </div>
          )}

          {/* Documents Section (Shown inside any folder, or at root when root-level files folder === "" exist) */}
          {showDocumentsTable && (
            <>
              {activeFolder === null && (
                <div className="mt-1 mb-2 flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[0.83rem] font-extrabold text-[#005a30]">
                    <FolderOpen className="w-4 h-4 text-amber-500" />
                    <span>Tệp lưu ở ngoài cùng ({visibleDocuments.length})</span>
                  </span>
                </div>
              )}

              {selectedFiles.size > 0 && (
                <div
                  data-testid="batch-action-bar"
                  className="mt-1 mb-3 flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-[10px] bg-[#ecfdf5] border-[1.5px] border-[#00a65a] shadow-sm"
                >
                  <span className="text-[0.8rem] font-extrabold text-[#005a30]">
                    Đã chọn {selectedFiles.size} tệp
                  </span>

                  <div className="flex flex-wrap items-center gap-2">
                    <div className="flex items-center gap-1.5">
                      <select
                        data-testid="batch-move-select"
                        value={batchMoveTarget}
                        onChange={(e) => setBatchMoveTarget(e.target.value)}
                        className="rounded-[6px] border border-[#cbd5e1] bg-white px-2 py-1 text-[0.78rem] font-semibold text-[#1e293b] outline-none max-w-[260px]"
                      >
                        <option value="__root__">📂 Ngoài thư mục (Lưu ở ngoài cùng)</option>
                        {folders
                          .filter((f) => f.name)
                          .map((f) => (
                            <option key={f.name} value={f.name}>
                              📁 {f.full_label || f.label}
                            </option>
                          ))}
                      </select>
                      <button
                        type="button"
                        data-testid="batch-move-btn"
                        onClick={handleBatchMove}
                        disabled={!batchMoveTarget}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[7px] bg-[#00703c] hover:bg-[#005a30] text-white text-[0.77rem] font-bold transition-colors cursor-pointer disabled:opacity-50"
                      >
                        <MoveRight className="w-3.5 h-3.5" />
                        <span>Di chuyển sang thư mục...</span>
                      </button>
                    </div>

                    {confirmBatchDelete ? (
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          data-testid="confirm-batch-delete-btn"
                          onClick={handleBatchDelete}
                          className="px-2.5 py-1 rounded-[7px] bg-red-600 hover:bg-red-700 text-white text-[0.77rem] font-bold cursor-pointer"
                        >
                          Xác nhận xóa ({selectedFiles.size})
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmBatchDelete(false)}
                          className="px-2 py-1 rounded-[7px] bg-white border border-slate-300 text-slate-700 text-[0.76rem] font-semibold cursor-pointer"
                        >
                          Hủy
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        data-testid="batch-delete-btn"
                        onClick={() => setConfirmBatchDelete(true)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[7px] bg-red-600 hover:bg-red-700 text-white text-[0.77rem] font-bold transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>Xóa đã chọn ({selectedFiles.size} tệp)</span>
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Documents Table (Hides Thư mục column when inside a folder) */}
              <div
                data-testid="admin-documents-table-wrapper"
                className="mt-2 overflow-x-auto rounded-[10px] border border-[#cbd5e1]"
              >
                <table
                  data-testid="admin-documents-table"
                  className="w-full table-auto text-left border-collapse text-[0.83rem]"
                >
                  <thead>
                    <tr className="bg-[#005a30] text-white text-[0.75rem] uppercase tracking-[0.3px]">
                      <th className="py-2.5 pl-3 pr-1.5 w-10 text-center">
                        <input
                          type="checkbox"
                          data-testid="select-all-docs-checkbox"
                          checked={allVisibleSelected}
                          onChange={toggleSelectAllVisible}
                          aria-label="Chọn tất cả tệp đang hiển thị"
                          className="w-4 h-4 accent-[#00a65a] cursor-pointer rounded"
                        />
                      </th>
                      <th className="py-2.5 px-3 font-bold">Tên tệp</th>
                      {showFolderColumn && (
                        <th className="py-2.5 px-2.5 font-bold whitespace-nowrap">Thư mục</th>
                      )}
                      <th className="py-2.5 px-2.5 font-bold whitespace-nowrap text-center">
                        Dung lượng &amp; Chunks
                      </th>
                      <th className="py-2.5 pl-2 pr-3.5 font-bold whitespace-nowrap text-right">
                        Thao tác
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 bg-white">
                    {isLoading ? (
                      <tr>
                        <td
                          colSpan={showFolderColumn ? 5 : 4}
                          className="py-8 text-center text-slate-500 font-medium"
                        >
                          Đang tải danh sách văn bản từ ChromaDB...
                        </td>
                      </tr>
                    ) : visibleDocuments.length === 0 ? (
                      <tr>
                        <td
                          colSpan={showFolderColumn ? 5 : 4}
                          className="py-8 text-center text-slate-500 font-medium"
                        >
                          {docSearchQuery.trim()
                            ? "Không tìm thấy tệp văn bản nào khớp từ khóa."
                            : "Thư mục này chưa có tệp văn bản nào."}
                        </td>
                      </tr>
                    ) : (
                      visibleDocuments.map((doc) => {
                        const isChecked = selectedFiles.has(doc.filename);
                        const isRowBusy = processingFiles.has(doc.filename);
                        const isConfirmingDel = confirmSingleDelete === doc.filename;
                        return (
                          <tr
                            key={doc.filename}
                            data-testid="admin-doc-row"
                            className={`transition-colors ${
                              isRowBusy
                                ? "bg-amber-50/50 opacity-75"
                                : isChecked
                                  ? "bg-[#f0fdf4]"
                                  : "hover:bg-[#f8fafc]"
                            }`}
                          >
                            <td className="py-2.5 pl-3 pr-1.5 w-10 text-center">
                              {isRowBusy ? (
                                <RefreshCw
                                  data-testid="row-processing-spinner"
                                  className="w-4 h-4 text-[#00703c] animate-spin inline-block"
                                />
                              ) : (
                                <input
                                  type="checkbox"
                                  data-testid="doc-row-checkbox"
                                  checked={isChecked}
                                  onChange={() => toggleSelectOne(doc.filename)}
                                  aria-label={`Chọn ${doc.filename}`}
                                  className="w-4 h-4 accent-[#00703c] cursor-pointer rounded"
                                />
                              )}
                            </td>
                            <td className="py-2.5 px-3 min-w-0">
                              <div className="font-bold text-[#1e293b] break-words [overflow-wrap:anywhere] leading-snug">
                                {doc.filename}
                              </div>
                              <div className="text-[0.72rem] text-slate-500 mt-0.5">
                                Cập nhật: {doc.updated_at}
                              </div>
                            </td>
                            {showFolderColumn && (
                              <td className="py-2.5 px-2.5 w-[195px] max-w-[220px]">
                                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] bg-amber-50 border border-amber-200 text-amber-900 text-[0.73rem] font-bold max-w-full">
                                  <Folder className="w-3.5 h-3.5 text-amber-500 fill-amber-300/70 shrink-0" />
                                  <span className="break-words">{doc.folder_label}</span>
                                </span>
                              </td>
                            )}
                            <td className="py-2.5 px-2.5 whitespace-nowrap text-center">
                              <div className="inline-flex flex-wrap items-center justify-center gap-1.5">
                                <span className="text-[0.78rem] text-slate-600 font-semibold">
                                  {doc.size_display}
                                </span>
                                <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-slate-100 text-[#0f172a] font-bold text-[0.74rem]">
                                  {doc.chunks_count} chunks
                                </span>
                              </div>
                            </td>
                            <td className="py-2.5 pl-2 pr-3.5 whitespace-nowrap text-right">
                              <div className="inline-flex items-center justify-end gap-1.5">
                                <button
                                  type="button"
                                  data-testid="view-chunks-btn"
                                  disabled={isRowBusy}
                                  onClick={() => handleOpenChunkExplorer(doc.filename)}
                                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[7px] border border-[#00703c]/40 bg-[#ecfdf5] hover:bg-[#00703c] text-[#00703c] hover:text-white text-[0.75rem] font-bold transition-colors cursor-pointer disabled:opacity-50"
                                >
                                  <Eye className="w-3.5 h-3.5" strokeWidth={2.2} />
                                  <span>Xem Chunks</span>
                                </button>

                                {isConfirmingDel ? (
                                  <>
                                    <button
                                      type="button"
                                      data-testid="confirm-delete-doc-btn"
                                      disabled={isRowBusy}
                                      onClick={() => handleDeleteDocument(doc.filename)}
                                      className="px-2.5 py-1 rounded-[6px] bg-red-600 hover:bg-red-700 text-white text-[0.75rem] font-bold cursor-pointer disabled:opacity-50"
                                    >
                                      Xác nhận
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isRowBusy}
                                      onClick={() => setConfirmSingleDelete(null)}
                                      className="px-2 py-1 rounded-[6px] bg-slate-200 hover:bg-slate-300 text-slate-700 text-[0.75rem] font-semibold cursor-pointer"
                                    >
                                      Hủy
                                    </button>
                                  </>
                                ) : (
                                  <button
                                    type="button"
                                    data-testid="delete-doc-btn"
                                    disabled={isRowBusy}
                                    onClick={() => setConfirmSingleDelete(doc.filename)}
                                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[7px] border border-red-200 bg-red-50 hover:bg-red-600 text-red-600 hover:text-white text-[0.75rem] font-bold transition-colors cursor-pointer disabled:opacity-50"
                                  >
                                    <Trash2 className="w-3.5 h-3.5" strokeWidth={2.2} />
                                    <span>Xóa</span>
                                  </button>
                                )}
                              </div>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>

        {/* ===================================================================== */}
        {/* AREA 4: FULL-WIDTH FAST RETRIEVAL TESTER (Test Retrieval)             */}
        {/* ===================================================================== */}
        <section
          data-testid="test-retrieval-panel"
          className="w-full bg-white border-[1.5px] border-[#cbd5e1] rounded-[12px] p-4 md:p-5 shadow-sm flex flex-col"
        >
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <Search className="w-5 h-5 text-[#00703c]" strokeWidth={2.2} />
              <h2 className="text-[1rem] font-extrabold text-[#005a30]">
                Kiểm thử Truy xuất Nhanh (Test Retrieval)
              </h2>
            </div>
            <span className="text-[0.74rem] font-bold text-[#00703c] bg-[#ecfdf5] px-2.5 py-0.5 rounded-full border border-[#a7f3d0]">
              Top-K = {topKInput}
            </span>
          </div>

          <p className="text-[0.79rem] text-slate-500 mb-3">
            Nhập câu hỏi kiểm thử để xem trực tiếp các chunks được trích xuất, tệp nguồn và điểm tương đồng (Similarity Score).
          </p>

          <form onSubmit={handleRunTestRetrieval} className="flex flex-wrap sm:flex-nowrap gap-2 mb-3.5">
            <input
              type="text"
              data-testid="test-retrieval-input"
              value={testQuery}
              onChange={(e) => setTestQuery(e.target.value)}
              placeholder="VD: học phí năm đầu ngành cntt..."
              className="flex-1 min-w-[240px] rounded-[9px] border-[1.5px] border-[#cbd5e1] focus:border-[#00703c] bg-[#f8fafc] focus:bg-white px-3.5 py-2 text-[0.86rem] font-medium outline-none"
            />
            <button
              type="submit"
              data-testid="test-retrieval-btn"
              disabled={isTestingRetrieval || !testQuery.trim()}
              className="shrink-0 inline-flex items-center gap-1.5 px-4 py-2 rounded-[9px] bg-[#00703c] hover:bg-[#005a30] text-white font-bold text-[0.84rem] transition-colors cursor-pointer disabled:opacity-50"
            >
              <Search className="w-4 h-4" />
              <span>{isTestingRetrieval ? "Đang tìm..." : "Truy xuất thử"}</span>
            </button>
          </form>

          {retrievalError && (
            <div className="mb-3 px-3 py-2 rounded-[8px] bg-red-50 border border-red-200 text-red-700 text-[0.8rem] font-semibold">
              {retrievalError}
            </div>
          )}

          {retrievalResult && (
            <div className="space-y-2.5 flex-1">
              <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-[8px] bg-[#f8fafc] border border-slate-200 text-[0.78rem]">
                <span
                  className={`font-bold ${
                    retrievalResult.gate_passed ? "text-[#00703c]" : "text-amber-700"
                  }`}
                >
                  {retrievalResult.gate_passed
                    ? `✅ Đạt cổng đối soát (${retrievalResult.results.length} chunks khớp)`
                    : "🛡️ Cổng từ chối chặn (câu hỏi ngoài phạm vi tài liệu)"}
                </span>
                <span className="text-slate-500 font-semibold tabular-nums">
                  {retrievalResult.elapsed_ms}ms
                </span>
              </div>

              {retrievalResult.expanded_query &&
                retrievalResult.expanded_query.toLowerCase() !==
                  retrievalResult.query.toLowerCase() && (
                  <div className="text-[0.75rem] text-[#005587] bg-sky-50 border border-sky-200 rounded-[8px] px-3 py-1.5">
                    <strong>Mở rộng từ viết tắt tự học:</strong> {retrievalResult.expanded_query}
                  </div>
                )}

              {retrievalResult.results.length === 0 ? (
                <div className="p-4 rounded-[9px] bg-amber-50/70 border border-amber-200 text-[0.82rem] text-amber-900 font-medium">
                  {retrievalResult.refusal_preview}
                </div>
              ) : (
                <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
                  {retrievalResult.results.map((item) => (
                    <div
                      key={`${item.rank}-${item.source}-${item.page}`}
                      data-testid="test-retrieval-result-item"
                      className="rounded-[9px] border border-[#cbd5e1] bg-[#fcfdfd] p-3 hover:border-[#00703c] transition-colors"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1.5">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="px-2 py-0.5 rounded-[5px] bg-[#005a30] text-white text-[0.72rem] font-extrabold">
                            #{item.rank}
                          </span>
                          <span className="text-[0.8rem] font-bold text-[#005a30] truncate">
                            {item.source}
                          </span>
                          <span className="text-[0.72rem] font-semibold text-slate-500">
                            • Trang {item.page}
                          </span>
                        </div>
                        <span
                          data-testid="similarity-score-badge"
                          className="px-2.5 py-0.5 rounded-full bg-[#ecfdf5] border border-[#a7f3d0] text-[#00703c] text-[0.74rem] font-extrabold tabular-nums"
                        >
                          Similarity: {Number(item.similarity_score).toFixed(4)}
                        </span>
                      </div>
                      <div className="text-[0.73rem] font-semibold text-slate-600 mb-1">
                        Mục: {item.section}
                      </div>
                      <pre className="whitespace-pre-wrap break-words font-sans text-[0.79rem] leading-[1.45] text-[#1e293b] bg-slate-50 p-2.5 rounded-[7px] border border-slate-100">
                        {item.content}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* ===================================================================== */}
      {/* DUPLICATE FILE UPLOAD CONFIRMATION MODAL                              */}
      {/* ===================================================================== */}
      <AnimatePresence>
        {duplicateUploadPrompt && (
          <div
            data-testid="duplicate-upload-modal"
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 backdrop-blur-[2px] p-4"
            onClick={() => setDuplicateUploadPrompt(null)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: 8 }}
              transition={{ duration: 0.18, ease: FM_EASE_OUT }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-[520px] bg-white rounded-[14px] border border-amber-300 shadow-2xl overflow-hidden"
            >
              <div className="px-5 py-3.5 bg-amber-600 text-white flex items-center gap-2.5">
                <AlertTriangle className="w-5 h-5 shrink-0" />
                <h3 className="text-[0.98rem] font-extrabold">Phát hiện Tệp Trùng Tên</h3>
              </div>
              <div className="p-5 space-y-3.5">
                <p className="text-[0.87rem] text-[#1e293b] leading-relaxed">
                  Tên tệp bạn vừa chọn đã tồn tại trong{" "}
                  <strong className="text-[#005a30]">{duplicateUploadPrompt.destLabel}</strong>. Bạn muốn xử lý như thế nào?
                </p>

                <div className="max-h-[150px] overflow-y-auto space-y-1.5 rounded-[9px] bg-amber-50/70 border border-amber-200 p-3 text-[0.8rem]">
                  {duplicateUploadPrompt.conflicts.map((c) => (
                    <div key={c.originalName} className="flex flex-col gap-0.5">
                      <span className="font-bold text-slate-800 break-all">
                        • {c.originalName} <span className="text-slate-500 font-medium">({c.existingFolderLabel})</span>
                      </span>
                      <span className="text-[#00703c] font-semibold pl-3">
                        → Nếu giữ cả hai: đổi thành <code>{c.renamedPreview}</code>
                      </span>
                    </div>
                  ))}
                </div>

                <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
                  <button
                    type="button"
                    data-testid="dup-cancel-btn"
                    onClick={() => setDuplicateUploadPrompt(null)}
                    className="px-3.5 py-2 rounded-[8px] bg-slate-100 hover:bg-slate-200 text-slate-700 text-[0.82rem] font-semibold cursor-pointer"
                  >
                    Hủy
                  </button>
                  <button
                    type="button"
                    data-testid="dup-keep-both-btn"
                    onClick={() => {
                      const filesToRun = duplicateUploadPrompt.files;
                      setDuplicateUploadPrompt(null);
                      executeUploadBatch(filesToRun, "keep_both");
                    }}
                    className="px-3.5 py-2 rounded-[8px] bg-[#0073b7] hover:bg-[#005587] text-white text-[0.82rem] font-bold cursor-pointer"
                  >
                    Giữ cả hai
                  </button>
                  <button
                    type="button"
                    data-testid="dup-overwrite-btn"
                    onClick={() => {
                      const filesToRun = duplicateUploadPrompt.files;
                      setDuplicateUploadPrompt(null);
                      executeUploadBatch(filesToRun, "overwrite");
                    }}
                    className="px-3.5 py-2 rounded-[8px] bg-amber-600 hover:bg-amber-700 text-white text-[0.82rem] font-bold cursor-pointer"
                  >
                    Ghi đè bản cũ
                  </button>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* ===================================================================== */}
      {/* BATCH DELETE FOLDERS CONFIRMATION MODAL                               */}
      {/* ===================================================================== */}
      <AnimatePresence>
        {confirmBatchDeleteFoldersModal && selectedFolders.size > 0 && (
          <div
            data-testid="batch-delete-folders-modal"
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 backdrop-blur-[2px] p-4"
            onClick={() => !isBatchDeletingFolders && setConfirmBatchDeleteFoldersModal(false)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: 8 }}
              transition={{ duration: 0.18, ease: FM_EASE_OUT }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-[480px] bg-white rounded-[14px] border border-red-200 shadow-2xl overflow-hidden"
            >
              <div className="px-5 py-3.5 bg-red-600 text-white flex items-center gap-2.5">
                <AlertTriangle className="w-5 h-5 shrink-0" />
                <h3 className="text-[0.98rem] font-extrabold">Xác nhận Xóa Hàng Loạt Thư mục</h3>
              </div>
              <div className="p-5 space-y-3">
                <p className="text-[0.88rem] text-[#1e293b] leading-relaxed">
                  Bạn có chắc chắn muốn xóa vĩnh viễn{" "}
                  <strong className="text-red-700">{batchDeleteFolderStats.count} thư mục</strong> đã chọn (bao gồm mọi thư mục con bên trong)?
                </p>
                {batchDeleteFolderStats.totalFiles > 0 ? (
                  <div className="p-3 rounded-[9px] bg-red-50 border border-red-200 text-red-800 text-[0.83rem] font-semibold">
                    ⚠️ Cảnh báo: Tổng cộng đang có{" "}
                    <strong>{batchDeleteFolderStats.totalFiles} tệp</strong> (
                    <strong>{batchDeleteFolderStats.totalChunks} chunks</strong>) sẽ bị xóa khỏi ổ đĩa và ChromaDB.
                  </div>
                ) : (
                  <div className="p-3 rounded-[9px] bg-slate-50 border border-slate-200 text-slate-600 text-[0.82rem]">
                    Các thư mục đã chọn hiện đang trống, có thể xóa ngay lập tức.
                  </div>
                )}
                <div className="flex items-center justify-end gap-2 pt-2">
                  <button
                    type="button"
                    disabled={isBatchDeletingFolders}
                    onClick={() => setConfirmBatchDeleteFoldersModal(false)}
                    className="px-4 py-2 rounded-[8px] bg-slate-100 hover:bg-slate-200 text-slate-700 text-[0.83rem] font-semibold cursor-pointer"
                  >
                    Hủy bỏ
                  </button>
                  <button
                    type="button"
                    data-testid="confirm-batch-delete-folders-btn"
                    disabled={isBatchDeletingFolders}
                    onClick={handleConfirmBatchDeleteFolders}
                    className="px-4 py-2 rounded-[8px] bg-red-600 hover:bg-red-700 text-white text-[0.83rem] font-bold cursor-pointer disabled:opacity-60"
                  >
                    {isBatchDeletingFolders
                      ? "Đang xóa..."
                      : `Xác nhận Xóa (${batchDeleteFolderStats.count} thư mục)`}
                  </button>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* ===================================================================== */}
      {/* DELETE FOLDER CONFIRMATION MODAL (Non-empty warning)                  */}
      {/* ===================================================================== */}
      <AnimatePresence>
        {deletingFolderTarget && (
          <div
            data-testid="delete-folder-modal"
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 backdrop-blur-[2px] p-4"
            onClick={() => !isDeletingFolder && setDeletingFolderTarget(null)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: 8 }}
              transition={{ duration: 0.18, ease: FM_EASE_OUT }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-[460px] bg-white rounded-[14px] border border-red-200 shadow-2xl overflow-hidden"
            >
              <div className="px-5 py-3.5 bg-red-600 text-white flex items-center gap-2.5">
                <AlertTriangle className="w-5 h-5 shrink-0" />
                <h3 className="text-[0.98rem] font-extrabold">Xác nhận Xóa Thư mục</h3>
              </div>
              <div className="p-5 space-y-3">
                <p className="text-[0.88rem] text-[#1e293b] leading-relaxed">
                  Bạn có chắc chắn muốn xóa thư mục{" "}
                  <strong className="text-[#005a30]">{deletingFolderTarget.label}</strong> (
                  <code>{deletingFolderTarget.name}/</code>)?
                </p>
                {deletingFolderTarget.files_count > 0 ? (
                  <div className="p-3 rounded-[9px] bg-red-50 border border-red-200 text-red-800 text-[0.83rem] font-semibold">
                    ⚠️ Cảnh báo: Thư mục này đang chứa{" "}
                    <strong>{deletingFolderTarget.files_count} tệp</strong> (
                    <strong>{deletingFolderTarget.chunks_count} chunks</strong>). Toàn bộ tệp vật lý và dữ liệu vector liên quan trong ChromaDB sẽ bị xóa vĩnh viễn!
                  </div>
                ) : (
                  <div className="p-3 rounded-[9px] bg-slate-50 border border-slate-200 text-slate-600 text-[0.82rem]">
                    Thư mục hiện đang trống, có thể xóa an toàn.
                  </div>
                )}
                <div className="flex items-center justify-end gap-2 pt-2">
                  <button
                    type="button"
                    disabled={isDeletingFolder}
                    onClick={() => setDeletingFolderTarget(null)}
                    className="px-4 py-2 rounded-[8px] bg-slate-100 hover:bg-slate-200 text-slate-700 text-[0.83rem] font-semibold cursor-pointer"
                  >
                    Hủy bỏ
                  </button>
                  <button
                    type="button"
                    data-testid="confirm-delete-folder-btn"
                    disabled={isDeletingFolder}
                    onClick={handleConfirmDeleteFolder}
                    className="px-4 py-2 rounded-[8px] bg-red-600 hover:bg-red-700 text-white text-[0.83rem] font-bold cursor-pointer disabled:opacity-60"
                  >
                    {isDeletingFolder ? "Đang xóa..." : "Xác nhận Xóa"}
                  </button>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* ===================================================================== */}
      {/* AREA 3: CHUNK EXPLORER MODAL                                          */}
      {/* ===================================================================== */}
      <AnimatePresence>
        {chunkModalOpen && (
          <div
            data-testid="chunk-explorer-modal"
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 backdrop-blur-[2px] p-3 sm:p-6"
            onClick={() => setChunkModalOpen(false)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.97, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97, y: 10 }}
              transition={{ duration: 0.2, ease: FM_EASE_OUT }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-[980px] max-h-[88vh] bg-white rounded-[14px] border-[1.5px] border-[#cbd5e1] shadow-2xl flex flex-col overflow-hidden"
            >
              <div
                className="px-5 py-3.5 text-white flex items-center justify-between gap-3 border-b-[3px] border-[#00a65a]"
                style={{
                  background: "linear-gradient(135deg, #005a30 0%, #00733c 100%)",
                }}
              >
                <div className="min-w-0">
                  <h3 className="text-[0.98rem] md:text-[1.06rem] font-extrabold truncate">
                    Chi tiết Phân mảnh Chunks — {chunkModalDoc?.filename}
                  </h3>
                  <p className="text-[0.76rem] text-[#ecfdf5]">
                    Tổng cộng {chunkModalDoc?.total_chunks ?? 0} chunks đã gắn ngữ cảnh nguồn & đề mục
                  </p>
                </div>
                <button
                  type="button"
                  data-testid="close-chunk-modal-btn"
                  onClick={() => setChunkModalOpen(false)}
                  className="w-8 h-8 rounded-[8px] bg-white/15 hover:bg-white/30 flex items-center justify-center text-white cursor-pointer shrink-0"
                >
                  <X className="w-4 h-4" strokeWidth={2.4} />
                </button>
              </div>

              <div className="px-5 py-3 bg-[#f8fafc] border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div className="relative flex-1 min-w-[240px]">
                  <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    data-testid="chunk-filter-input"
                    value={chunkModalFilter}
                    onChange={(e) => setChunkModalFilter(e.target.value)}
                    placeholder="Lọc nhanh chunk theo từ khóa, mã ngành, mục hoặc số trang..."
                    className="w-full pl-9 pr-3 py-1.5 rounded-[8px] border border-[#cbd5e1] focus:border-[#00703c] bg-white text-[0.83rem] outline-none"
                  />
                </div>
                <span className="text-[0.78rem] font-bold text-[#00703c]">
                  Hiển thị {filteredModalChunks.length} / {chunkModalDoc?.total_chunks ?? 0} chunks
                </span>
              </div>

              <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-3 bg-[#f6f9f8]">
                {chunkModalLoading ? (
                  <div className="py-12 text-center text-slate-500 font-semibold">
                    Đang tải dữ liệu phân mảnh từ ChromaDB...
                  </div>
                ) : chunkModalError ? (
                  <div className="p-4 rounded-[10px] bg-red-50 border border-red-200 text-red-700 font-semibold text-[0.85rem]">
                    {chunkModalError}
                  </div>
                ) : filteredModalChunks.length === 0 ? (
                  <div className="py-10 text-center text-slate-500 font-medium">
                    Không tìm thấy chunk nào khớp từ khóa lọc.
                  </div>
                ) : (
                  filteredModalChunks.map((ch) => (
                    <div
                      key={ch.id || ch.index}
                      data-testid="chunk-explorer-item"
                      className="bg-white rounded-[10px] border border-[#cbd5e1] p-3.5 shadow-sm"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="px-2.5 py-0.5 rounded-[6px] bg-[#005a30] text-white text-[0.73rem] font-extrabold">
                            Chunk #{ch.index}
                          </span>
                          <span className="px-2.5 py-0.5 rounded-[6px] bg-[#ecfdf5] border border-[#a7f3d0] text-[#00703c] text-[0.73rem] font-bold">
                            Trang {ch.page}
                          </span>
                          <span className="px-2.5 py-0.5 rounded-[6px] bg-sky-50 border border-sky-200 text-[#005587] text-[0.73rem] font-semibold">
                            Mục: {ch.section}
                          </span>
                          {ch.has_table && (
                            <span className="px-2 py-0.5 rounded-[6px] bg-amber-50 border border-amber-200 text-amber-800 text-[0.71rem] font-bold">
                              Bảng biểu
                            </span>
                          )}
                        </div>
                        <span className="text-[0.72rem] text-slate-400 font-semibold">
                          {ch.char_count} ký tự
                        </span>
                      </div>
                      <pre className="whitespace-pre-wrap break-words font-sans text-[0.82rem] leading-[1.52] text-[#1e293b] bg-[#f8fafc] p-3 rounded-[8px] border border-slate-100">
                        {ch.content}
                      </pre>
                    </div>
                  ))
                )}
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
