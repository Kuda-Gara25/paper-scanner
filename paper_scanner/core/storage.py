"""Unified Session Document Bundle & Scan History SQLite Store (1 Session = 1 Multi-Page Document File) + Auto-Save."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from paper_scanner.core.image_ops import EnhancementParams, load_image_bgr, save_image_bgr
from paper_scanner.core.layout_model import StructuredDocument, StructuredPage
from paper_scanner.paths import get_autosave_dir, get_history_dir


@dataclass
class HistoryEntry:
    id: int
    doc_uid: str
    title: str
    source_path: str
    page_count: int
    word_count: int
    text_content: str
    preview_path: str
    ocr_mode: str
    paper_size: str
    created_at: float
    updated_at: float


class HistoryStore:
    """Stores multi-page Session Documents (1 session of N scans = 1 unified file entry with full page images & .psdoc)."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else get_history_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir = self.base_dir / "previews"
        self.previews_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir = self.base_dir / "documents"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "history.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_uid TEXT UNIQUE DEFAULT '',
                    title TEXT NOT NULL,
                    source_path TEXT DEFAULT '',
                    page_count INTEGER DEFAULT 1,
                    word_count INTEGER DEFAULT 0,
                    text_content TEXT DEFAULT '',
                    preview_path TEXT DEFAULT '',
                    ocr_mode TEXT DEFAULT 'hybrid',
                    paper_size TEXT DEFAULT 'A4',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL DEFAULT 0
                )
                """
            )
            # Migrate older v1.0/v1.1 tables seamlessly if missing new columns
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(scan_history)").fetchall()}
            if "doc_uid" not in cols:
                conn.execute("ALTER TABLE scan_history ADD COLUMN doc_uid TEXT DEFAULT ''")
            if "paper_size" not in cols:
                conn.execute("ALTER TABLE scan_history ADD COLUMN paper_size TEXT DEFAULT 'A4'")
            if "updated_at" not in cols:
                conn.execute("ALTER TABLE scan_history ADD COLUMN updated_at REAL NOT NULL DEFAULT 0")
            # Backfill doc_uid for any legacy rows
            for r in conn.execute("SELECT id, created_at FROM scan_history WHERE doc_uid IS NULL OR doc_uid=''").fetchall():
                conn.execute(
                    "UPDATE scan_history SET doc_uid=?, updated_at=? WHERE id=?",
                    (f"doc_{r['id']}_{uuid.uuid4().hex[:6]}", float(r["created_at"]), r["id"]),
                )

    def _save_thumbnail(self, preview_bgr: Optional[np.ndarray], doc_uid: str) -> str:
        if preview_bgr is None or preview_bgr.size == 0:
            return ""
        h, w = preview_bgr.shape[:2]
        scale = min(1.0, 900.0 / max(1, max(h, w)))
        thumb = (
            cv2.resize(preview_bgr, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else preview_bgr
        )
        prev_rel = f"thumb_{doc_uid}.jpg"
        save_image_bgr(self.previews_dir / prev_rel, thumb, quality=84)
        return prev_rel

    def upsert_session_document(
        self,
        doc_uid: str,
        title: str,
        pages: list[dict[str, Any]],
        ocr_mode: str = "hybrid",
        source_path: str = "",
    ) -> int:
        """
        Save or update ONE unified Session Document containing all scanned pages in that session.
        Each page dict: {raw_bgr, enhanced_bgr, params, edited_text, paper_spec, orientation, custom_mm, structured_page}
        """
        if not doc_uid:
            doc_uid = f"doc_{uuid.uuid4().hex[:10]}"
        doc_folder = self.docs_dir / doc_uid
        if doc_folder.exists():
            shutil.rmtree(doc_folder, ignore_errors=True)
        doc_folder.mkdir(parents=True, exist_ok=True)

        manifest_pages: list[dict[str, Any]] = []
        combined_texts: list[str] = []
        cover_bgr: Optional[np.ndarray] = None
        first_paper = "A4"

        for idx, p in enumerate(pages):
            raw_bgr = p.get("raw_bgr")
            enh_bgr = p.get("enhanced_bgr")
            if cover_bgr is None:
                cover_bgr = enh_bgr if enh_bgr is not None else raw_bgr
            raw_fn = f"p{idx:03d}_raw.png"
            enh_fn = f"p{idx:03d}_enh.png"
            if raw_bgr is not None:
                save_image_bgr(doc_folder / raw_fn, raw_bgr)
            if enh_bgr is not None:
                save_image_bgr(doc_folder / enh_fn, enh_bgr)

            psdoc_fn = ""
            sp: Optional[StructuredPage] = p.get("structured_page")
            if sp is not None:
                psdoc_fn = f"p{idx:03d}.psdoc"
                StructuredDocument(pages=[sp]).save_psdoc(doc_folder / psdoc_fn)
                if idx == 0:
                    first_paper = sp.paper_size
            elif idx == 0 and p.get("paper_spec") and p.get("paper_spec") != "Auto":
                first_paper = str(p.get("paper_spec"))

            params_obj = p.get("params")
            params_dict = params_obj.__dict__ if hasattr(params_obj, "__dict__") else (params_obj or {})
            ed_txt = str(p.get("edited_text", ""))
            if ed_txt.strip():
                combined_texts.append(ed_txt)

            manifest_pages.append(
                {
                    "name": p.get("name", f"Page {idx + 1}"),
                    "raw_file": raw_fn if raw_bgr is not None else "",
                    "enh_file": enh_fn if enh_bgr is not None else "",
                    "psdoc_file": psdoc_fn,
                    "params": params_dict,
                    "edited_text": ed_txt,
                    "paper_spec": p.get("paper_spec", "Auto"),
                    "orientation": p.get("orientation", "auto"),
                    "custom_mm": list(p["custom_mm"]) if p.get("custom_mm") else None,
                    "scan_mode": p.get("scan_mode", "ocr"),
                }
            )

        (doc_folder / "bundle.json").write_text(
            json.dumps({"doc_uid": doc_uid, "title": title, "pages": manifest_pages}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        full_text = "\n\n--- Page Break ---\n\n".join(combined_texts)
        words = len(full_text.split()) if full_text.strip() else 0
        prev_rel = self._save_thumbnail(cover_bgr, doc_uid)
        now = time.time()

        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM scan_history WHERE doc_uid=?", (doc_uid,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE scan_history
                    SET title=?, source_path=?, page_count=?, word_count=?, text_content=?,
                        preview_path=?, ocr_mode=?, paper_size=?, updated_at=?
                    WHERE id=?
                    """,
                    (title, source_path, len(pages), words, full_text, prev_rel, ocr_mode, first_paper, now, existing["id"]),
                )
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO scan_history(
                    doc_uid, title, source_path, page_count, word_count,
                    text_content, preview_path, ocr_mode, paper_size, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_uid, title, source_path, len(pages), words, full_text, prev_rel, ocr_mode, first_paper, now, now),
            )
            return int(cur.lastrowid)

    def load_session_document(self, doc_uid: str) -> Optional[dict[str, Any]]:
        """Load all pages (images, params, texts, .psdoc structures) of a saved Session Document."""
        doc_folder = self.docs_dir / doc_uid
        bundle_p = doc_folder / "bundle.json"
        if not bundle_p.exists():
            return None
        try:
            data = json.loads(bundle_p.read_text(encoding="utf-8"))
            loaded_pages: list[dict[str, Any]] = []
            for pm in data.get("pages", []):
                raw_bgr = load_image_bgr(doc_folder / pm["raw_file"]) if pm.get("raw_file") and (doc_folder / pm["raw_file"]).exists() else None
                enh_bgr = load_image_bgr(doc_folder / pm["enh_file"]) if pm.get("enh_file") and (doc_folder / pm["enh_file"]).exists() else raw_bgr
                if raw_bgr is None and enh_bgr is not None:
                    raw_bgr = enh_bgr.copy()
                if raw_bgr is None:
                    continue
                sp = None
                if pm.get("psdoc_file") and (doc_folder / pm["psdoc_file"]).exists():
                    sdoc = StructuredDocument.from_json((doc_folder / pm["psdoc_file"]).read_text(encoding="utf-8"))
                    if sdoc.pages:
                        sp = sdoc.pages[0]
                p_dict = pm.get("params") or {}
                valid_p = {k: v for k, v in p_dict.items() if k in EnhancementParams.__dataclass_fields__}
                loaded_pages.append(
                    {
                        "name": pm.get("name", "Page"),
                        "raw_bgr": raw_bgr,
                        "enhanced_bgr": enh_bgr if enh_bgr is not None else raw_bgr.copy(),
                        "params": EnhancementParams(**valid_p),
                        "edited_text": pm.get("edited_text", ""),
                        "paper_spec": pm.get("paper_spec", "Auto"),
                        "orientation": pm.get("orientation", "auto"),
                        "custom_mm": tuple(pm["custom_mm"]) if pm.get("custom_mm") else None,
                        "scan_mode": pm.get("scan_mode", "ocr"),
                        "structured_page": sp,
                    }
                )
            return {"doc_uid": doc_uid, "title": data.get("title", "Document"), "pages": loaded_pages}
        except Exception:
            return None

    def add_entry(
        self,
        title: str,
        text_content: str,
        preview_bgr: Optional[np.ndarray] = None,
        source_path: str = "",
        page_count: int = 1,
        ocr_mode: str = "hybrid",
    ) -> int:
        """Backward-compatible single-entry add (also used by batch worker)."""
        doc_uid = f"doc_{uuid.uuid4().hex[:10]}"
        prev_rel = self._save_thumbnail(preview_bgr, doc_uid)
        words = len(text_content.split()) if text_content.strip() else 0
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history(
                    doc_uid, title, source_path, page_count, word_count,
                    text_content, preview_path, ocr_mode, paper_size, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'A4', ?, ?)
                """,
                (doc_uid, title, source_path, int(page_count), words, text_content, prev_rel, ocr_mode, now, now),
            )
            return int(cur.lastrowid)

    def rename_entry(self, entry_id: int, new_title: str) -> None:
        new_title = new_title.strip()
        if not new_title:
            return
        with self._connect() as conn:
            r = conn.execute("SELECT doc_uid FROM scan_history WHERE id=?", (entry_id,)).fetchone()
            conn.execute("UPDATE scan_history SET title=?, updated_at=? WHERE id=?", (new_title, time.time(), entry_id))
            if r and r["doc_uid"]:
                bp = self.docs_dir / r["doc_uid"] / "bundle.json"
                if bp.exists():
                    try:
                        d = json.loads(bp.read_text(encoding="utf-8"))
                        d["title"] = new_title
                        bp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass

    def list_entries(self, search: str = "", limit: int = 200) -> list[HistoryEntry]:
        with self._connect() as conn:
            if search.strip():
                q = f"%{search.strip()}%"
                rows = conn.execute(
                    "SELECT * FROM scan_history WHERE title LIKE ? OR text_content LIKE ? ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (q, q, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM scan_history ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
        return [
            HistoryEntry(
                id=r["id"],
                doc_uid=r["doc_uid"] or f"legacy_{r['id']}",
                title=r["title"],
                source_path=r["source_path"] or "",
                page_count=int(r["page_count"]),
                word_count=int(r["word_count"]),
                text_content=r["text_content"] or "",
                preview_path=r["preview_path"] or "",
                ocr_mode=r["ocr_mode"] or "hybrid",
                paper_size=r["paper_size"] or "A4",
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"] or r["created_at"]),
            )
            for r in rows
        ]

    def resolve_preview(self, rel_path: str) -> Optional[Path]:
        if not rel_path:
            return None
        p = self.previews_dir / rel_path
        return p if p.exists() else None

    def delete_entry(self, entry_id: int) -> None:
        with self._connect() as conn:
            r = conn.execute("SELECT doc_uid, preview_path FROM scan_history WHERE id=?", (entry_id,)).fetchone()
            if r:
                if r["preview_path"]:
                    (self.previews_dir / r["preview_path"]).unlink(missing_ok=True)
                if r["doc_uid"]:
                    shutil.rmtree(self.docs_dir / r["doc_uid"], ignore_errors=True)
            conn.execute("DELETE FROM scan_history WHERE id=?", (entry_id,))


class AutoSaveManager:
    """Saves active draft automatically for crash recovery; archived cleanly to History on next fresh startup."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else get_autosave_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.base_dir / "session.json"

    def save_session(self, doc_name: str, text: str, pages_bgr: list[np.ndarray]) -> None:
        page_files: list[str] = []
        for idx, bgr in enumerate(pages_bgr):
            fname = f"page_{idx:03d}.png"
            save_image_bgr(self.base_dir / fname, bgr)
            page_files.append(fname)
        payload = {
            "doc_name": doc_name,
            "text": text,
            "page_files": page_files,
            "saved_at": time.time(),
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_session(self) -> Optional[dict[str, Any]]:
        if not self.manifest_path.exists():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            pages: list[np.ndarray] = []
            for fname in data.get("page_files", []):
                p = self.base_dir / fname
                if p.exists():
                    pages.append(load_image_bgr(p))
            data["pages_bgr"] = pages
            return data
        except Exception:
            return None

    def clear_session(self) -> None:
        self.manifest_path.unlink(missing_ok=True)
        for f in self.base_dir.glob("page_*.png"):
            f.unlink(missing_ok=True)
