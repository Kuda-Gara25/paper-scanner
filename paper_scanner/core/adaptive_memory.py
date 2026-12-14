"""Persistent Adaptive Memory Bank & Human-Assisted Progressive Learning Engine."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from paper_scanner.core.image_ops import load_image_bgr, save_image_bgr
from paper_scanner.paths import get_memory_dir


@dataclass
class GlyphMemoryEntry:
    id: int
    profile: str
    level: str  # "char" | "word"
    ocr_guess: str
    correct_text: str
    ocr_confidence: float
    is_high_conf_misread: bool
    is_noise: bool
    category: str
    notes: str
    patch_path: str
    context_path: str
    weight: float
    hit_count: int
    source_doc: str
    created_at: float


@dataclass
class MemoryMatchResult:
    matched: bool
    correct_text: str = ""
    similarity: float = 0.0
    memory_id: int = -1
    reason: str = ""  # "visual_rescue" | "high_conf_misread_guard" | "word_rule" | "noise_filter"
    is_noise: bool = False


@dataclass
class ReviewItem:
    id: int
    doc_name: str
    page_idx: int
    bbox: list[int]  # [x, y, w, h]
    ocr_guess: str
    ocr_confidence: float
    status: str  # "pending" | "labeled" | "ignored"
    patch_path: str
    context_path: str
    context_text: str
    is_manual: bool
    created_at: float


def extract_glyph_feature(patch_bgr: np.ndarray) -> np.ndarray:
    """Extract a 388-dim L2-normalized visual descriptor for a character or word patch."""
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros((388,), dtype=np.float32)

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr.copy()
    h, w = gray.shape[:2]
    aspect = float(w) / max(1.0, float(h))

    # Invert so ink is high (1.0) and paper background is 0.0
    if gray.mean() > 127:
        inv = 255 - gray
    else:
        inv = gray
    # Normalize contrast
    p99 = float(np.percentile(inv, 99))
    if p99 > 5:
        inv = np.clip(inv.astype(np.float32) / p99 * 255.0, 0, 255).astype(np.uint8)

    # Center ink inside a 32x32 square canvas preserving aspect ratio
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(bw > 0)
    if len(xs) > 4 and len(ys) > 4:
        crop = inv[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    else:
        crop = inv
    ch, cw = crop.shape[:2]
    scale = 26.0 / max(1, max(ch, cw))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((32, 32), dtype=np.float32)
    ox = (32 - nw) // 2
    oy = (32 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized.astype(np.float32) / 255.0

    # 1. Downsampled 16x16 ink grid (256 dims)
    grid16 = cv2.resize(canvas, (16, 16), interpolation=cv2.INTER_AREA).flatten()

    # 2. 4x4 cell x 8-bin gradient orientation histogram (128 dims)
    gx = cv2.Sobel(canvas, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(canvas, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    hog_parts: list[np.ndarray] = []
    for r in range(4):
        for c in range(4):
            cell_mag = mag[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8]
            cell_ang = ang[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8]
            hist, _ = np.histogram(cell_ang, bins=8, range=(0.0, 180.0), weights=cell_mag)
            hog_parts.append(hist.astype(np.float32))
    hog = np.concatenate(hog_parts)
    hog_norm = float(np.linalg.norm(hog))
    if hog_norm > 1e-6:
        hog = hog / hog_norm

    # 3. Shape & ink density features (4 dims)
    ink_density = float((canvas > 0.25).mean())
    top_half = float(canvas[:16, :].mean())
    bot_half = float(canvas[16:, :].mean())
    meta = np.array([min(aspect, 4.0) / 4.0, ink_density, top_half, bot_half], dtype=np.float32)

    feat = np.concatenate([grid16 * 1.15, hog * 0.95, meta * 0.35]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat /= norm
    return feat


class AdaptiveMemoryStore:
    """SQLite + Visual Prototype Memory Bank with Progressive Human-Assisted Learning."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else get_memory_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.patches_dir = self.base_dir / "patches"
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "memory.db"
        self._init_db()
        self._cache_dirty = True
        self._glyph_cache: list[tuple[GlyphMemoryEntry, np.ndarray]] = []

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS style_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    description TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS glyph_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile TEXT NOT NULL DEFAULT 'Default',
                    level TEXT NOT NULL DEFAULT 'char',
                    ocr_guess TEXT NOT NULL DEFAULT '',
                    correct_text TEXT NOT NULL DEFAULT '',
                    ocr_confidence REAL NOT NULL DEFAULT 0.0,
                    is_high_conf_misread INTEGER NOT NULL DEFAULT 0,
                    is_noise INTEGER NOT NULL DEFAULT 0,
                    category TEXT NOT NULL DEFAULT 'General',
                    notes TEXT NOT NULL DEFAULT '',
                    patch_path TEXT NOT NULL DEFAULT '',
                    context_path TEXT NOT NULL DEFAULT '',
                    feature_blob BLOB NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    source_doc TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS word_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile TEXT NOT NULL DEFAULT 'Default',
                    ocr_guess TEXT NOT NULL,
                    correct_text TEXT NOT NULL,
                    context_before TEXT DEFAULT '',
                    context_after TEXT DEFAULT '',
                    weight REAL NOT NULL DEFAULT 1.0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_name TEXT NOT NULL DEFAULT '',
                    page_idx INTEGER NOT NULL DEFAULT 0,
                    bbox_json TEXT NOT NULL DEFAULT '[0,0,0,0]',
                    ocr_guess TEXT NOT NULL DEFAULT '',
                    ocr_confidence REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    patch_path TEXT NOT NULL DEFAULT '',
                    context_path TEXT NOT NULL DEFAULT '',
                    context_text TEXT NOT NULL DEFAULT '',
                    is_manual INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )
            now = time.time()
            for default_prof, desc in [
                ("Default", "General printed & handwritten documents"),
                ("My Handwriting", "Personal handwritten notes on white paper"),
                ("Receipts & Thermal", "Small/faded receipt fonts"),
                ("Old Scanned Books", "Aged book typography & noisy scans"),
            ]:
                conn.execute(
                    "INSERT OR IGNORE INTO style_profiles(name, description, created_at) VALUES (?, ?, ?)",
                    (default_prof, desc, now),
                )

    def _save_patch(self, img: Optional[np.ndarray], prefix: str) -> str:
        if img is None or img.size == 0:
            return ""
        fname = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
        full = self.patches_dir / fname
        save_image_bgr(full, img)
        return fname

    def resolve_patch_path(self, rel_name: str) -> Optional[Path]:
        if not rel_name:
            return None
        p = self.patches_dir / rel_name
        return p if p.exists() else None

    # ---- Profiles ----
    def list_profiles(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT name FROM style_profiles ORDER BY id ASC").fetchall()
            return [r["name"] for r in rows]

    def add_profile(self, name: str, description: str = "") -> None:
        name = name.strip()
        if not name:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO style_profiles(name, description, created_at) VALUES (?, ?, ?)",
                (name, description, time.time()),
            )

    # ---- Teaching & Storing Memory ----
    def teach_glyph(
        self,
        patch_bgr: np.ndarray,
        correct_text: str,
        ocr_guess: str = "",
        ocr_confidence: float = 0.0,
        profile: str = "Default",
        level: str = "char",
        is_noise: bool = False,
        category: str = "Author Assist",
        notes: str = "",
        context_bgr: Optional[np.ndarray] = None,
        source_doc: str = "",
        high_conf_threshold: float = 0.72,
    ) -> int:
        """Record an Author correction (from Right-Click Assist or Review Queue) into persistent Memory Bank."""
        self.add_profile(profile)
        feat = extract_glyph_feature(patch_bgr)
        patch_rel = self._save_patch(patch_bgr, "glyph")
        ctx_rel = self._save_patch(context_bgr, "ctx") if context_bgr is not None else ""
        is_hc_misread = int(
            (not is_noise)
            and ocr_confidence >= high_conf_threshold
            and bool(ocr_guess.strip())
            and ocr_guess.strip() != correct_text.strip()
        )
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO glyph_memory(
                    profile, level, ocr_guess, correct_text, ocr_confidence,
                    is_high_conf_misread, is_noise, category, notes,
                    patch_path, context_path, feature_blob, weight, hit_count,
                    source_doc, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, 0, ?, ?, ?)
                """,
                (
                    profile,
                    level,
                    ocr_guess,
                    "" if is_noise else correct_text,
                    float(ocr_confidence),
                    is_hc_misread,
                    int(is_noise),
                    "High-Confidence Misread" if is_hc_misread and category == "Author Assist" else category,
                    notes,
                    patch_rel,
                    ctx_rel,
                    feat.tobytes(),
                    source_doc,
                    now,
                    now,
                ),
            )
            entry_id = int(cur.lastrowid)

        # Also reinforce word-level rule if this is a multi-character word correction
        if (not is_noise) and len(correct_text.strip()) >= 2 and ocr_guess.strip() and ocr_guess.strip() != correct_text.strip():
            self.teach_word_rule(ocr_guess.strip(), correct_text.strip(), profile=profile)

        self._cache_dirty = True
        return entry_id

    def teach_word_rule(
        self,
        ocr_guess: str,
        correct_text: str,
        profile: str = "Default",
        context_before: str = "",
        context_after: str = "",
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, weight FROM word_memory WHERE profile=? AND ocr_guess=? AND correct_text=?",
                (profile, ocr_guess, correct_text),
            ).fetchone()
            if row:
                new_w = min(5.0, float(row["weight"]) + 0.35)
                conn.execute("UPDATE word_memory SET weight=?, updated_at=?, enabled=1 WHERE id=?", (new_w, now, row["id"]))
                return int(row["id"])
            cur = conn.execute(
                """
                INSERT INTO word_memory(profile, ocr_guess, correct_text, context_before, context_after, weight, hit_count, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1.0, 0, 1, ?, ?)
                """,
                (profile, ocr_guess, correct_text, context_before, context_after, now, now),
            )
            return int(cur.lastrowid)

    # ---- Progressive Adaptive Matching ----
    def _ensure_cache(self) -> None:
        if not self._cache_dirty:
            return
        items: list[tuple[GlyphMemoryEntry, np.ndarray]] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM glyph_memory ORDER BY id DESC").fetchall()
            for r in rows:
                entry = GlyphMemoryEntry(
                    id=r["id"],
                    profile=r["profile"],
                    level=r["level"],
                    ocr_guess=r["ocr_guess"],
                    correct_text=r["correct_text"],
                    ocr_confidence=float(r["ocr_confidence"]),
                    is_high_conf_misread=bool(r["is_high_conf_misread"]),
                    is_noise=bool(r["is_noise"]),
                    category=r["category"],
                    notes=r["notes"],
                    patch_path=r["patch_path"],
                    context_path=r["context_path"],
                    weight=float(r["weight"]),
                    hit_count=int(r["hit_count"]),
                    source_doc=r["source_doc"],
                    created_at=float(r["created_at"]),
                )
                vec = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                if vec.shape == (388,):
                    items.append((entry, vec))
        self._glyph_cache = items
        self._cache_dirty = False

    def match_glyph(
        self,
        patch_bgr: np.ndarray,
        ocr_guess: str,
        ocr_confidence: float,
        profile: str = "Default",
        low_conf_threshold: float = 0.72,
    ) -> MemoryMatchResult:
        """Match a glyph/word patch against learned prototypes (progressive k-NN + High-Confidence Misread Guard)."""
        self._ensure_cache()
        if not self._glyph_cache or patch_bgr is None or patch_bgr.size == 0:
            return MemoryMatchResult(matched=False)

        q = extract_glyph_feature(patch_bgr)
        if float(np.linalg.norm(q)) < 1e-6:
            return MemoryMatchResult(matched=False)

        scored: list[tuple[float, GlyphMemoryEntry]] = []
        for entry, vec in self._glyph_cache:
            if entry.profile not in (profile, "Default"):
                continue
            sim = float(np.dot(q, vec))
            # Slight preference for active profile over Default
            bonus = 0.02 if entry.profile == profile and profile != "Default" else 0.0
            scored.append((sim + bonus, entry))

        if not scored:
            return MemoryMatchResult(matched=False)

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_k = scored[:5]

        # Weighted k-NN vote across similar taught prototypes (multi-sample progressive learning!)
        votes: dict[tuple[str, bool], float] = {}
        best_entry_for_label: dict[tuple[str, bool], tuple[float, GlyphMemoryEntry]] = {}
        for sim, entry in top_k:
            if sim < 0.72:
                continue
            key = (entry.correct_text, entry.is_noise)
            vote_score = sim * (1.0 + 0.15 * min(entry.weight, 4.0))
            votes[key] = votes.get(key, 0.0) + vote_score
            if key not in best_entry_for_label or sim > best_entry_for_label[key][0]:
                best_entry_for_label[key] = (sim, entry)

        if not votes:
            return MemoryMatchResult(matched=False)

        best_key = max(votes, key=lambda k: votes[k])
        best_sim, best_entry = best_entry_for_label[best_key]
        best_sim = min(1.0, best_sim)

        # Case 1: Noise filter taught by Author
        if best_entry.is_noise and best_sim >= 0.85:
            self._record_hit(best_entry.id)
            return MemoryMatchResult(
                matched=True,
                correct_text="",
                similarity=best_sim,
                memory_id=best_entry.id,
                reason="noise_filter",
                is_noise=True,
            )

        # Case 2: Low-confidence rescue (OCR was unsure/unrecognized)
        if ocr_confidence < low_conf_threshold and best_sim >= 0.78:
            if best_entry.correct_text != ocr_guess:
                self._record_hit(best_entry.id)
                return MemoryMatchResult(
                    matched=True,
                    correct_text=best_entry.correct_text,
                    similarity=best_sim,
                    memory_id=best_entry.id,
                    reason="visual_rescue",
                )

        # Case 3: High-Confidence Misread Guard (OCR felt confident, but previously made this exact visual mistake!)
        if best_entry.is_high_conf_misread and best_sim >= 0.84:
            if (not best_entry.ocr_guess or best_entry.ocr_guess == ocr_guess) and best_entry.correct_text != ocr_guess:
                self._record_hit(best_entry.id)
                return MemoryMatchResult(
                    matched=True,
                    correct_text=best_entry.correct_text,
                    similarity=best_sim,
                    memory_id=best_entry.id,
                    reason="high_conf_misread_guard",
                )

        # Case 4: Very strong multi-sample visual match (>0.92) even if OCR disagreed
        if best_sim >= 0.92 and best_entry.correct_text and best_entry.correct_text != ocr_guess:
            self._record_hit(best_entry.id)
            return MemoryMatchResult(
                matched=True,
                correct_text=best_entry.correct_text,
                similarity=best_sim,
                memory_id=best_entry.id,
                reason="visual_rescue",
            )

        return MemoryMatchResult(matched=False)

    def match_word_rule(self, token_text: str, profile: str = "Default") -> Optional[tuple[str, int]]:
        """Check enabled word-level correction memory."""
        if not token_text:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, correct_text FROM word_memory
                WHERE enabled=1 AND ocr_guess=? AND profile IN (?, 'Default')
                ORDER BY CASE WHEN profile=? THEN 0 ELSE 1 END, weight DESC
                LIMIT 1
                """,
                (token_text, profile, profile),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE word_memory SET hit_count = hit_count + 1, weight = MIN(5.0, weight + 0.05) WHERE id=?",
                    (row["id"],),
                )
                return str(row["correct_text"]), int(row["id"])
        return None

    def _record_hit(self, memory_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE glyph_memory SET hit_count = hit_count + 1, weight = MIN(5.0, weight + 0.08), updated_at=? WHERE id=?",
                (time.time(), memory_id),
            )
        self._cache_dirty = True

    # ---- CRUD & Inspection for Memory Bank UI ----
    def list_glyph_memories(self, profile: str = "", search: str = "") -> list[GlyphMemoryEntry]:
        self._ensure_cache()
        out: list[GlyphMemoryEntry] = []
        s = search.strip().lower()
        for entry, _ in self._glyph_cache:
            if profile and profile != "All" and entry.profile != profile:
                continue
            if s and (s not in entry.correct_text.lower() and s not in entry.ocr_guess.lower() and s not in entry.category.lower() and s not in entry.notes.lower()):
                continue
            out.append(entry)
        return out

    def update_glyph_memory(self, memory_id: int, correct_text: str, category: str, notes: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE glyph_memory SET correct_text=?, category=?, notes=?, updated_at=? WHERE id=?",
                (correct_text, category, notes, time.time(), memory_id),
            )
        self._cache_dirty = True

    def delete_glyph_memory(self, memory_id: int) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT patch_path, context_path FROM glyph_memory WHERE id=?", (memory_id,)).fetchone()
            if row:
                for k in ("patch_path", "context_path"):
                    if row[k]:
                        (self.patches_dir / row[k]).unlink(missing_ok=True)
            conn.execute("DELETE FROM glyph_memory WHERE id=?", (memory_id,))
        self._cache_dirty = True

    def clear_all_memory(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM glyph_memory")
            conn.execute("DELETE FROM word_memory")
            conn.execute("DELETE FROM review_queue")
        for f in self.patches_dir.glob("*.png"):
            f.unlink(missing_ok=True)
        self._cache_dirty = True

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            g_cnt = int(conn.execute("SELECT COUNT(*) FROM glyph_memory").fetchone()[0])
            g_hits = int(conn.execute("SELECT COALESCE(SUM(hit_count), 0) FROM glyph_memory").fetchone()[0])
            hc_cnt = int(conn.execute("SELECT COUNT(*) FROM glyph_memory WHERE is_high_conf_misread=1").fetchone()[0])
            w_cnt = int(conn.execute("SELECT COUNT(*) FROM word_memory WHERE enabled=1").fetchone()[0])
            q_pending = int(conn.execute("SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0])
            confusion = conn.execute(
                """
                SELECT ocr_guess, correct_text, COUNT(*) as cnt
                FROM glyph_memory
                WHERE is_noise=0 AND ocr_guess != '' AND ocr_guess != correct_text
                GROUP BY ocr_guess, correct_text
                ORDER BY cnt DESC LIMIT 12
                """
            ).fetchall()
        return {
            "glyph_count": g_cnt,
            "total_hits": g_hits,
            "high_conf_misreads": hc_cnt,
            "word_rules": w_cnt,
            "pending_review": q_pending,
            "confusion_top": [(r["ocr_guess"], r["correct_text"], int(r["cnt"])) for r in confusion],
        }

    # ---- Review Queue (Auto-Capture & Manual Capture) ----
    def enqueue_review(
        self,
        patch_bgr: np.ndarray,
        ocr_guess: str,
        ocr_confidence: float,
        bbox: list[int],
        doc_name: str = "",
        page_idx: int = 0,
        context_bgr: Optional[np.ndarray] = None,
        context_text: str = "",
        is_manual: bool = False,
    ) -> int:
        patch_rel = self._save_patch(patch_bgr, "rev")
        ctx_rel = self._save_patch(context_bgr, "revctx") if context_bgr is not None else ""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_queue(
                    doc_name, page_idx, bbox_json, ocr_guess, ocr_confidence,
                    status, patch_path, context_path, context_text, is_manual, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
                """,
                (
                    doc_name,
                    int(page_idx),
                    json.dumps(bbox),
                    ocr_guess,
                    float(ocr_confidence),
                    patch_rel,
                    ctx_rel,
                    context_text,
                    int(is_manual),
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    def list_review_queue(self, status: str = "pending") -> list[ReviewItem]:
        with self._connect() as conn:
            if status == "all":
                rows = conn.execute("SELECT * FROM review_queue ORDER BY ocr_confidence ASC, id DESC LIMIT 300").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_queue WHERE status=? ORDER BY ocr_confidence ASC, id DESC LIMIT 300",
                    (status,),
                ).fetchall()
        return [
            ReviewItem(
                id=r["id"],
                doc_name=r["doc_name"],
                page_idx=int(r["page_idx"]),
                bbox=json.loads(r["bbox_json"]),
                ocr_guess=r["ocr_guess"],
                ocr_confidence=float(r["ocr_confidence"]),
                status=r["status"],
                patch_path=r["patch_path"],
                context_path=r["context_path"],
                context_text=r["context_text"],
                is_manual=bool(r["is_manual"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def resolve_review_item(
        self,
        review_id: int,
        correct_text: str,
        profile: str = "Default",
        is_noise: bool = False,
        category: str = "Review Queue",
        notes: str = "",
        high_conf_threshold: float = 0.72,
    ) -> Optional[int]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM review_queue WHERE id=?", (review_id,)).fetchone()
            if not r:
                return None
            new_status = "ignored" if is_noise else "labeled"
            conn.execute("UPDATE review_queue SET status=? WHERE id=?", (new_status, review_id))

        patch_p = self.resolve_patch_path(r["patch_path"])
        ctx_p = self.resolve_patch_path(r["context_path"])
        if not patch_p:
            return None
        patch_bgr = load_image_bgr(patch_p)
        ctx_bgr = load_image_bgr(ctx_p) if ctx_p else None
        return self.teach_glyph(
            patch_bgr=patch_bgr,
            correct_text=correct_text,
            ocr_guess=r["ocr_guess"],
            ocr_confidence=float(r["ocr_confidence"]),
            profile=profile,
            level="char" if len(correct_text.strip()) <= 1 else "word",
            is_noise=is_noise,
            category=category,
            notes=notes,
            context_bgr=ctx_bgr,
            source_doc=r["doc_name"],
            high_conf_threshold=high_conf_threshold,
        )

    # ---- Backup / Restore (.ocrmem) ----
    def export_backup(self, out_zip_path: str | Path) -> Path:
        out_p = Path(out_zip_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(out_p), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if self.db_path.exists():
                zf.write(str(self.db_path), "memory.db")
            for f in self.patches_dir.glob("*.png"):
                zf.write(str(f), f"patches/{f.name}")
        return out_p

    def import_backup(self, zip_path: str | Path) -> int:
        """Import and merge another .ocrmem backup into this Memory Bank (with Zip Slip & Zip Bomb protection)."""
        tmp_dir = (self.base_dir / f"_import_{uuid.uuid4().hex[:6]}").resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        imported = 0
        max_files = 5000
        max_total_bytes = 250 * 1024 * 1024  # 250 MB cap against zip bombs
        try:
            with zipfile.ZipFile(str(zip_path), "r") as zf:
                infos = zf.infolist()
                if len(infos) > max_files:
                    raise ValueError(f"Refused .ocrmem archive: too many entries ({len(infos)})")
                total_uncompressed = 0
                for info in infos:
                    if info.is_dir():
                        continue
                    total_uncompressed += int(info.file_size)
                    if total_uncompressed > max_total_bytes:
                        raise ValueError("Refused .ocrmem archive: exceeds safe uncompressed size limit")
                    # Strict Zip Slip / Path Traversal check
                    member_path = Path(info.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise ValueError(f"Unsafe path in .ocrmem archive: {info.filename}")
                    dest_path = (tmp_dir / member_path).resolve()
                    if not dest_path.is_relative_to(tmp_dir):
                        raise ValueError(f"Path traversal blocked in .ocrmem archive: {info.filename}")
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_f, open(dest_path, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
            src_db = tmp_dir / "memory.db"
            if not src_db.exists():
                raise ValueError("Invalid .ocrmem archive: missing memory.db")
            src_conn = sqlite3.connect(str(src_db))
            src_conn.row_factory = sqlite3.Row
            try:
                for p in src_conn.execute("SELECT name, description FROM style_profiles").fetchall():
                    self.add_profile(p["name"], p["description"])
                with self._connect() as dst:
                    for r in src_conn.execute("SELECT * FROM glyph_memory").fetchall():
                        new_patch = ""
                        raw_patch_name = Path(str(r["patch_path"])).name if r["patch_path"] else ""
                        if raw_patch_name and (tmp_dir / "patches" / raw_patch_name).is_file():
                            new_patch = f"imp_{uuid.uuid4().hex[:8]}_{raw_patch_name}"
                            shutil.copy2(tmp_dir / "patches" / raw_patch_name, self.patches_dir / new_patch)
                        new_ctx = ""
                        raw_ctx_name = Path(str(r["context_path"])).name if r["context_path"] else ""
                        if raw_ctx_name and (tmp_dir / "patches" / raw_ctx_name).is_file():
                            new_ctx = f"imp_{uuid.uuid4().hex[:8]}_{raw_ctx_name}"
                            shutil.copy2(tmp_dir / "patches" / raw_ctx_name, self.patches_dir / new_ctx)
                        dst.execute(
                            """
                            INSERT INTO glyph_memory(
                                profile, level, ocr_guess, correct_text, ocr_confidence,
                                is_high_conf_misread, is_noise, category, notes,
                                patch_path, context_path, feature_blob, weight, hit_count,
                                source_doc, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                r["profile"], r["level"], r["ocr_guess"], r["correct_text"],
                                r["ocr_confidence"], r["is_high_conf_misread"], r["is_noise"],
                                r["category"], r["notes"], new_patch, new_ctx, r["feature_blob"],
                                r["weight"], r["hit_count"], r["source_doc"], r["created_at"], r["updated_at"],
                            ),
                        )
                        imported += 1
                word_rows = src_conn.execute("SELECT * FROM word_memory").fetchall()
                for w in word_rows:
                    self.teach_word_rule(w["ocr_guess"], w["correct_text"], profile=w["profile"])
            finally:
                src_conn.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        self._cache_dirty = True
        return imported

    # ---- Fine-Tuning Dataset Exporter ----
    def export_finetune_dataset(self, output_dir: str | Path) -> tuple[Path, int]:
        out = Path(output_dir)
        img_dir = out / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        entries = [e for e in self.list_glyph_memories() if not e.is_noise and e.correct_text.strip()]
        manifest: list[dict[str, Any]] = []
        train_lines: list[str] = []
        exported = 0
        for idx, e in enumerate(entries, start=1):
            src = self.resolve_patch_path(e.patch_path)
            if not src:
                continue
            name = f"sample_{idx:05d}.png"
            dst_img = img_dir / name
            shutil.copy2(src, dst_img)
            (img_dir / f"sample_{idx:05d}.gt.txt").write_text(e.correct_text, encoding="utf-8")
            train_lines.append(f"images/{name}\t{e.correct_text}")
            manifest.append(
                {
                    "image": f"images/{name}",
                    "ground_truth": e.correct_text,
                    "ocr_guess": e.ocr_guess,
                    "ocr_confidence": e.ocr_confidence,
                    "profile": e.profile,
                    "category": e.category,
                    "is_high_conf_misread": e.is_high_conf_misread,
                }
            )
            exported += 1
        (out / "train_list.txt").write_text("\n".join(train_lines), encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return out, exported

    # ---- Regression Benchmark ----
    def run_regression_benchmark(self, profile: str = "Default", low_conf_threshold: float = 0.72) -> dict[str, Any]:
        """Compare raw OCR accuracy vs Adaptive Memory accuracy across all labeled samples."""
        entries = [e for e in self.list_glyph_memories(profile if profile != "All" else "") if not e.is_noise and e.correct_text.strip()]
        total = 0
        before_correct = 0
        after_correct = 0
        details: list[dict[str, Any]] = []
        for e in entries:
            p = self.resolve_patch_path(e.patch_path)
            if not p:
                continue
            patch = load_image_bgr(p)
            total += 1
            raw_ok = e.ocr_guess.strip() == e.correct_text.strip()
            if raw_ok:
                before_correct += 1
            m = self.match_glyph(patch, e.ocr_guess, e.ocr_confidence, profile=e.profile, low_conf_threshold=low_conf_threshold)
            pred = m.correct_text if (m.matched and not m.is_noise) else e.ocr_guess
            after_ok = pred.strip() == e.correct_text.strip()
            if after_ok:
                after_correct += 1
            details.append(
                {
                    "id": e.id,
                    "gt": e.correct_text,
                    "before": e.ocr_guess,
                    "after": pred,
                    "improved": (not raw_ok) and after_ok,
                    "sim": round(m.similarity, 3),
                }
            )
        return {
            "total": total,
            "before_correct": before_correct,
            "after_correct": after_correct,
            "before_acc": round(100.0 * before_correct / total, 1) if total else 0.0,
            "after_acc": round(100.0 * after_correct / total, 1) if total else 0.0,
            "details": details,
        }
