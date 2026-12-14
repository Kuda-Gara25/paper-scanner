"""Lightweight Microsoft Word-style Ribbon (strictly Home + Layout tabs) for Scan Result QTextEdit."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextListFormat,
    QTextOption,
)
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.page_scale import PAPER_CHOICES
from paper_scanner.i18n import I18nManager


class WordRibbonWidget(QFrame):
    """Compact Word-like Ribbon with strictly two tabs: Home & Layout."""

    find_requested = Signal()
    replace_requested = Signal()
    page_size_changed = Signal(str)
    orientation_changed = Signal(str)
    margins_changed = Signal(float, float, float, float)  # top, bottom, left, right in cm
    columns_changed = Signal(str)
    format_applied = Signal()

    def __init__(self, i18n: I18nManager, editor: QTextEdit, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("WordRibbon")
        self.i18n = i18n
        self.editor = editor
        self._syncing = False
        self._show_pilcrow = False
        self._line_spacing_mult = 1.15
        self._styles_defs: dict[str, tuple[float, bool, bool, str]] = {
            "Normal": (11.0, False, False, "#000000"),
            "Title": (22.0, True, False, "#111827"),
            "Subtitle": (14.0, False, True, "#4B5563"),
            "Heading 1": (16.0, True, False, "#1E3A8A"),
            "Heading 2": (13.0, True, False, "#1E40AF"),
            "Heading 3": (12.0, True, True, "#374151"),
            "Quote": (11.0, False, True, "#4B5563"),
            "List Paragraph": (11.0, False, False, "#000000"),
        }

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("WordRibbonTabs")
        self.tabs.setFixedHeight(92)

        self.tab_home = self._build_home_tab()
        self.tab_layout = self._build_layout_tab()
        self.tabs.addTab(self.tab_home, "Home")
        self.tabs.addTab(self.tab_layout, "Layout")
        lay.addWidget(self.tabs)

        self.editor.cursorPositionChanged.connect(self.sync_from_cursor)
        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _btn(self, text: str, tip: str = "", checkable: bool = False, w: int = 26) -> QPushButton:
        b = QPushButton(text)
        b.setFixedHeight(24)
        if w > 0:
            b.setMinimumWidth(w)
        b.setCheckable(checkable)
        b.setToolTip(tip or text)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setStyleSheet("padding: 1px 5px; font-size: 11.5px; border-radius: 5px;")
        return b

    def _sep(self) -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFixedWidth(1)
        line.setStyleSheet("background-color: #D5DBE6; border: none; margin: 4px 2px;")
        return line

    def _build_home_tab(self) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(6, 4, 6, 4)
        row.setSpacing(4)

        # ---- 1. Font Group ----
        font_grp = QVBoxLayout()
        font_grp.setSpacing(3)
        f_top = QHBoxLayout()
        f_top.setSpacing(3)
        self.combo_font = QComboBox()
        self.combo_font.setEditable(True)
        self.combo_font.setFixedHeight(24)
        self.combo_font.setMaximumWidth(126)
        self.combo_font.addItems([
            "Times New Roman", "Arial", "Calibri", "Courier New",
            "Georgia", "Segoe UI", "Tahoma", "Verdana", "Consolas", "Plus Jakarta Sans",
        ])
        self.combo_font.currentTextChanged.connect(self._on_font_family_text)

        self.combo_fsize = QComboBox()
        self.combo_fsize.setEditable(True)
        self.combo_fsize.setFixedSize(50, 24)
        for sz in (8, 9, 10, 10.5, 11, 12, 14, 16, 18, 20, 22, 24, 28, 36, 48):
            self.combo_fsize.addItem(str(sz), float(sz))
        self.combo_fsize.setCurrentText("11")
        self.combo_fsize.currentTextChanged.connect(self._on_font_size_text)

        self.btn_grow = self._btn("A+", "Increase Font Size", w=26)
        self.btn_shrink = self._btn("A−", "Decrease Font Size", w=26)
        self.btn_grow.clicked.connect(lambda: self._step_font_size(1.0))
        self.btn_shrink.clicked.connect(lambda: self._step_font_size(-1.0))

        self.btn_case = self._btn("Aa▾", "Change Case", w=32)
        case_menu = QMenu(self.btn_case)
        case_menu.addAction("UPPERCASE", lambda: self._change_case("upper"))
        case_menu.addAction("lowercase", lambda: self._change_case("lower"))
        case_menu.addAction("Capitalize Each Word", lambda: self._change_case("title"))
        case_menu.addAction("Sentence case", lambda: self._change_case("sentence"))
        self.btn_case.setMenu(case_menu)

        self.btn_clear_fmt = self._btn("Tx", "Clear All Formatting", w=26)
        self.btn_clear_fmt.clicked.connect(self._clear_formatting)

        for ctrl in (self.combo_font, self.combo_fsize, self.btn_grow, self.btn_shrink, self.btn_case, self.btn_clear_fmt):
            f_top.addWidget(ctrl)

        f_bot = QHBoxLayout()
        f_bot.setSpacing(3)
        self.btn_bold = self._btn("B", "Bold", checkable=True)
        self.btn_bold.setStyleSheet("padding: 1px 5px; font-weight: 800; font-size: 11.5px; border-radius: 5px;")
        self.btn_italic = self._btn("I", "Italic", checkable=True)
        self.btn_italic.setStyleSheet("padding: 1px 5px; font-style: italic; font-size: 11.5px; border-radius: 5px;")
        self.btn_underline = self._btn("U", "Underline", checkable=True)
        self.btn_strike = self._btn("S", "Strikethrough", checkable=True)
        self.btn_sub = self._btn("x₂", "Subscript", checkable=True)
        self.btn_sup = self._btn("x²", "Superscript", checkable=True)
        self.btn_fg = self._btn("A▾", "Font Color", w=30)
        self.btn_hl = self._btn("🖍", "Text Highlight Color", w=28)

        self.btn_bold.clicked.connect(self._toggle_bold)
        self.btn_italic.clicked.connect(self._toggle_italic)
        self.btn_underline.clicked.connect(self._toggle_underline)
        self.btn_strike.clicked.connect(self._toggle_strike)
        self.btn_sub.clicked.connect(lambda: self._toggle_script("sub"))
        self.btn_sup.clicked.connect(lambda: self._toggle_script("sup"))
        self.btn_fg.clicked.connect(self._pick_text_color)
        self.btn_hl.clicked.connect(self._pick_highlight_color)

        for ctrl in (self.btn_bold, self.btn_italic, self.btn_underline, self.btn_strike, self.btn_sub, self.btn_sup, self.btn_fg, self.btn_hl):
            f_bot.addWidget(ctrl)
        f_bot.addStretch(1)

        font_grp.addLayout(f_top)
        font_grp.addLayout(f_bot)
        row.addLayout(font_grp)
        row.addWidget(self._sep())

        # ---- 2. Paragraph Group ----
        para_grp = QVBoxLayout()
        para_grp.setSpacing(3)
        p_top = QHBoxLayout()
        p_top.setSpacing(3)
        self.btn_bullet = self._btn("•≡", "Bullets", w=28)
        self.btn_number = self._btn("1≡", "Numbering", w=28)
        self.btn_multi = self._btn("1.a", "Multilevel List", w=30)
        self.btn_outdent = self._btn("⇤", "Decrease Indent")
        self.btn_indent = self._btn("⇥", "Increase Indent")
        self.btn_pilcrow = self._btn("¶", "Show/Hide Paragraph Marks", checkable=True)

        self.btn_bullet.clicked.connect(lambda: self._toggle_list(QTextListFormat.Style.ListDisc))
        self.btn_number.clicked.connect(lambda: self._toggle_list(QTextListFormat.Style.ListDecimal))
        self.btn_multi.clicked.connect(lambda: self._toggle_list(QTextListFormat.Style.ListLowerAlpha))
        self.btn_outdent.clicked.connect(lambda: self._adjust_indent(-18.0))
        self.btn_indent.clicked.connect(lambda: self._adjust_indent(18.0))
        self.btn_pilcrow.toggled.connect(self._toggle_pilcrow)

        for ctrl in (self.btn_bullet, self.btn_number, self.btn_multi, self.btn_outdent, self.btn_indent, self.btn_pilcrow):
            p_top.addWidget(ctrl)

        p_bot = QHBoxLayout()
        p_bot.setSpacing(3)
        self.btn_align_l = self._btn("⫷", "Align Left")
        self.btn_align_c = self._btn("≡", "Center")
        self.btn_align_r = self._btn("⫸", "Align Right")
        self.btn_align_j = self._btn("≣", "Justify")
        self.btn_lspace = self._btn("↕▾", "Line Spacing", w=32)
        ls_menu = QMenu(self.btn_lspace)
        for v in (1.0, 1.15, 1.5, 2.0, 2.5, 3.0):
            ls_menu.addAction(f"{v}", lambda val=v: self._set_line_spacing(val))
        ls_menu.addAction("Custom...", self._custom_line_spacing)
        self.btn_lspace.setMenu(ls_menu)

        self.btn_shading = self._btn("🪣", "Paragraph Shading", w=28)
        self.btn_shading.clicked.connect(self._pick_para_shading)

        self.btn_borders = self._btn("⊞▾", "Paragraph Borders", w=32)
        bdr_menu = QMenu(self.btn_borders)
        bdr_menu.addAction("Bottom Border", lambda: self._set_para_border("bottom"))
        bdr_menu.addAction("Top Border", lambda: self._set_para_border("top"))
        bdr_menu.addAction("All Borders", lambda: self._set_para_border("all"))
        bdr_menu.addAction("No Border", lambda: self._set_para_border("none"))
        self.btn_borders.setMenu(bdr_menu)

        self.btn_align_l.clicked.connect(lambda: self._set_alignment(Qt.AlignmentFlag.AlignLeft))
        self.btn_align_c.clicked.connect(lambda: self._set_alignment(Qt.AlignmentFlag.AlignHCenter))
        self.btn_align_r.clicked.connect(lambda: self._set_alignment(Qt.AlignmentFlag.AlignRight))
        self.btn_align_j.clicked.connect(lambda: self._set_alignment(Qt.AlignmentFlag.AlignJustify))

        for ctrl in (self.btn_align_l, self.btn_align_c, self.btn_align_r, self.btn_align_j, self.btn_lspace, self.btn_shading, self.btn_borders):
            p_bot.addWidget(ctrl)

        para_grp.addLayout(p_top)
        para_grp.addLayout(p_bot)
        row.addLayout(para_grp)
        row.addWidget(self._sep())

        # ---- 3. Styles Group ----
        sty_grp = QVBoxLayout()
        sty_grp.setSpacing(3)
        self.combo_styles = QComboBox()
        self.combo_styles.setFixedHeight(24)
        self.combo_styles.setMinimumWidth(100)
        for sname in self._styles_defs:
            self.combo_styles.addItem(sname, sname)
        self.combo_styles.currentTextChanged.connect(self._apply_named_style)

        self.btn_update_style = self._btn("↻ Update Style", "Update Selected Style to Match Selection", w=92)
        self.btn_update_style.clicked.connect(self._update_style_from_selection)
        sty_grp.addWidget(self.combo_styles)
        sty_grp.addWidget(self.btn_update_style)
        row.addLayout(sty_grp)
        row.addWidget(self._sep())

        # ---- 4. Editing Group ----
        ed_grp = QVBoxLayout()
        ed_grp.setSpacing(3)
        e_top = QHBoxLayout()
        e_top.setSpacing(3)
        self.btn_find = self._btn("Find", "Find Text", w=40)
        self.btn_replace = self._btn("Replace", "Find & Replace", w=52)
        self.btn_goto = self._btn("Go To", "Go To Line", w=42)
        self.btn_find.clicked.connect(self.find_requested.emit)
        self.btn_replace.clicked.connect(self.replace_requested.emit)
        self.btn_goto.clicked.connect(self._goto_line)
        e_top.addWidget(self.btn_find)
        e_top.addWidget(self.btn_replace)
        e_top.addWidget(self.btn_goto)

        e_bot = QHBoxLayout()
        e_bot.setSpacing(3)
        self.btn_sel_all = self._btn("Select All", "Select All Text", w=60)
        self.btn_undo = self._btn("↶", "Undo", w=26)
        self.btn_redo = self._btn("↷", "Redo", w=26)
        self.btn_sel_all.clicked.connect(self._select_all)
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo.clicked.connect(self._redo)
        e_bot.addWidget(self.btn_sel_all)
        e_bot.addWidget(self.btn_undo)
        e_bot.addWidget(self.btn_redo)
        e_bot.addStretch(1)

        ed_grp.addLayout(e_top)
        ed_grp.addLayout(e_bot)
        row.addLayout(ed_grp)
        row.addStretch(1)
        return w

    def _build_layout_tab(self) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(6, 4, 6, 4)
        row.setSpacing(6)

        # ---- 1. Page Setup Group ----
        ps_grp = QVBoxLayout()
        ps_grp.setSpacing(3)
        ps_top = QHBoxLayout()
        ps_top.setSpacing(4)
        self.btn_margins = self._btn("Margins▾", "Page Margins (cm)", w=74)
        m_menu = QMenu(self.btn_margins)
        m_menu.addAction("Normal (2.54 cm)", lambda: self._emit_margins(2.54, 2.54, 2.54, 2.54))
        m_menu.addAction("Narrow (1.27 cm)", lambda: self._emit_margins(1.27, 1.27, 1.27, 1.27))
        m_menu.addAction("Moderate (2.54 / 1.91 cm)", lambda: self._emit_margins(2.54, 2.54, 1.91, 1.91))
        m_menu.addAction("Wide (2.54 / 5.08 cm)", lambda: self._emit_margins(2.54, 2.54, 5.08, 5.08))
        m_menu.addAction("Custom...", self._custom_margins)
        self.btn_margins.setMenu(m_menu)

        self.combo_orient = QComboBox()
        self.combo_orient.setFixedHeight(24)
        self.combo_orient.addItem("Portrait", "portrait")
        self.combo_orient.addItem("Landscape", "landscape")
        self.combo_orient.currentIndexChanged.connect(
            lambda idx: self.orientation_changed.emit(str(self.combo_orient.itemData(idx) or "portrait"))
        )

        self.combo_layout_size = QComboBox()
        self.combo_layout_size.setFixedHeight(24)
        self.combo_layout_size.setMinimumWidth(118)
        for key, label in PAPER_CHOICES:
            short = "Auto (A4)" if key == "Auto" else label.split(" (")[0]
            self.combo_layout_size.addItem(short, key)
        self.combo_layout_size.currentIndexChanged.connect(
            lambda idx: self.page_size_changed.emit(str(self.combo_layout_size.itemData(idx) or "Auto"))
        )

        ps_top.addWidget(self.btn_margins)
        ps_top.addWidget(self.combo_orient)
        ps_top.addWidget(self.combo_layout_size)

        ps_bot = QHBoxLayout()
        ps_bot.setSpacing(4)
        self.btn_columns = self._btn("Columns▾", "Page Columns", w=74)
        col_menu = QMenu(self.btn_columns)
        for c_name in ("1", "2", "3", "Left", "Right"):
            col_menu.addAction(f"{c_name} Column(s)" if c_name.isdigit() else c_name, lambda v=c_name: self.columns_changed.emit(v))
        self.btn_columns.setMenu(col_menu)

        self.btn_page_break = self._btn("Page Break", "Insert Page Break", w=76)
        self.btn_page_break.clicked.connect(self._insert_page_break)
        ps_bot.addWidget(self.btn_columns)
        ps_bot.addWidget(self.btn_page_break)
        ps_bot.addStretch(1)

        ps_grp.addLayout(ps_top)
        ps_grp.addLayout(ps_bot)
        row.addLayout(ps_grp)
        row.addWidget(self._sep())

        # ---- 2. Paragraph Spacing & Indent Group ----
        lp_grp = QVBoxLayout()
        lp_grp.setSpacing(3)
        lp_top = QHBoxLayout()
        lp_top.setSpacing(4)
        self.lbl_ind_l = QLabel("Indent L (cm):")
        self.spin_ind_l = QDoubleSpinBox()
        self.spin_ind_l.setRange(0.0, 10.0)
        self.spin_ind_l.setSingleStep(0.25)
        self.spin_ind_l.setFixedSize(56, 24)
        self.spin_ind_l.valueChanged.connect(self._apply_layout_paragraph_props)

        self.lbl_ind_r = QLabel("R (cm):")
        self.spin_ind_r = QDoubleSpinBox()
        self.spin_ind_r.setRange(0.0, 10.0)
        self.spin_ind_r.setSingleStep(0.25)
        self.spin_ind_r.setFixedSize(56, 24)
        self.spin_ind_r.valueChanged.connect(self._apply_layout_paragraph_props)

        lp_top.addWidget(self.lbl_ind_l)
        lp_top.addWidget(self.spin_ind_l)
        lp_top.addWidget(self.lbl_ind_r)
        lp_top.addWidget(self.spin_ind_r)

        lp_bot = QHBoxLayout()
        lp_bot.setSpacing(4)
        self.lbl_sp_b = QLabel("Before (pt):")
        self.spin_sp_b = QDoubleSpinBox()
        self.spin_sp_b.setRange(0.0, 72.0)
        self.spin_sp_b.setSingleStep(2.0)
        self.spin_sp_b.setFixedSize(56, 24)
        self.spin_sp_b.valueChanged.connect(self._apply_layout_paragraph_props)

        self.lbl_sp_a = QLabel("After (pt):")
        self.spin_sp_a = QDoubleSpinBox()
        self.spin_sp_a.setRange(0.0, 72.0)
        self.spin_sp_a.setSingleStep(2.0)
        self.spin_sp_a.setFixedSize(56, 24)
        self.spin_sp_a.valueChanged.connect(self._apply_layout_paragraph_props)

        lp_bot.addWidget(self.lbl_sp_b)
        lp_bot.addWidget(self.spin_sp_b)
        lp_bot.addWidget(self.lbl_sp_a)
        lp_bot.addWidget(self.spin_sp_a)

        lp_grp.addLayout(lp_top)
        lp_grp.addLayout(lp_bot)
        row.addLayout(lp_grp)
        row.addStretch(1)
        return w

    def retranslate(self) -> None:
        t = self.i18n.t
        self.tabs.setTabText(0, t("ribbon_tab_home"))
        self.tabs.setTabText(1, t("ribbon_tab_layout"))
        self.btn_margins.setText(f"{t('ribbon_margins')}▾")
        self.btn_columns.setText(f"{t('ribbon_columns')}▾")
        self.btn_page_break.setText(t("ribbon_breaks"))
        self.lbl_ind_l.setText(f"{t('ribbon_indent_l')}:")
        self.lbl_sp_b.setText(f"{t('ribbon_space_b')}:")
        self.lbl_sp_a.setText(f"{t('ribbon_space_a')}:")

    def sync_paper_size(self, spec: str) -> None:
        idx = self.combo_layout_size.findData(spec)
        if idx >= 0:
            self.combo_layout_size.blockSignals(True)
            self.combo_layout_size.setCurrentIndex(idx)
            self.combo_layout_size.blockSignals(False)

    # ---- Safe Formatting Handlers (guarded with try/except) ----
    def _merge_char_format(self, fmt: QTextCharFormat) -> None:
        try:
            cur = self.editor.textCursor()
            if not cur.hasSelection():
                cur.select(QTextCursor.SelectionType.WordUnderCursor)
            cur.mergeCharFormat(fmt)
            self.editor.mergeCurrentCharFormat(fmt)
            self.format_applied.emit()
        except Exception:
            pass

    def _merge_block_format(self, fn) -> None:
        try:
            cur = self.editor.textCursor()
            bf = cur.blockFormat()
            fn(bf)
            cur.setBlockFormat(bf)
            self.editor.setTextCursor(cur)
            self.format_applied.emit()
        except Exception:
            pass

    def _on_font_family_text(self, family: str) -> None:
        if self._syncing or not family.strip():
            return
        fmt = QTextCharFormat()
        fmt.setFontFamily(family.strip())
        self._merge_char_format(fmt)

    def _on_font_size_text(self, text: str) -> None:
        if self._syncing:
            return
        try:
            val = float(text.strip())
            if 5.0 <= val <= 96.0:
                fmt = QTextCharFormat()
                fmt.setFontPointSize(val)
                self._merge_char_format(fmt)
        except ValueError:
            pass

    def _step_font_size(self, delta: float) -> None:
        try:
            cur_sz = self.editor.currentCharFormat().fontPointSize() or 11.0
            nxt = max(6.0, min(72.0, cur_sz + delta))
            self.combo_fsize.setCurrentText(f"{nxt:g}")
        except Exception:
            pass

    def _toggle_bold(self) -> None:
        fmt = QTextCharFormat()
        fmt.setFontWeight(QFont.Weight.Bold if self.btn_bold.isChecked() else QFont.Weight.Normal)
        self._merge_char_format(fmt)

    def _toggle_italic(self) -> None:
        fmt = QTextCharFormat()
        fmt.setFontItalic(self.btn_italic.isChecked())
        self._merge_char_format(fmt)

    def _toggle_underline(self) -> None:
        fmt = QTextCharFormat()
        fmt.setFontUnderline(self.btn_underline.isChecked())
        self._merge_char_format(fmt)

    def _toggle_strike(self) -> None:
        fmt = QTextCharFormat()
        fmt.setFontStrikeOut(self.btn_strike.isChecked())
        self._merge_char_format(fmt)

    def _toggle_script(self, kind: str) -> None:
        fmt = QTextCharFormat()
        if kind == "sub":
            active = self.btn_sub.isChecked()
            self.btn_sup.setChecked(False)
            fmt.setVerticalAlignment(
                QTextCharFormat.VerticalAlignment.AlignSubScript if active else QTextCharFormat.VerticalAlignment.AlignNormal
            )
        else:
            active = self.btn_sup.isChecked()
            self.btn_sub.setChecked(False)
            fmt.setVerticalAlignment(
                QTextCharFormat.VerticalAlignment.AlignSuperScript if active else QTextCharFormat.VerticalAlignment.AlignNormal
            )
        self._merge_char_format(fmt)

    def _pick_text_color(self) -> None:
        try:
            col = QColorDialog.getColor(QColor("#000000"), self, "Font Color")
            if col.isValid():
                fmt = QTextCharFormat()
                fmt.setForeground(col)
                self._merge_char_format(fmt)
        except Exception:
            pass

    def _pick_highlight_color(self) -> None:
        try:
            col = QColorDialog.getColor(QColor("#FEF08A"), self, "Text Highlight Color")
            if col.isValid():
                fmt = QTextCharFormat()
                fmt.setBackground(col)
                self._merge_char_format(fmt)
        except Exception:
            pass

    def _change_case(self, mode: str) -> None:
        try:
            cur = self.editor.textCursor()
            if not cur.hasSelection():
                return
            txt = cur.selectedText()
            if mode == "upper":
                new_t = txt.upper()
            elif mode == "lower":
                new_t = txt.lower()
            elif mode == "title":
                new_t = txt.title()
            else:
                new_t = txt[:1].upper() + txt[1:].lower() if txt else txt
            cur.insertText(new_t)
            self.format_applied.emit()
        except Exception:
            pass

    def _clear_formatting(self) -> None:
        try:
            cur = self.editor.textCursor()
            if not cur.hasSelection():
                cur.select(QTextCursor.SelectionType.WordUnderCursor)
            plain = QTextCharFormat()
            plain.setFontFamily("Times New Roman")
            plain.setFontPointSize(11.0)
            cur.setCharFormat(plain)
            self.editor.setCurrentCharFormat(plain)
            self.format_applied.emit()
        except Exception:
            pass

    def _toggle_list(self, style: QTextListFormat.Style) -> None:
        try:
            cur = self.editor.textCursor()
            lf = QTextListFormat()
            lf.setStyle(style)
            cur.createList(lf)
            self.format_applied.emit()
        except Exception:
            pass

    def _adjust_indent(self, delta_pt: float) -> None:
        self._merge_block_format(lambda bf: bf.setLeftMargin(max(0.0, bf.leftMargin() + delta_pt)))

    def _set_alignment(self, align: Qt.AlignmentFlag) -> None:
        try:
            self.editor.setAlignment(align)
            self.format_applied.emit()
        except Exception:
            pass

    def _set_line_spacing(self, mult: float) -> None:
        self._line_spacing_mult = float(mult)
        self._merge_block_format(lambda bf: bf.setLineHeight(mult * 100.0, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value))

    def _custom_line_spacing(self) -> None:
        val, ok = QInputDialog.getDouble(self, "Line Spacing", "Line spacing multiplier:", self._line_spacing_mult, 1.0, 4.0, 2)
        if ok:
            self._set_line_spacing(val)

    def _pick_para_shading(self) -> None:
        try:
            col = QColorDialog.getColor(QColor("#F3F4F6"), self, "Paragraph Shading")
            if col.isValid():
                self._merge_block_format(lambda bf: bf.setBackground(col))
        except Exception:
            pass

    def _set_para_border(self, kind: str) -> None:
        try:
            cur = self.editor.textCursor()
            bf = cur.blockFormat()
            if kind == "none":
                bf.setTopMargin(0)
                bf.setBottomMargin(4)
                bf.setBackground(QColor(0, 0, 0, 0))
            else:
                bf.setTopMargin(4)
                bf.setBottomMargin(4)
            cur.setBlockFormat(bf)
            self.format_applied.emit()
        except Exception:
            pass

    def _toggle_pilcrow(self, checked: bool) -> None:
        try:
            self._show_pilcrow = checked
            opt = self.editor.document().defaultTextOption()
            flags = opt.flags()
            if checked:
                flags |= QTextOption.Flag.ShowTabsAndSpaces | QTextOption.Flag.ShowLineAndParagraphSeparators
            else:
                flags &= ~(QTextOption.Flag.ShowTabsAndSpaces | QTextOption.Flag.ShowLineAndParagraphSeparators)
            opt.setFlags(flags)
            self.editor.document().setDefaultTextOption(opt)
        except Exception:
            pass

    def _apply_named_style(self, name: str) -> None:
        if self._syncing or name not in self._styles_defs:
            return
        pt, bold, italic, col_hex = self._styles_defs[name]
        fmt = QTextCharFormat()
        fmt.setFontPointSize(pt)
        fmt.setFontWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
        fmt.setFontItalic(italic)
        fmt.setForeground(QColor(col_hex))
        cur = self.editor.textCursor()
        if not cur.hasSelection():
            cur.select(QTextCursor.SelectionType.BlockUnderCursor)
        cur.mergeCharFormat(fmt)
        self.editor.mergeCurrentCharFormat(fmt)
        self.format_applied.emit()

    def _update_style_from_selection(self) -> None:
        try:
            name = self.combo_styles.currentText()
            cf = self.editor.currentCharFormat()
            self._styles_defs[name] = (
                float(cf.fontPointSize() or 11.0),
                cf.fontWeight() >= QFont.Weight.Bold,
                cf.fontItalic(),
                cf.foreground().color().name(),
            )
        except Exception:
            pass

    def _goto_line(self) -> None:
        try:
            total = max(1, self.editor.document().blockCount())
            ln, ok = QInputDialog.getInt(self, "Go To Line", f"Line number (1 - {total}):", 1, 1, total)
            if ok:
                blk = self.editor.document().findBlockByNumber(ln - 1)
                if blk.isValid():
                    cur = QTextCursor(blk)
                    self.editor.setTextCursor(cur)
                    self.editor.ensureCursorVisible()
        except Exception:
            pass

    def _select_all(self) -> None:
        try:
            self.editor.selectAll()
        except Exception:
            pass

    def _undo(self) -> None:
        try:
            self.editor.undo()
        except Exception:
            pass

    def _redo(self) -> None:
        try:
            self.editor.redo()
        except Exception:
            pass

    def _emit_margins(self, t: float, b: float, l: float, r: float) -> None:
        self.margins_changed.emit(t, b, l, r)

    def _custom_margins(self) -> None:
        val, ok = QInputDialog.getDouble(self, "Custom Margins (cm)", "All margins (cm):", 2.54, 0.5, 8.0, 2)
        if ok:
            self._emit_margins(val, val, val, val)

    def _insert_page_break(self) -> None:
        try:
            self.editor.insertPlainText("\n--- Page Break ---\n")
            self.format_applied.emit()
        except Exception:
            pass

    def _apply_layout_paragraph_props(self) -> None:
        if self._syncing:
            return
        pt_per_cm = 28.3465
        self._merge_block_format(
            lambda bf: (
                bf.setLeftMargin(self.spin_ind_l.value() * pt_per_cm),
                bf.setRightMargin(self.spin_ind_r.value() * pt_per_cm),
                bf.setTopMargin(self.spin_sp_b.value()),
                bf.setBottomMargin(self.spin_sp_a.value()),
            )
        )

    def sync_from_cursor(self) -> None:
        """Keep ribbon buttons & spinboxes synchronized with the text at cursor."""
        if self._syncing or self.editor is None:
            return
        self._syncing = True
        try:
            cf = self.editor.currentCharFormat()
            bf = self.editor.textCursor().blockFormat()
            self.btn_bold.setChecked(cf.fontWeight() >= QFont.Weight.Bold)
            self.btn_italic.setChecked(cf.fontItalic())
            self.btn_underline.setChecked(cf.fontUnderline())
            self.btn_strike.setChecked(cf.fontStrikeOut())
            va = cf.verticalAlignment()
            self.btn_sub.setChecked(va == QTextCharFormat.VerticalAlignment.AlignSubScript)
            self.btn_sup.setChecked(va == QTextCharFormat.VerticalAlignment.AlignSuperScript)
            sz = cf.fontPointSize()
            if sz > 0:
                self.combo_fsize.blockSignals(True)
                self.combo_fsize.setCurrentText(f"{sz:g}")
                self.combo_fsize.blockSignals(False)
            fam = cf.font().family()
            if fam:
                self.combo_font.blockSignals(True)
                self.combo_font.setCurrentText(fam)
                self.combo_font.blockSignals(False)
            self.spin_ind_l.blockSignals(True)
            self.spin_ind_r.blockSignals(True)
            self.spin_sp_b.blockSignals(True)
            self.spin_sp_a.blockSignals(True)
            self.spin_ind_l.setValue(round(bf.leftMargin() / 28.3465, 2))
            self.spin_ind_r.setValue(round(bf.rightMargin() / 28.3465, 2))
            self.spin_sp_b.setValue(round(bf.topMargin(), 1))
            self.spin_sp_a.setValue(round(bf.bottomMargin(), 1))
            self.spin_ind_l.blockSignals(False)
            self.spin_ind_r.blockSignals(False)
            self.spin_sp_b.blockSignals(False)
            self.spin_sp_a.blockSignals(False)
        except Exception:
            pass
        finally:
            self._syncing = False
