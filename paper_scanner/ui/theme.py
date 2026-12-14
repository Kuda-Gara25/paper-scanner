"""macOS Finder-inspired Light & Dark QSS themes with Plus Jakarta Sans & smooth rounded geometry."""

from __future__ import annotations

LIGHT_QSS = """
* {
    font-family: "Plus Jakarta Sans", "Segoe UI Variable", "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 400;
    color: #1D2129;
}

QMainWindow, QDialog {
    background-color: #FFFFFF;
}

QWidget#MainContainer {
    background-color: #FFFFFF;
    border: none;
}

/* Unified macOS Finder Top Toolbar */
QWidget#TitleBar {
    background-color: #F6F7FA;
    border-bottom: 1px solid #E5E7EE;
}

QLabel#AppTitleLabel {
    font-size: 13.5px;
    font-weight: 800;
    color: #111827;
    padding-left: 2px;
    letter-spacing: -0.2px;
}

/* Windows 11 Top-Right Window Controls */
QPushButton#WinBtnMin, QPushButton#WinBtnMax, QPushButton#WinBtnClose {
    background-color: transparent;
    border: none;
    border-radius: 0px;
    font-family: "Segoe MDL2 Assets", "Segoe UI Symbol", "Segoe UI";
    font-size: 12px;
    color: #2B2F36;
    min-width: 44px;
    max-width: 44px;
    min-height: 44px;
    max-height: 44px;
    padding: 0px;
}
QPushButton#WinBtnMin:hover, QPushButton#WinBtnMax:hover {
    background-color: #E7E9F0;
}
QPushButton#WinBtnClose:hover {
    background-color: #E81123;
    color: #FFFFFF;
    border-top-right-radius: 7px;
}

/* Finder Sidebar */
QWidget#FinderSidebar {
    background-color: #F2F4F8;
    border-right: 1px solid #E5E7EE;
}

QLabel#SidebarSectionLabel {
    color: #7D8592;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
    padding: 13px 14px 4px 14px;
}

QPushButton#SidebarItem {
    background-color: transparent;
    border: none;
    border-radius: 9px;
    text-align: left;
    padding: 7px 12px;
    margin: 1px 10px;
    color: #2D333B;
    font-weight: 500;
}
QPushButton#SidebarItem:hover {
    background-color: #E6E9F0;
}
QPushButton#SidebarItem[active="true"] {
    background-color: #DCEAFF;
    color: #0058E6;
    font-weight: 600;
}

/* Toolbar & Standard Buttons (8px smooth radius) */
QPushButton {
    background-color: #FFFFFF;
    border: 1px solid #D8DCE5;
    border-radius: 8px;
    padding: 5px 12px;
    color: #1F2328;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #F3F5F9;
    border-color: #C4CAD6;
}
QPushButton:pressed {
    background-color: #E8ECF4;
}
QPushButton:disabled {
    color: #9CA3AF;
    background-color: #F8F9FB;
    border-color: #E5E7EB;
}

QPushButton#PrimaryBtn {
    background-color: #0A66FF;
    border: 1px solid #0958DB;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0055E0;
}
QPushButton#PrimaryBtn:pressed {
    background-color: #0047BD;
}

QPushButton#DangerBtn {
    background-color: #FFF5F5;
    border: 1px solid #F5C2C7;
    color: #C81E1E;
}
QPushButton#DangerBtn:hover {
    background-color: #FEE2E2;
}

QPushButton#PresetChip {
    background-color: #F2F4F7;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 500;
    color: #374151;
}
QPushButton#PresetChip:hover {
    background-color: #E5E8EE;
}
QPushButton#PresetChip[active="true"] {
    background-color: #E0ECFF;
    border: 1px solid #8AB4FF;
    color: #0052D9;
    font-weight: 600;
}

QPushButton#QualityCard {
    background-color: #F9FAFC;
    border: 2px solid #E2E5EE;
    border-radius: 12px;
    padding: 12px;
    text-align: left;
}
QPushButton#QualityCard:hover {
    border-color: #93C5FD;
    background-color: #F4F8FF;
}
QPushButton#QualityCard[active="true"] {
    border: 2px solid #0A66FF;
    background-color: #EEF5FF;
}

/* Inputs & Search Box */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #D8DCE5;
    border-radius: 8px;
    padding: 5px 10px;
    color: #1F2328;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #0A66FF;
}
QLineEdit#FinderSearch {
    background-color: #ECEEF3;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 4px 11px;
}
QLineEdit#FinderSearch:focus {
    background-color: #FFFFFF;
    border: 1px solid #0A66FF;
}

QTextEdit, QPlainTextEdit {
    background-color: #FFFFFF;
    border: 1px solid #E3E6EE;
    border-radius: 12px;
    padding: 10px;
    selection-background-color: #CBE0FF;
    selection-color: #0F172A;
}

/* Action Bar below recognized text (Copy All / Word / PDF) */
QWidget#TextBottomActionBar {
    background-color: #F6F7FA;
    border: 1px solid #E3E6EE;
    border-radius: 12px;
}

/* Status Bar (Finder bottom info bar) */
QWidget#FinderStatusBar {
    background-color: #F6F7FA;
    border-top: 1px solid #E5E7EE;
}
QLabel#StatusText {
    color: #57606A;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#ReviewBadgeBtn {
    background-color: #FEF3C7;
    border: 1px solid #FCD34D;
    border-radius: 10px;
    color: #92400E;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 10px;
}
QPushButton#ReviewBadgeBtn:hover {
    background-color: #FDE68A;
}

/* Tables, Lists, Tabs */
QListWidget, QTableWidget {
    background-color: #FFFFFF;
    border: 1px solid #E3E6EE;
    border-radius: 12px;
    outline: none;
    alternate-background-color: #F9FAFC;
}
QListWidget::item:selected, QTableWidget::item:selected {
    background-color: #DCEAFF;
    color: #004ECC;
}
QHeaderView::section {
    background-color: #F6F7FA;
    border: none;
    border-bottom: 1px solid #E5E7EE;
    padding: 7px 9px;
    font-weight: 600;
    color: #4B5563;
}

QTabWidget::pane {
    border: 1px solid #E3E6EE;
    border-radius: 12px;
    background-color: #FFFFFF;
}
QTabBar::tab {
    background-color: #F2F4F7;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 6px 14px;
    margin: 2px 4px 4px 0px;
    color: #4B5563;
    font-weight: 500;
}
QTabBar::tab:hover {
    background-color: #E6E9F0;
}
QTabBar::tab:selected {
    background-color: #DCEAFF;
    color: #0058E6;
    font-weight: 600;
}

QGroupBox {
    border: 1px solid #E3E6EE;
    border-radius: 12px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QSplitter::handle {
    background-color: #E2E5EE;
}
QSplitter::handle:horizontal {
    width: 1px;
    margin: 0px;
    background-color: #E2E5EE;
}
QSplitter::handle:horizontal:hover {
    background-color: #93B4E8;
}
QSplitter::handle:vertical {
    height: 1px;
    margin: 0px;
    background-color: #E2E5EE;
}
QSplitter::handle:vertical:hover {
    background-color: #93B4E8;
}

/* Theme Light / Dark pill bar with text inside */
QPushButton#ThemePillBtn {
    background-color: #FFFFFF;
    border: 1px solid #CFD5E2;
    border-radius: 14px;
    padding: 3px 12px;
    color: #1E293B;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#ThemePillBtn:hover {
    background-color: #EEF3FF;
    border-color: #0A66FF;
    color: #0052D9;
}

/* Left Sidebar Scrollable History Files */
QListWidget#HistorySidebarList {
    background-color: #FFFFFF;
    border: 1px solid #DFE3EC;
    border-radius: 10px;
    padding: 3px;
    margin: 2px 10px 4px 10px;
    font-size: 12px;
}
QListWidget#HistorySidebarList::item {
    border-radius: 7px;
    padding: 5px 7px;
    margin: 1px 0px;
    color: #2D333B;
}
QListWidget#HistorySidebarList::item:hover {
    background-color: #EEF2F9;
}
QListWidget#HistorySidebarList::item:selected {
    background-color: #DCEAFF;
    color: #0052D9;
    font-weight: 600;
}

QPushButton#SidebarActionBtn {
    background-color: #FFFFFF;
    border: 1px solid #D4D9E3;
    border-radius: 8px;
    padding: 4px 6px;
    font-size: 11.5px;
    font-weight: 600;
    color: #1F2328;
}
QPushButton#SidebarActionBtn:hover {
    background-color: #E8F0FF;
    border-color: #0A66FF;
    color: #0052D9;
}

/* Bottom-left Live Progress Box */
QWidget#SidebarProgressBox {
    background-color: #FFFFFF;
    border: 1px solid #DFE3EC;
    border-radius: 10px;
}
QLabel#ProgressStageLabel {
    color: #4B5563;
    font-size: 11px;
    font-weight: 600;
}
QLabel#ProgressPctLabel {
    color: #0A66FF;
    font-size: 11px;
    font-weight: 700;
}
QProgressBar#BottomProgressBar {
    background-color: #E8ECF4;
    border: none;
    border-radius: 4px;
    height: 7px;
    text-align: center;
}
QProgressBar#BottomProgressBar::chunk {
    background-color: #0A66FF;
    border-radius: 4px;
}

/* Floating 6-level Background Removal Popup Bar */
QFrame#BgRemovePopup {
    background-color: #FFFFFF;
    border: 1px solid #C6CFDE;
    border-radius: 12px;
}
QLabel#BgRemoveTitle {
    font-size: 11.5px;
    font-weight: 700;
    color: #374151;
}
QPushButton#BgStrengthBtn {
    background-color: #F3F5F9;
    border: 1px solid #D5DBE6;
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11.5px;
    font-weight: 600;
    color: #1F2937;
    min-width: 44px;
}
QPushButton#BgStrengthBtn:hover {
    background-color: #E5EEFF;
    border-color: #7FAFFF;
    color: #0052D9;
}
QPushButton#BgStrengthBtn[active="true"] {
    background-color: #0A66FF;
    border-color: #0052D9;
    color: #FFFFFF;
}

/* 2-second Hover Info Card */
QFrame#HoverInfoCard {
    background-color: #FFFFFF;
    border: 1px solid #C8D1DF;
    border-radius: 10px;
}
QLabel#HoverInfoTitle {
    font-size: 12px;
    font-weight: 700;
    color: #0A66FF;
}
QLabel#HoverInfoBody {
    font-size: 11.5px;
    color: #374151;
}

/* Bottom-right Custom Window Resize Grip */
QWidget#CornerResizeGrip {
    background: transparent;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #DDE1E8;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #FFFFFF;
    border: 1.5px solid #0A66FF;
}

QScrollBar:vertical, QScrollBar:horizontal {
    background: transparent;
    width: 8px;
    height: 8px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #C9CFD8;
    border-radius: 4px;
    min-height: 24px;
    min-width: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    height: 0px;
    width: 0px;
}

QFrame#InlineAssistPopover {
    background-color: #FFFFFF;
    border: 1px solid #C8D0DC;
    border-radius: 12px;
}
"""

DARK_QSS = """
* {
    font-family: "Plus Jakarta Sans", "Segoe UI Variable", "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 400;
    color: #E5E7EB;
}

QMainWindow, QDialog {
    background-color: #181A1E;
}

QWidget#MainContainer {
    background-color: #181A1E;
    border: none;
}

QWidget#TitleBar {
    background-color: #21242B;
    border-bottom: 1px solid #2E333E;
}

QLabel#AppTitleLabel {
    font-size: 13.5px;
    font-weight: 800;
    color: #F9FAFB;
    padding-left: 2px;
    letter-spacing: -0.2px;
}

QPushButton#WinBtnMin, QPushButton#WinBtnMax, QPushButton#WinBtnClose {
    background-color: transparent;
    border: none;
    border-radius: 0px;
    font-family: "Segoe MDL2 Assets", "Segoe UI Symbol", "Segoe UI";
    font-size: 12px;
    color: #D1D5DB;
    min-width: 44px;
    max-width: 44px;
    min-height: 44px;
    max-height: 44px;
    padding: 0px;
}
QPushButton#WinBtnMin:hover, QPushButton#WinBtnMax:hover {
    background-color: #323742;
}
QPushButton#WinBtnClose:hover {
    background-color: #E81123;
    color: #FFFFFF;
    border-top-right-radius: 7px;
}

QWidget#FinderSidebar {
    background-color: #1D2026;
    border-right: 1px solid #2E333E;
}

QLabel#SidebarSectionLabel {
    color: #8B949E;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
    padding: 13px 14px 4px 14px;
}

QPushButton#SidebarItem {
    background-color: transparent;
    border: none;
    border-radius: 9px;
    text-align: left;
    padding: 7px 12px;
    margin: 1px 10px;
    color: #D1D5DB;
    font-weight: 500;
}
QPushButton#SidebarItem:hover {
    background-color: #2A2E37;
}
QPushButton#SidebarItem[active="true"] {
    background-color: #1E3A5F;
    color: #60A5FA;
    font-weight: 600;
}

QPushButton {
    background-color: #262A32;
    border: 1px solid #373D49;
    border-radius: 8px;
    padding: 5px 12px;
    color: #E5E7EB;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #303540;
    border-color: #4B5563;
}
QPushButton:pressed {
    background-color: #373E49;
}
QPushButton:disabled {
    color: #6B7280;
    background-color: #1F2228;
    border-color: #2C3038;
}

QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #3B82F6;
}

QPushButton#DangerBtn {
    background-color: #3B1D22;
    border: 1px solid #7F1D1D;
    color: #FCA5A5;
}
QPushButton#DangerBtn:hover {
    background-color: #542229;
}

QPushButton#PresetChip {
    background-color: #262A32;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 500;
    color: #D1D5DB;
}
QPushButton#PresetChip:hover {
    background-color: #313640;
}
QPushButton#PresetChip[active="true"] {
    background-color: #1E3A5F;
    border: 1px solid #3B82F6;
    color: #93C5FD;
    font-weight: 600;
}

QPushButton#QualityCard {
    background-color: #22262E;
    border: 2px solid #353B46;
    border-radius: 12px;
    padding: 12px;
    text-align: left;
}
QPushButton#QualityCard:hover {
    border-color: #60A5FA;
}
QPushButton#QualityCard[active="true"] {
    border: 2px solid #3B82F6;
    background-color: #1B2C47;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #22252C;
    border: 1px solid #373D49;
    border-radius: 8px;
    padding: 5px 10px;
    color: #F3F4F6;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #3B82F6;
}
QLineEdit#FinderSearch {
    background-color: #181B21;
    border: 1px solid #2E333E;
    border-radius: 9px;
    padding: 4px 11px;
}
QLineEdit#FinderSearch:focus {
    border: 1px solid #3B82F6;
}

QTextEdit, QPlainTextEdit {
    background-color: #1D2026;
    border: 1px solid #2E333E;
    border-radius: 12px;
    padding: 10px;
    color: #F3F4F6;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}

QWidget#TextBottomActionBar {
    background-color: #21242B;
    border: 1px solid #2E333E;
    border-radius: 12px;
}

QWidget#FinderStatusBar {
    background-color: #21242B;
    border-top: 1px solid #2E333E;
}
QLabel#StatusText {
    color: #9CA3AF;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#ReviewBadgeBtn {
    background-color: #422F0B;
    border: 1px solid #B45309;
    border-radius: 10px;
    color: #FCD34D;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 10px;
}

QListWidget, QTableWidget {
    background-color: #1D2026;
    border: 1px solid #2E333E;
    border-radius: 12px;
    outline: none;
    alternate-background-color: #22262C;
}
QListWidget::item:selected, QTableWidget::item:selected {
    background-color: #1E3A5F;
    color: #93C5FD;
}
QHeaderView::section {
    background-color: #242830;
    border: none;
    border-bottom: 1px solid #2E333E;
    padding: 7px 9px;
    font-weight: 600;
    color: #D1D5DB;
}

QTabWidget::pane {
    border: 1px solid #2E333E;
    border-radius: 12px;
    background-color: #1D2026;
}
QTabBar::tab {
    background-color: #23272F;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 6px 14px;
    margin: 2px 4px 4px 0px;
    color: #9CA3AF;
    font-weight: 500;
}
QTabBar::tab:hover {
    background-color: #2D323C;
}
QTabBar::tab:selected {
    background-color: #1E3A5F;
    color: #60A5FA;
    font-weight: 600;
}

QGroupBox {
    border: 1px solid #2E333E;
    border-radius: 12px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QSplitter::handle {
    background-color: #2E333E;
}
QSplitter::handle:horizontal {
    width: 1px;
    margin: 0px;
    background-color: #2E333E;
}
QSplitter::handle:horizontal:hover {
    background-color: #4B6584;
}
QSplitter::handle:vertical {
    height: 1px;
    margin: 0px;
    background-color: #2E333E;
}
QSplitter::handle:vertical:hover {
    background-color: #4B6584;
}

/* Theme Light / Dark pill bar with text inside */
QPushButton#ThemePillBtn {
    background-color: #262A32;
    border: 1px solid #3D4554;
    border-radius: 14px;
    padding: 3px 12px;
    color: #F3F4F6;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#ThemePillBtn:hover {
    background-color: #1E3A5F;
    border-color: #3B82F6;
    color: #93C5FD;
}

/* Left Sidebar Scrollable History Files */
QListWidget#HistorySidebarList {
    background-color: #171A20;
    border: 1px solid #2E333E;
    border-radius: 10px;
    padding: 3px;
    margin: 2px 10px 4px 10px;
    font-size: 12px;
}
QListWidget#HistorySidebarList::item {
    border-radius: 7px;
    padding: 5px 7px;
    margin: 1px 0px;
    color: #D1D5DB;
}
QListWidget#HistorySidebarList::item:hover {
    background-color: #262B34;
}
QListWidget#HistorySidebarList::item:selected {
    background-color: #1E3A5F;
    color: #93C5FD;
    font-weight: 600;
}

QPushButton#SidebarActionBtn {
    background-color: #262A32;
    border: 1px solid #373D49;
    border-radius: 8px;
    padding: 4px 6px;
    font-size: 11.5px;
    font-weight: 600;
    color: #E5E7EB;
}
QPushButton#SidebarActionBtn:hover {
    background-color: #1E3A5F;
    border-color: #3B82F6;
    color: #93C5FD;
}

/* Bottom-left Live Progress Box */
QWidget#SidebarProgressBox {
    background-color: #171A20;
    border: 1px solid #2E333E;
    border-radius: 10px;
}
QLabel#ProgressStageLabel {
    color: #D1D5DB;
    font-size: 11px;
    font-weight: 600;
}
QLabel#ProgressPctLabel {
    color: #60A5FA;
    font-size: 11px;
    font-weight: 700;
}
QProgressBar#BottomProgressBar {
    background-color: #2A2F3A;
    border: none;
    border-radius: 4px;
    height: 7px;
    text-align: center;
}
QProgressBar#BottomProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}

/* Floating 6-level Background Removal Popup Bar */
QFrame#BgRemovePopup {
    background-color: #22262E;
    border: 1px solid #4B5563;
    border-radius: 12px;
}
QLabel#BgRemoveTitle {
    font-size: 11.5px;
    font-weight: 700;
    color: #E5E7EB;
}
QPushButton#BgStrengthBtn {
    background-color: #2B303B;
    border: 1px solid #3D4554;
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11.5px;
    font-weight: 600;
    color: #E5E7EB;
    min-width: 44px;
}
QPushButton#BgStrengthBtn:hover {
    background-color: #1E3A5F;
    border-color: #60A5FA;
    color: #FFFFFF;
}
QPushButton#BgStrengthBtn[active="true"] {
    background-color: #2563EB;
    border-color: #60A5FA;
    color: #FFFFFF;
}

/* 2-second Hover Info Card */
QFrame#HoverInfoCard {
    background-color: #232730;
    border: 1px solid #4B5563;
    border-radius: 10px;
}
QLabel#HoverInfoTitle {
    font-size: 12px;
    font-weight: 700;
    color: #60A5FA;
}
QLabel#HoverInfoBody {
    font-size: 11.5px;
    color: #D1D5DB;
}

/* Bottom-right Custom Window Resize Grip */
QWidget#CornerResizeGrip {
    background: transparent;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #373D49;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #181A1E;
    border: 1.5px solid #3B82F6;
}

QScrollBar:vertical, QScrollBar:horizontal {
    background: transparent;
    width: 8px;
    height: 8px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #4B5563;
    border-radius: 4px;
    min-height: 24px;
    min-width: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    height: 0px;
    width: 0px;
}

QFrame#InlineAssistPopover {
    background-color: #242830;
    border: 1px solid #4B5563;
    border-radius: 12px;
}
"""


def get_stylesheet(theme: str) -> str:
    return DARK_QSS if theme == "dark" else LIGHT_QSS
