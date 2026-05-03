import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AI-Assisted Data Wrangler",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# SESSION STATE
# =========================================================
def init_state() -> None:
    defaults = {
        "logged_in": False,
        "user_name": "Togzhan",
        "user_email": "togzhan@example.com",
        "workspace_name": "My Workspace",
        "current_page": "dashboard",
        "theme": "Premium",
        "font": "Inter",
        "language": "ENG",
        "df": None,
        "original_df": None,
        "before_df": None,
        "file_name": None,
        "file_type": None,
        "recent_uploads": [],
        "projects": [],
        "reports": [],
        "activity": [],
        "history_stack": [],
        "transformation_log": [],
        "pending_preview": None,
        "experiment_previews": [],
        "search_query": "",
        "last_report_generated": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# =========================================================
# LANGUAGE SYSTEM
# =========================================================
LANGUAGES = {
    "ENG": "English",
    "RUS": "Русский",
    "KZ": "Қазақша",
}

TEXT = {
    "ENG": {
        "dashboard": "Dashboard",
        "projects": "Projects",
        "datasets": "Datasets",
        "upload": "Upload & Overview",
        "understanding": "Data Understanding",
        "cleaning": "Cleaning & Preparation",
        "visualization": "Visualization Builder",
        "export": "Export & Report",
        "settings": "Settings",
        "help": "Help & Support",
        "ai_assistant": "AI Assistant",
        "welcome": "Welcome back",
        "workspace_subtitle": "Here is what is happening in your workspace.",
        "projects_metric": "Projects",
        "datasets_metric": "Datasets",
        "reports_metric": "Reports",
        "quality_metric": "Data Quality",
        "active_projects": "Active projects",
        "uploaded_datasets": "Uploaded datasets",
        "generated_reports": "Generated reports",
        "current_dataset": "Current dataset",
        "guided_workflow": "Guided workflow",
        "insights": "Data Quality Summary",
        "quick_actions": "Quick actions",
        "recent_datasets": "Recent datasets",
        "recent_activity": "Recent activity",
        "quality_progress": "Quality score progress",
        "upload_dataset": "Upload Dataset",
        "go_upload": "Go to Upload",
        "use_sample": "Use Sample Dataset",
        "clean_prepare": "Clean and prepare your data.",
        "create_charts": "Create charts and insights.",
        "download_results": "Download results and reports.",
        "no_dataset": "No dataset is currently loaded",
        "no_dataset_text": "Upload a file or load the sample dataset to begin the guided workflow.",
        "no_recent": "No recent datasets yet.",
        "no_activity": "No activity yet. Uploading, cleaning, and exporting actions will appear here.",
        "safe": "Safe",
        "review": "Review",
        "risky": "Risky",
        "ready": "Ready",
        "needs_review": "Needs Review",
        "partially_clean": "Partially Clean",
        "auto_clean": "Auto Clean: Safe Changes Only",
        "health": "Data Health Breakdown",
        "simulation": "What-if Simulation",
        "readiness": "Dataset Readiness",
    },
    "RUS": {
        "dashboard": "Панель",
        "projects": "Проекты",
        "datasets": "Датасеты",
        "upload": "Загрузка и обзор",
        "understanding": "Понимание данных",
        "cleaning": "Очистка и подготовка",
        "visualization": "Визуализация",
        "export": "Экспорт и отчет",
        "settings": "Настройки",
        "help": "Помощь и поддержка",
        "ai_assistant": "ИИ Ассистент",
        "welcome": "С возвращением",
        "workspace_subtitle": "Вот что происходит в вашем рабочем пространстве.",
        "projects_metric": "Проекты",
        "datasets_metric": "Датасеты",
        "reports_metric": "Отчеты",
        "quality_metric": "Качество данных",
        "active_projects": "Активные проекты",
        "uploaded_datasets": "Загруженные датасеты",
        "generated_reports": "Созданные отчеты",
        "current_dataset": "Текущий датасет",
        "guided_workflow": "Пошаговый процесс",
        "insights": "Сводка качества данных",
        "quick_actions": "Быстрые действия",
        "recent_datasets": "Недавние датасеты",
        "recent_activity": "Недавняя активность",
        "quality_progress": "Прогресс качества данных",
        "upload_dataset": "Загрузить датасет",
        "go_upload": "Перейти к загрузке",
        "use_sample": "Использовать пример",
        "clean_prepare": "Очистить и подготовить данные.",
        "create_charts": "Создать графики и инсайты.",
        "download_results": "Скачать результаты и отчеты.",
        "no_dataset": "Датасет еще не загружен",
        "no_dataset_text": "Загрузите файл или используйте пример, чтобы начать работу.",
        "no_recent": "Недавних датасетов пока нет.",
        "no_activity": "Активности пока нет. Загрузки, очистка и экспорт появятся здесь.",
        "safe": "Безопасно",
        "review": "Проверить",
        "risky": "Рискованно",
        "ready": "Готово",
        "needs_review": "Нужно проверить",
        "partially_clean": "Частично очищено",
        "auto_clean": "Автоочистка: только безопасные изменения",
        "health": "Разбор качества данных",
        "simulation": "What-if симуляция",
        "readiness": "Готовность датасета",
    },
    "KZ": {
        "dashboard": "Басты бет",
        "projects": "Жобалар",
        "datasets": "Датасеттер",
        "upload": "Жүктеу және шолу",
        "understanding": "Деректерді түсіну",
        "cleaning": "Тазалау және дайындау",
        "visualization": "Визуализация",
        "export": "Экспорт және есеп",
        "settings": "Баптаулар",
        "help": "Көмек және қолдау",
        "ai_assistant": "AI Көмекші",
        "welcome": "Қайта қош келдіңіз",
        "workspace_subtitle": "Жұмыс кеңістігіңіздегі ағымдағы жағдай.",
        "projects_metric": "Жобалар",
        "datasets_metric": "Датасеттер",
        "reports_metric": "Есептер",
        "quality_metric": "Дерек сапасы",
        "active_projects": "Белсенді жобалар",
        "uploaded_datasets": "Жүктелген датасеттер",
        "generated_reports": "Құрылған есептер",
        "current_dataset": "Ағымдағы датасет",
        "guided_workflow": "Жұмыс барысы",
        "insights": "Дерек сапасының қорытындысы",
        "quick_actions": "Жылдам әрекеттер",
        "recent_datasets": "Соңғы датасеттер",
        "recent_activity": "Соңғы әрекеттер",
        "quality_progress": "Дерек сапасының прогресі",
        "upload_dataset": "Датасет жүктеу",
        "go_upload": "Жүктеуге өту",
        "use_sample": "Үлгі датасетті қолдану",
        "clean_prepare": "Деректерді тазалау және дайындау.",
        "create_charts": "Графиктер мен инсайттар жасау.",
        "download_results": "Нәтижелер мен есептерді жүктеу.",
        "no_dataset": "Датасет әлі жүктелмеген",
        "no_dataset_text": "Жұмысты бастау үшін файл жүктеңіз немесе үлгі датасетті қолданыңыз.",
        "no_recent": "Соңғы датасеттер әлі жоқ.",
        "no_activity": "Әзірге әрекет жоқ. Жүктеу, тазалау және экспорт әрекеттері осы жерде көрінеді.",
        "safe": "Қауіпсіз",
        "review": "Тексеру",
        "risky": "Қауіпті",
        "ready": "Дайын",
        "needs_review": "Тексеру қажет",
        "partially_clean": "Жартылай тазаланған",
        "auto_clean": "Автотазалау: тек қауіпсіз өзгерістер",
        "health": "Дерек сапасының талдауы",
        "simulation": "What-if симуляция",
        "readiness": "Датасеттің дайындығы",
    },
}


def t(key: str) -> str:
    lang = st.session_state.get("language", "ENG")
    return TEXT.get(lang, TEXT["ENG"]).get(key, key)


# =========================================================
# THEME SYSTEM
# =========================================================
THEMES = {
    "Premium": {
        "bg": "#F4F6F8",
        "card": "#FFFFFF",
        "text": "#111827",
        "muted": "#6B7280",
        "primary": "#0F766E",
        "primary_hover": "#115E59",
        "secondary": "#ECFDF5",
        "border": "#E5E7EB",
        "sidebar": "#0F172A",
        "sidebar_text": "#F9FAFB",
        "sidebar_active": "#1E293B",
        "input": "#FFFFFF",
        "shadow": "0 12px 28px rgba(15, 23, 42, 0.06)",
    },
    "Light": {
        "bg": "#F7F8FA",
        "card": "#FFFFFF",
        "text": "#111827",
        "muted": "#6B7280",
        "primary": "#1F4E79",
        "primary_hover": "#173B5C",
        "secondary": "#EAF1F7",
        "border": "#E5E7EB",
        "sidebar": "#FFFFFF",
        "sidebar_text": "#374151",
        "sidebar_active": "#EAF1F7",
        "input": "#FFFFFF",
        "shadow": "0 8px 22px rgba(15, 23, 42, 0.04)",
    },
    "Night": {
        "bg": "#0F172A",
        "card": "#111827",
        "text": "#F9FAFB",
        "muted": "#CBD5E1",
        "primary": "#60A5FA",
        "primary_hover": "#3B82F6",
        "secondary": "#1E293B",
        "border": "#334155",
        "sidebar": "#020617",
        "sidebar_text": "#E5E7EB",
        "sidebar_active": "#1E293B",
        "input": "#111827",
        "shadow": "0 8px 22px rgba(0, 0, 0, 0.18)",
    },
    "Minimal": {
        "bg": "#FAFAFA",
        "card": "#FFFFFF",
        "text": "#18181B",
        "muted": "#71717A",
        "primary": "#3F3F46",
        "primary_hover": "#27272A",
        "secondary": "#F4F4F5",
        "border": "#E4E4E7",
        "sidebar": "#FFFFFF",
        "sidebar_text": "#3F3F46",
        "sidebar_active": "#F4F4F5",
        "input": "#FFFFFF",
        "shadow": "none",
    },
    "Executive": {
        "bg": "#F3F4F6",
        "card": "#FFFFFF",
        "text": "#111827",
        "muted": "#4B5563",
        "primary": "#1F4E79",
        "primary_hover": "#173B5C",
        "secondary": "#EAF1F7",
        "border": "#D1D5DB",
        "sidebar": "#111827",
        "sidebar_text": "#F9FAFB",
        "sidebar_active": "#1F2937",
        "input": "#FFFFFF",
        "shadow": "0 10px 24px rgba(15, 23, 42, 0.05)",
    },
}

FONTS = {
    "Inter": "'Inter', sans-serif",
    "System": "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    "Serif": "Georgia, serif",
    "Compact": "Arial, sans-serif",
}


def inject_css() -> None:
    theme = THEMES[st.session_state.theme]
    font = FONTS[st.session_state.font]

    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: {font} !important;
}}

.stApp {{
    background: {theme["bg"]};
    color: {theme["text"]};
}}

#MainMenu, footer {{
    visibility: hidden;
}}

header[data-testid="stHeader"] {{
    background: transparent;
}}

.main .block-container {{
    padding-top: 1.1rem;
    padding-bottom: 2rem;
    max-width: 1480px;
}}

section[data-testid="stSidebar"] {{
    background: {theme["sidebar"]};
    border-right: 1px solid {theme["border"]};
}}

section[data-testid="stSidebar"] * {{
    color: {theme["sidebar_text"]};
}}

.sidebar-brand {{
    padding: 18px 8px 20px 8px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 12px;
}}

.brand-title {{
    font-size: 1.02rem;
    font-weight: 800;
    line-height: 1.25;
    color: {theme["sidebar_text"]};
}}

.brand-mark {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: {theme["primary"]};
    display: inline-block;
}}

.group-title {{
    color: {theme["muted"]} !important;
    font-size: 0.75rem;
    font-weight: 800;
    margin: 22px 0 8px 8px;
    letter-spacing: 0.06em;
}}

.active-nav {{
    background: {theme["sidebar_active"]};
    color: {theme["sidebar_text"]} !important;
    border-radius: 10px;
    padding: 11px 13px;
    font-weight: 750;
    margin: 5px 0;
    border: 1px solid rgba(255,255,255,0.08);
}}

section[data-testid="stSidebar"] .stButton > button {{
    background: transparent !important;
    color: {theme["sidebar_text"]} !important;
    text-align: left !important;
    box-shadow: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}}

section[data-testid="stSidebar"] .stButton > button:hover {{
    background: {theme["sidebar_active"]} !important;
}}

.card {{
    background: {theme["card"]};
    border: 1px solid {theme["border"]};
    border-radius: 16px;
    padding: 22px;
    box-shadow: {theme["shadow"]};
    margin-bottom: 18px;
    color: {theme["text"]};
}}

.card-tight {{
    background: {theme["card"]};
    border: 1px solid {theme["border"]};
    border-radius: 14px;
    padding: 18px;
    box-shadow: {theme["shadow"]};
    margin-bottom: 16px;
    color: {theme["text"]};
}}

.page-title {{
    font-size: 2rem;
    font-weight: 780;
    color: {theme["text"]};
    margin-bottom: 4px;
}}

.page-subtitle {{
    color: {theme["muted"]};
    font-size: 1rem;
    margin-bottom: 22px;
}}

.section-title {{
    font-size: 1.15rem;
    font-weight: 760;
    color: {theme["text"]};
    margin: 8px 0 14px 0;
}}

.small-muted {{
    color: {theme["muted"]};
    font-size: 0.92rem;
}}

.stat-card {{
    background: {theme["card"]};
    border: 1px solid {theme["border"]};
    border-radius: 16px;
    padding: 20px;
    min-height: 132px;
    box-shadow: {theme["shadow"]};
}}

.stat-title {{
    color: {theme["muted"]};
    font-size: 0.9rem;
    font-weight: 650;
}}

.stat-value {{
    color: {theme["text"]};
    font-size: 1.9rem;
    font-weight: 800;
    margin-top: 8px;
}}

.stat-sub {{
    color: {theme["muted"]};
    font-size: 0.88rem;
    margin-top: 4px;
}}

.stButton > button {{
    border: 0 !important;
    border-radius: 10px !important;
    background: {theme["primary"]} !important;
    color: white !important;
    font-weight: 650 !important;
    padding: 0.62rem 1rem !important;
    box-shadow: none !important;
}}

.stButton > button:hover {{
    background: {theme["primary_hover"]} !important;
    color: white !important;
}}

.badge-safe, .badge-review, .badge-risky, .badge-neutral {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 750;
    font-size: 0.78rem;
}}

.badge-safe {{
    background: #DCFCE7;
    color: #166534;
}}

.badge-review {{
    background: #FEF3C7;
    color: #92400E;
}}

.badge-risky {{
    background: #FEE2E2;
    color: #991B1B;
}}

.badge-neutral {{
    background: {theme["secondary"]};
    color: {theme["text"]};
}}

.info-box {{
    border-left: 4px solid {theme["primary"]};
    background: {theme["secondary"]};
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
    color: {theme["text"]};
}}

.warning-box {{
    border-left: 4px solid #F59E0B;
    background: #FFFBEB;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
    color: #111827;
}}

.empty-state {{
    border: 1px dashed {theme["border"]};
    border-radius: 16px;
    padding: 42px;
    text-align: center;
    background: {theme["card"]};
}}

.workflow-step {{
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    font-weight: 750;
    border: 1px solid {theme["border"]};
    background: {theme["card"]};
    min-height: 74px;
}}

.workflow-done {{
    background: #DCFCE7;
    color: #166534;
}}

.workflow-current {{
    background: {theme["secondary"]};
    color: {theme["text"]};
    border: 2px solid {theme["primary"]};
}}

.workflow-locked {{
    background: {theme["card"]};
    color: {theme["muted"]};
}}

.quality-row {{
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid {theme["border"]};
    padding: 10px 0;
}}

.activity-item {{
    border-left: 2px solid {theme["border"]};
    padding-left: 14px;
    margin-left: 5px;
    padding-bottom: 14px;
}}

[data-testid="stDataFrame"] {{
    border-radius: 12px;
    border: 1px solid {theme["border"]};
}}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {{
    background: {theme["input"]} !important;
    color: {theme["text"]} !important;
    border: 1px solid {theme["border"]} !important;
    border-radius: 10px !important;
}}

hr {{
    border-color: {theme["border"]};
}}

</style>
""",
        unsafe_allow_html=True,
    )


inject_css()


# =========================================================
# NAVIGATION
# =========================================================
PAGE_ORDER = [
    "dashboard",
    "projects",
    "datasets",
    "upload",
    "cleaning",
    "ai_assistant",
    "visualization",
    "export",
    "settings",
    "help",
]

PAGE_META = {
    "dashboard": {"group": "WORKSPACE"},
    "projects": {"group": "WORKSPACE"},
    "datasets": {"group": "WORKSPACE"},
    "upload": {"group": "TOOLS"},
    "cleaning": {"group": "TOOLS"},
    "ai_assistant": {"group": "TOOLS"},
    "visualization": {"group": "TOOLS"},
    "export": {"group": "TOOLS"},
    "settings": {"group": "ACCOUNT"},
    "help": {"group": "ACCOUNT"},
}


# =========================================================
# DATA FUNCTIONS
# =========================================================
def set_page(page: str) -> None:
    st.session_state.current_page = page


def add_activity(title: str, description: str = "") -> None:
    st.session_state.activity.insert(
        0,
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "title": title,
            "description": description,
        },
    )
    st.session_state.activity = st.session_state.activity[:15]


def add_project(name: str) -> None:
    st.session_state.projects.append(
        {
            "name": name,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "dataset": st.session_state.file_name or "No dataset attached",
            "status": "Active",
        }
    )
    add_activity("Project created", f"{name} was created.")


def push_history() -> None:
    if st.session_state.df is not None:
        st.session_state.history_stack.append(st.session_state.df.copy(deep=True))
        st.session_state.history_stack = st.session_state.history_stack[-25:]


def detect_inconsistent_categories(df: pd.DataFrame) -> List[str]:
    result = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        s = df[col].dropna().astype(str)
        if len(s) == 0:
            continue
        if s.str.strip().str.lower().nunique() < s.nunique():
            result.append(col)
    return result


def detect_suspicious_values(df: pd.DataFrame) -> List[Dict[str, str]]:
    findings = []
    for col in df.select_dtypes(include=np.number).columns:
        s = pd.to_numeric(df[col], errors="coerce")
        lower = col.lower()

        if "age" in lower:
            invalid = int(((s < 0) | (s > 120)).sum())
            if invalid > 0:
                findings.append(
                    {
                        "Column": col,
                        "Issue": f"{invalid} values outside a realistic age range",
                        "Suggestion": "Review values below 0 or above 120 before analysis.",
                    }
                )

        if s.notna().sum() > 0 and s.min() < 0 and any(
            word in lower for word in ["price", "amount", "salary", "income", "revenue"]
        ):
            findings.append(
                {
                    "Column": col,
                    "Issue": "Negative values found in a monetary column",
                    "Suggestion": "Check whether negative values are valid refunds or errors.",
                }
            )
    return findings


def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    result = []
    for col in df.select_dtypes(include=np.number).columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 5:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        count = int(((s < low) | (s > high)).sum())
        if count > 0:
            result.append(
                {
                    "Column": col,
                    "Outliers": count,
                    "Lower Bound": round(low, 2),
                    "Upper Bound": round(high, 2),
                }
            )
    return pd.DataFrame(result)


def quality_breakdown(df: Optional[pd.DataFrame]) -> Dict[str, float]:
    if df is None or df.empty:
        return {
            "missing_penalty": 0,
            "duplicate_penalty": 0,
            "inconsistency_penalty": 0,
            "outlier_penalty": 0,
            "score": 0,
        }

    total_cells = max(df.shape[0] * df.shape[1], 1)
    missing_penalty = round((df.isna().sum().sum() / total_cells) * 100, 1)
    duplicate_penalty = round((df.duplicated().sum() / max(len(df), 1)) * 100, 1)
    inconsistency_penalty = round(len(detect_inconsistent_categories(df)) * 2, 1)

    outlier_df = detect_outliers(df)
    outlier_penalty = 0
    if not outlier_df.empty:
        outlier_penalty = round(
            min((outlier_df["Outliers"].sum() / max(len(df), 1)) * 10, 15),
            1,
        )

    score = round(
        max(100 - missing_penalty - duplicate_penalty - inconsistency_penalty - outlier_penalty, 0),
        1,
    )

    return {
        "missing_penalty": missing_penalty,
        "duplicate_penalty": duplicate_penalty,
        "inconsistency_penalty": inconsistency_penalty,
        "outlier_penalty": outlier_penalty,
        "score": score,
    }


def quality_score(df: Optional[pd.DataFrame]) -> float:
    if df is None:
        return 0
    return quality_breakdown(df)["score"]


def dataset_readiness(df: Optional[pd.DataFrame]) -> str:
    if df is None:
        return "No Data"

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    inconsistent = len(detect_inconsistent_categories(df))
    outliers = len(detect_outliers(df))

    if missing == 0 and duplicates == 0 and inconsistent == 0 and outliers == 0:
        return t("ready")

    if outliers > 0 or quality_score(df) < 80:
        return t("needs_review")

    return t("partially_clean")


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Count": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Data Type": [str(x) for x in df.dtypes.values],
        }
    )


def duplicate_summary(df: pd.DataFrame) -> Tuple[int, float]:
    duplicate_count = int(df.duplicated().sum())
    duplicate_percent = round((duplicate_count / max(len(df), 1)) * 100, 2)
    return duplicate_count, duplicate_percent


def add_recent_upload(name: str, file_type: str, df: pd.DataFrame) -> None:
    item = {
        "Name": name,
        "Rows": int(df.shape[0]),
        "Columns": int(df.shape[1]),
        "Uploaded": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Quality": quality_score(df),
        "Status": "Needs Review" if quality_score(df) < 90 else "Ready",
        "Type": file_type,
    }
    existing = [x for x in st.session_state.recent_uploads if x["Name"] != name]
    st.session_state.recent_uploads = [item] + existing[:7]


def add_report(name: str, report_type: str) -> None:
    st.session_state.reports.insert(
        0,
        {
            "Name": name,
            "Created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Type": report_type,
        },
    )
    st.session_state.last_report_generated = True


def add_log(operation: str, parameters: Optional[dict] = None, impact: str = "") -> None:
    if parameters is None:
        parameters = {}

    st.session_state.transformation_log.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operation": operation,
            "parameters": parameters,
            "impact": impact,
            "quality_after": quality_score(st.session_state.df),
        }
    )


def apply_change(new_df: pd.DataFrame, operation: str, parameters: Optional[dict] = None, impact: str = "") -> None:
    before = st.session_state.df.copy(deep=True)
    before_score = quality_score(before)

    st.session_state.before_df = before
    push_history()
    st.session_state.df = new_df.copy(deep=True)

    after_score = quality_score(st.session_state.df)
    add_log(operation, parameters, impact)
    add_activity(operation, f"Quality changed from {before_score}/100 to {after_score}/100. {impact}")


def undo_last() -> bool:
    if st.session_state.history_stack:
        st.session_state.before_df = st.session_state.df.copy(deep=True)
        st.session_state.df = st.session_state.history_stack.pop()
        if st.session_state.transformation_log:
            st.session_state.transformation_log.pop()
        add_activity("Undo applied", "The previous transformation was reversed.")
        return True
    return False


def load_file(uploaded_file):
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file), "CSV", None
        if name.endswith(".xlsx"):
            return pd.read_excel(uploaded_file), "Excel", None
        if name.endswith(".json"):
            try:
                return pd.read_json(uploaded_file), "JSON", None
            except ValueError:
                uploaded_file.seek(0)
                data = json.load(uploaded_file)
                return pd.json_normalize(data), "JSON", None
        return None, None, "Unsupported file type. Please upload CSV, XLSX, or JSON."
    except Exception as e:
        return None, None, str(e)

# 👇 ADD THIS RIGHT HERE (under load_file)

def load_google_sheet(url: str):
    import re
    import ssl
    import urllib.request
    import io
    try:
        url = url.strip()

        # Extract spreadsheet ID from any Google Sheets URL format
        match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
        if not match:
            return None, "Could not find a valid Google Sheets ID in the URL. Make sure you copied the full link."

        sheet_id = match.group(1)

        # Extract optional gid (tab/sheet index)
        gid_match = re.search(r"[#&?]gid=(\d+)", url)
        gid = gid_match.group(1) if gid_match else "0"

        export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"

        # Bypass SSL verification issues (common on Mac / some cloud envs)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        req = urllib.request.Request(export_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx) as response:
            if response.status == 403:
                return None, "Access denied (403). Make sure the sheet is shared as 'Anyone with the link can view'."
            csv_bytes = response.read()

        df = pd.read_csv(io.BytesIO(csv_bytes))
        return df, None

    except Exception as e:
        err = str(e)
        if "403" in err or "Forbidden" in err:
            return None, "Access denied (403). Make sure the sheet is shared as 'Anyone with the link can view'."
        elif "404" in err:
            return None, "Sheet not found (404). Check that the link is correct."
        return None, f"Failed to load: {err}"


import random as _random

def get_ai_reply(user_msg: str):
    """Returns (reply_text, needs_confirmation, action_label)."""
    msg = user_msg.lower().strip()
    df = st.session_state.get("df")

    # GREETING
    if any(k in msg for k in ["hi", "hello", "hey", "привет", "сәлем", "хай", "sup", "сал"]):
        return _random.choice([
            "Hello! I'm your data assistant. Ask me about missing values, duplicates, outliers, visualizations, or data quality!",
            "Hi there! Upload your dataset and ask me anything — cleaning advice, analysis, chart recommendations.",
            "Hey! Ready to help with your data. What would you like to explore?",
        ]), False, ""

    # HELP
    if any(k in msg for k in ["help", "can you", "what do", "что умеешь", "помог"]):
        return (
            "I can help you with:\n"
            "- Missing values — how to find and fill them\n"
            "- Duplicates — detect and remove\n"
            "- Outliers — detect and explain\n"
            "- Data types — conversion advice\n"
            "- Correlations — which columns are related\n"
            "- Visualization — what chart fits your data\n"
            "- Quality score — understand your dataset health\n"
            "- Python scripts — ready-to-use cleaning code\n\n"
            "Just ask in plain words!"
        ), False, ""

    # NO DATASET
    if df is None:
        return "No dataset is loaded yet. Please upload a file or use the sample dataset first.", False, ""

    # ANALYZE / WHAT TO CLEAN
    if any(k in msg for k in ["analyze", "анализ", "what should", "clean first", "start", "begin", "что чистить", "с чего"]):
        issues = []
        missing_total = int(df.isna().sum().sum())
        dup_count = int(df.duplicated().sum())
        inconsistent = detect_inconsistent_categories(df)
        outlier_df = detect_outliers(df)
        score = quality_score(df)
        if missing_total > 0:
            issues.append(f"- {missing_total} missing values found. Fill or drop them in Cleaning > Missing Values.")
        if dup_count > 0:
            issues.append(f"- {dup_count} duplicate rows found. Remove them in Cleaning > Duplicates.")
        if inconsistent:
            issues.append(f"- Inconsistent categories in: {', '.join(inconsistent)}. Fix in Cleaning > Categorical Tools.")
        if not outlier_df.empty:
            issues.append(f"- Outliers detected in {len(outlier_df)} column(s). Review in Cleaning > Numeric Cleaning.")
        if not issues:
            return f"Your dataset looks clean! Quality score: {score}/100. You can move to Visualization or Export.", False, ""
        return f"Dataset quality score: {score}/100. Here is what I recommend fixing:\n" + "\n".join(issues), False, ""

    # MISSING VALUES
    if any(k in msg for k in ["missing", "null", "nan", "пропуск", "заполн"]):
        missing_total = int(df.isna().sum().sum())
        if missing_total == 0:
            return "No missing values found in your dataset.", False, ""
        per_col = df.isna().sum()
        top = per_col[per_col > 0].sort_values(ascending=False).head(5)
        lines = [f"- {c}: {v} missing ({v/len(df)*100:.1f}%)" for c, v in top.items()]
        reply = f"Found {missing_total} missing values total.\nTop columns:\n" + "\n".join(lines)
        reply += "\n\nWould you like me to fill them with mean/median automatically?"
        return reply, True, "Fill missing values with mean"

    # DUPLICATES
    if any(k in msg for k in ["duplicate", "дубликат", "повтор"]):
        dup_count = int(df.duplicated().sum())
        if dup_count == 0:
            return "No duplicate rows found in your dataset.", False, ""
        return f"Found {dup_count} duplicate row(s). Would you like me to remove them?", True, "Remove duplicates"

    # OUTLIERS
    if any(k in msg for k in ["outlier", "выброс", "extreme", "аномал"]):
        outlier_df = detect_outliers(df)
        if outlier_df.empty:
            return "No clear outliers detected using the IQR method.", False, ""
        cols = outlier_df["Column"].tolist() if "Column" in outlier_df.columns else []
        return (
            f"Outliers detected in {len(outlier_df)} column(s): {', '.join(cols)}.\n"
            "Outliers are values that fall far outside the normal range (IQR method).\n"
            "You can cap them, remove those rows, or keep them if they are valid data points."
        ), False, ""

    # QUALITY SCORE
    if any(k in msg for k in ["quality", "score", "качество", "оценка"]):
        score = quality_score(df)
        b = quality_breakdown(df)
        return (
            f"Your current data quality score is {score}/100.\n\n"
            f"Breakdown:\n"
            f"- Missing value penalty: -{b.get('missing_penalty', 0)}\n"
            f"- Duplicate penalty: -{b.get('duplicate_penalty', 0)}\n"
            f"- Category inconsistency penalty: -{b.get('inconsistency_penalty', 0)}\n"
            f"- Outlier penalty: -{b.get('outlier_penalty', 0)}"
        ), False, ""

    # DATA SHAPE / SIZE
    if any(k in msg for k in ["shape", "rows", "columns", "size", "how many", "строк", "столбц", "размер"]):
        return f"Your dataset has {df.shape[0]} rows and {df.shape[1]} columns.", False, ""

    # CORRELATIONS
    if any(k in msg for k in ["correlat", "корреляц", "related", "связ"]):
        num_cols = list(df.select_dtypes(include=np.number).columns)
        if len(num_cols) < 2:
            return "Not enough numeric columns to compute correlations. Try converting some columns first.", False, ""
        corr = df[num_cols].corr()
        pairs = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                val = corr.iloc[i, j]
                if abs(val) >= 0.5:
                    pairs.append(f"- {num_cols[i]} & {num_cols[j]}: {val:.2f}")
        if pairs:
            return "Strong correlations (>= 0.5) found:\n" + "\n".join(pairs), False, ""
        return "No strong correlations found between numeric columns.", False, ""

    # VISUALIZATION
    if any(k in msg for k in ["chart", "visual", "plot", "график", "диаграмм"]):
        suggestions = []
        num_cols = list(df.select_dtypes(include=np.number).columns)
        cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
        if cat_cols:
            suggestions.append(f"- Bar chart: compare categories in '{cat_cols[0]}'")
        if len(num_cols) >= 2:
            suggestions.append(f"- Scatter chart: explore relationship between '{num_cols[0]}' and '{num_cols[1]}'")
        if num_cols:
            suggestions.append(f"- Line chart: show trend if rows have a meaningful order in '{num_cols[0]}'")
        if len(num_cols) >= 2:
            suggestions.append("- Correlation heatmap: see which numeric columns are related")
        if not suggestions:
            return "Not enough structure to suggest charts. Try cleaning and converting columns first.", False, ""
        return "Based on your dataset, I suggest:\n" + "\n".join(suggestions), False, ""

    # MEAN VS MEDIAN
    if any(k in msg for k in ["mean", "median", "среднее", "медиана"]):
        return (
            "Use median when your numeric column has outliers or is skewed — it is more robust.\n"
            "Use mean when the data is roughly symmetric and has no extreme outliers.\n\n"
            "For most real-world datasets with unknown distributions, median is the safer default."
        ), False, ""

    # PYTHON SCRIPT
    if any(k in msg for k in ["python", "script", "code", "скрипт", "код"]):
        num_cols = list(df.select_dtypes(include=np.number).columns)
        cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
        script = "import pandas as pd\n\ndf = pd.read_csv('your_file.csv')\n\n"
        script += "# Drop duplicates\ndf = df.drop_duplicates()\n\n"
        if num_cols:
            script += f"# Fill numeric missing values with median\nfor col in {num_cols}:\n    df[col] = df[col].fillna(df[col].median())\n\n"
        if cat_cols:
            script += f"# Standardize categorical columns\nfor col in {cat_cols}:\n    df[col] = df[col].astype(str).str.strip().str.lower()\n\n"
        script += "print(df.shape)\nprint(df.isnull().sum())"
        return f"Here is a cleaning script for your dataset:\n\n{script}", False, ""

    # CATEGORIES
    if any(k in msg for k in ["categor", "категор", "inconsist", "стандарт"]):
        inconsistent = detect_inconsistent_categories(df)
        if not inconsistent:
            return "No inconsistent category formatting detected.", False, ""
        return (
            f"Inconsistent formatting found in: {', '.join(inconsistent)}.\n"
            "For example, 'Almaty', 'almaty ', and 'ALMATY' are treated as different values.\n"
            "Go to Cleaning > Categorical Data Tools to standardize them."
        ), False, ""

    # FALLBACK
    return _random.choice([
        "I can help with: missing values, duplicates, outliers, correlations, visualizations, quality score, and Python scripts. What would you like to explore?",
        "Try asking: 'What should I clean first?', 'Mean or median?', 'What chart fits my data?', 'Show me a Python script', or 'What is my quality score?'",
        "Not sure I understood that. Try rephrasing around: data cleaning, missing values, outliers, visualization, or dataset quality.",
    ]), False, ""


def create_sample_dataset() -> None:
    df = pd.DataFrame(
        {
            "Customer_ID": [101, 102, 103, 104, 105, 105, 106, 107, 108, 109, 110, 111],
            "Age": [21, 22, np.nan, 25, 24, 24, 45, 300, 29, np.nan, 31, 28],
            "Gender": ["Female", "female ", "Male", "MALE", "Female", "Female", "male", "Female ", np.nan, "female", "Male", " male"],
            "City": ["Almaty", "Astana", "almaty ", "Shymkent", "Astana", "Astana", "Almaty", "almaty", "Taraz", np.nan, "Astana ", "ALMATY"],
            "Purchase_Amount": [12000, 15000, 8000, np.nan, 22000, 22000, 18000, 999999, 14000, 16000, 12500, 15500],
            "Satisfaction": [5, 4, 3, 4, np.nan, np.nan, 5, 1, 4, 3, 5, 4],
        }
    )

    st.session_state.df = df.copy(deep=True)
    st.session_state.original_df = df.copy(deep=True)
    st.session_state.before_df = None
    st.session_state.file_name = "sample_customer_dataset.csv"
    st.session_state.file_type = "Sample CSV"
    st.session_state.history_stack = []
    st.session_state.transformation_log = []
    st.session_state.pending_preview = None
    st.session_state.experiment_previews = []
    st.session_state.last_report_generated = False

    add_recent_upload("sample_customer_dataset.csv", "Sample CSV", df)
    add_activity("Sample dataset loaded", "The built-in sample dataset was loaded for testing.")

def smart_cleaning_ai(question: str, df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "Please upload a dataset first so I can analyze it."

    q = question.lower().strip()

    missing = missing_summary(df)
    missing_problem_cols = missing[missing["Missing Count"] > 0]
    duplicate_count = int(df.duplicated().sum())
    outlier_df = detect_outliers(df)
    inconsistent_cols = detect_inconsistent_categories(df)
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)

    if not q:
        return "Ask me something like: What should I clean first? Which columns have missing values? Are there outliers?"

    if "first" in q or "priority" in q or "clean" in q:
        steps = []

        if not missing_problem_cols.empty:
            steps.append("1. Start with missing values because they directly affect analysis and charts.")
        if duplicate_count > 0:
            steps.append(f"2. Check duplicates: I found {duplicate_count} duplicate row(s).")
        if inconsistent_cols:
            steps.append(f"3. Standardize categorical columns: {', '.join(inconsistent_cols)}.")
        if not outlier_df.empty:
            steps.append(f"4. Review outliers in: {', '.join(outlier_df['Column'].tolist())}.")
        if numeric_cols:
            steps.append("5. Apply scaling only if you plan to compare numeric columns or use ML models.")

        return "\n".join(steps) if steps else "Your dataset looks quite clean. You can move to visualization."

    if "missing" in q or "null" in q:
        if missing_problem_cols.empty:
            return "I do not see missing values in this dataset."

        top_missing = missing_problem_cols.sort_values("Missing %", ascending=False).head(5)
        lines = ["These columns have missing values:"]
        for _, row in top_missing.iterrows():
            lines.append(f"- {row['Column']}: {row['Missing Count']} missing ({row['Missing %']}%)")

        lines.append("\nRecommendation: use median for numeric columns, most frequent value for categorical columns, and drop columns only if the missing percentage is very high.")
        return "\n".join(lines)

    if "drop" in q and "missing" in q:
        if missing_problem_cols.empty:
            return "There are no missing values to drop."

        high_missing = missing_problem_cols[missing_problem_cols["Missing %"] >= 50]

        if high_missing.empty:
            return "I would not drop columns yet because no column has extremely high missing values. Filling missing values is safer."
        else:
            cols = ", ".join(high_missing["Column"].tolist())
            return f"You may consider dropping these columns because they have 50% or more missing values: {cols}."

    if "duplicate" in q:
        if duplicate_count == 0:
            return "I do not see full-row duplicates in this dataset."
        return f"I found {duplicate_count} full-row duplicate(s). You can review duplicate groups first, then remove them using keep first or keep last."

    if "outlier" in q:
        if outlier_df.empty:
            return "I do not see strong IQR-based outliers in numeric columns."

        lines = ["I found possible outliers in these columns:"]
        for _, row in outlier_df.iterrows():
            lines.append(f"- {row['Column']}: {row['Outliers']} outlier(s), expected range {row['Lower Bound']} to {row['Upper Bound']}")

        lines.append("\nRecommendation: cap/winsorize first if the values may be real, and remove rows only if they are clearly errors.")
        return "\n".join(lines)

    if "categor" in q or "text" in q or "standard" in q:
        if not cat_cols:
            return "I do not see categorical/text columns in this dataset."

        if inconsistent_cols:
            return f"These categorical columns may need standardization: {', '.join(inconsistent_cols)}. I recommend trimming spaces and using lower/title case."
        return f"Categorical columns found: {', '.join(cat_cols)}. They look okay, but you can still check rare categories and mapping."

    if "scale" in q or "normal" in q or "z-score" in q or "min-max" in q:
        if not numeric_cols:
            return "There are no numeric columns available for scaling."

        return f"You can scale these numeric columns: {', '.join(numeric_cols)}. Use min-max scaling for 0–1 range, and z-score if you want values centered around the mean."

    if "type" in q or "convert" in q or "datetime" in q or "numeric" in q:
        suggestions = []

        for col in df.columns:
            sample = df[col].dropna().astype(str).head(20)

            if sample.str.contains(r"[$₸€,]", regex=True).any():
                suggestions.append(f"- {col}: may be dirty numeric because it contains currency signs or commas.")

            parsed_dates = pd.to_datetime(sample, errors="coerce")
            if parsed_dates.notna().mean() > 0.6 and not pd.api.types.is_datetime64_any_dtype(df[col]):
                suggestions.append(f"- {col}: may be convertible to datetime.")

        if suggestions:
            return "Type conversion suggestions:\n" + "\n".join(suggestions)

        return "I do not see obvious type conversion problems, but you can manually check columns that should be numeric or datetime."

    if "validation" in q or "rule" in q:
        return "For validation, use three simple checks: numeric range checks, allowed category lists, and non-null constraints for important columns."

    return (
        "I can help with Cleaning & Prep questions. Try asking:\n"
        "- What should I clean first?\n"
        "- Which columns have missing values?\n"
        "- Are there duplicates?\n"
        "- Which columns have outliers?\n"
        "- Should I scale numeric columns?\n"
        "- What columns should I convert?"
    )

def filtered_preview(df: pd.DataFrame) -> pd.DataFrame:
    query = st.session_state.search_query.strip().lower()
    if not query:
        return df

    mask = pd.Series(False, index=df.index)
    for col in df.columns:
        mask = mask | df[col].astype(str).str.lower().str.contains(query, na=False)
    return df[mask]


def auto_clean_safe(df: pd.DataFrame) -> pd.DataFrame:
    new_df = df.copy()

    for col in new_df.columns:
        if new_df[col].isna().sum() > 0:
            if pd.api.types.is_numeric_dtype(new_df[col]):
                new_df[col] = new_df[col].fillna(new_df[col].median())
            else:
                mode = new_df[col].mode(dropna=True)
                if not mode.empty:
                    new_df[col] = new_df[col].fillna(mode.iloc[0])

    for col in new_df.select_dtypes(include=["object", "category"]).columns:
        new_df[col] = new_df[col].astype(str).str.strip()

    new_df = new_df.drop_duplicates()
    return new_df


def simulate_strategies(df: pd.DataFrame) -> pd.DataFrame:
    safe_df = auto_clean_safe(df)

    balanced_df = auto_clean_safe(df.copy())
    for col in balanced_df.select_dtypes(include=np.number).columns:
        low = balanced_df[col].quantile(0.01)
        high = balanced_df[col].quantile(0.99)
        balanced_df[col] = balanced_df[col].clip(low, high)

    aggressive_df = df.dropna().drop_duplicates()

    rows = [
        {
            "Strategy": "Safe only",
            "Quality": quality_score(safe_df),
            "Rows Lost": len(df) - len(safe_df),
            "Risk": "Low",
        },
        {
            "Strategy": "Balanced",
            "Quality": quality_score(balanced_df),
            "Rows Lost": len(df) - len(balanced_df),
            "Risk": "Medium",
        },
        {
            "Strategy": "Aggressive",
            "Quality": quality_score(aggressive_df),
            "Rows Lost": len(df) - len(aggressive_df),
            "Risk": "High",
        },
    ]

    return pd.DataFrame(rows)


def smart_missing_explanation(df: pd.DataFrame, col: str) -> str:
    missing_count = int(df[col].isna().sum())
    missing_percent = round(df[col].isna().mean() * 100, 2)

    if missing_count == 0:
        return f"{col} has no missing values."

    if pd.api.types.is_numeric_dtype(df[col]):
        outlier_info = detect_outliers(df[[col]])
        if not outlier_info.empty:
            return (
                f"This column has {missing_percent}% missing values. "
                f"Filling with median is safer than mean because the column also has possible outliers."
            )

        skew_value = pd.to_numeric(df[col], errors="coerce").skew()
        if abs(skew_value) > 1:
            return (
                f"This column has {missing_percent}% missing values. "
                f"Median is recommended because the distribution appears skewed."
            )

        return (
            f"This column has {missing_percent}% missing values. "
            f"Mean can be used for balanced numeric data, while median is more conservative."
        )

    return (
        f"This column has {missing_percent}% missing values. "
        f"For categorical data, filling with the most frequent value is safer than creating random labels."
    )


def smart_column_explanation(df: pd.DataFrame, col: str) -> str:
    missing_percent = round(df[col].isna().mean() * 100, 2)
    unique_count = df[col].nunique(dropna=True)

    if pd.api.types.is_numeric_dtype(df[col]):
        outlier_df = detect_outliers(df[[col]])
        outlier_text = "Possible outliers were detected." if not outlier_df.empty else "No strong IQR outliers were detected."
        return (
            f"{col} is numeric. It has {missing_percent}% missing values and {unique_count} unique values. "
            f"{outlier_text} Use median for missing values if the column is skewed or has outliers."
        )

    if col in detect_inconsistent_categories(df):
        return (
            f"{col} is a categorical/text column with inconsistent formatting. "
            f"Values may differ because of spacing or capitalization. Standardization is recommended."
        )

    return (
        f"{col} is a categorical/text column. It has {missing_percent}% missing values and {unique_count} unique values. "
        f"Check spelling, extra spaces, and mixed capitalization before analysis."
    )


def risk_label(action: str) -> str:
    action = action.lower()
    if any(w in action for w in ["drop", "delete", "remove rows", "outlier", "remove iqr", "drop column"]):
        return "Risky"
    if any(w in action for w in ["mean", "replace", "standardize", "normalize", "z-score", "cap", "convert"]):
        return "Review"
    return "Safe"


def risk_html(label: str) -> str:
    css = {
        "Safe": "badge-safe",
        "Review": "badge-review",
        "Risky": "badge-risky",
        t("safe"): "badge-safe",
        t("review"): "badge-review",
        t("risky"): "badge-risky",
    }.get(label, "badge-neutral")

    return f'<span class="{css}">{label}</span>'


def create_ai_recommendations(df: pd.DataFrame) -> List[Dict[str, str]]:
    suggestions = []

    total_missing = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    inconsistent = detect_inconsistent_categories(df)
    outlier_df = detect_outliers(df)

    if total_missing > 0:
        suggestions.append(
            {
                "title": "Handle missing values",
                "problem": f"{total_missing} missing values were detected.",
                "recommendation": "Fill numeric columns with median and categorical columns with mode.",
                "why": "Median protects numeric columns from outlier influence. Mode is suitable for frequent category replacement.",
                "action": "auto_missing",
                "risk": "Review",
                "confidence": "High",
                "order": 1,
            }
        )

    if duplicate_count > 0:
        suggestions.append(
            {
                "title": "Remove exact duplicates",
                "problem": f"{duplicate_count} duplicate rows were detected.",
                "recommendation": "Preview duplicates and remove exact duplicate rows.",
                "why": "Exact duplicates can overrepresent observations and affect summary statistics.",
                "action": "remove_duplicates",
                "risk": "Safe",
                "confidence": "High",
                "order": 2,
            }
        )

    if inconsistent:
        suggestions.append(
            {
                "title": "Standardize categorical values",
                "problem": f"Inconsistent category formatting was found in: {', '.join(inconsistent)}.",
                "recommendation": "Trim spaces and convert category text to a consistent case.",
                "why": "Values such as 'Almaty', 'almaty ', and 'ALMATY' should be counted as the same category.",
                "action": "standardize_categories",
                "risk": "Safe",
                "confidence": "High",
                "order": 3,
            }
        )

    if not outlier_df.empty:
        suggestions.append(
            {
                "title": "Review outliers",
                "problem": f"Possible outliers were detected in {len(outlier_df)} numeric column(s).",
                "recommendation": "Inspect outliers before removing or capping them.",
                "why": "Outliers may represent valid extreme cases. Removing them without review can damage analysis.",
                "action": "review_outliers",
                "risk": "Risky",
                "confidence": "Medium",
                "order": 4,
            }
        )

    if not suggestions:
        suggestions.append(
            {
                "title": "Dataset is ready for analysis",
                "problem": "No major quality problems were detected.",
                "recommendation": "Move to visualization or export.",
                "why": "The dataset has no urgent missing value, duplicate, category, or outlier issues.",
                "action": "none",
                "risk": "Safe",
                "confidence": "High",
                "order": 1,
            }
        )

    return sorted(suggestions, key=lambda x: x["order"])


def preview_ai_action(df: pd.DataFrame, action: str):
    new_df = df.copy()

    if action == "auto_missing":
        for col in new_df.columns:
            if new_df[col].isna().sum() > 0:
                if pd.api.types.is_numeric_dtype(new_df[col]):
                    new_df[col] = new_df[col].fillna(new_df[col].median())
                else:
                    mode = new_df[col].mode(dropna=True)
                    if not mode.empty:
                        new_df[col] = new_df[col].fillna(mode.iloc[0])
        return new_df, "AI recommendation: handled missing values", "Filled missing values using median/mode."

    if action == "remove_duplicates":
        new_df = new_df.drop_duplicates()
        return new_df, "AI recommendation: removed duplicates", f"Rows: {len(df)} to {len(new_df)}"

    if action == "standardize_categories":
        for col in detect_inconsistent_categories(new_df):
            new_df[col] = new_df[col].astype(str).str.strip().str.lower()
        return new_df, "AI recommendation: standardized categories", "Trimmed spaces and lowercased inconsistent category columns."

    return None, None, None


def suggest_visualizations(df: pd.DataFrame) -> List[Dict[str, str]]:
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    categorical_cols = list(df.select_dtypes(include=["object", "category"]).columns)
    suggestions = []

    if categorical_cols:
        suggestions.append(
            {
                "title": "Category frequency chart",
                "risk": "Safe",
                "text": f"Use a bar chart for {categorical_cols[0]} to compare category frequency.",
            }
        )

    if len(numeric_cols) >= 2:
        suggestions.append(
            {
                "title": "Relationship check",
                "risk": "Safe",
                "text": f"Use a scatter chart between {numeric_cols[0]} and {numeric_cols[1]} to check relationships and unusual values.",
            }
        )

    if numeric_cols:
        suggestions.append(
            {
                "title": "Distribution caution",
                "risk": "Review",
                "text": f"Use a line chart only if the row order of {numeric_cols[0]} has meaning, such as time or sequence.",
            }
        )

    if not suggestions:
        suggestions.append(
            {
                "title": "Limited chart recommendation",
                "risk": "Review",
                "text": "The dataset has limited numeric or categorical structure. Clean or convert columns first.",
            }
        )

    return suggestions


def next_step_text() -> str:
    df = st.session_state.df

    if df is None:
        return "Next step: upload a dataset or load the sample dataset."

    if not st.session_state.transformation_log:
        return "Next step: review data quality and inspect column-level issues."

    if quality_score(df) < 85:
        return "Next step: continue cleaning missing values, duplicates, categories, or outliers."

    if not st.session_state.last_report_generated:
        return "Next step: create visualizations and export a report."

    return "Workflow complete: the dataset has been prepared and a report was generated."


def preparation_checklist(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None:
        rows = [
            ["Missing values reviewed", False],
            ["Duplicates reviewed", False],
            ["Categories standardized", False],
            ["Outliers reviewed", False],
            ["Quality improved", False],
            ["Report generated", False],
        ]
    else:
        log_text = " ".join([x["operation"].lower() for x in st.session_state.transformation_log])
        initial_score = quality_score(st.session_state.original_df) if st.session_state.original_df is not None else quality_score(df)
        current_score = quality_score(df)

        rows = [
            ["Missing values reviewed", "missing" in log_text or int(df.isna().sum().sum()) == 0],
            ["Duplicates reviewed", "duplicate" in log_text or int(df.duplicated().sum()) == 0],
            ["Categories standardized", "categor" in log_text or len(detect_inconsistent_categories(df)) == 0],
            ["Outliers reviewed", "outlier" in log_text or detect_outliers(df).empty],
            ["Quality improved", current_score >= initial_score],
            ["Report generated", st.session_state.last_report_generated],
        ]

    return pd.DataFrame(rows, columns=["Checklist item", "Completed"])


def generate_json_report() -> Dict:
    df = st.session_state.df
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": st.session_state.user_name,
        "workspace": st.session_state.workspace_name,
        "file_name": st.session_state.file_name,
        "file_type": st.session_state.file_type,
        "final_shape": list(df.shape) if df is not None else None,
        "quality_score": quality_score(df) if df is not None else None,
        "quality_breakdown": quality_breakdown(df),
        "dataset_readiness": dataset_readiness(df),
        "missing_values": int(df.isna().sum().sum()) if df is not None else None,
        "duplicate_rows": int(df.duplicated().sum()) if df is not None else None,
        "issues_found": create_ai_recommendations(df) if df is not None else [],
        "transformations": st.session_state.transformation_log,
        "recent_activity": st.session_state.activity,
    }


def generate_html_report() -> str:
    report = generate_json_report()
    df = st.session_state.df
    table_preview = df.head(25).to_html(index=False) if df is not None else ""

    issue_items = "".join(
        [
            f"<li><b>{i['title']}</b>: {i['problem']} Recommendation: {i['recommendation']}</li>"
            for i in report["issues_found"]
        ]
    )

    return f"""
<html>
<head>
<meta charset="UTF-8">
<title>AI-Assisted Data Wrangler Report</title>
<style>
body {{ font-family: Arial, sans-serif; padding: 36px; color: #111827; }}
h1 {{ color: #0F766E; }}
.card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
th, td {{ border: 1px solid #E5E7EB; padding: 8px; text-align: left; }}
th {{ background: #ECFDF5; }}
pre {{ background: #F3F4F6; padding: 14px; border-radius: 10px; white-space: pre-wrap; }}
</style>
</head>
<body>
<h1>AI-Assisted Data Wrangler Report</h1>
<div class="card">
<p><b>Generated:</b> {report["generated_at"]}</p>
<p><b>User:</b> {report["user"]}</p>
<p><b>Workspace:</b> {report["workspace"]}</p>
<p><b>File:</b> {report["file_name"]}</p>
<p><b>File Type:</b> {report["file_type"]}</p>
<p><b>Final Shape:</b> {report["final_shape"]}</p>
<p><b>Final Quality Score:</b> {report["quality_score"]}/100</p>
<p><b>Dataset Readiness:</b> {report["dataset_readiness"]}</p>
</div>
<h2>Problems Identified</h2>
<ul>{issue_items}</ul>
<h2>Quality Breakdown</h2>
<pre>{json.dumps(report["quality_breakdown"], indent=2, ensure_ascii=False)}</pre>
<h2>Cleaning Steps</h2>
<pre>{json.dumps(report["transformations"], indent=2, ensure_ascii=False)}</pre>
<h2>Recent Activity</h2>
<pre>{json.dumps(report["recent_activity"], indent=2, ensure_ascii=False)}</pre>
<h2>Data Preview</h2>
{table_preview}
<p style="margin-top:24px;font-size:12px;color:#6B7280;">
To save this as PDF, open this HTML file in a browser and choose Print > Save as PDF.
</p>
</body>
</html>
"""


def render_title(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def render_metric(title: str, value, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-title">{title}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def workflow_progress() -> Tuple[int, str]:
    df = st.session_state.df
    if df is None:
        return 0, "Upload data"
    if df is not None and not st.session_state.transformation_log:
        return 25, "Check quality"
    if st.session_state.transformation_log and quality_score(df) < 85:
        return 55, "Clean"
    if df is not None and quality_score(df) >= 85 and not st.session_state.last_report_generated:
        return 75, "Visualize"
    if st.session_state.last_report_generated:
        return 100, "Export"
    return 75, "Visualize"


def render_workflow() -> None:
    progress, current = workflow_progress()
    st.markdown(f'<div class="section-title">{t("guided_workflow")}</div>', unsafe_allow_html=True)
    st.caption("Upload data -> Check quality -> Clean -> Visualize -> Export")
    st.progress(progress / 100)

    steps = [
        ("Upload data", 0),
        ("Check quality", 25),
        ("Clean", 50),
        ("Visualize", 75),
        ("Export", 100),
    ]

    cols = st.columns(5)
    for col, (label, value) in zip(cols, steps):
        if progress >= value and progress != 0:
            css = "workflow-step workflow-done"
            status = "Completed"
        elif label == current:
            css = "workflow-step workflow-current"
            status = "Current"
        else:
            css = "workflow-step workflow-locked"
            status = "Pending"

        with col:
            st.markdown(
                f"""
                <div class="{css}">
                    <div>{label}</div>
                    <div class="small-muted">{status}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"""
        <div class="info-box" style="margin-top:14px;">
            <b>{next_step_text()}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, show_buttons: bool = True, key_prefix: str = "empty") -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <h3>{title}</h3>
            <p class="small-muted">{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_buttons:
        c1, c2, c3 = st.columns([1, 1, 2])

        with c1:
            if st.button(t("go_upload"), key=f"{key_prefix}_go_upload"):
                set_page("upload")
                st.rerun()

        with c2:
            if st.button(t("use_sample"), key=f"{key_prefix}_use_sample"):
                create_sample_dataset()
                st.rerun()

def require_data(key_prefix: str = "require_data") -> bool:
    if st.session_state.df is None:
        render_empty_state(
            t("no_dataset"),
            t("no_dataset_text"),
            key_prefix=key_prefix
        )
        return False
    return True


def render_quality_breakdown(df: pd.DataFrame) -> None:
    b = quality_breakdown(df)
    rows = [
        ("Missing values penalty", b["missing_penalty"]),
        ("Duplicate rows penalty", b["duplicate_penalty"]),
        ("Category inconsistency penalty", b["inconsistency_penalty"]),
        ("Outlier penalty", b["outlier_penalty"]),
    ]
    for label, value in rows:
        st.markdown(
            f"""
            <div class="quality-row">
                <span>{label}</span>
                <b>{value}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )# =========================================================
# LOGIN
# =========================================================
if not st.session_state.logged_in:
    col1, col2, col3 = st.columns([1, 1.05, 1])

    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="card">
                <h2 style="margin-bottom:4px;">AI-Assisted Data Wrangler</h2>
                <p class="small-muted">Sign in to continue to your data workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        name = st.text_input("Name", value="Togzhan")
        email = st.text_input("Email", value="togzhan@example.com")
        password = st.text_input("Password", type="password", value="12345")

        if st.button("Log in", use_container_width=True):
            if name.strip() and email.strip() and password.strip():
                st.session_state.user_name = name.strip()
                st.session_state.user_email = email.strip()
                st.session_state.logged_in = True
                add_activity("Logged in", "User entered the workspace.")
                st.rerun()
            else:
                st.error("Please fill in all fields.")

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div style="display:flex;align-items:center;gap:12px;">
            <div class="brand-mark"></div>
            <div class="brand-title">AI-Assisted<br>Data Wrangler</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for group in ["WORKSPACE", "TOOLS", "ACCOUNT"]:
    st.sidebar.markdown(f'<div class="group-title">{group}</div>', unsafe_allow_html=True)

    for page_id in PAGE_ORDER:
        meta = PAGE_META[page_id]
        if meta["group"] == group:
            label = t(page_id)
            if st.session_state.current_page == page_id:
                st.sidebar.markdown(f'<div class="active-nav">{label}</div>', unsafe_allow_html=True)
            else:
                if st.sidebar.button(label, key=f"nav_{page_id}", use_container_width=True):
                    set_page(page_id)
                    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(f"Signed in as {st.session_state.user_name}")

if st.sidebar.button("Log out", use_container_width=True):
    st.session_state.logged_in = False
    st.rerun()


# =========================================================
# TOP BAR
# =========================================================
top1, top2, top3, top4, top5 = st.columns([3.4, 1.1, 1.2, 1.2, 1.5])

with top1:
    st.text_input(
        "Search",
        placeholder="Search inside data preview, projects, datasets...",
        key="search_query",
        label_visibility="collapsed",
        help="Use this to filter rows in the data preview.",
    )

with top2:
    selected_language = st.selectbox(
        "Language",
        list(LANGUAGES.keys()),
        index=list(LANGUAGES.keys()).index(st.session_state.language),
        format_func=lambda x: LANGUAGES[x],
        label_visibility="collapsed",
    )
    if selected_language != st.session_state.language:
        st.session_state.language = selected_language
        add_activity("Language changed", f"Language changed to {LANGUAGES[selected_language]}.")
        st.rerun()

with top3:
    selected_theme = st.selectbox(
        "Theme",
        list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state.theme),
        label_visibility="collapsed",
        help="Change the visual mode of the app.",
    )
    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        add_activity("Theme changed", f"Theme changed to {selected_theme}.")
        st.rerun()

with top4:
    selected_font = st.selectbox(
        "Font",
        list(FONTS.keys()),
        index=list(FONTS.keys()).index(st.session_state.font),
        label_visibility="collapsed",
        help="Change the app font style.",
    )
    if selected_font != st.session_state.font:
        st.session_state.font = selected_font
        add_activity("Font changed", f"Font changed to {selected_font}.")
        st.rerun()

with top5:
    if st.button(f"{st.session_state.user_name}", use_container_width=True):
        set_page("settings")
        st.rerun()


# =========================================================
# PAGES
# =========================================================
page = st.session_state.current_page


# ---------------- DASHBOARD ----------------
if page == "dashboard":
    render_title(f"{t('welcome')}, {st.session_state.user_name}", t("workspace_subtitle"))

    df = st.session_state.df
    project_count = len(st.session_state.projects)
    dataset_count = len(st.session_state.recent_uploads)
    report_count = len(st.session_state.reports)
    current_quality = f"{quality_score(df)}/100" if df is not None else "No dataset"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric(t("projects_metric"), project_count, t("active_projects"))
    with c2:
        render_metric(t("datasets_metric"), dataset_count, t("uploaded_datasets"))
    with c3:
        render_metric(t("reports_metric"), report_count, t("generated_reports"))
    with c4:
        render_metric(t("quality_metric"), current_quality, t("current_dataset"))

    render_workflow()

    left, right = st.columns([1.18, 0.82])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{t("insights")}</div>', unsafe_allow_html=True)

        if df is None:
            st.write("No dataset has been loaded yet. Once data is available, this panel will summarize quality issues and recommend the next step.")
            st.markdown(
                """
                <div class="info-box">
                    <b>Recommended next step:</b> Upload a dataset or use the sample dataset.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            suggestions = create_ai_recommendations(df)
            readiness = dataset_readiness(df)
            st.write(f"Dataset readiness: **{readiness}**")
            st.write(f"The current dataset contains {len([s for s in suggestions if s['action'] != 'none'])} issue group(s).")

            for s in suggestions[:4]:
                st.markdown(
                    f"""
                    <div style="padding:10px 0;border-bottom:1px solid {THEMES[st.session_state.theme]["border"]};">
                        <b>{s["title"]}</b> {risk_html(s["risk"])}<br>
                        <span class="small-muted">{s["recommendation"]}</span><br>
                        <span class="small-muted">Confidence: {s.get("confidence", "Medium")}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{t("quick_actions")}</div>', unsafe_allow_html=True)

        q1, q2 = st.columns([1, 1.15])

        with q1:
            st.markdown(
                f"""
                <div class="empty-state" style="padding:28px;">
                    <h3>{t("upload_dataset")}</h3>
                    <p class="small-muted">Supported formats: CSV, Excel, JSON.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(t("go_upload"), use_container_width=True, help="Upload CSV, XLSX, or JSON."):
                set_page("upload")
                st.rerun()

            if st.button(t("use_sample"), use_container_width=True, help="Load a built-in messy dataset for testing."):
                create_sample_dataset()
                st.rerun()

        with q2:
            if st.button(t("cleaning"), use_container_width=True):
                set_page("cleaning")
                st.rerun()
            st.caption(t("clean_prepare"))

            if st.button(t("visualization"), use_container_width=True):
                set_page("visualization")
                st.rerun()
            st.caption(t("create_charts"))

            if st.button(t("export"), use_container_width=True):
                set_page("export")
                st.rerun()
            st.caption(t("download_results"))

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{t("quality_progress")}</div>', unsafe_allow_html=True)

        if df is None:
            st.write("No quality score available yet.")
        else:
            initial = quality_score(st.session_state.original_df) if st.session_state.original_df is not None else quality_score(df)
            current = quality_score(df)
            improvement = round(current - initial, 1)

            c_before, c_mid, c_after = st.columns(3)
            c_before.metric("Before", f"{initial}/100")
            c_mid.metric("Change", improvement)
            c_after.metric("Current", f"{current}/100")

            render_quality_breakdown(df)

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{t("recent_activity")}</div>', unsafe_allow_html=True)

        if st.session_state.activity:
            for item in st.session_state.activity[:7]:
                st.markdown(
                    f"""
                    <div class="activity-item">
                        <b>{item["title"]}</b><br>
                        <span class="small-muted">{item["description"]}</span><br>
                        <span class="small-muted">{item["time"]}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.write(t("no_activity"))

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{t("recent_datasets")}</div>', unsafe_allow_html=True)

    if st.session_state.recent_uploads:
        st.dataframe(pd.DataFrame(st.session_state.recent_uploads), use_container_width=True, hide_index=True)
    else:
        st.write(t("no_recent"))

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- PROJECTS ----------------
elif page == "projects":
    render_title(t("projects"), "Projects created in this session.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        project_name = st.text_input("New project name", placeholder="Example: Customer data preparation")
    with col_b:
        st.write("")
        st.write("")
        if st.button("Create project", use_container_width=True):
            if project_name.strip():
                add_project(project_name.strip())
                st.success("Project created.")
                st.rerun()
            else:
                st.warning("Enter a project name first.")

    if st.session_state.projects:
        st.dataframe(pd.DataFrame(st.session_state.projects), use_container_width=True, hide_index=True)
    else:
        render_empty_state("No projects yet", "Create a project after uploading or preparing a dataset.", show_buttons=False)

# ---------------- DATASETS ----------------
elif page == "datasets":
    render_title(t("datasets"), "View datasets uploaded during this session.")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Recent Datasets</div>', unsafe_allow_html=True)

    if st.session_state.recent_uploads:
        st.dataframe(
            pd.DataFrame(st.session_state.recent_uploads),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No datasets uploaded yet. Upload a file or use the sample dataset to start.")

        col1, col2, col3 = st.columns([1, 1, 3])

        with col1:
            if st.button("Go to Upload", key="datasets_only_go_upload", use_container_width=True):
                set_page("upload")
                st.rerun()

        with col2:
            if st.button("Use Sample Dataset", key="datasets_only_use_sample", use_container_width=True):
                create_sample_dataset()
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- UPLOAD ----------------
elif page == "upload":
    render_title(t("upload"), "Upload your file, connect Google Sheets, and review quality indicators.")

    c1, c2 = st.columns([2, 1])

    with c1:
        uploaded_file = st.file_uploader(
            "Upload CSV, Excel, or JSON",
            type=["csv", "xlsx", "json"],
            help="Supported formats: CSV, XLSX, JSON.",
            key="main_file_uploader",
        )

        if uploaded_file is not None:
            df_loaded, file_type, error = load_file(uploaded_file)

            if error:
                st.error(f"Could not load file: {error}")
            else:
                st.session_state.df = df_loaded.copy(deep=True)
                st.session_state.original_df = df_loaded.copy(deep=True)
                st.session_state.before_df = None
                st.session_state.file_name = uploaded_file.name
                st.session_state.file_type = file_type
                st.session_state.history_stack = []
                st.session_state.transformation_log = []
                st.session_state.pending_preview = None
                st.session_state.experiment_previews = []
                st.session_state.last_report_generated = False

                add_recent_upload(uploaded_file.name, file_type, df_loaded)
                add_activity("Dataset uploaded", f"{uploaded_file.name} loaded successfully.")
                st.success(f"Loaded successfully: {uploaded_file.name}")

        st.markdown("---")
        st.markdown("### Load from Google Sheets")
        st.info("Make sure your Google Sheet is set to: Anyone with the link can view.")

        gs_url = st.text_input(
            "Paste Google Sheets link",
            placeholder="https://docs.google.com/spreadsheets/d/...",
            key="gsheet_url",
        )

        if st.button("Load Google Sheet", key="load_gsheet_btn", use_container_width=True):
            if gs_url.strip():
                df_loaded, error = load_google_sheet(gs_url)

                if error:
                    st.error(f"Could not load Google Sheet: {error}")
                else:
                    st.session_state.df = df_loaded.copy(deep=True)
                    st.session_state.original_df = df_loaded.copy(deep=True)
                    st.session_state.before_df = None
                    st.session_state.file_name = "Google_Sheet_Data"
                    st.session_state.file_type = "Google Sheets"
                    st.session_state.history_stack = []
                    st.session_state.transformation_log = []
                    st.session_state.pending_preview = None
                    st.session_state.experiment_previews = []
                    st.session_state.last_report_generated = False

                    add_recent_upload("Google Sheet", "Google Sheets", df_loaded)
                    add_activity("Google Sheet loaded", "Dataset loaded from Google Sheets.")

                    st.success("Google Sheet loaded successfully!")
                    st.rerun()
            else:
                st.warning("Please paste a Google Sheets link first.")

    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Test mode</div>', unsafe_allow_html=True)
        st.write("Use a built-in messy dataset to test the full workflow without uploading a file.")

        if st.button(t("use_sample"), use_container_width=True, key="upload_use_sample_btn"):
            create_sample_dataset()
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.df is not None:
        df = st.session_state.df

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows", df.shape[0])
        c2.metric("Columns", df.shape[1])
        c3.metric("Missing values", int(df.isna().sum().sum()))
        c4.metric("Duplicates", int(df.duplicated().sum()))
        c5.metric("Quality", f"{quality_score(df)}/100")

        st.markdown('<div class="section-title">Smart quality explanations</div>', unsafe_allow_html=True)

        missing_cols = missing_summary(df)
        missing_cols = missing_cols[missing_cols["Missing Count"] > 0]["Column"].tolist()

        if missing_cols:
            for col in missing_cols[:5]:
                st.info(smart_missing_explanation(df, col))
        else:
            st.success("No missing values detected.")

        tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Missing values", "Duplicates", "Outliers"])

        with tab1:
            st.dataframe(filtered_preview(df).head(150), use_container_width=True)

        with tab2:
            st.dataframe(missing_summary(df), use_container_width=True, hide_index=True)

        with tab3:
            dup_count, dup_percent = duplicate_summary(df)
            st.write(f"Duplicate rows: {dup_count} ({dup_percent}%)")

            if dup_count > 0:
                st.dataframe(df[df.duplicated(keep=False)].head(80), use_container_width=True)
            else:
                st.success("No duplicates detected.")

        with tab4:
            outlier_df = detect_outliers(df)

            if outlier_df.empty:
                st.success("No clear IQR outliers detected.")
            else:
                st.warning("Outliers may be valid extreme cases. Review them before deleting.")
                st.dataframe(outlier_df, use_container_width=True, hide_index=True)

# ---------------- CLEANING ----------------
elif page == "cleaning":
    render_title(
        "Cleaning & Preparation",
        "Choose a cleaning option, review the preview, then apply changes safely."
    )

    if require_data(key_prefix="cleaning_page"):
        df = st.session_state.df

        # =====================================================
        # CLEANING STEP SETUP
        # =====================================================
        cleaning_steps = [
            "missing",
            "duplicates",
            "types",
            "categorical",
            "numeric",
            "scaling",
            "columns",
            "validation",
            "log",
        ]

        step_labels = {
            "missing": "4.1 Missing Values",
            "duplicates": "4.2 Duplicates",
            "types": "4.3 Data Types & Parsing",
            "categorical": "4.4 Categorical Data Tools",
            "numeric": "4.5 Numeric Cleaning",
            "scaling": "4.6 Normalization / Scaling",
            "columns": "4.7 Column Operations",
            "validation": "4.8 Data Validation Rules",
            "log": "Transformation Log",
        }

        step_descriptions = {
            "missing": "Handle null values using drop, fill, mean, median, mode, forward fill, or backward fill.",
            "duplicates": "Detect full-row duplicates or duplicates by selected key columns.",
            "types": "Convert columns to numeric, categorical, datetime, or clean dirty numeric strings.",
            "categorical": "Standardize text, map values, group rare categories, and apply one-hot encoding.",
            "numeric": "Detect outliers, cap values, remove outlier rows, or keep them.",
            "scaling": "Apply min-max scaling or z-score standardization with before/after stats.",
            "columns": "Rename columns, drop columns, create formula columns, or bin numeric columns.",
            "validation": "Create validation rules and export rows that violate those rules.",
            "log": "Review all transformations and undo/reset if needed.",
        }

        if "cleaning_step" not in st.session_state:
            st.session_state.cleaning_step = None

        # =====================================================
        # TOP STATUS CARD
        # =====================================================
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Current Dataset Status</div>', unsafe_allow_html=True)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows", df.shape[0])
        m2.metric("Columns", df.shape[1])
        m3.metric("Missing cells", int(df.isna().sum().sum()))
        m4.metric("Duplicates", int(df.duplicated().sum()))
        m5.metric("Quality", f"{quality_score(df)}/100")

        a1, a2, a3 = st.columns([1, 1, 3])

        with a1:
            if st.button("Undo last step", key="clean_full_undo", use_container_width=True):
                if undo_last():
                    st.success("Last step undone.")
                    st.rerun()
                else:
                    st.warning("Nothing to undo.")

        with a2:
            if st.button("Reset all", key="clean_full_reset", use_container_width=True):
                if st.session_state.original_df is not None:
                    st.session_state.df = st.session_state.original_df.copy(deep=True)
                    st.session_state.history_stack = []
                    st.session_state.transformation_log = []
                    st.session_state.before_df = None
                    st.session_state.cleaning_step = None
                    add_activity("Dataset reset", "All transformations were removed.")
                    st.success("Dataset reset successfully.")
                    st.rerun()
                else:
                    st.warning("No original dataset found.")

        with a3:
            progress_value = min(len(st.session_state.transformation_log), 8) / 8
            st.progress(progress_value)
            st.caption(f"{len(st.session_state.transformation_log)} transformation step(s) applied.")

        st.markdown("</div>", unsafe_allow_html=True)

        # =====================================================
        # MAIN OPTION BOXES
        # =====================================================
        if st.session_state.cleaning_step is None:
            st.markdown("### Cleaning & Prep Options")

            st.write(
                "Open one section at a time. Each section includes safe actions, before/after previews, and clear apply buttons."
            )

            row1 = st.columns(4)
            row2 = st.columns(4)
            all_cards = row1 + row2

            visible_steps = cleaning_steps[:8]

            for i, step_name in enumerate(visible_steps):
                with all_cards[i]:
                    st.markdown(
                        f"""
                        <div class="card-tight" style="min-height:170px;">
                            <h4>{step_labels[step_name]}</h4>
                            <p class="small-muted">{step_descriptions[step_name]}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if st.button("Open", key=f"open_clean_box_{step_name}", use_container_width=True):
                        st.session_state.cleaning_step = step_name
                        st.rerun()

            st.markdown("---")

            c1, c2 = st.columns([2, 1])

            with c1:
                st.markdown("### Dataset Preview")
                st.dataframe(df.head(30), use_container_width=True)

            with c2:
                st.markdown("### Quick Summary")
                st.write(f"**File:** {st.session_state.file_name}")
                st.write(f"**Type:** {st.session_state.file_type}")
                st.write(f"**Readiness:** {dataset_readiness(df)}")

                if st.button("View Transformation Log", key="open_log_from_clean_home", use_container_width=True):
                    st.session_state.cleaning_step = "log"
                    st.rerun()

        # =====================================================
        # INDIVIDUAL SECTION VIEW
        # =====================================================
        else:
            step = st.session_state.cleaning_step
            current_index = cleaning_steps.index(step)

            nav1, nav2, nav3, nav4 = st.columns([1, 1, 1, 4])

            with nav1:
                if st.button("← All options", key="clean_back_options", use_container_width=True):
                    st.session_state.cleaning_step = None
                    st.rerun()

            with nav2:
                if current_index > 0:
                    if st.button("← Previous", key="clean_prev_step", use_container_width=True):
                        st.session_state.cleaning_step = cleaning_steps[current_index - 1]
                        st.rerun()

            with nav3:
                if current_index < len(cleaning_steps) - 1:
                    if st.button("Next →", key="clean_next_step", use_container_width=True):
                        st.session_state.cleaning_step = cleaning_steps[current_index + 1]
                        st.rerun()

            st.markdown(
                f"""
                <div class="card">
                    <h2>{step_labels[step]}</h2>
                    <p class="small-muted">{step_descriptions[step]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # =====================================================
            # 4.1 MISSING VALUES
            # =====================================================
            if step == "missing":
                st.subheader("Missing Value Summary")
                st.dataframe(missing_summary(df), use_container_width=True, hide_index=True)

                missing_cols = df.columns[df.isna().any()].tolist()

                if not missing_cols:
                    st.success("No missing values found.")
                else:
                    selected_cols = st.multiselect(
                        "Select columns to handle missing values",
                        missing_cols,
                        default=missing_cols[:1],
                        key="clean_missing_selected_cols",
                    )

                    action = st.selectbox(
                        "Choose missing value action",
                        [
                            "Drop rows with missing values in selected columns",
                            "Drop columns above missing threshold",
                            "Replace with constant value",
                            "Replace numeric with mean",
                            "Replace numeric with median",
                            "Replace with mode / most frequent",
                            "Forward fill",
                            "Backward fill",
                        ],
                        key="clean_missing_action",
                    )

                    threshold = 50
                    constant_value = None

                    if action == "Drop columns above missing threshold":
                        threshold = st.slider(
                            "Drop columns where missing % is above",
                            min_value=1,
                            max_value=100,
                            value=50,
                            key="clean_missing_threshold",
                        )

                    if action == "Replace with constant value":
                        constant_value = st.text_input(
                            "Constant replacement value",
                            value="Unknown",
                            key="clean_missing_constant",
                        )

                    if selected_cols:
                        preview_df = df.copy(deep=True)
                        affected_cols = selected_cols.copy()
                        rows_before = len(df)
                        cols_before = df.shape[1]

                        try:
                            if action == "Drop rows with missing values in selected columns":
                                preview_df = preview_df.dropna(subset=selected_cols)

                            elif action == "Drop columns above missing threshold":
                                miss_pct = preview_df.isna().mean() * 100
                                affected_cols = miss_pct[miss_pct > threshold].index.tolist()
                                preview_df = preview_df.drop(columns=affected_cols)

                            elif action == "Replace with constant value":
                                preview_df[selected_cols] = preview_df[selected_cols].fillna(constant_value)

                            elif action == "Replace numeric with mean":
                                for col in selected_cols:
                                    if pd.api.types.is_numeric_dtype(preview_df[col]):
                                        preview_df[col] = preview_df[col].fillna(preview_df[col].mean())
                                    else:
                                        st.warning(f"{col} skipped because it is not numeric.")

                            elif action == "Replace numeric with median":
                                for col in selected_cols:
                                    if pd.api.types.is_numeric_dtype(preview_df[col]):
                                        preview_df[col] = preview_df[col].fillna(preview_df[col].median())
                                    else:
                                        st.warning(f"{col} skipped because it is not numeric.")

                            elif action == "Replace with mode / most frequent":
                                for col in selected_cols:
                                    mode_value = preview_df[col].mode(dropna=True)
                                    if not mode_value.empty:
                                        preview_df[col] = preview_df[col].fillna(mode_value.iloc[0])

                            elif action == "Forward fill":
                                preview_df[selected_cols] = preview_df[selected_cols].ffill()

                            elif action == "Backward fill":
                                preview_df[selected_cols] = preview_df[selected_cols].bfill()

                            rows_after = len(preview_df)
                            cols_after = preview_df.shape[1]

                            st.markdown("### Before / After Preview")

                            p1, p2, p3 = st.columns(3)
                            p1.metric("Rows before", rows_before)
                            p2.metric("Rows after", rows_after, delta=rows_after - rows_before)
                            p3.metric("Columns after", cols_after, delta=cols_after - cols_before)

                            st.dataframe(preview_df.head(30), use_container_width=True)

                            if st.button("Apply missing value action", key="apply_missing_values",
                                         use_container_width=True):
                                apply_change(
                                    preview_df,
                                    "Missing value handling",
                                    {"action": action, "columns": selected_cols},
                                    f"Rows: {rows_before} → {rows_after}, Columns: {cols_before} → {cols_after}",
                                )
                                st.success("Missing values handled successfully.")
                                st.rerun()

                        except Exception as e:
                            st.error(f"Error processing missing values: {e}")

                # =====================================================
                # 4.2 DUPLICATES
                # =====================================================
                # =====================================================
            elif step == "duplicates":
                st.subheader("Duplicate Detection")

                full_dup = df.duplicated().sum()
                st.metric("Full-row duplicates", full_dup)

                subset_cols = st.multiselect(
                    "Optional: detect duplicates by selected columns",
                    df.columns.tolist(),
                    key="dup_subset_cols",
                )

                if subset_cols:
                    dup_df = df[df.duplicated(subset=subset_cols, keep=False)]
                else:
                    dup_df = df[df.duplicated(keep=False)]

                if not dup_df.empty:
                    st.dataframe(dup_df.head(100), use_container_width=True)
                else:
                    st.success("No duplicates found.")

                keep_option = st.selectbox("Keep option", ["first", "last"], key="dup_keep")

                if st.button("Remove duplicates", key="remove_duplicates", use_container_width=True):
                    new_df = df.drop_duplicates(
                        subset=subset_cols if subset_cols else None,
                        keep=keep_option
                    )

                    apply_change(
                        new_df,
                        "Remove duplicates",
                        {"subset": subset_cols, "keep": keep_option},
                        f"Removed {len(df) - len(new_df)} duplicate rows",
                    )

                    st.success("Duplicates removed.")
                    st.rerun()

            # =====================================================
            # 4.3 DATA TYPES & PARSING
            # =====================================================
            elif step == "types":
                st.subheader("Data Types & Parsing")

                col = st.selectbox("Select column", df.columns, key="dtype_col")

                conversion = st.selectbox(
                    "Convert to",
                    ["Numeric", "Categorical", "Datetime", "Clean numeric strings"],
                    key="dtype_convert",
                )

                preview_df = df.copy()

                try:
                    if conversion == "Numeric":
                        preview_df[col] = pd.to_numeric(preview_df[col], errors="coerce")

                    elif conversion == "Categorical":
                        preview_df[col] = preview_df[col].astype("category")

                    elif conversion == "Datetime":
                        preview_df[col] = pd.to_datetime(preview_df[col], errors="coerce")

                    elif conversion == "Clean numeric strings":
                        preview_df[col] = (
                            preview_df[col]
                            .astype(str)
                            .str.replace(",", "", regex=False)
                            .str.replace("$", "", regex=False)
                        )
                        preview_df[col] = pd.to_numeric(preview_df[col], errors="coerce")

                    st.dataframe(
                        pd.DataFrame({
                            "Before": df[col].head(20),
                            "After": preview_df[col].head(20)
                        }),
                        use_container_width=True
                    )

                    if st.button("Apply type conversion", key="apply_dtype"):
                        apply_change(
                            preview_df,
                            "Type conversion",
                            {"column": col, "type": conversion},
                            f"{col} converted to {conversion}",
                        )
                        st.success("Conversion applied.")
                        st.rerun()

                except Exception as e:
                    st.error(f"Type conversion failed: {e}")

            # =====================================================
            # 4.4 CATEGORICAL DATA TOOLS
            # =====================================================
            elif step == "categorical":
                cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)

                if not cat_cols:
                    st.info("No categorical or text columns found in this dataset.")
                else:
                    col = st.selectbox("Select a categorical column", cat_cols, key="cat_col_select")

                    cat_action = st.selectbox(
                        "Choose action",
                        [
                            "Trim whitespace & fix case",
                            "Map / replace values",
                            "Group rare categories",
                            "One-hot encoding",
                            "View value counts",
                        ],
                        key="cat_action_select",
                    )

                    preview_df = df.copy()

                    try:
                        if cat_action == "Trim whitespace & fix case":
                            case_mode = st.selectbox(
                                "Case mode",
                                ["lowercase", "UPPERCASE", "Title Case", "Strip only"],
                                key="cat_case_mode",
                            )
                            if case_mode == "lowercase":
                                preview_df[col] = preview_df[col].astype(str).str.strip().str.lower()
                            elif case_mode == "UPPERCASE":
                                preview_df[col] = preview_df[col].astype(str).str.strip().str.upper()
                            elif case_mode == "Title Case":
                                preview_df[col] = preview_df[col].astype(str).str.strip().str.title()
                            else:
                                preview_df[col] = preview_df[col].astype(str).str.strip()

                            st.dataframe(
                                pd.DataFrame({"Before": df[col].head(20), "After": preview_df[col].head(20)}),
                                use_container_width=True,
                            )

                            if st.button("Apply", key="cat_apply_case"):
                                apply_change(preview_df, "Categorical standardize", {"column": col, "mode": case_mode}, f"{col}: standardized text ({case_mode})")
                                st.success("Applied.")
                                st.rerun()

                        elif cat_action == "Map / replace values":
                            unique_vals = df[col].dropna().unique().tolist()
                            st.write("Enter replacement values for each unique value (leave blank to keep original):")
                            mapping = {}
                            for v in unique_vals[:20]:
                                new_val = st.text_input(f"  '{v}' →", value=str(v), key=f"cat_map_{col}_{v}")
                                if new_val.strip() != str(v):
                                    mapping[v] = new_val.strip()

                            if mapping:
                                preview_df[col] = preview_df[col].replace(mapping)
                                st.dataframe(
                                    pd.DataFrame({"Before": df[col].head(20), "After": preview_df[col].head(20)}),
                                    use_container_width=True,
                                )
                                if st.button("Apply mapping", key="cat_apply_map"):
                                    apply_change(preview_df, "Value mapping", {"column": col, "mapping": str(mapping)}, f"{col}: value mapping applied")
                                    st.success("Applied.")
                                    st.rerun()
                            else:
                                st.info("Change at least one value to enable the preview and apply.")

                        elif cat_action == "Group rare categories":
                            threshold_pct = st.slider("Group categories with frequency below (%)", 1, 20, 5, key="cat_rare_threshold")
                            label = st.text_input("Replace rare categories with", value="Other", key="cat_rare_label")
                            counts = df[col].value_counts(normalize=True) * 100
                            rare_vals = counts[counts < threshold_pct].index.tolist()
                            st.write(f"**{len(rare_vals)} rare categories** will be replaced with '{label}':")
                            st.write(rare_vals[:30])
                            if rare_vals:
                                preview_df[col] = preview_df[col].replace({v: label for v in rare_vals})
                                st.dataframe(
                                    pd.DataFrame({"Before": df[col].head(20), "After": preview_df[col].head(20)}),
                                    use_container_width=True,
                                )
                                if st.button("Apply grouping", key="cat_apply_rare"):
                                    apply_change(preview_df, "Group rare categories", {"column": col, "threshold": threshold_pct, "label": label}, f"{col}: {len(rare_vals)} rare categories grouped as '{label}'")
                                    st.success("Applied.")
                                    st.rerun()

                        elif cat_action == "One-hot encoding":
                            n_unique = df[col].nunique()
                            st.write(f"This will create **{n_unique} new columns** (one per category) and drop the original column.")
                            if n_unique > 30:
                                st.warning(f"High cardinality: {n_unique} unique values. Consider grouping rare categories first.")
                            preview_df = pd.get_dummies(preview_df, columns=[col], prefix=col)
                            st.dataframe(preview_df.head(10), use_container_width=True)
                            if st.button("Apply one-hot encoding", key="cat_apply_ohe"):
                                apply_change(preview_df, "One-hot encoding", {"column": col}, f"{col}: one-hot encoded into {n_unique} columns")
                                st.success("Applied.")
                                st.rerun()

                        elif cat_action == "View value counts":
                            vc = df[col].value_counts().reset_index()
                            vc.columns = ["Value", "Count"]
                            vc["Percentage"] = (vc["Count"] / len(df) * 100).round(2)
                            st.dataframe(vc, use_container_width=True, hide_index=True)

                    except Exception as e:
                        st.error(f"Categorical operation failed: {e}")

            # =====================================================
            # 4.5 NUMERIC CLEANING
            # =====================================================
            elif step == "numeric":
                num_cols = list(df.select_dtypes(include=np.number).columns)

                if not num_cols:
                    st.info("No numeric columns found in this dataset.")
                else:
                    col = st.selectbox("Select a numeric column", num_cols, key="num_col_select")

                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
                    n_outliers = int(outlier_mask.sum())

                    st.markdown(
                        f"""
                        <div class="info-box">
                            <b>{col}</b> — Min: {df[col].min():.2f} | Max: {df[col].max():.2f} |
                            Mean: {df[col].mean():.2f} | IQR bounds: [{lower_bound:.2f}, {upper_bound:.2f}]<br>
                            Detected <b>{n_outliers}</b> outlier rows using IQR method.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    num_action = st.selectbox(
                        "Choose action",
                        ["Cap outliers (Winsorize)", "Remove outlier rows", "Keep outliers (no change)", "View outlier rows"],
                        key="num_action_select",
                    )

                    preview_df = df.copy()

                    try:
                        if num_action == "Cap outliers (Winsorize)":
                            preview_df[col] = preview_df[col].clip(lower=lower_bound, upper=upper_bound)
                            st.dataframe(
                                pd.DataFrame({"Before": df[col].head(20), "After": preview_df[col].head(20)}),
                                use_container_width=True,
                            )
                            if st.button("Apply capping", key="num_apply_cap"):
                                apply_change(preview_df, "Cap outliers", {"column": col}, f"{col}: outliers capped at [{lower_bound:.2f}, {upper_bound:.2f}]")
                                st.success("Applied.")
                                st.rerun()

                        elif num_action == "Remove outlier rows":
                            preview_df = preview_df[~outlier_mask]
                            st.write(f"Rows after removal: {len(preview_df)} (removed {n_outliers} rows)")
                            st.dataframe(preview_df.head(20), use_container_width=True)
                            if st.button("Apply removal", key="num_apply_remove"):
                                apply_change(preview_df, "Remove outliers", {"column": col}, f"{col}: {n_outliers} outlier rows removed")
                                st.success("Applied.")
                                st.rerun()

                        elif num_action == "Keep outliers (no change)":
                            st.info("No changes will be made. The outliers are kept as-is.")

                        elif num_action == "View outlier rows":
                            st.dataframe(df[outlier_mask], use_container_width=True)

                    except Exception as e:
                        st.error(f"Numeric cleaning failed: {e}")

            # =====================================================
            # 4.6 NORMALIZATION / SCALING
            # =====================================================
            elif step == "scaling":
                num_cols = list(df.select_dtypes(include=np.number).columns)

                if not num_cols:
                    st.info("No numeric columns found for scaling.")
                else:
                    selected_cols = st.multiselect("Select columns to scale", num_cols, default=num_cols[:2], key="scale_cols")
                    scale_method = st.selectbox("Scaling method", ["Min-Max (0–1)", "Z-score (standardize)"], key="scale_method")

                    if selected_cols:
                        preview_df = df.copy()
                        try:
                            for c in selected_cols:
                                if scale_method == "Min-Max (0–1)":
                                    col_min = preview_df[c].min()
                                    col_max = preview_df[c].max()
                                    if col_max != col_min:
                                        preview_df[c] = (preview_df[c] - col_min) / (col_max - col_min)
                                    else:
                                        st.warning(f"{c} has constant values, skipped.")
                                elif scale_method == "Z-score (standardize)":
                                    col_mean = preview_df[c].mean()
                                    col_std = preview_df[c].std()
                                    if col_std > 0:
                                        preview_df[c] = (preview_df[c] - col_mean) / col_std
                                    else:
                                        st.warning(f"{c} has zero std, skipped.")

                            before_stats = df[selected_cols].describe().round(3)
                            after_stats = preview_df[selected_cols].describe().round(3)

                            tab_b, tab_a = st.tabs(["Before", "After"])
                            with tab_b:
                                st.dataframe(before_stats, use_container_width=True)
                            with tab_a:
                                st.dataframe(after_stats, use_container_width=True)

                            if st.button("Apply scaling", key="scale_apply"):
                                apply_change(preview_df, "Scaling", {"columns": selected_cols, "method": scale_method}, f"Scaled {len(selected_cols)} column(s) using {scale_method}")
                                st.success("Scaling applied.")
                                st.rerun()

                        except Exception as e:
                            st.error(f"Scaling failed: {e}")

            # =====================================================
            # 4.7 COLUMN OPERATIONS
            # =====================================================
            elif step == "columns":
                col_action = st.selectbox(
                    "Choose column operation",
                    ["Rename column", "Drop columns", "Create formula column", "Bin numeric column"],
                    key="col_op_select",
                )

                preview_df = df.copy()

                try:
                    if col_action == "Rename column":
                        old_name = st.selectbox("Column to rename", df.columns.tolist(), key="col_rename_old")
                        new_name = st.text_input("New name", value=old_name, key="col_rename_new")
                        if new_name.strip() and new_name.strip() != old_name:
                            preview_df = preview_df.rename(columns={old_name: new_name.strip()})
                            st.write(f"Preview: '{old_name}' → '{new_name.strip()}'")
                            if st.button("Apply rename", key="col_apply_rename"):
                                apply_change(preview_df, "Rename column", {"old": old_name, "new": new_name.strip()}, f"Column renamed: '{old_name}' → '{new_name.strip()}'")
                                st.success("Applied.")
                                st.rerun()

                    elif col_action == "Drop columns":
                        cols_to_drop = st.multiselect("Select columns to drop", df.columns.tolist(), key="col_drop_select")
                        if cols_to_drop:
                            preview_df = preview_df.drop(columns=cols_to_drop)
                            st.write(f"Columns remaining: {preview_df.shape[1]}")
                            st.dataframe(preview_df.head(10), use_container_width=True)
                            if st.button("Apply drop", key="col_apply_drop"):
                                apply_change(preview_df, "Drop columns", {"columns": cols_to_drop}, f"Dropped columns: {', '.join(cols_to_drop)}")
                                st.success("Applied.")
                                st.rerun()

                    elif col_action == "Create formula column":
                        new_col_name = st.text_input("New column name", placeholder="e.g. profit_margin", key="col_formula_name")
                        formula = st.text_input(
                            "Formula (use column names as variables)",
                            placeholder="e.g. revenue - cost",
                            key="col_formula_expr",
                        )
                        st.caption("Available columns: " + ", ".join(df.select_dtypes(include=np.number).columns.tolist()))
                        if new_col_name.strip() and formula.strip():
                            try:
                                local_vars = {c: preview_df[c] for c in df.select_dtypes(include=np.number).columns}
                                preview_df[new_col_name.strip()] = eval(formula, {"__builtins__": {}}, local_vars)
                                st.dataframe(preview_df[[new_col_name.strip()]].head(10), use_container_width=True)
                                if st.button("Apply formula column", key="col_apply_formula"):
                                    apply_change(preview_df, "Formula column", {"name": new_col_name, "formula": formula}, f"New column '{new_col_name}' created from formula")
                                    st.success("Applied.")
                                    st.rerun()
                            except Exception as fe:
                                st.error(f"Formula error: {fe}")

                    elif col_action == "Bin numeric column":
                        num_cols = list(df.select_dtypes(include=np.number).columns)
                        if not num_cols:
                            st.info("No numeric columns available for binning.")
                        else:
                            bin_col = st.selectbox("Column to bin", num_cols, key="col_bin_col")
                            n_bins = st.slider("Number of bins", 2, 20, 5, key="col_bin_count")
                            bin_labels_input = st.text_input("Bin labels (comma-separated, optional)", placeholder="e.g. Low,Medium,High", key="col_bin_labels")
                            new_bin_col = st.text_input("New binned column name", value=f"{bin_col}_binned", key="col_bin_newname")
                            bin_labels = [l.strip() for l in bin_labels_input.split(",")] if bin_labels_input.strip() else None
                            if bin_labels and len(bin_labels) != n_bins:
                                st.warning(f"You provided {len(bin_labels)} label(s) but need exactly {n_bins}.")
                                bin_labels = None
                            preview_df[new_bin_col] = pd.cut(preview_df[bin_col], bins=n_bins, labels=bin_labels)
                            st.dataframe(
                                pd.DataFrame({"Original": df[bin_col].head(20), "Binned": preview_df[new_bin_col].head(20)}),
                                use_container_width=True,
                            )
                            if st.button("Apply binning", key="col_apply_bin"):
                                apply_change(preview_df, "Bin column", {"column": bin_col, "bins": n_bins}, f"{bin_col} binned into {n_bins} groups as '{new_bin_col}'")
                                st.success("Applied.")
                                st.rerun()

                except Exception as e:
                    st.error(f"Column operation failed: {e}")

            # =====================================================
            # 4.8 DATA VALIDATION RULES
            # =====================================================
            elif step == "validation":
                num_cols = list(df.select_dtypes(include=np.number).columns)
                all_cols = df.columns.tolist()

                val_col = st.selectbox("Select column to validate", all_cols, key="val_col_select")
                val_rule = st.selectbox(
                    "Validation rule",
                    ["Values must be non-null", "Numeric must be >= threshold", "Numeric must be <= threshold", "Value must be in allowed list"],
                    key="val_rule_select",
                )

                threshold_val = None
                allowed_vals = None

                if ">= threshold" in val_rule or "<= threshold" in val_rule:
                    threshold_val = st.number_input("Threshold value", value=0.0, key="val_threshold")

                if "allowed list" in val_rule:
                    allowed_input = st.text_input("Allowed values (comma-separated)", placeholder="e.g. Yes,No,Maybe", key="val_allowed")
                    allowed_vals = [v.strip() for v in allowed_input.split(",") if v.strip()]

                if st.button("Run validation", key="val_run"):
                    try:
                        if val_rule == "Values must be non-null":
                            violating = df[df[val_col].isna()]
                        elif ">= threshold" in val_rule:
                            violating = df[pd.to_numeric(df[val_col], errors="coerce") < threshold_val]
                        elif "<= threshold" in val_rule:
                            violating = df[pd.to_numeric(df[val_col], errors="coerce") > threshold_val]
                        elif "allowed list" in val_rule and allowed_vals:
                            violating = df[~df[val_col].astype(str).isin(allowed_vals)]
                        else:
                            violating = pd.DataFrame()

                        st.write(f"**{len(violating)} row(s) violate the rule.**")
                        if not violating.empty:
                            st.dataframe(violating, use_container_width=True)
                            csv_violations = violating.to_csv(index=False).encode("utf-8")
                            st.download_button("Download violating rows as CSV", data=csv_violations, file_name="validation_violations.csv", mime="text/csv", key="val_download")
                        else:
                            st.success("All rows pass this validation rule.")
                    except Exception as e:
                        st.error(f"Validation failed: {e}")

            # =====================================================
            # TRANSFORMATION LOG
            # =====================================================
            elif step == "log":
                log = st.session_state.transformation_log

                if not log:
                    st.info("No transformations have been applied yet.")
                else:
                    log_df = pd.DataFrame(log)
                    st.dataframe(log_df, use_container_width=True, hide_index=True)

                    csv_log = log_df.to_csv(index=False).encode("utf-8")
                    st.download_button("Download log as CSV", data=csv_log, file_name="transformation_log.csv", mime="text/csv", key="log_download_csv")

                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Undo last step", key="log_undo_btn", use_container_width=True):
                        if undo_last():
                            st.success("Last step undone.")
                            st.rerun()
                        else:
                            st.warning("Nothing to undo.")
                with c2:
                    if st.button("Reset all transformations", key="log_reset_btn", use_container_width=True):
                        if st.session_state.original_df is not None:
                            st.session_state.df = st.session_state.original_df.copy(deep=True)
                            st.session_state.history_stack = []
                            st.session_state.transformation_log = []
                            st.session_state.before_df = None
                            add_activity("Dataset reset", "All transformations were removed.")
                            st.success("Dataset reset to original.")
                            st.rerun()
                        else:
                            st.warning("No original dataset found.")

# ---------------- AI ASSISTANT ----------------
elif page == "ai_assistant":
    render_title("AI Assistant", "Your intelligent data companion — ask anything, get smart recommendations.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {"role": "bot", "text": "Hi! I'm your AI data assistant. Upload a dataset and ask me anything — cleaning advice, outliers, visualizations, quality scores, and more!"}
        ]
    if "pending_ai_action" not in st.session_state:
        st.session_state["pending_ai_action"] = None

    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        for msg in st.session_state["chat_history"]:
            role = msg["role"]
            text = msg["text"]
            if role == "user":
                st.markdown(
                    f'<div style="text-align:right;margin:8px 0;">'
                    f'<div style="display:inline-block;background:#0F766E;color:white;padding:10px 14px;border-radius:14px 14px 2px 14px;max-width:80%;text-align:left;">{text}</div>'
                    f'<div style="font-size:0.78rem;color:#6B7280;margin-top:3px;">You</div></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div style="text-align:left;margin:8px 0;">'
                    f'<div style="display:inline-block;background:#F3F4F6;color:#111827;padding:10px 14px;border-radius:14px 14px 14px 2px;max-width:80%;white-space:pre-wrap;">{text}</div>'
                    f'<div style="font-size:0.78rem;color:#6B7280;margin-top:3px;">AI Assistant</div></div>',
                    unsafe_allow_html=True
                )

        if st.session_state["pending_ai_action"]:
            action = st.session_state["pending_ai_action"]
            st.warning(f"AI suggests applying: **{action}**. Confirm?")
            cy, cn = st.columns(2)
            with cy:
                if st.button("Yes, apply it", key="confirm_yes"):
                    if st.session_state["df"] is not None:
                        df_copy = st.session_state["df"].copy()
                        if action == "Fill missing values with mean":
                            for col in df_copy.select_dtypes(include="number").columns:
                                df_copy[col] = df_copy[col].fillna(df_copy[col].mean())
                            apply_change(df_copy, "AI: Fill missing values with mean", {}, "Filled numeric nulls with mean")
                        elif action == "Remove duplicates":
                            df_copy = df_copy.drop_duplicates()
                            apply_change(df_copy, "AI: Remove duplicates", {}, "Removed duplicate rows")
                    st.session_state["chat_history"].append({"role": "bot", "text": f"Done! Applied '{action}'. Check the Transformation Log for details."})
                    st.session_state["pending_ai_action"] = None
                    st.rerun()
            with cn:
                if st.button("Cancel", key="confirm_no"):
                    st.session_state["chat_history"].append({"role": "bot", "text": "No problem! Action cancelled. Let me know if you'd like something else."})
                    st.session_state["pending_ai_action"] = None
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        chat_input = st.text_input("Ask about your data...", key="ai_chat_input", placeholder="e.g. 'What should I clean first?'")
        c_send, c_clear = st.columns([1, 0.3])
        with c_send:
            if st.button("Send", key="send_msg", use_container_width=True):
                if chat_input.strip():
                    st.session_state["chat_history"].append({"role": "user", "text": chat_input})
                    reply, needs_confirm, action_label = get_ai_reply(chat_input)
                    st.session_state["chat_history"].append({"role": "bot", "text": reply})
                    if needs_confirm:
                        st.session_state["pending_ai_action"] = action_label
                    st.rerun()
        with c_clear:
            if st.button("Clear", key="clear_chat"):
                st.session_state["chat_history"] = [{"role": "bot", "text": "Chat cleared. How can I help?"}]
                st.session_state["pending_ai_action"] = None
                st.rerun()

    with right_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Quick Prompts</div>', unsafe_allow_html=True)
        prompts = [
            ("Analyze dataset",            "Analyze my dataset and suggest what to clean"),
            ("Suggest chart",              "What visualization should I use for my data?"),
            ("Explain outliers",           "What are outliers and how do I handle them?"),
            ("Mean or median?",            "Should I fill missing values with mean or median?"),
            ("Python script",              "Generate a Python script to clean this data"),
            ("Quality score",              "What is my data quality score?"),
            ("Correlations",               "Which columns are correlated in my data?"),
            ("Data shape",                 "How many rows and columns does my dataset have?"),
            ("Duplicates",                 "Are there any duplicate rows in my dataset?"),
            ("Categories",                 "Are there inconsistent categorical values?"),
        ]
        for label, prompt in prompts:
            if st.button(label, key=f"qp_{label}", use_container_width=True):
                st.session_state["chat_history"].append({"role": "user", "text": prompt})
                reply, needs_confirm, action_label = get_ai_reply(prompt)
                st.session_state["chat_history"].append({"role": "bot", "text": reply})
                if needs_confirm:
                    st.session_state["pending_ai_action"] = action_label
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">AI Recommendations</div>', unsafe_allow_html=True)
        df = st.session_state.get("df")
        if df is not None:
            miss_cols = int((df.isna().mean() > 0.2).sum())
            dups = int(df.duplicated().sum())
            score = quality_score(df)
            if miss_cols > 0:
                st.warning(f"{miss_cols} column(s) with >20% missing values.")
            else:
                st.success("No major missing value issues.")
            if dups > 0:
                st.warning(f"{dups} duplicate rows found.")
            else:
                st.success("No duplicate rows.")
            if score >= 85:
                st.success(f"Quality score: {score}/100 — looks good!")
            elif score >= 65:
                st.warning(f"Quality score: {score}/100 — some issues to fix.")
            else:
                st.error(f"Quality score: {score}/100 — needs cleaning.")
            if len(list(df.select_dtypes(include="number").columns)) >= 2:
                st.info("Try a Correlation Heatmap in Visualization Builder.")
        else:
            st.info("Upload a dataset to get live AI recommendations.")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- VISUALIZATION ----------------
elif page == "visualization":
    render_title(t("visualization"), "Choose chart type, columns, filters, and aggregation.")

    if require_data(key_prefix="visualization_page"):
        df = st.session_state.df.copy()

        numeric_cols = list(df.select_dtypes(include=np.number).columns)
        cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
        all_cols = df.columns.tolist()

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Chart Builder</div>', unsafe_allow_html=True)

        # =====================================================
        # FILTERS
        # =====================================================
        st.markdown("### Filters")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            if cat_cols:
                category_filter_col = st.selectbox(
                    "Filter by category column",
                    ["None"] + cat_cols,
                    key="viz_category_filter_col",
                )

                if category_filter_col != "None":
                    category_values = df[category_filter_col].dropna().astype(str).unique().tolist()
                    selected_values = st.multiselect(
                        "Select category values",
                        category_values,
                        default=category_values[: min(5, len(category_values))],
                        key="viz_selected_category_values",
                    )

                    if selected_values:
                        df = df[df[category_filter_col].astype(str).isin(selected_values)]
            else:
                st.info("No categorical columns available for category filtering.")

        with filter_col2:
            if numeric_cols:
                numeric_filter_col = st.selectbox(
                    "Filter by numeric column",
                    ["None"] + numeric_cols,
                    key="viz_numeric_filter_col",
                )

                if numeric_filter_col != "None":
                    min_val = float(df[numeric_filter_col].min())
                    max_val = float(df[numeric_filter_col].max())

                    selected_range = st.slider(
                        "Select numeric range",
                        min_value=min_val,
                        max_value=max_val,
                        value=(min_val, max_val),
                        key="viz_numeric_range",
                    )

                    df = df[
                        (df[numeric_filter_col] >= selected_range[0])
                        & (df[numeric_filter_col] <= selected_range[1])
                    ]
            else:
                st.info("No numeric columns available for numeric filtering.")

        st.markdown("---")

        # =====================================================
        # CHART OPTIONS
        # =====================================================
        chart_type = st.selectbox(
            "Plot type",
            [
                "Histogram",
                "Box Plot",
                "Scatter Plot",
                "Line Chart",
                "Bar Chart",
                "Correlation Heatmap",
                "Area Chart",
                "Pie Chart",
            ],
            key="viz_chart_type",
        )

        chart_title = st.text_input(
            "Chart title",
            placeholder="Example: Sales by City",
            key="viz_chart_title",
        )

        aggregation = st.selectbox(
            "Aggregation",
            ["None", "sum", "mean", "count", "median"],
            key="viz_aggregation",
        )

        group_col = st.selectbox(
            "Optional color/group column",
            ["None"] + cat_cols,
            key="viz_group_col",
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        try:
            # =====================================================
            # HISTOGRAM
            # =====================================================
            if chart_type == "Histogram":
                if not numeric_cols:
                    st.warning("Histogram requires at least one numeric column.")
                else:
                    x_col = st.selectbox("Numeric column", numeric_cols, key="viz_hist_x")
                    bins = st.slider("Bins", 5, 50, 20, key="viz_hist_bins")

                    ax.hist(df[x_col].dropna(), bins=bins)
                    ax.set_xlabel(x_col)
                    ax.set_ylabel("Frequency")
                    ax.set_title(chart_title or f"Histogram of {x_col}")
                    st.pyplot(fig)

            # =====================================================
            # BOX PLOT
            # =====================================================
            elif chart_type == "Box Plot":
                if not numeric_cols:
                    st.warning("Box plot requires numeric columns.")
                else:
                    y_col = st.selectbox("Numeric column", numeric_cols, key="viz_box_y")

                    ax.boxplot(df[y_col].dropna())
                    ax.set_ylabel(y_col)
                    ax.set_title(chart_title or f"Box Plot of {y_col}")
                    st.pyplot(fig)

            # =====================================================
            # SCATTER PLOT
            # =====================================================
            elif chart_type == "Scatter Plot":
                if len(numeric_cols) < 2:
                    st.warning("Scatter plot requires at least two numeric columns.")
                else:
                    x_col = st.selectbox("X column", numeric_cols, key="viz_scatter_x")
                    y_col = st.selectbox("Y column", numeric_cols, index=1, key="viz_scatter_y")

                    ax.scatter(df[x_col], df[y_col])
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(chart_title or f"{y_col} vs {x_col}")
                    st.pyplot(fig)

            # =====================================================
            # LINE CHART
            # =====================================================
            elif chart_type == "Line Chart":
                if not numeric_cols:
                    st.warning("Line chart requires numeric columns.")
                else:
                    x_col = st.selectbox("X column / time column", all_cols, key="viz_line_x")
                    y_col = st.selectbox("Y numeric column", numeric_cols, key="viz_line_y")

                    line_df = df[[x_col, y_col]].dropna()

                    ax.plot(line_df[x_col], line_df[y_col])
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(chart_title or f"{y_col} over {x_col}")
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

            # =====================================================
            # BAR CHART
            # =====================================================
            elif chart_type == "Bar Chart":
                if not cat_cols:
                    st.warning("Bar chart requires at least one categorical column.")
                else:
                    x_col = st.selectbox("X category column", cat_cols, key="viz_bar_x")
                    y_options = ["None"] + numeric_cols
                    y_col = st.selectbox("Y numeric column", y_options, key="viz_bar_y")

                    top_n = st.slider("Top N categories", 3, 30, 10, key="viz_top_n")

                    if y_col == "None" or aggregation == "count":
                        chart_data = (
                            df[x_col]
                            .astype(str)
                            .value_counts()
                            .head(top_n)
                        )
                        ax.bar(chart_data.index, chart_data.values)
                        ax.set_ylabel("Count")
                    else:
                        if aggregation == "None":
                            aggregation_func = "mean"
                        else:
                            aggregation_func = aggregation

                        chart_data = (
                            df.groupby(x_col)[y_col]
                            .agg(aggregation_func)
                            .sort_values(ascending=False)
                            .head(top_n)
                        )
                        ax.bar(chart_data.index.astype(str), chart_data.values)
                        ax.set_ylabel(f"{aggregation_func} of {y_col}")

                    ax.set_xlabel(x_col)
                    ax.set_title(chart_title or f"Bar Chart by {x_col}")
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

            # =====================================================
            # CORRELATION HEATMAP
            # =====================================================
            elif chart_type == "Correlation Heatmap":
                if len(numeric_cols) < 2:
                    st.warning("Correlation heatmap requires at least two numeric columns.")
                else:
                    selected_corr_cols = st.multiselect(
                        "Select numeric columns",
                        numeric_cols,
                        default=numeric_cols[: min(5, len(numeric_cols))],
                        key="viz_corr_cols",
                    )

                    if selected_corr_cols:
                        corr = df[selected_corr_cols].corr()

                        im = ax.imshow(corr, aspect="auto")
                        ax.set_xticks(range(len(corr.columns)))
                        ax.set_yticks(range(len(corr.columns)))
                        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
                        ax.set_yticklabels(corr.columns)

                        for i in range(len(corr.columns)):
                            for j in range(len(corr.columns)):
                                ax.text(j, i, round(corr.iloc[i, j], 2), ha="center", va="center")

                        ax.set_title(chart_title or "Correlation Heatmap")
                        fig.colorbar(im)
                        st.pyplot(fig)

            # =====================================================
            # AREA CHART
            # =====================================================
            elif chart_type == "Area Chart":
                if not numeric_cols:
                    st.warning("Area chart requires numeric columns.")
                else:
                    selected_cols = st.multiselect(
                        "Numeric columns",
                        numeric_cols,
                        default=numeric_cols[:1],
                        key="viz_area_cols",
                    )

                    if selected_cols:
                        ax.stackplot(range(len(df)), [df[col].fillna(0) for col in selected_cols], labels=selected_cols)
                        ax.legend(loc="upper left")
                        ax.set_title(chart_title or "Area Chart")
                        st.pyplot(fig)

            # =====================================================
            # PIE CHART
            # =====================================================
            elif chart_type == "Pie Chart":
                if not cat_cols:
                    st.warning("Pie chart requires a categorical column.")
                else:
                    x_col = st.selectbox("Category column", cat_cols, key="viz_pie_col")
                    top_n = st.slider("Top N categories", 3, 15, 6, key="viz_pie_top_n")

                    pie_data = df[x_col].astype(str).value_counts().head(top_n)

                    ax.pie(pie_data.values, labels=pie_data.index, autopct="%1.1f%%")
                    ax.set_title(chart_title or f"Pie Chart of {x_col}")
                    st.pyplot(fig)

        except Exception as e:
            st.error(f"Could not create chart: {e}")

        st.markdown("</div>", unsafe_allow_html=True)


# ---------------- EXPORT ----------------
elif page == "export":
    render_title(t("export"), "Download cleaned data and a professional transformation report.")

    if require_data():
        df = st.session_state.df

        c1, c2, c3 = st.columns(3)

        with c1:
            st.download_button(
                "Download cleaned CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with c2:
            json_report = json.dumps(generate_json_report(), indent=2, ensure_ascii=False)
            if st.download_button(
                "Download JSON report",
                data=json_report.encode("utf-8"),
                file_name="transformation_report.json",
                mime="application/json",
                use_container_width=True,
            ):
                add_report("transformation_report.json", "JSON")
                add_activity("Report generated", "JSON transformation report was generated.")

        with c3:
            html_report = generate_html_report()
            if st.download_button(
                "Download HTML report",
                data=html_report.encode("utf-8"),
                file_name="transformation_report.html",
                mime="text/html",
                use_container_width=True,
            ):
                add_report("transformation_report.html", "HTML/PDF-ready")
                add_activity("Report generated", "HTML report was generated.")

        st.markdown('<div class="section-title">Report preview</div>', unsafe_allow_html=True)
        st.code(json.dumps(generate_json_report(), indent=2, ensure_ascii=False), language="json")

        st.markdown('<div class="section-title">Data preparation checklist</div>', unsafe_allow_html=True)
        st.dataframe(preparation_checklist(df), use_container_width=True, hide_index=True)


# ---------------- SETTINGS ----------------
elif page == "settings":
    render_title(t("settings"), "Manage your account and app preferences.")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Appearance & Preferences</div>', unsafe_allow_html=True)

    language = st.selectbox(
        "Language",
        list(LANGUAGES.keys()),
        index=list(LANGUAGES.keys()).index(st.session_state.language),
        format_func=lambda x: LANGUAGES[x],
        key="settings_language_selectbox",
    )

    theme = st.selectbox(
        "Theme",
        list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state.theme),
        key="settings_theme_selectbox",
    )

    if st.button("Save preferences", key="settings_save_preferences_btn", use_container_width=True):
        st.session_state.language = language
        st.session_state.theme = theme
        add_activity("Settings updated", "Language and theme preferences were updated.")
        st.success("Preferences saved successfully.")
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Account</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        first_name = st.text_input(
            "Name",
            value=st.session_state.get("user_name", "Togzhan"),
            key="settings_first_name",
        )

    with col2:
        surname = st.text_input(
            "Surname",
            value=st.session_state.get("user_surname", "Omarova"),
            key="settings_surname",
        )

    gmail = st.text_input(
        "Gmail",
        value=st.session_state.get("user_email", "togzhan@example.com"),
        key="settings_gmail",
    )

    password = st.text_input(
        "Password",
        value=st.session_state.get("user_password", ""),
        type="password",
        key="settings_password",
    )

    if st.button("Save account details", key="settings_save_account_btn", use_container_width=True):
        st.session_state.user_name = first_name
        st.session_state.user_surname = surname
        st.session_state.user_email = gmail
        st.session_state.user_password = password

        add_activity("Account updated", "Account details were updated.")
        st.success("Account details saved successfully.")
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- HELP ----------------
elif page == "help":
    render_title(t("help"), "Get support, report bugs, and find answers to common questions.")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Report a Problem</div>', unsafe_allow_html=True)

    st.write("If something does not work correctly, please describe the issue below.")

    bug_type = st.selectbox(
        "Type of issue",
        [
            "Upload problem",
            "Google Sheets problem",
            "Cleaning & Preparation bug",
            "Visualization bug",
            "Export problem",
            "Design/UI issue",
            "App is slow",
            "Other",
        ],
        key="help_bug_type",
    )

    bug_priority = st.selectbox(
        "Priority",
        ["Low", "Medium", "High", "Urgent"],
        key="help_bug_priority",
    )

    bug_description = st.text_area(
        "Describe the problem",
        placeholder="Example: I uploaded an Excel file, but the app showed an error...",
        height=140,
        key="help_bug_description",
    )

    contact_email = st.text_input(
        "Your email, optional",
        placeholder="example@gmail.com",
        key="help_contact_email",
    )

    if st.button("Submit report", use_container_width=True, key="help_submit_report"):
        if bug_description.strip():
            report = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "type": bug_type,
                "priority": bug_priority,
                "description": bug_description,
                "contact": contact_email,
            }

            if "bug_reports" not in st.session_state:
                st.session_state.bug_reports = []

            st.session_state.bug_reports.insert(0, report)
            add_activity("Bug report submitted", f"{bug_type} issue was reported.")
            st.success("Thank you! Your report has been saved in this session.")
        else:
            st.warning("Please describe the problem before submitting.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Developer Contact</div>', unsafe_allow_html=True)

    st.write("For support or project questions, contact the developer:")
    st.write("**Developer:** Togzhan Omarova")
    st.write("**Email:** togzhan5365@gmail.com")
    st.write("**Phone:** +7 777 456 23 89")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">FAQ</div>', unsafe_allow_html=True)

    with st.expander("What file types can I upload?"):
        st.write("You can upload CSV, Excel .xlsx, and JSON files. You can also connect a public Google Sheet.")

    with st.expander("Why is my Google Sheet not loading?"):
        st.write("Make sure the sheet is shared as 'Anyone with the link can view'. Also check that the first sheet contains clean table-like data.")

    with st.expander("Can I undo cleaning steps?"):
        st.write("Yes. Go to Cleaning & Preparation and click 'Undo last step'. You can also reset the dataset.")

    with st.expander("What does the quality score mean?"):
        st.write("The quality score is based on missing values, duplicates, inconsistent categories, and possible outliers.")

    with st.expander("Does the AI Assistant use real AI?"):
        st.write("The assistant is a smart rule-based assistant. It analyzes the uploaded dataset and gives recommendations based on data quality issues.")

    with st.expander("Can I export my cleaned dataset?"):
        st.write("Yes. Go to Export & Report to download the cleaned dataset and report files.")

    st.markdown("</div>", unsafe_allow_html=True)

    if "bug_reports" in st.session_state and st.session_state.bug_reports:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Submitted Reports This Session</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state.bug_reports), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
