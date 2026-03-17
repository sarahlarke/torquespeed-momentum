import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="TorqueSpeed Momentum",
    page_icon="⚽",
    layout="centered",
    initial_sidebar_state="expanded",
)

# =====================================================
# STORAGE
# =====================================================
BASE_DIR = Path("torquespeed_momentum_data")
BASE_DIR.mkdir(exist_ok=True)

CONFIG_FILE = BASE_DIR / "team_config.json"
MISSION_FILE = BASE_DIR / "weekly_mission.csv"
MATCH_FILE = BASE_DIR / "match_reviews.csv"
SHOUT_FILE = BASE_DIR / "shoutouts.csv"
PULSE_FILE = BASE_DIR / "pulse.csv"
VOTES_FILE = BASE_DIR / "votes.csv"

LOGO_FILE = Path("logo.png")  # fine if missing

# =====================================================
# DEFAULTS
# =====================================================
DEFAULT_CONFIG = {
    "team_name": "TorqueSpeed FC",
    "app_title": "TorqueSpeed Momentum",
    "tagline": "Built on effort. Driven by progress.",
    "motto": "More than a scoreline. We track how we grow, compete and rise together.",
    "identity": "We are a new team building confidence, teamwork and belief every single week.",
    "principles": [
        "We support each other",
        "We never stop trying",
        "We learn from mistakes",
        "We play with courage",
        "We improve every week",
        "We keep our heads up",
    ],
    "admin_password": "torque2026",
    "gear": "Growing",
}

MISSION_COLUMNS = ["created_date", "opponent", "match_date", "m1", "m2", "m3", "message"]
MATCH_COLUMNS = [
    "match_date",
    "opponent",
    "goals_for",
    "goals_against",
    "effort",
    "teamwork",
    "communication",
    "confidence",
    "resilience",
    "organisation",
    "enjoyment",
    "positive_1",
    "positive_2",
    "positive_3",
    "next_focus",
    "mission_1_achieved",
    "mission_2_achieved",
    "mission_3_achieved",
    "summary",
]
SHOUT_COLUMNS = ["date", "category", "player", "reason"]
PULSE_COLUMNS = ["date", "mood", "enjoyment", "belief", "support", "excited", "comment"]
VOTES_COLUMNS = ["date", "category", "player"]

PUBLIC_PAGES = [
    "Home",
    "Our Team",
    "This Week's Boost",
    "Momentum Tracker",
    "Shout-Outs",
    "Team Pulse",
    "Gear Level",
    "Player Votes",
    "Coach Login",
]

ADMIN_PAGES = [
    "Dashboard",
    "Weekly Mission Editor",
    "Match Review",
    "Shout-Out Manager",
    "Pulse Insights",
    "Principles Editor",
    "Summary Generator",
    "Log Out",
]

# =====================================================
# INITIALISE FILES
# =====================================================
def init_files() -> None:
    if not CONFIG_FILE.exists():
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)

    if not MISSION_FILE.exists():
        pd.DataFrame(
            [
                {
                    "created_date": str(date.today()),
                    "opponent": "Next Opponent",
                    "match_date": str(date.today()),
                    "m1": "Communicate louder",
                    "m2": "Keep shape when defending",
                    "m3": "Heads up after mistakes",
                    "message": "Progress comes from effort, teamwork and belief.",
                }
            ]
        ).to_csv(MISSION_FILE, index=False)

    if not MATCH_FILE.exists():
        pd.DataFrame(columns=MATCH_COLUMNS).to_csv(MATCH_FILE, index=False)

    if not SHOUT_FILE.exists():
        pd.DataFrame(columns=SHOUT_COLUMNS).to_csv(SHOUT_FILE, index=False)

    if not PULSE_FILE.exists():
        pd.DataFrame(columns=PULSE_COLUMNS).to_csv(PULSE_FILE, index=False)

    if not VOTES_FILE.exists():
        pd.DataFrame(columns=VOTES_COLUMNS).to_csv(VOTES_FILE, index=False)


init_files()

# =====================================================
# HELPERS
# =====================================================
def load_config() -> dict:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: dict) -> None:
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def read_csv_safe(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path)
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    return df[columns]


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def latest_row(df: pd.DataFrame, date_col: str | None = None):
    if df.empty:
        return None
    temp = df.copy()
    if date_col and date_col in temp.columns:
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        temp = temp.sort_values(date_col)
    return temp.iloc[-1]


def format_date_value(value) -> str:
    if pd.isna(value):
        return ""
    try:
        return pd.to_datetime(value).strftime("%d %b %Y")
    except Exception:
        return str(value)


def bool_from_value(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def calculate_arrow(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) < 4:
        return "→"
    recent = vals.tail(3).mean()
    previous = vals.head(len(vals) - 3).tail(3).mean()
    if recent > previous:
        return "⬆"
    if recent < previous:
        return "⬇"
    return "→"


def recent_average(df: pd.DataFrame, metric: str, n: int = 3):
    if df.empty or metric not in df.columns:
        return None
    vals = pd.to_numeric(df[metric], errors="coerce").dropna().tail(n)
    if vals.empty:
        return None
    return float(vals.mean())


def metric_tile(label: str, value, arrow: str = "") -> None:
    if value is None or pd.isna(value):
        value_text = "–"
    else:
        try:
            value_text = f"{float(value):.1f}"
        except Exception:
            value_text = str(value)

    st.markdown(
        f"""
        <div class="metric-tile">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value_text} <span class="metric-arrow">{arrow}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_summary(row) -> str:
    opponent = row.get("opponent", "the opposition")
    goals_for = int(float(row.get("goals_for", 0) or 0))
    goals_against = int(float(row.get("goals_against", 0) or 0))

    strong_areas = []
    for metric, label in [
        ("effort", "effort"),
        ("teamwork", "teamwork"),
        ("communication", "communication"),
        ("confidence", "confidence"),
        ("resilience", "resilience"),
        ("organisation", "organisation"),
        ("enjoyment", "energy"),
    ]:
        try:
            if float(row.get(metric, 0)) >= 4:
                strong_areas.append(label)
        except Exception:
            pass

    positives = []
    for k in ["positive_1", "positive_2", "positive_3"]:
        val = str(row.get(k, "")).strip()
        if val and val.lower() != "nan":
            positives.append(val)

    first = f"The result against {opponent} was {goals_for}-{goals_against},"
    if strong_areas:
        if len(strong_areas) == 1:
            middle = f" but the team showed strong {strong_areas[0]}."
        else:
            middle = f" but the team showed strong {', '.join(strong_areas[:-1])} and {strong_areas[-1]}."
    else:
        middle = " but there were still positives to build on."

    if positives:
        positive_text = " ".join(
            [f"Positive signs included {positives[0]}." ]
            + [f"Also, {p[0].lower() + p[1:] if len(p) > 1 else p.lower()}." for p in positives[1:]]
        )
    else:
        positive_text = " The team kept working and has clear areas to build from."

    focus = str(row.get("next_focus", "")).strip()
    ending = f" Next focus: {focus}." if focus and focus.lower() != "nan" else " Keep building confidence, shape and belief next time out."

    return first + middle + " " + positive_text + ending


def calculate_overall_momentum(matches_df: pd.DataFrame):
    if matches_df.empty:
        return None
    metrics = ["effort", "teamwork", "communication", "confidence", "resilience", "organisation", "enjoyment"]
    temp = matches_df.copy()
    for m in metrics:
        temp[m] = pd.to_numeric(temp[m], errors="coerce")
    score = temp[metrics].tail(5).mean().mean()
    if pd.isna(score):
        return None
    return int((score / 5) * 100)


def momentum_bar(percent):
    if percent is None:
        return "░░░░░░░░░░"
    filled = max(0, min(10, round(percent / 10)))
    return "█" * filled + "░" * (10 - filled)


def calculate_gear(matches_df: pd.DataFrame, config_gear: str) -> str:
    if matches_df.empty:
        return config_gear or "Building"

    temp = matches_df.copy()
    for col in ["effort", "teamwork", "communication", "confidence", "resilience", "organisation", "enjoyment"]:
        temp[col] = pd.to_numeric(temp[col], errors="coerce")

    recent = temp.tail(5)
    effort = recent["effort"].mean()
    teamwork = recent["teamwork"].mean()
    communication = recent["communication"].mean()
    confidence = recent["confidence"].mean()
    resilience = recent["resilience"].mean()
    enjoyment = recent["enjoyment"].mean()

    mission_score = 0
    for col in ["mission_1_achieved", "mission_2_achieved", "mission_3_achieved"]:
        mission_score += recent[col].apply(bool_from_value).sum()

    if enjoyment >= 4 and resilience >= 4 and confidence >= 4 and mission_score >= 6:
        return "Flying"
    if communication >= 3.5 and confidence >= 3.5 and mission_score >= 4:
        return "Competing"
    if effort >= 3.5 and teamwork >= 3.5 and len(matches_df) >= 3:
        return "Growing"
    return "Building"


def gear_description(gear: str) -> str:
    mapping = {
        "Building": "Learning the basics, growing together and laying strong foundations.",
        "Growing": "Confidence and teamwork are improving. Momentum is building.",
        "Competing": "The team is becoming organised, confident and harder to play against.",
        "Flying": "Strong energy, belief and togetherness. Full momentum mode.",
    }
    return mapping.get(gear, "Progress is happening every week.")


def next_targets(gear: str) -> list[str]:
    mapping = {
        "Building": [
            "Average effort above 3.5",
            "Average teamwork above 3.5",
            "Keep showing up and working hard",
        ],
        "Growing": [
            "Communication average above 3.5",
            "Confidence average above 3.5",
            "Complete more match missions",
        ],
        "Competing": [
            "Enjoyment average above 4",
            "Resilience average above 4",
            "Strong recent mission success",
        ],
        "Flying": [
            "Keep standards high",
            "Keep supporting each other",
            "Protect the momentum",
        ],
    }
    return mapping.get(gear, [])


# =====================================================
# DATA LOAD
# =====================================================
config = load_config()
missions_df = read_csv_safe(MISSION_FILE, MISSION_COLUMNS)
matches_df = read_csv_safe(MATCH_FILE, MATCH_COLUMNS)
shouts_df = read_csv_safe(SHOUT_FILE, SHOUT_COLUMNS)
pulse_df = read_csv_safe(PULSE_FILE, PULSE_COLUMNS)
votes_df = read_csv_safe(VOTES_FILE, VOTES_COLUMNS)

current_mission = latest_row(missions_df, "match_date")
current_match = latest_row(matches_df, "match_date")
current_gear = calculate_gear(matches_df, config.get("gear", "Growing"))
momentum_percent = calculate_overall_momentum(matches_df)

# =====================================================
# SESSION STATE
# =====================================================
if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False

if "page" not in st.session_state:
    st.session_state.page = "Home"

# =====================================================
# STYLING
# =====================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #060606 0%, #111111 55%, #161616 100%);
        color: white;
    }

    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }

    section[data-testid="stSidebar"] {
        background: #0b0b0b;
        border-right: 1px solid rgba(255,122,0,0.15);
    }

    button[kind="header"] {
        background: #ff7a00 !important;
        color: black !important;
        border-radius: 8px !important;
    }

    h1, h2, h3, h4, h5, h6, p, div, span, label {
        color: white;
    }

    .header-wrap {
        text-align: center;
        padding: 10px 0 6px 0;
        margin-bottom: 12px;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 900;
        line-height: 1.05;
        margin-bottom: 0.25rem;
    }

    .tagline {
        color: #ff7a00;
        font-size: 1.1rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .motto {
        color: #e4e4e4;
        font-size: 1rem;
        margin-bottom: 0.8rem;
    }

    .section-title {
        color: #ff7a00;
        font-size: 1.45rem;
        font-weight: 900;
        margin: 0.5rem 0 0.6rem 0;
    }

    .card {
        background: #161616;
        padding: 18px;
        border-radius: 22px;
        margin-bottom: 14px;
        border: 1px solid rgba(255,122,0,0.16);
        box-shadow: 0 8px 22px rgba(0,0,0,0.25);
    }

    .card.orange {
        background: #ff8a19;
        color: black;
        border: none;
    }

    .card.orange * {
        color: black !important;
    }

    .card-title {
        font-size: 1.15rem;
        font-weight: 900;
        margin-bottom: 10px;
    }

    .gear-pill {
        display: inline-block;
        background: #ff7a00;
        color: black !important;
        font-weight: 900;
        padding: 5px 14px;
        border-radius: 999px;
        margin-bottom: 10px;
    }

    .metric-tile {
        background: #181818;
        border: 1px solid rgba(255,122,0,0.18);
        border-radius: 18px;
        padding: 14px;
        text-align: center;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #d7d7d7;
        font-size: 0.88rem;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .metric-value {
        color: #ff7a00;
        font-size: 1.6rem;
        font-weight: 900;
    }

    .metric-arrow {
        color: white;
        font-size: 1.15rem;
        font-weight: 900;
    }

    .momentum-bar {
        font-size: 2rem;
        font-weight: 900;
        color: #ff7a00;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    .small-note {
        color: #cfcfcf;
        font-size: 0.92rem;
    }

    .principle-card {
        background: #171717;
        border-left: 5px solid #ff7a00;
        border-radius: 16px;
        padding: 14px;
        margin-bottom: 10px;
        font-weight: 800;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: #ff7a00 !important;
        color: black !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.65rem 1rem !important;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #ff962f !important;
        color: black !important;
    }

    input, textarea {
        color: black !important;
        background: white !important;
        -webkit-text-fill-color: black !important;
    }

    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input {
        color: black !important;
        background: white !important;
        border-radius: 10px !important;
        -webkit-text-fill-color: black !important;
    }

    .stDateInput input {
        color: black !important;
        -webkit-text-fill-color: black !important;
    }

    .stSelectbox div[data-baseweb="select"] {
        background: white !important;
        border-radius: 10px !important;
    }

    .stSelectbox div[data-baseweb="select"],
    .stSelectbox div[data-baseweb="select"] *,
    .stSelectbox div[data-baseweb="select"] span,
    .stSelectbox div[data-baseweb="select"] input,
    .stSelectbox div[data-baseweb="select"] div,
    .stSelectbox div[data-baseweb="popover"] *,
    ul[role="listbox"] li,
    li[role="option"] {
        color: black !important;
        -webkit-text-fill-color: black !important;
    }

    .footer-note {
        text-align: center;
        color: #b7b7b7;
        font-size: 0.85rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# HEADER
# =====================================================
if LOGO_FILE.exists():
    st.image(str(LOGO_FILE), width=220)

st.markdown(
    f"""
    <div class="header-wrap">
        <div class="main-title">{config.get('app_title', 'TorqueSpeed Momentum')}</div>
        <div class="tagline">{config.get('tagline', '')}</div>
        <div class="motto">{config.get('motto', '')}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("## Player View")
    selected_public = st.radio(
        "Player Navigation",
        PUBLIC_PAGES,
        index=PUBLIC_PAGES.index(st.session_state.page) if st.session_state.page in PUBLIC_PAGES else 0,
        label_visibility="collapsed",
    )

    if selected_public != st.session_state.page and selected_public in PUBLIC_PAGES:
        st.session_state.page = selected_public

    if st.session_state.admin_logged_in:
        st.markdown("---")
        st.markdown("## Coach & Admin")
        selected_admin = st.radio(
            "Admin Navigation",
            ADMIN_PAGES,
            index=0 if st.session_state.page not in ADMIN_PAGES else ADMIN_PAGES.index(st.session_state.page),
            label_visibility="collapsed",
        )
        if selected_admin != st.session_state.page and selected_admin in ADMIN_PAGES:
            st.session_state.page = selected_admin

    st.markdown("---")
    st.caption("Players use the main pages. Coach/admin uses the protected tools.")

page = st.session_state.page

# =====================================================
# HOME
# =====================================================
if page == "Home":
    if st.button("🔐 Coach / Admin Login"):
        st.session_state.page = "Coach Login"
        st.rerun()

    st.markdown('<div class="section-title">Team Momentum</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        metric_tile("Confidence", recent_average(matches_df, "confidence"), calculate_arrow(matches_df["confidence"]) if not matches_df.empty else "→")
        metric_tile("Teamwork", recent_average(matches_df, "teamwork"), calculate_arrow(matches_df["teamwork"]) if not matches_df.empty else "→")
    with c2:
        metric_tile("Communication", recent_average(matches_df, "communication"), calculate_arrow(matches_df["communication"]) if not matches_df.empty else "→")
        metric_tile("Resilience", recent_average(matches_df, "resilience"), calculate_arrow(matches_df["resilience"]) if not matches_df.empty else "→")

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Overall Momentum</div>
            <div class="momentum-bar">{momentum_bar(momentum_percent)} {momentum_percent if momentum_percent is not None else "–"}%</div>
            <div class="small-note">This is based on recent effort, teamwork, communication, confidence, resilience, organisation and enjoyment.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if current_mission is not None:
        st.markdown(
            f"""
            <div class="card orange">
                <div class="card-title">⚡ This Week’s Boost</div>
                <ul>
                    <li>{current_mission.get('m1', '')}</li>
                    <li>{current_mission.get('m2', '')}</li>
                    <li>{current_mission.get('m3', '')}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if current_match is not None:
        positives = []
        for col in ["positive_1", "positive_2", "positive_3"]:
            val = str(current_match.get(col, "")).strip()
            if val and val.lower() != "nan":
                positives.append(f"<li>{val}</li>")
        body = "".join(positives) if positives else "<li>Match positives will appear here after the first review is logged.</li>"
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">🧡 Last Match Positives</div>
                <ul>{body}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="card">
                <div class="card-title">🧡 Last Match Positives</div>
                <ul><li>Match positives will appear here after the first review is logged.</li></ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not shouts_df.empty:
        latest_shouts = shouts_df.copy()
        latest_shouts["date"] = pd.to_datetime(latest_shouts["date"], errors="coerce")
        latest_shouts = latest_shouts.sort_values("date", ascending=False).head(3)
        shout_html = ""
        for _, row in latest_shouts.iterrows():
            shout_html += f"<div><strong>{row['category']}:</strong> {row['player']}</div><div style='margin-bottom:8px;'>{row['reason']}</div>"
        st.markdown(
            f"""
            <div class="card orange">
                <div class="card-title">🏆 Latest Shout-Outs</div>
                {shout_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="card orange">
                <div class="card-title">🏆 Latest Shout-Outs</div>
                <div>Shout-outs will appear here soon.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    targets_html = "".join([f"<li>{t}</li>" for t in next_targets(current_gear)])
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">🚀 Current Gear</div>
            <div class="gear-pill">{current_gear}</div>
            <div>{gear_description(current_gear)}</div>
            <div style="margin-top:12px;"><strong>Next targets:</strong></div>
            <ul>{targets_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# OUR TEAM
# =====================================================
elif page == "Our Team":
    st.markdown('<div class="section-title">Our Team Identity</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="card orange">
            <div class="card-title">Team Motto</div>
            <div>{config.get('motto', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">What kind of team are we becoming?</div>
            <div>{config.get('identity', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">Our Principles</div>', unsafe_allow_html=True)
    for principle in config.get("principles", []):
        st.markdown(f'<div class="principle-card">🧡 {principle}</div>', unsafe_allow_html=True)

# =====================================================
# THIS WEEK'S BOOST
# =====================================================
elif page == "This Week's Boost":
    if current_mission is None:
        st.info("No weekly mission has been set yet.")
    else:
        st.markdown(
            f"""
            <div class="card orange">
                <div class="card-title">Upcoming Fixture</div>
                <div><strong>Opponent:</strong> {current_mission.get('opponent', '')}</div>
                <div><strong>Date:</strong> {format_date_value(current_mission.get('match_date', ''))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for i, mission_text in enumerate([current_mission.get("m1", ""), current_mission.get("m2", ""), current_mission.get("m3", "")], start=1):
            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">Mission {i}</div>
                    <div>{mission_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Manager’s Message</div>
                <div>{current_mission.get('message', '')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =====================================================
# MOMENTUM TRACKER
# =====================================================
elif page == "Momentum Tracker":
    st.markdown('<div class="section-title">Momentum Tracker</div>', unsafe_allow_html=True)
    st.caption("We track progress, teamwork, confidence and resilience — not just scorelines.")

    if matches_df.empty:
        st.info("No match data logged yet.")
    else:
        chart_df = matches_df.copy()
        chart_df["match_date"] = pd.to_datetime(chart_df["match_date"], errors="coerce")
        chart_df = chart_df.sort_values("match_date")

        for metric in ["effort", "teamwork", "communication", "confidence", "resilience", "organisation", "enjoyment"]:
            temp = chart_df[["match_date", metric]].copy()
            temp[metric] = pd.to_numeric(temp[metric], errors="coerce")
            temp = temp.dropna().set_index("match_date")
            st.markdown(f'<div class="card-title">{metric.capitalize()}</div>', unsafe_allow_html=True)
            if temp.empty:
                st.info(f"No data for {metric} yet.")
            else:
                st.line_chart(temp[metric], height=180)

        latest = chart_df.iloc[-1]
        wins_html = ""
        for col in ["positive_1", "positive_2", "positive_3"]:
            val = str(latest.get(col, "")).strip()
            if val and val.lower() != "nan":
                wins_html += f"<li>{val}</li>"
        if not wins_html:
            wins_html = "<li>Track progress after each match.</li>"

        st.markdown(
            f"""
            <div class="card orange">
                <div class="card-title">Wins Beyond the Scoreline</div>
                <ul>{wins_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =====================================================
# SHOUT-OUTS
# =====================================================
elif page == "Shout-Outs":
    st.markdown('<div class="section-title">Shout-Outs</div>', unsafe_allow_html=True)
    if shouts_df.empty:
        st.info("No shout-outs yet.")
    else:
        temp = shouts_df.copy()
        temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
        temp = temp.sort_values("date", ascending=False)
        for _, row in temp.iterrows():
            st.markdown(
                f"""
                <div class="card orange">
                    <div class="card-title">🏆 {row['category']} — {row['player']}</div>
                    <div>{row['reason']}</div>
                    <div style="margin-top:8px;font-size:0.85rem;">{format_date_value(row['date'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =====================================================
# TEAM PULSE
# =====================================================
elif page == "Team Pulse":
    st.markdown('<div class="section-title">Team Pulse</div>', unsafe_allow_html=True)
    st.caption("Quick anonymous check-in. Your voice helps the team grow.")

    with st.form("pulse_form"):
        mood = st.slider("How are you feeling about football this week?", 1, 5, 3)
        enjoyment = st.slider("Did you enjoy the last match or training?", 1, 5, 3)
        belief = st.slider("Do you feel the team is improving?", 1, 5, 3)
        support = st.slider("Do you feel supported by teammates?", 1, 5, 4)
        excited = st.slider("Are you looking forward to the next game?", 1, 5, 3)
        comment = st.text_area("Optional comment", placeholder="Type a quick thought if you want to…")

        if st.form_submit_button("Submit Team Pulse"):
            pulse_df.loc[len(pulse_df)] = [str(date.today()), mood, enjoyment, belief, support, excited, comment]
            save_csv(pulse_df, PULSE_FILE)
            st.success("Thanks — your voice helps the team grow.")

# =====================================================
# GEAR LEVEL
# =====================================================
elif page == "Gear Level":
    st.markdown('<div class="section-title">Gear Level</div>', unsafe_allow_html=True)
    for gear in ["Building", "Growing", "Competing", "Flying"]:
        orange = " orange" if gear == current_gear else ""
        targets_html = "".join([f"<li>{t}</li>" for t in next_targets(gear)])
        st.markdown(
            f"""
            <div class="card{orange}">
                <div class="card-title">{gear}</div>
                <div>{gear_description(gear)}</div>
                <div style="margin-top:10px;"><strong>Targets:</strong></div>
                <ul>{targets_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =====================================================
# PLAYER VOTES
# =====================================================
elif page == "Player Votes":
    st.markdown('<div class="section-title">Player of the Week Vote</div>', unsafe_allow_html=True)
    st.caption("Vote for teammates who lifted the team this week.")

    with st.form("votes_form"):
        category = st.selectbox("Vote category", ["Best Teammate", "Hardest Worker", "Most Improved"])
        player_name = st.text_input("Player name")
        if st.form_submit_button("Submit Vote"):
            if player_name.strip():
                votes_df.loc[len(votes_df)] = [str(date.today()), category, player_name.strip()]
                save_csv(votes_df, VOTES_FILE)
                st.success("Vote submitted.")
            else:
                st.error("Please enter a player name.")

    if not votes_df.empty:
        st.markdown('<div class="section-title">Latest Vote Results</div>', unsafe_allow_html=True)
        latest_vote_date = votes_df["date"].max()
        latest_votes = votes_df[votes_df["date"] == latest_vote_date].copy()
        grouped = latest_votes.groupby(["category", "player"]).size().reset_index(name="votes")
        grouped = grouped.sort_values(["category", "votes"], ascending=[True, False])

        for category_name in grouped["category"].unique():
            subset = grouped[grouped["category"] == category_name].head(3)
            inner = "".join([f"<div><strong>{r['player']}</strong> — {r['votes']} vote(s)</div>" for _, r in subset.iterrows()])
            st.markdown(
                f"""
                <div class="card orange">
                    <div class="card-title">{category_name}</div>
                    {inner}
                </div>
                """,
                unsafe_allow_html=True,
            )

# =====================================================
# COACH LOGIN
# =====================================================
elif page == "Coach Login":
    st.markdown('<div class="section-title">Coach / Admin Login</div>', unsafe_allow_html=True)
    pwd = st.text_input("Enter coach password", type="password")
    if st.button("Login"):
        if pwd == config.get("admin_password", "torque2026"):
            st.session_state.admin_logged_in = True
            st.session_state.page = "Dashboard"
            st.success("Coach access granted.")
            st.rerun()
        else:
            st.error("Incorrect password.")

# =====================================================
# PROTECTED ADMIN PAGES
# =====================================================
elif page in ADMIN_PAGES and not st.session_state.admin_logged_in:
    st.warning("Please use Coach Login first.")
    st.session_state.page = "Coach Login"
    st.rerun()

elif page == "Dashboard":
    st.markdown('<div class="section-title">Coach Dashboard</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        metric_tile("Matches Logged", len(matches_df), "")
        metric_tile("Pulse Responses", len(pulse_df), "")
    with c2:
        metric_tile("Confidence Avg", recent_average(matches_df, "confidence"), calculate_arrow(matches_df["confidence"]) if not matches_df.empty else "→")
        metric_tile("Enjoyment Avg", recent_average(matches_df, "enjoyment"), calculate_arrow(matches_df["enjoyment"]) if not matches_df.empty else "→")

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Current Gear</div>
            <div class="gear-pill">{current_gear}</div>
            <div>{gear_description(current_gear)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if current_mission is not None:
        st.markdown(
            f"""
            <div class="card orange">
                <div class="card-title">This Week’s Boost Preview</div>
                <div><strong>{current_mission.get('opponent', '')}</strong> — {format_date_value(current_mission.get('match_date', ''))}</div>
                <ul>
                    <li>{current_mission.get('m1', '')}</li>
                    <li>{current_mission.get('m2', '')}</li>
                    <li>{current_mission.get('m3', '')}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if current_match is not None:
        summary = str(current_match.get("summary", "")).strip()
        if not summary or summary.lower() == "nan":
            summary = build_summary(current_match)
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Latest Match Summary</div>
                <div>{summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif page == "Weekly Mission Editor":
    st.markdown('<div class="section-title">Weekly Mission Editor</div>', unsafe_allow_html=True)
    current = current_mission if current_mission is not None else pd.Series(dtype="object")

    with st.form("mission_editor_form"):
        opponent = st.text_input("Opponent", value=str(current.get("opponent", "")))
        default_date = pd.to_datetime(current.get("match_date", date.today()), errors="coerce")
        match_date = st.date_input("Match date", value=default_date.date() if pd.notna(default_date) else date.today())
        m1 = st.text_input("Mission 1", value=str(current.get("m1", "")))
        m2 = st.text_input("Mission 2", value=str(current.get("m2", "")))
        m3 = st.text_input("Mission 3", value=str(current.get("m3", "")))
        message = st.text_area("Manager’s message", value=str(current.get("message", "")))

        if st.form_submit_button("Save Weekly Mission"):
            missions_df.loc[len(missions_df)] = [str(date.today()), opponent, str(match_date), m1, m2, m3, message]
            save_csv(missions_df, MISSION_FILE)
            st.success("Weekly mission saved.")

elif page == "Match Review":
    st.markdown('<div class="section-title">Match Review</div>', unsafe_allow_html=True)

    with st.form("match_review_form"):
        match_date = st.date_input("Match date", value=date.today())
        opponent = st.text_input("Opponent")

        c1, c2 = st.columns(2)
        with c1:
            goals_for = st.number_input("Goals for", min_value=0, max_value=30, value=0)
        with c2:
            goals_against = st.number_input("Goals against", min_value=0, max_value=30, value=0)

        effort = st.slider("Effort", 1, 5, 3)
        teamwork = st.slider("Teamwork", 1, 5, 3)
        communication = st.slider("Communication", 1, 5, 3)
        confidence = st.slider("Confidence", 1, 5, 3)
        resilience = st.slider("Resilience", 1, 5, 3)
        organisation = st.slider("Organisation", 1, 5, 3)
        enjoyment = st.slider("Enjoyment", 1, 5, 3)

        positive_1 = st.text_input("Positive 1")
        positive_2 = st.text_input("Positive 2")
        positive_3 = st.text_input("Positive 3")
        next_focus = st.text_input("Next focus")

        mission_1_achieved = st.checkbox("Mission 1 achieved")
        mission_2_achieved = st.checkbox("Mission 2 achieved")
        mission_3_achieved = st.checkbox("Mission 3 achieved")

        if st.form_submit_button("Save Match Review"):
            row = {
                "match_date": str(match_date),
                "opponent": opponent,
                "goals_for": goals_for,
                "goals_against": goals_against,
                "effort": effort,
                "teamwork": teamwork,
                "communication": communication,
                "confidence": confidence,
                "resilience": resilience,
                "organisation": organisation,
                "enjoyment": enjoyment,
                "positive_1": positive_1,
                "positive_2": positive_2,
                "positive_3": positive_3,
                "next_focus": next_focus,
                "mission_1_achieved": mission_1_achieved,
                "mission_2_achieved": mission_2_achieved,
                "mission_3_achieved": mission_3_achieved,
            }
            row["summary"] = build_summary(row)
            matches_df.loc[len(matches_df)] = [row.get(col, "") for col in MATCH_COLUMNS]
            save_csv(matches_df, MATCH_FILE)
            st.success("Match review saved.")
            st.info(row["summary"])

elif page == "Shout-Out Manager":
    st.markdown('<div class="section-title">Shout-Out Manager</div>', unsafe_allow_html=True)

    with st.form("shout_form"):
        shout_date = st.date_input("Date", value=date.today())
        category = st.selectbox(
            "Category",
            ["Team Player", "Hardest Worker", "Most Improved", "Brave Moment", "Encourager of the Week"],
        )
        player = st.text_input("Player")
        reason = st.text_area("Reason")

        if st.form_submit_button("Add Shout-Out"):
            if player.strip() and reason.strip():
                shouts_df.loc[len(shouts_df)] = [str(shout_date), category, player.strip(), reason.strip()]
                save_csv(shouts_df, SHOUT_FILE)
                st.success("Shout-out added.")
            else:
                st.error("Please complete player and reason.")

    if not shouts_df.empty:
        temp = shouts_df.copy()
        temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
        temp = temp.sort_values("date", ascending=False)
        st.dataframe(temp, use_container_width=True, hide_index=True)

elif page == "Pulse Insights":
    st.markdown('<div class="section-title">Pulse Insights</div>', unsafe_allow_html=True)

    if pulse_df.empty:
        st.info("No pulse responses yet.")
    else:
        temp = pulse_df.copy()
        temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
        temp = temp.sort_values("date")

        c1, c2 = st.columns(2)
        with c1:
            metric_tile("Mood", pd.to_numeric(temp["mood"], errors="coerce").mean(), "")
            metric_tile("Enjoyment", pd.to_numeric(temp["enjoyment"], errors="coerce").mean(), "")
            metric_tile("Belief", pd.to_numeric(temp["belief"], errors="coerce").mean(), "")
        with c2:
            metric_tile("Support", pd.to_numeric(temp["support"], errors="coerce").mean(), "")
            metric_tile("Excitement", pd.to_numeric(temp["excited"], errors="coerce").mean(), "")

        for col, label in [
            ("mood", "Mood"),
            ("enjoyment", "Enjoyment"),
            ("belief", "Belief in Improvement"),
            ("support", "Teammate Support"),
            ("excited", "Excitement"),
        ]:
            st.markdown(f'<div class="card-title">{label}</div>', unsafe_allow_html=True)
            chart = temp[["date", col]].copy()
            chart[col] = pd.to_numeric(chart[col], errors="coerce")
            chart = chart.dropna().set_index("date")
            if not chart.empty:
                st.line_chart(chart[col], height=180)

        comments = temp[temp["comment"].astype(str).str.strip() != ""]
        if not comments.empty:
            st.markdown('<div class="section-title">Anonymous Comments</div>', unsafe_allow_html=True)
            for _, row in comments.tail(10).iterrows():
                st.markdown(
                    f"""
                    <div class="card">
                        <div>{row['comment']}</div>
                        <div style="margin-top:8px;font-size:0.85rem;color:#bbbbbb;">{format_date_value(row['date'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

elif page == "Principles Editor":
    st.markdown('<div class="section-title">Principles Editor</div>', unsafe_allow_html=True)
    current_principles = config.get("principles", [])

    with st.form("principles_form"):
        team_name = st.text_input("Team name", value=config.get("team_name", ""))
        app_title = st.text_input("App title", value=config.get("app_title", ""))
        tagline = st.text_input("Tagline", value=config.get("tagline", ""))
        motto = st.text_area("Motto", value=config.get("motto", ""))
        identity = st.text_area("Identity statement", value=config.get("identity", ""))

        principles = []
        for i in range(6):
            default_val = current_principles[i] if i < len(current_principles) else ""
            principles.append(st.text_input(f"Principle {i + 1}", value=default_val))

        gear = st.selectbox(
            "Current gear",
            ["Building", "Growing", "Competing", "Flying"],
            index=["Building", "Growing", "Competing", "Flying"].index(config.get("gear", "Growing")),
        )
        admin_password = st.text_input("Admin password", value=config.get("admin_password", "torque2026"))

        if st.form_submit_button("Save Team Settings"):
            new_config = {
                "team_name": team_name,
                "app_title": app_title,
                "tagline": tagline,
                "motto": motto,
                "identity": identity,
                "principles": [p for p in principles if p.strip()],
                "admin_password": admin_password,
                "gear": gear,
            }
            save_config(new_config)
            st.success("Team settings saved.")

elif page == "Summary Generator":
    st.markdown('<div class="section-title">Summary Generator</div>', unsafe_allow_html=True)

    if matches_df.empty:
        st.info("No match review available yet.")
    else:
        latest = latest_row(matches_df, "match_date")
        generated = build_summary(latest)
        st.text_area("Latest Momentum Summary", value=generated, height=180)

        if st.button("Save Summary to Latest Match"):
            temp = matches_df.copy()
            temp.loc[temp.index[-1], "summary"] = generated
            save_csv(temp, MATCH_FILE)
            st.success("Summary saved.")

elif page == "Log Out":
    st.session_state.admin_logged_in = False
    st.session_state.page = "Home"
    st.success("You have been logged out.")
    st.rerun()

st.markdown(
    '<div class="footer-note">TorqueSpeed Momentum • Built on effort. Driven by progress.</div>',
    unsafe_allow_html=True,
)
