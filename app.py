import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, date
import json
import math

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="TorqueSpeed Momentum",
    page_icon="⚽",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# =====================================================
# STORAGE SETUP
# =====================================================
BASE_DIR = Path("torquespeed_momentum_data")
BASE_DIR.mkdir(exist_ok=True)

CONFIG_FILE = BASE_DIR / "team_config.json"
MISSION_FILE = BASE_DIR / "weekly_mission.csv"
MATCH_FILE = BASE_DIR / "match_reviews.csv"
SHOUTOUT_FILE = BASE_DIR / "shoutouts.csv"
PULSE_FILE = BASE_DIR / "pulse_responses.csv"
VOTE_FILE = BASE_DIR / "player_votes.csv"
LOGO_FILE = Path("/mnt/data/0ACD4532-615F-474E-AAF4-403942F8E750.jpeg")

# =====================================================
# DEFAULT DATA
# =====================================================
DEFAULT_CONFIG = {
    "team_name": "TorqueSpeed FC U14",
    "app_title": "TorqueSpeed Momentum",
    "tagline": "Built on effort. Driven by progress.",
    "motto": "More than a scoreline. We track how we grow, compete and rise together.",
    "identity_statement": "We are a new team building confidence, teamwork, courage and belief every single week.",
    "principles": [
        "We support each other",
        "We never stop trying",
        "We learn from mistakes",
        "We play with courage",
        "We improve every week",
        "We keep our heads up"
    ],
    "current_gear": "Growing",
    "admin_password": "torque2026"
}

MATCH_COLUMNS = [
    "match_date", "opponent", "goals_for", "goals_against",
    "effort", "teamwork", "communication", "confidence",
    "resilience", "organisation", "enjoyment",
    "positive_1", "positive_2", "positive_3", "next_focus",
    "mission_1_achieved", "mission_2_achieved", "mission_3_achieved",
    "summary"
]

PULSE_COLUMNS = [
    "response_date", "mood", "enjoyment", "improvement_belief",
    "teammate_support", "excitement", "comment"
]

SHOUTOUT_COLUMNS = ["date", "category", "player_name", "reason"]
VOTE_COLUMNS = ["vote_date", "category", "player_name"]
MISSION_COLUMNS = [
    "created_date", "opponent", "match_date", "mission_1",
    "mission_2", "mission_3", "manager_message"
]

# =====================================================
# INITIALISE FILES
# =====================================================
def ensure_files():
    if not CONFIG_FILE.exists():
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)

    if not MISSION_FILE.exists():
        pd.DataFrame([
            {
                "created_date": str(date.today()),
                "opponent": "Next Opponent",
                "match_date": str(date.today()),
                "mission_1": "Communicate louder",
                "mission_2": "Keep shape when defending",
                "mission_3": "Heads up after mistakes",
                "manager_message": "Progress comes from effort, teamwork and belief."
            }
        ]).to_csv(MISSION_FILE, index=False)

    if not MATCH_FILE.exists():
        pd.DataFrame(columns=MATCH_COLUMNS).to_csv(MATCH_FILE, index=False)

    if not SHOUTOUT_FILE.exists():
        pd.DataFrame(columns=SHOUTOUT_COLUMNS).to_csv(SHOUTOUT_FILE, index=False)

    if not PULSE_FILE.exists():
        pd.DataFrame(columns=PULSE_COLUMNS).to_csv(PULSE_FILE, index=False)

    if not VOTE_FILE.exists():
        pd.DataFrame(columns=VOTE_COLUMNS).to_csv(VOTE_FILE, index=False)

ensure_files()

# =====================================================
# HELPERS
# =====================================================
def load_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def read_csv_safe(path, columns=None):
    if path.exists():
        df = pd.read_csv(path)
        if columns:
            for col in columns:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[columns]
        return df
    return pd.DataFrame(columns=columns or [])


def save_csv(df, path):
    df.to_csv(path, index=False)


def latest_mission():
    df = read_csv_safe(MISSION_FILE, MISSION_COLUMNS)
    if df.empty:
        return None
    return df.iloc[-1].to_dict()


def latest_match():
    df = read_csv_safe(MATCH_FILE, MATCH_COLUMNS)
    if df.empty:
        return None
    try:
        df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
        df = df.sort_values("match_date")
    except Exception:
        pass
    return df.iloc[-1].to_dict()


def latest_shoutouts(n=3):
    df = read_csv_safe(SHOUTOUT_FILE, SHOUTOUT_COLUMNS)
    if df.empty:
        return df
    try:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date", ascending=False)
    except Exception:
        pass
    return df.head(n)


def get_matches_sorted():
    df = read_csv_safe(MATCH_FILE, MATCH_COLUMNS)
    if df.empty:
        return df
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    return df.sort_values("match_date")


def get_pulse_sorted():
    df = read_csv_safe(PULSE_FILE, PULSE_COLUMNS)
    if df.empty:
        return df
    df["response_date"] = pd.to_datetime(df["response_date"], errors="coerce")
    return df.sort_values("response_date")


def calculate_gear(matches_df, pulse_df, manual_gear=None):
    if manual_gear and manual_gear.strip():
        return manual_gear

    if matches_df.empty:
        return "Building"

    recent = matches_df.tail(5).copy()
    metric_cols = ["effort", "teamwork", "communication", "confidence", "resilience", "organisation", "enjoyment"]
    for col in metric_cols:
        recent[col] = pd.to_numeric(recent[col], errors="coerce")

    avg_effort = recent["effort"].mean()
    avg_teamwork = recent["teamwork"].mean()
    avg_comms = recent["communication"].mean()
    avg_conf = recent["confidence"].mean()
    avg_res = recent["resilience"].mean()
    avg_enj = recent["enjoyment"].mean()

    mission_cols = ["mission_1_achieved", "mission_2_achieved", "mission_3_achieved"]
    mission_score = 0
    for col in mission_cols:
        if col in recent.columns:
            mission_score += recent[col].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).sum()

    pulse_good = False
    if not pulse_df.empty:
        recent_pulse = pulse_df.tail(10).copy()
        for c in ["mood", "enjoyment", "improvement_belief", "teammate_support", "excitement"]:
            recent_pulse[c] = pd.to_numeric(recent_pulse[c], errors="coerce")
        pulse_good = recent_pulse[["mood", "enjoyment", "improvement_belief", "teammate_support", "excitement"]].mean().mean() >= 4

    if avg_enj >= 4 and avg_res >= 4 and avg_conf >= 4 and mission_score >= 6 and pulse_good:
        return "Flying"
    if avg_conf >= 3.5 and avg_comms >= 3.5 and mission_score >= 4:
        return "Competing"
    if len(matches_df) >= 3 and avg_effort >= 3.5 and avg_teamwork >= 3.5:
        return "Growing"
    return "Building"


def gear_description(gear):
    desc = {
        "Building": "Learning the basics, growing together and laying strong foundations.",
        "Growing": "Confidence and teamwork are improving. Momentum is building.",
        "Competing": "The team is becoming organised, confident and harder to play against.",
        "Flying": "Strong energy, belief and togetherness. Full momentum mode."
    }
    return desc.get(gear, "Progress is happening every week.")


def next_gear_targets(gear):
    targets = {
        "Building": [
            "Average effort above 3.5",
            "Average teamwork above 3.5",
            "Keep showing up and working hard"
        ],
        "Growing": [
            "Communication average above 3.5",
            "Confidence average above 3.5",
            "Complete more match missions"
        ],
        "Competing": [
            "Enjoyment average above 4",
            "Resilience average above 4",
            "Strong recent mission success"
        ],
        "Flying": [
            "Keep standards high",
            "Keep supporting each other",
            "Protect the momentum"
        ],
    }
    return targets.get(gear, [])


def build_summary(row):
    positives = [
        str(row.get("positive_1", "")).strip(),
        str(row.get("positive_2", "")).strip(),
        str(row.get("positive_3", "")).strip(),
    ]
    positives = [p for p in positives if p and p.lower() != "nan"]

    score_part = f"The result against {row.get('opponent', 'the opposition')} was {int(row.get('goals_for', 0))}-{int(row.get('goals_against', 0))},"

    strengths = []
    for metric, label in [
        ("effort", "effort"),
        ("teamwork", "teamwork"),
        ("communication", "communication"),
        ("confidence", "confidence"),
        ("resilience", "resilience"),
        ("organisation", "organisation"),
        ("enjoyment", "energy and enjoyment"),
    ]:
        try:
            if float(row.get(metric, 0)) >= 4:
                strengths.append(label)
        except Exception:
            pass

    if strengths:
        strengths_text = ", ".join(strengths[:-1]) + (" and " + strengths[-1] if len(strengths) > 1 else strengths[0])
        mid = f" but the team showed strong {strengths_text}."
    else:
        mid = " but there were still important positives to build on."

    if positives:
        pos_text = " ".join([f"Positive signs included {positives[0]}." ] + [f"Also, {p.lower()}." for p in positives[1:]])
    else:
        pos_text = " The team kept working and has clear areas to build from."

    next_focus = str(row.get("next_focus", "")).strip()
    if next_focus and next_focus.lower() != "nan":
        end = f" Next focus: {next_focus}."
    else:
        end = " Keep building confidence, shape and belief next time out."

    return score_part + mid + " " + pos_text + end


def metric_card(label, value, suffix="/5"):
    v = "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.1f}{suffix}"
    st.markdown(
        f"""
        <div class='ts-card stat-card'>
            <div class='small-label'>{label}</div>
            <div class='stat-number'>{v}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_card(title, content, orange=False):
    cls = "ts-card orange-card" if orange else "ts-card"
    st.markdown(f"<div class='{cls}'><div class='card-title'>{title}</div>{content}</div>", unsafe_allow_html=True)


def show_logo():
    if LOGO_FILE.exists():
        st.image(str(LOGO_FILE), width=220)


def plot_metric(df, metric, label):
    if df.empty:
        st.info("No match data yet.")
        return
    chart_df = df[["match_date", metric]].copy()
    chart_df[metric] = pd.to_numeric(chart_df[metric], errors="coerce")
    chart_df = chart_df.dropna()
    if chart_df.empty:
        st.info("No data for this metric yet.")
        return
    chart_df = chart_df.set_index("match_date")
    st.line_chart(chart_df[metric], height=180)
    st.caption(label)


def latest_vote_results():
    df = read_csv_safe(VOTE_FILE, VOTE_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=["category", "player_name", "votes"])
    latest_date = df["vote_date"].max()
    recent = df[df["vote_date"] == latest_date].copy()
    res = recent.groupby(["category", "player_name"]).size().reset_index(name="votes")
    res = res.sort_values(["category", "votes"], ascending=[True, False])
    return res

# =====================================================
# STYLING
# =====================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f0f0f 0%, #151515 55%, #1b1b1b 100%);
        color: #ffffff;
    }
    [data-testid="stHeader"] {background: rgba(0,0,0,0);}
    [data-testid="stSidebar"] {background: #111111;}
    h1, h2, h3, h4, h5, h6, p, div, span, label { color: #ffffff; }
    .main-title {
        font-size: 2rem;
        font-weight: 800;
        text-align: center;
        margin-top: 0.2rem;
        color: #ffffff;
    }
    .tagline {
        text-align: center;
        color: #ff7a00;
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.3rem;
    }
    .motto {
        text-align: center;
        color: #dddddd;
        font-size: 0.95rem;
        margin-bottom: 1rem;
    }
    .ts-card {
        background: #1a1a1a;
        border: 1px solid rgba(255,122,0,0.18);
        border-radius: 18px;
        padding: 16px 16px 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.28);
    }
    .orange-card {
        background: linear-gradient(135deg, #ff7a00 0%, #ff9433 100%);
        color: #111111;
        border: none;
    }
    .orange-card .card-title, .orange-card div, .orange-card p, .orange-card li {
        color: #111111 !important;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .small-label {
        color: #cfcfcf;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .stat-number {
        font-size: 1.55rem;
        font-weight: 800;
        color: #ff7a00;
    }
    .stat-card {
        text-align: center;
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .principle-card {
        background: #1e1e1e;
        border-left: 5px solid #ff7a00;
        border-radius: 16px;
        padding: 14px;
        margin-bottom: 10px;
        font-weight: 700;
    }
    .section-label {
        color: #ff7a00;
        font-weight: 800;
        font-size: 1.1rem;
        margin-top: 0.6rem;
        margin-bottom: 0.5rem;
    }
    .pill {
        display: inline-block;
        background: #ff7a00;
        color: #111111;
        font-weight: 800;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-bottom: 8px;
    }
    .gear-box {
        border-radius: 18px;
        padding: 16px;
        background: linear-gradient(135deg, #242424 0%, #111111 100%);
        border: 1px solid rgba(255,122,0,0.25);
        margin-bottom: 12px;
    }
    .gear-title {
        color: #ff7a00;
        font-size: 1.3rem;
        font-weight: 900;
    }
    .footer-note {
        text-align: center;
        color: #bbbbbb;
        font-size: 0.82rem;
        margin-top: 1rem;
    }
    .stButton>button {
        border-radius: 999px;
        border: none;
        background: #ff7a00;
        color: #111111;
        font-weight: 800;
        width: 100%;
    }
    .stTextInput>div>div>input, .stTextArea textarea, .stDateInput input, .stNumberInput input {
        border-radius: 12px !important;
    }
    div[data-baseweb="select"] > div {
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# SESSION STATE
# =====================================================
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

config = load_config()
matches_df = get_matches_sorted()
pulse_df = get_pulse_sorted()
current_gear = calculate_gear(matches_df, pulse_df, manual_gear=config.get("current_gear", "Growing"))
mission = latest_mission()
last_match = latest_match()
shouts = latest_shoutouts(3)

# =====================================================
# HEADER
# =====================================================
show_logo()
st.markdown(f"<div class='main-title'>{config.get('app_title', 'TorqueSpeed Momentum')}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='tagline'>{config.get('tagline', '')}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='motto'>{config.get('motto', '')}</div>", unsafe_allow_html=True)

# =====================================================
# NAVIGATION
# =====================================================
player_pages = [
    "Home", "Our Team", "This Week’s Boost", "Momentum Tracker",
    "Shout-Outs", "Team Pulse", "Gear Level", "Player Votes"
]
admin_pages = [
    "Admin Login", "Dashboard", "Weekly Mission Editor", "Match Review",
    "Shout-Out Manager", "Pulse Insights", "Principles Editor", "Summary Generator"
]

with st.sidebar:
    st.markdown("## Player View")
    page = st.radio("Go to", player_pages + admin_pages, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Players use the main pages. Coach/admin uses the password-protected area.")

# =====================================================
# PLAYER PAGES
# =====================================================
if page == "Home":
    if mission:
        info_card(
            "⚡ This Week’s Boost",
            f"<ul><li>{mission.get('mission_1', '')}</li><li>{mission.get('mission_2', '')}</li><li>{mission.get('mission_3', '')}</li></ul>",
            orange=True,
        )

    if last_match:
        content = ""
        for p in [last_match.get("positive_1", ""), last_match.get("positive_2", ""), last_match.get("positive_3", "")]:
            if str(p).strip() and str(p).lower() != "nan":
                content += f"<div>• {p}</div>"
        if not content:
            content = "<div>• More match positives will appear here once reviews are added.</div>"
        info_card("🧡 Last Match Positives", content)
    else:
        info_card("🧡 Last Match Positives", "<div>• Match positives will appear here after the first review is logged.</div>")

    if not shouts.empty:
        content = ""
        for _, row in shouts.iterrows():
            content += f"<div><strong>{row['category']}:</strong> {row['player_name']}</div><div style='color:#cccccc;margin-bottom:8px;'>{row['reason']}</div>"
        info_card("🏆 Latest Shout-Outs", content, orange=True)
    else:
        info_card("🏆 Latest Shout-Outs", "<div>Shout-outs will appear here soon.</div>", orange=True)

    info_card(
        "🚀 Current Gear",
        f"<div class='pill'>{current_gear}</div><div>{gear_description(current_gear)}</div><div style='margin-top:10px;'><strong>Next targets:</strong><ul>{''.join([f'<li>{t}</li>' for t in next_gear_targets(current_gear)])}</ul></div>",
    )

    st.markdown("<div class='footer-note'>Open on mobile, save to home screen, and keep building momentum.</div>", unsafe_allow_html=True)

elif page == "Our Team":
    st.markdown("<div class='section-label'>Our Team Identity</div>", unsafe_allow_html=True)
    info_card("Team Motto", f"<div>{config.get('motto', '')}</div>", orange=True)
    info_card("What kind of team are we becoming?", f"<div>{config.get('identity_statement', '')}</div>")
    st.markdown("<div class='section-label'>Our Principles</div>", unsafe_allow_html=True)
    for p in config.get("principles", []):
        st.markdown(f"<div class='principle-card'>🧡 {p}</div>", unsafe_allow_html=True)

elif page == "This Week’s Boost":
    if mission:
        match_date = mission.get("match_date", "")
        opp = mission.get("opponent", "Next Opponent")
        info_card("Upcoming Fixture", f"<div><strong>Opponent:</strong> {opp}</div><div><strong>Date:</strong> {match_date}</div>", orange=True)
        for idx, m in enumerate([mission.get("mission_1", ""), mission.get("mission_2", ""), mission.get("mission_3", "")], start=1):
            info_card(f"Mission {idx}", f"<div>{m}</div>")
        info_card("Manager’s Message", f"<div>{mission.get('manager_message', '')}</div>")
    else:
        st.info("No weekly mission has been set yet.")

elif page == "Momentum Tracker":
    st.markdown("<div class='section-label'>Momentum Tracker</div>", unsafe_allow_html=True)
    st.caption("We track progress, effort, confidence and teamwork — not just scorelines.")
    if matches_df.empty:
        st.info("No match data logged yet.")
    else:
        for metric, label in [
            ("effort", "Effort"),
            ("teamwork", "Teamwork"),
            ("communication", "Communication"),
            ("confidence", "Confidence"),
            ("resilience", "Resilience"),
            ("organisation", "Organisation"),
            ("enjoyment", "Enjoyment"),
        ]:
            info_card(label, "")
            plot_metric(matches_df, metric, label)

        latest = matches_df.iloc[-1]
        content = ""
        for key in ["positive_1", "positive_2", "positive_3"]:
            value = str(latest.get(key, "")).strip()
            if value and value.lower() != "nan":
                content += f"<div>• {value}</div>"
        info_card("Wins Beyond the Scoreline", content if content else "<div>Track progress after each match.</div>", orange=True)

elif page == "Shout-Outs":
    all_shouts = read_csv_safe(SHOUTOUT_FILE, SHOUTOUT_COLUMNS)
    if all_shouts.empty:
        st.info("No shout-outs yet.")
    else:
        all_shouts["date"] = pd.to_datetime(all_shouts["date"], errors="coerce")
        all_shouts = all_shouts.sort_values("date", ascending=False)
        for _, row in all_shouts.iterrows():
            info_card(
                f"🏆 {row['category']} — {row['player_name']}",
                f"<div>{row['reason']}</div><div style='margin-top:8px;color:#bbbbbb;'>Date: {row['date'].date() if pd.notna(row['date']) else ''}</div>",
                orange=True,
            )

elif page == "Team Pulse":
    st.markdown("<div class='section-label'>Team Pulse</div>", unsafe_allow_html=True)
    st.caption("Quick anonymous check-in. Your voice helps the team grow.")
    with st.form("pulse_form"):
        mood = st.slider("How are you feeling about football this week?", 1, 5, 3)
        enjoyment = st.slider("Did you enjoy the last match or training?", 1, 5, 3)
        improvement_belief = st.slider("Do you feel the team is improving?", 1, 5, 3)
        teammate_support = st.slider("Do you feel supported by teammates?", 1, 5, 4)
        excitement = st.slider("Are you looking forward to the next game?", 1, 5, 3)
        comment = st.text_area("Optional comment", placeholder="Type a quick thought if you want to…")
        submitted = st.form_submit_button("Submit Team Pulse")
        if submitted:
            pulse = read_csv_safe(PULSE_FILE, PULSE_COLUMNS)
            pulse.loc[len(pulse)] = [str(date.today()), mood, enjoyment, improvement_belief, teammate_support, excitement, comment]
            save_csv(pulse, PULSE_FILE)
            st.success("Thanks — your voice helps the team grow.")

elif page == "Gear Level":
    st.markdown("<div class='section-label'>Gear Level</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='gear-box'><div class='gear-title'>Current Gear: {current_gear}</div><div style='margin-top:6px;'>{gear_description(current_gear)}</div></div>", unsafe_allow_html=True)
    for gear in ["Building", "Growing", "Competing", "Flying"]:
        targets = "".join([f"<li>{t}</li>" for t in next_gear_targets(gear)])
        info_card(gear, f"<div>{gear_description(gear)}</div><div style='margin-top:8px;'><strong>Targets:</strong><ul>{targets}</ul></div>", orange=(gear == current_gear))

elif page == "Player Votes":
    st.markdown("<div class='section-label'>Player of the Week Vote</div>", unsafe_allow_html=True)
    st.caption("Vote for teammates who lifted the team this week.")
    with st.form("vote_form"):
        cat = st.selectbox("Vote category", ["Best Teammate", "Hardest Worker", "Most Improved"])
        name = st.text_input("Player name")
        submit_vote = st.form_submit_button("Submit Vote")
        if submit_vote:
            if name.strip():
                votes = read_csv_safe(VOTE_FILE, VOTE_COLUMNS)
                votes.loc[len(votes)] = [str(date.today()), cat, name.strip()]
                save_csv(votes, VOTE_FILE)
                st.success("Vote submitted.")
            else:
                st.error("Please enter a player name.")

    results = latest_vote_results()
    if not results.empty:
        st.markdown("<div class='section-label'>Latest Vote Results</div>", unsafe_allow_html=True)
        for category in results["category"].unique():
            subset = results[results["category"] == category].head(3)
            content = "".join([f"<div><strong>{r['player_name']}</strong> — {r['votes']} vote(s)</div>" for _, r in subset.iterrows()])
            info_card(category, content, orange=True)

# =====================================================
# ADMIN AUTH
# =====================================================
def admin_login_page():
    st.markdown("<div class='section-label'>Admin Login</div>", unsafe_allow_html=True)
    with st.form("admin_login"):
        pwd = st.text_input("Enter admin password", type="password")
        login = st.form_submit_button("Login")
        if login:
            if pwd == config.get("admin_password", "torque2026"):
                st.session_state.admin_authenticated = True
                st.success("Admin access granted.")
            else:
                st.error("Incorrect password.")


requires_auth = page in admin_pages and page != "Admin Login"
if page == "Admin Login":
    admin_login_page()
elif requires_auth and not st.session_state.admin_authenticated:
    st.warning("Please log in to access admin pages.")
    admin_login_page()
elif st.session_state.admin_authenticated and page == "Dashboard":
    st.markdown("<div class='section-label'>Admin Dashboard</div>", unsafe_allow_html=True)
    latest_conf = pd.to_numeric(matches_df["confidence"], errors="coerce").tail(5).mean() if not matches_df.empty else np.nan
    latest_enj = pd.to_numeric(matches_df["enjoyment"], errors="coerce").tail(5).mean() if not matches_df.empty else np.nan
    pulse_count = len(pulse_df)
    c1, c2 = st.columns(2)
    with c1:
        metric_card("Matches Logged", float(len(matches_df)) if len(matches_df) else 0, suffix="")
        metric_card("Confidence Avg", latest_conf)
        metric_card("Current Gear", 0, suffix="")
        st.markdown(f"<div class='ts-card stat-card'><div class='small-label'>Current Gear</div><div class='stat-number'>{current_gear}</div></div>", unsafe_allow_html=True)
    with c2:
        metric_card("Pulse Responses", float(pulse_count) if pulse_count else 0, suffix="")
        metric_card("Enjoyment Avg", latest_enj)
        metric_card("Shout-Outs", float(len(read_csv_safe(SHOUTOUT_FILE, SHOUTOUT_COLUMNS))), suffix="")

    if mission:
        info_card("This Week’s Boost Preview", f"<div><strong>{mission.get('opponent','')}</strong> — {mission.get('match_date','')}</div><ul><li>{mission.get('mission_1','')}</li><li>{mission.get('mission_2','')}</li><li>{mission.get('mission_3','')}</li></ul>", orange=True)
    if last_match:
        summary = last_match.get("summary", "") or build_summary(last_match)
        info_card("Latest Match Summary", f"<div>{summary}</div>")

elif st.session_state.admin_authenticated and page == "Weekly Mission Editor":
    st.markdown("<div class='section-label'>Weekly Mission Editor</div>", unsafe_allow_html=True)
    m = mission or {}
    with st.form("mission_editor"):
        opponent = st.text_input("Opponent", value=m.get("opponent", ""))
        match_date = st.date_input("Match date", value=pd.to_datetime(m.get("match_date", date.today()), errors="coerce").date() if m.get("match_date") else date.today())
        mission_1 = st.text_input("Mission 1", value=m.get("mission_1", ""))
        mission_2 = st.text_input("Mission 2", value=m.get("mission_2", ""))
        mission_3 = st.text_input("Mission 3", value=m.get("mission_3", ""))
        manager_message = st.text_area("Manager’s message", value=m.get("manager_message", ""))
        save_btn = st.form_submit_button("Save Weekly Mission")
        if save_btn:
            df = read_csv_safe(MISSION_FILE, MISSION_COLUMNS)
            df.loc[len(df)] = [str(date.today()), opponent, str(match_date), mission_1, mission_2, mission_3, manager_message]
            save_csv(df, MISSION_FILE)
            st.success("Weekly mission saved.")

elif st.session_state.admin_authenticated and page == "Match Review":
    st.markdown("<div class='section-label'>Match Review</div>", unsafe_allow_html=True)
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

        submitted = st.form_submit_button("Save Match Review")
        if submitted:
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
            df = read_csv_safe(MATCH_FILE, MATCH_COLUMNS)
            df.loc[len(df)] = [row.get(col, "") for col in MATCH_COLUMNS]
            save_csv(df, MATCH_FILE)
            st.success("Match review saved.")
            st.info(row["summary"])

elif st.session_state.admin_authenticated and page == "Shout-Out Manager":
    st.markdown("<div class='section-label'>Shout-Out Manager</div>", unsafe_allow_html=True)
    with st.form("shoutout_form"):
        shout_date = st.date_input("Date", value=date.today())
        category = st.selectbox("Category", ["Team Player", "Hardest Worker", "Most Improved", "Brave Moment", "Encourager of the Week"])
        player_name = st.text_input("Player name")
        reason = st.text_area("Reason")
        add_shout = st.form_submit_button("Add Shout-Out")
        if add_shout:
            if player_name.strip() and reason.strip():
                df = read_csv_safe(SHOUTOUT_FILE, SHOUTOUT_COLUMNS)
                df.loc[len(df)] = [str(shout_date), category, player_name.strip(), reason.strip()]
                save_csv(df, SHOUTOUT_FILE)
                st.success("Shout-out added.")
            else:
                st.error("Please complete player name and reason.")

    existing = read_csv_safe(SHOUTOUT_FILE, SHOUTOUT_COLUMNS)
    if not existing.empty:
        st.markdown("### Existing shout-outs")
        st.dataframe(existing.sort_values("date", ascending=False), use_container_width=True, hide_index=True)

elif st.session_state.admin_authenticated and page == "Pulse Insights":
    st.markdown("<div class='section-label'>Pulse Insights</div>", unsafe_allow_html=True)
    if pulse_df.empty:
        st.info("No pulse responses yet.")
    else:
        metric_names = [
            ("mood", "Mood"),
            ("enjoyment", "Enjoyment"),
            ("improvement_belief", "Belief in Improvement"),
            ("teammate_support", "Teammate Support"),
            ("excitement", "Excitement")
        ]
        c1, c2 = st.columns(2)
        with c1:
            for col, label in metric_names[:3]:
                metric_card(label, pd.to_numeric(pulse_df[col], errors="coerce").mean())
        with c2:
            for col, label in metric_names[3:]:
                metric_card(label, pd.to_numeric(pulse_df[col], errors="coerce").mean())

        for col, label in metric_names:
            info_card(label, "")
            chart_df = pulse_df[["response_date", col]].copy()
            chart_df[col] = pd.to_numeric(chart_df[col], errors="coerce")
            chart_df = chart_df.dropna().set_index("response_date")
            if not chart_df.empty:
                st.line_chart(chart_df[col], height=180)

        comments = pulse_df[pulse_df["comment"].astype(str).str.strip() != ""]["response_date", "comment"] if False else pulse_df[["response_date", "comment"]]
        comments = comments[comments["comment"].astype(str).str.strip() != ""]
        if not comments.empty:
            st.markdown("### Anonymous comments")
            for _, row in comments.tail(10).iterrows():
                info_card("Comment", f"<div>{row['comment']}</div><div style='margin-top:8px;color:#bbbbbb;'>{str(row['response_date']).split(' ')[0]}</div>")

elif st.session_state.admin_authenticated and page == "Principles Editor":
    st.markdown("<div class='section-label'>Principles Editor</div>", unsafe_allow_html=True)
    with st.form("principles_form"):
        team_name = st.text_input("Team name", value=config.get("team_name", ""))
        app_title = st.text_input("App title", value=config.get("app_title", ""))
        tagline = st.text_input("Tagline", value=config.get("tagline", ""))
        motto = st.text_area("Motto", value=config.get("motto", ""))
        identity_statement = st.text_area("Identity statement", value=config.get("identity_statement", ""))
        principles = []
        current_principles = config.get("principles", [])
        for i in range(6):
            default_val = current_principles[i] if i < len(current_principles) else ""
            principles.append(st.text_input(f"Principle {i+1}", value=default_val))
        current_gear_sel = st.selectbox("Current gear", ["Building", "Growing", "Competing", "Flying"], index=["Building", "Growing", "Competing", "Flying"].index(config.get("current_gear", "Growing")))
        admin_password = st.text_input("Admin password", value=config.get("admin_password", "torque2026"))
        save_config_btn = st.form_submit_button("Save Team Settings")
        if save_config_btn:
            new_config = {
                "team_name": team_name,
                "app_title": app_title,
                "tagline": tagline,
                "motto": motto,
                "identity_statement": identity_statement,
                "principles": [p for p in principles if p.strip()],
                "current_gear": current_gear_sel,
                "admin_password": admin_password,
            }
            save_config(new_config)
            st.success("Team settings saved.")

elif st.session_state.admin_authenticated and page == "Summary Generator":
    st.markdown("<div class='section-label'>Summary Generator</div>", unsafe_allow_html=True)
    if matches_df.empty:
        st.info("No match review available yet.")
    else:
        latest = matches_df.iloc[-1].to_dict()
        generated = build_summary(latest)
        st.text_area("Latest Momentum Summary", value=generated, height=180)
        if st.button("Save Summary to Latest Match"):
            df = read_csv_safe(MATCH_FILE, MATCH_COLUMNS)
            if not df.empty:
                df.loc[df.index[-1], "summary"] = generated
                save_csv(df, MATCH_FILE)
                st.success("Summary saved to latest match.")

st.markdown("<div class='footer-note'>TorqueSpeed Momentum • Built on effort. Driven by progress.</div>", unsafe_allow_html=True)
