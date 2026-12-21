import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from hr_attrition.service import explain, predict, public_view

st.set_page_config(page_title="Attrition risk check", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"] { display: none; }
    .stApp { background: #f3f0ea; color: #1f1a17; }
    .block-container { max-width: 1180px; padding: 2rem 1.6rem 3rem; }
    h1 { font-weight: 650; font-size: 1.75rem !important; letter-spacing: -0.02em; margin: 0 !important; padding: 0 !important; }
    .lede { color: #5c554e; font-size: 0.98rem; margin: 0.35rem 0 1rem; }

    /* Form */
    .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; }
    .stTabs [data-baseweb="tab"] { padding: 0.5rem 0.9rem; font-weight: 550; }
    div[data-testid="stSlider"] label p, div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p, div[data-testid="stToggle"] label p { font-size: 0.86rem; color: #3f3832; font-weight: 550; }

    /* Result panel stays in view while the form scrolls */
    .st-key-result { position: sticky; top: 1rem; }
    @media (max-width: 640px) {
        div[data-testid="stHorizontalBlock"]:has(.st-key-result) { flex-direction: column-reverse; }
        .st-key-result { position: static; }
        .big { font-size: 2.6rem !important; }
    }
    .card { border: 1px solid #d9d2c8; background: #faf8f5; border-radius: 14px; padding: 1.1rem 1.2rem 1rem; }
    .card.high { background: #f8ece6; border-color: #e3bfb2; }
    .card.mid  { background: #f8f2e4; border-color: #e5d5ae; }
    .card.low  { background: #ecf3ee; border-color: #c4d8ca; }
    .eyebrow, .stMarkdown .eyebrow { margin: 0 !important; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #6b625a; font-weight: 650; }
    .big { margin: 0.15rem 0 0.5rem; font-size: 3.2rem !important; line-height: 1; font-weight: 700; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
    .pill { display: inline-block; padding: 0.22rem 0.65rem; border-radius: 999px; font-size: 0.85rem; font-weight: 650; color: #fff; }
    .high .pill { background: #8f2d1f; } .mid .pill { background: #8a6512; } .low .pill { background: #1f5a3c; }
    .gauge { position: relative; height: 10px; border-radius: 999px; background: #e4ddd4; margin: 1rem 0 0.3rem; }
    .gauge .fill { position: absolute; inset: 0 auto 0 0; border-radius: 999px; }
    .high .fill { background: #8f2d1f; } .mid .fill { background: #b58a2a; } .low .fill { background: #2f7a52; }
    .gauge .cut { position: absolute; top: -5px; width: 2px; height: 20px; background: #1f1a17; }
    .scale { display: flex; justify-content: space-between; font-size: 0.74rem; color: #6b625a; }
    .advice { margin: 0.8rem 0 0; font-size: 0.92rem; line-height: 1.4; color: #3f3832; }

    .drivers { margin: 1.1rem 0 0.2rem; }
    .driver { display: grid; grid-template-columns: 1fr auto; gap: 0.1rem 0.6rem; padding: 0.55rem 0; border-top: 1px solid #e4ddd4; }
    .driver .name { grid-column: 1; grid-row: 1; font-weight: 600; font-size: 0.9rem; }
    .driver .detail { grid-column: 1; grid-row: 2; font-size: 0.8rem; color: #6b625a; }
    .driver .delta { grid-column: 2; grid-row: 1 / 3; text-align: right; align-self: center; font-weight: 700; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
    .driver .up { color: #8f2d1f; } .driver .down { color: #1f5a3c; }
    .none { font-size: 0.88rem; color: #6b625a; margin: 0.4rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    view = public_view()
except RuntimeError:
    st.error("No trained model was found. Run `PYTHONPATH=src python -m hr_attrition.train`, then reload this page.")
    st.stop()

report = view["test"]
threshold = float(view["threshold"])

# column, label, step, display format, help text
PERSON = [
    ("age", "Age", 1.0, "%d", None),
    ("total_working_years", "Years of work experience", 0.5, "%.1f", None),
    ("num_prior_companies", "Previous employers", 1.0, "%d", None),
    ("commute_minutes", "Commute (minutes, one way)", 1.0, "%d", None),
]
JOB = [
    ("job_level", "Job level", 1.0, "%d", "1 = entry level, 5 = senior leadership"),
    ("monthly_income", "Monthly income", 50.0, "%d", None),
    ("salary_hike_pct", "Last salary raise (%)", 0.5, "%.1f%%", None),
    ("stock_option_level", "Stock option level", 0.5, "%.1f", "0 = none"),
    ("years_at_company", "Years at this company", 0.5, "%.1f", None),
    ("years_since_promotion", "Years since last promotion", 0.5, "%.1f", None),
    ("overtime_hours_per_week", "Overtime (hours per week)", 0.5, "%.1f", None),
    ("business_travel_days_per_year", "Travel days per year", 1.0, "%d", None),
    ("training_hours", "Training hours per year", 1.0, "%d", None),
]
WELLBEING = [
    ("burnout_score", "Burnout", "Higher means more burned out"),
    ("engagement_score", "Engagement", "Higher means more engaged"),
    ("manager_support_score", "Manager support", "Higher means better support"),
    ("work_life_balance_score", "Work-life balance", "Higher is better"),
    ("performance_rating", "Performance rating", None),
    ("last_review_score", "Last review score", None),
    ("perceived_ai_job_risk", "Worry about AI replacing their job", "Higher means more worried"),
]
ROLE = [
    ("department", "Department"),
    ("job_role", "Role"),
    ("work_mode", "Work mode"),
]
ABOUT = [
    ("gender", "Gender"),
    ("marital_status", "Marital status"),
    ("education_level", "Education"),
]

LABELS = {col: label for col, label, *_ in PERSON + JOB + WELLBEING + ROLE + ABOUT}
LABELS["uses_ai_tools_at_work"] = "Uses AI tools at work"
FORMATS = {col: fmt for col, _l, _s, fmt, _h in PERSON + JOB}
STEPS = {col: step for col, _l, step, _f, _h in PERSON + JOB}
STEPS.update({col: 0.1 for col, *_ in WELLBEING})


def bounds(column):
    low = float(view["ranges"][column]["min"])
    high = float(view["ranges"][column]["max"])
    if high <= low:
        high = low + 1.0
    return low, high


def snap(column, value):
    step = STEPS[column]
    low, high = bounds(column)
    stepped = low + round((float(value) - low) / step) * step
    return round(min(max(stepped, low), high), 4)


def profile_source(name):
    key = "example_leaver" if name == "leaver" else "example_stayer"
    source = dict(view.get(key) or {})
    for column in view["numeric"]:
        source.setdefault(column, view["ranges"][column]["median"])
    for column in view["categorical"]:
        source.setdefault(column, view["choices"][column][0])
    return source


def apply_profile(name):
    source = profile_source(name)
    for column in STEPS:
        st.session_state[f"n-{column}"] = snap(column, source[column])
    for column, _label in ROLE + ABOUT:
        choices = view["choices"][column]
        st.session_state[f"c-{column}"] = source[column] if source[column] in choices else choices[0]
    st.session_state["uses_ai"] = float(source["uses_ai_tools_at_work"]) >= 0.5
    st.session_state.pop("last_trace", None)


def current_values():
    values = {column: st.session_state[f"c-{column}"] for column, _label in ROLE + ABOUT}
    values.update({column: float(st.session_state[f"n-{column}"]) for column in STEPS})
    values["uses_ai_tools_at_work"] = 1.0 if st.session_state["uses_ai"] else 0.0
    return values


def show(column, value):
    if column == "uses_ai_tools_at_work":
        return "yes" if float(value) >= 0.5 else "no"
    if isinstance(value, str):
        return value
    fmt = FORMATS.get(column, "%.1f")
    text = fmt % value
    return f"{float(value):,.0f}" if column == "monthly_income" else text


def slider(column, label, fmt="%.1f", help=None):
    low, high = bounds(column)
    st.slider(label, min_value=low, max_value=high, step=STEPS[column], format=fmt, key=f"n-{column}", help=help)


if "boot" not in st.session_state:
    apply_profile("stayer")
    st.session_state.boot = True

# ---------- Header ----------
head, actions = st.columns([3, 2], vertical_alignment="bottom")
with head:
    st.markdown("# Attrition risk check")
    st.markdown(
        '<p class="lede">Enter an employee\'s details to see how likely they are to leave. '
        "The result updates as you type.</p>",
        unsafe_allow_html=True,
    )
with actions:
    st.caption("Start from an example")
    b1, b2 = st.columns(2)
    b1.button("Typical stayer", on_click=apply_profile, args=("stayer",), use_container_width=True, icon="🙂")
    b2.button("Typical leaver", on_click=apply_profile, args=("leaver",), use_container_width=True, icon="🚪")

form, result = st.columns([1.55, 1], gap="large")

# ---------- Form ----------
with form:
    tab_job, tab_wellbeing, tab_person = st.tabs(["💼  Job & pay", "❤️  Wellbeing", "👤  Person"])

    with tab_job:
        c1, c2 = st.columns(2)
        c1.selectbox("Department", view["choices"]["department"], key="c-department")
        c2.selectbox("Role", view["choices"]["job_role"], key="c-job_role")
        c1, c2 = st.columns(2)
        with c1:
            st.radio("Work mode", view["choices"]["work_mode"], key="c-work_mode", horizontal=True)
        with c2:
            low, high = bounds("monthly_income")
            st.number_input("Monthly income", min_value=low, max_value=high, step=50.0, format="%.0f", key="n-monthly_income")
        c1, c2 = st.columns(2)
        for index, (column, label, _step, fmt, help_text) in enumerate(j for j in JOB if j[0] != "monthly_income"):
            with (c1 if index % 2 == 0 else c2):
                slider(column, label, fmt, help_text)

    with tab_wellbeing:
        st.caption("Survey and review scores. Move a slider to see how it changes the risk.")
        c1, c2 = st.columns(2)
        for index, (column, label, help_text) in enumerate(WELLBEING):
            with (c1 if index % 2 == 0 else c2):
                slider(column, label, "%.1f", help_text)
        st.toggle("Uses AI tools at work", key="uses_ai")

    with tab_person:
        c1, c2 = st.columns(2)
        for index, (column, label, _step, fmt, help_text) in enumerate(PERSON):
            with (c1 if index % 2 == 0 else c2):
                slider(column, label, fmt, help_text)
        c1, c2, c3 = st.columns(3)
        for col_box, (column, label) in zip((c1, c2, c3), ABOUT):
            col_box.selectbox(label, view["choices"][column], key=f"c-{column}")

# ---------- Result ----------
values = current_values()
try:
    scored = predict(values, record=False)
    drivers = explain(values)
except ValueError as exc:
    st.error(f"One of the values can't be scored: {exc}.")
    st.stop()
except RuntimeError:
    st.error("The model could not be loaded. Retrain it, then reload this page.")
    st.stop()

probability = float(scored["probability"])
if probability >= threshold:
    level, pill = "high", "High risk · flag for review"
    advice = "This employee is likely to leave. Consider a stay conversation soon."
elif probability >= threshold - 0.2:
    level, pill = "mid", "Medium risk · keep an eye on"
    advice = "Some warning signs. Worth checking in."
else:
    level, pill = "low", "Low risk"
    advice = "No strong signs that this employee will leave."

rows = []
for item in drivers:
    points = item["effect"] * 100
    direction = "up" if points > 0 else "down"
    arrow = "▲" if points > 0 else "▼"
    rows.append(
        f'<div class="driver"><span class="name">{escape(LABELS.get(item["field"], item["field"]))}</span>'
        f'<span class="delta {direction}">{arrow} {abs(points):.0f} pts</span>'
        f'<span class="detail">{escape(show(item["field"], item["value"]))} '
        f'· typical stayer: {escape(show(item["field"], item["typical"]))}</span></div>'
    )
driver_html = "".join(rows) or '<p class="none">This employee looks like a typical stayer. Nothing stands out.</p>'

with result:
    with st.container(key="result"):
        st.markdown(
            f"""
            <div class="card {level}">
              <div class="eyebrow">Chance of leaving</div>
              <div class="big">{probability:.0%}</div>
              <span class="pill">{pill}</span>
              <div class="gauge">
                <span class="fill" style="width:{max(0.0, min(100.0, probability * 100)):.1f}%"></span>
                <span class="cut" style="left:{threshold * 100:.1f}%" title="Flag line"></span>
              </div>
              <div class="scale"><span>0%</span><span>flag at {threshold:.0%}</span><span>100%</span></div>
              <div class="advice">{advice}</div>
            </div>
            <div class="drivers">
              <div class="eyebrow" style="margin-bottom:0.3rem">What drives this result</div>
              {driver_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Save this check", type="primary", use_container_width=True, icon="💾"):
            try:
                saved = predict(values, record=True)
            except (ValueError, RuntimeError):
                st.error("The check was not saved. Try again.")
            else:
                st.session_state.last_trace = saved["trace_id"]
        if st.session_state.get("last_trace"):
            st.success(f"Saved as {st.session_state.last_trace}. Only the result is stored, not the form values.")
        with st.expander("How reliable is this?"):
            st.markdown(
                f"""
                On employees the model never saw during training:

                - It is right **{report['accuracy']:.0%}** of the time overall.
                - When it flags someone, they actually leave **{report['precision']:.0%}** of the time.
                - It catches **{report['recall']:.0%}** of the people who leave.

                "▲ pts" means the field adds that many percentage points of risk compared with a
                typical employee who stays. Treat this as a prompt for a conversation, not a final decision.
                """
            )
