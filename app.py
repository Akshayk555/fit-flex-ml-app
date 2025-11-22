import streamlit as st
import pandas as pd
import numpy as np
import joblib
import hashlib
import os
from datetime import datetime
import math
import base64

# ------------------ CONFIG ------------------
USERS_FILE = "users.csv"
WEIGHTS_FILE = "weights.csv"
BODYFAT_MODEL_FILE = "bodyfat_model.pkl"


# ------------------ THEME (LIGHT BEAST ONLY) ------------------

def apply_theme():
    """
    Light Beast Mode (red/white) with Anton font.
    Hides ugly 'keyboard_double_arrow_right' by making Material icons invisible
    and targeting any leftover elements with that title.
    """
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Anton&display=swap');

    /* Kill any element that exposes 'keyboard_double_arrow_right' as text */
    [title="keyboard_double_arrow_right"],
    [aria-label="keyboard_double_arrow_right"] {
        display: none !important;
        visibility: hidden !important;
        color: transparent !important;
        font-size: 0 !important;
        width: 0 !important;
        height: 0 !important;
        overflow: hidden !important;
    }

    /* Main typography for app */
    body, input, button, label, [class^="css"], [class*=" css"] {
        font-family: 'Anton', sans-serif !important;
        letter-spacing: 0.03em;
    }

    body {
        background-color: #ffffff;
        color: #111111;
    }

    .stApp {
        background: linear-gradient(180deg, #ffffff 0, #ffecec 60%, #ffffff 100%);
        color: #111111;
    }

    /* Main content layout */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 900px;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #d50000;
        text-transform: uppercase;
    }

    h1 { font-size: 2.3rem; }
    h2 { font-size: 1.6rem; }
    h3 { font-size: 1.2rem; }

    /* Sidebar */
    .stSidebar {
        background: linear-gradient(180deg, #ffffff 0, #ffe5e5 100%) !important;
    }
    .stSidebar h1, .stSidebar h2, .stSidebar h3, .stSidebar h4 {
        color: #b71c1c !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #d50000, #ff1744);
        color: white;
        border-radius: 999px;
        border: 1px solid #ff5252;
        padding: 0.35rem 1.1rem;
        font-size: 0.90rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        box-shadow: 0 0 10px rgba(213, 0, 0, 0.35);
        cursor: pointer;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #ff1744, #d50000);
        box-shadow: 0 0 16px rgba(213, 0, 0, 0.6);
    }

    label {
        font-size: 0.85rem !important;
        text-transform: uppercase;
    }

    /* Inputs & selects */
    .stTextInput>div>div>input,
    .stNumberInput>div>input,
    .stSelectbox>div>div>div {
        background-color: #ffffff !important;
        color: #111111 !important;
        border-radius: 8px !important;
        border: 1px solid #ff5252 !important;
    }

    .stTextInput>div>div>input:focus,
    .stNumberInput>div>input:focus,
    .stSelectbox>div>div>div:focus {
        outline: none !important;
        border: 1px solid #d50000 !important;
        box-shadow: 0 0 8px rgba(213, 0, 0, 0.5) !important;
    }

    /* Tables */
    .stDataFrame {
        background-color: #ffffff !important;
        border-radius: 12px !important;
        border: 1px solid #ffcccc !important;
    }

    /* Restore Material Icons font for any internal icons
       but make them invisible so names never appear visually */
    .material-icons {
        font-family: 'Material Icons' !important;
        font-style: normal;
        font-weight: normal;
        font-size: 24px;
        line-height: 1;
        letter-spacing: normal;
        text-transform: none;
        display: inline-block;
        white-space: nowrap;
        word-wrap: normal;
        direction: ltr;
        color: transparent !important;  /* hide icons & fallback text */
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ------------------ PREMIUM SIDEBAR IMAGE ------------------

def sidebar_premium_image(path: str, size: int = 165):
    """
    Shows a circular image with animated neon glow and gradient border in sidebar.
    """
    try:
        with open(path, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode()
    except FileNotFoundError:
        st.sidebar.warning("Fit.jpg not found in app folder.")
        return

    st.sidebar.markdown(f"""
    <style>
    @keyframes glow-pulse {{
        0% {{
            box-shadow: 0 0 6px rgba(255,0,0,0.4),
                        0 0 12px rgba(255,0,0,0.35),
                        0 0 18px rgba(255,0,0,0.25);
            transform: scale(1);
        }}
        50% {{
            box-shadow: 0 0 10px rgba(255,0,0,0.6),
                        0 0 22px rgba(255,0,0,0.5),
                        0 0 34px rgba(255,0,0,0.4);
            transform: scale(1.03);
        }}
        100% {{
            box-shadow: 0 0 6px rgba(255,0,0,0.4),
                        0 0 12px rgba(255,0,0,0.35),
                        0 0 18px rgba(255,0,0,0.25);
            transform: scale(1);
        }}
    }}
    .premium-logo {{
        width: {size}px;
        height: {size}px;
        border-radius: 50%;
        object-fit: cover;
        border: 5px solid;
        border-image-slice: 1;
        border-image-source: linear-gradient(135deg, #ff1744, #a30000, #000000);
        animation: glow-pulse 2.4s infinite ease-in-out;
    }}
    </style>

    <div style="
        display: flex;
        justify-content: center;
        margin-top: 12px;
        margin-bottom: 18px;
    ">
        <img src="data:image/png;base64,{encoded}" class="premium-logo"/>
    </div>
    """, unsafe_allow_html=True)


# ------------------ BASIC UTILS ------------------

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def verify_password(password: str, hashed: str) -> bool:
    return hash_password(password) == hashed


import gdown
import joblib
import os

def load_bodyfat_model():
    url = "YOUR_DIRECT_DOWNLOAD_LINK"  # replace with your actual link
    model_path = "bodyfat_model.pkl"

    # If model not downloaded yet, download it
    if not os.path.exists(model_path):
        with st.spinner("Downloading ML model... please wait"):
            gdown.download(url, model_path, quiet=False)

    model = joblib.load(model_path)
    return model



def init_users_file():
    if not os.path.exists(USERS_FILE):
        df = pd.DataFrame(
            columns=["email", "password_hash", "name", "gender", "age", "height_cm"]
        )
        df.to_csv(USERS_FILE, index=False)


def init_weights_file():
    if not os.path.exists(WEIGHTS_FILE):
        df = pd.DataFrame(columns=["email", "timestamp", "week_index", "weight_kg"])
        df.to_csv(WEIGHTS_FILE, index=False)


def get_users_df():
    init_users_file()
    return pd.read_csv(USERS_FILE)


def save_users_df(df):
    df.to_csv(USERS_FILE, index=False)


def get_weights_df():
    init_weights_file()
    return pd.read_csv(WEIGHTS_FILE)


def save_weights_df(df):
    df.to_csv(WEIGHTS_FILE, index=False)


# ------------------ BODY + GOAL CALCS ------------------

def calculate_bmr_tdee(weight, bodyfat, gender, activity_factor):
    lean_mass = weight * (1 - bodyfat / 100.0)
    bmr = 370 + (21.6 * lean_mass)
    tdee = bmr * activity_factor
    return lean_mass, bmr, tdee


def cutting_plan(tdee, gender, cut_level):
    deficit_week = cut_level * 7700
    daily_deficit = deficit_week / 7.0

    target_intake = tdee - daily_deficit
    safe_limit = 1500 if gender == "male" else 1200

    if target_intake >= safe_limit:
        intake = target_intake
        exercise_burn = 0
    else:
        intake = safe_limit
        deficit_from_diet = tdee - safe_limit
        exercise_burn = max(0, daily_deficit - deficit_from_diet)

    return round(intake), round(exercise_burn), round(daily_deficit)


def recomposition_calories(tdee, bodyfat, gender):
    if (gender == "male" and bodyfat > 20) or (gender == "female" and bodyfat > 28):
        return round(tdee - 200)
    else:
        return round(tdee - 100)


def compute_ffmi(lean_mass_kg, height_cm):
    h_m = height_cm / 100.0
    if h_m <= 0:
        return None, None
    ffmi = lean_mass_kg / (h_m ** 2)
    ffmi_corr = ffmi + 6.1 * (1.8 - h_m)
    if ffmi_corr < 17:
        cat = "Below average"
    elif ffmi_corr < 19:
        cat = "Average"
    elif ffmi_corr < 21:
        cat = "Athletic"
    elif ffmi_corr < 23:
        cat = "Advanced / Fitness Model"
    else:
        cat = "Bodybuilder / Enhanced"
    return ffmi_corr, cat


def fat_and_muscle_masses(weight_kg, bodyfat):
    fat_mass = weight_kg * (bodyfat / 100.0)
    lean_mass = weight_kg - fat_mass
    muscle_mass = lean_mass * 0.85
    return fat_mass, lean_mass, muscle_mass


def ideal_weights(height_cm, gender):
    h_over = max(0, height_cm - 152.4)
    if gender == "male":
        devine = 50 + 0.9 * h_over
        robinson = 52 + 0.75 * h_over
        miller = 56.2 + 0.556 * h_over
    else:
        devine = 45.5 + 0.9 * h_over
        robinson = 49 + 0.67 * h_over
        miller = 53.1 + 0.556 * h_over
    return devine, robinson, miller


def estimate_goal_timeline(current_bf, target_bf, goal, cut_level=None):
    if target_bf >= current_bf:
        return None
    diff = current_bf - target_bf
    if goal == "Cut":
        if cut_level == 1:
            weekly_drop = 0.7
        elif cut_level == 2:
            weekly_drop = 1.4
        else:
            weekly_drop = 2.0
    elif goal == "Recomp":
        weekly_drop = 0.4
    else:
        return None
    weeks = diff / weekly_drop
    return max(1.0, weeks)


# ------------------ DIET & ACTIVITY ------------------

veg_meals = {
    "breakfast": [
        ("Oats with fruits", 350),
        ("Vegetable upma", 300),
        ("Poha + sprouts", 320),
        ("Paneer sandwich", 350),
    ],
    "lunch": [
        ("Dal + Rice + Salad", 500),
        ("Roti + Paneer + Veg", 600),
        ("Khichdi + Curd + Salad", 550),
    ],
    "snack": [
        ("Fruits + nuts", 150),
        ("Buttermilk + chana", 120),
        ("Peanut chaat", 130),
    ],
    "dinner": [
        ("Roti + Dal + Veg", 450),
        ("Paneer bhurji + Salad", 500),
        ("Veg pulao + Raita", 480),
    ],
}

nonveg_meals = {
    "breakfast": [
        ("Egg omelette + toast", 350),
        ("Boiled eggs + oats", 330),
        ("Chicken sandwich", 360),
    ],
    "lunch": [
        ("Chicken curry + Rice + Salad", 650),
        ("Egg curry + Roti + Veg", 600),
        ("Fish curry + Rice", 620),
    ],
    "snack": [
        ("Egg whites + fruit", 150),
        ("Chicken soup", 120),
        ("Greek yogurt + nuts", 130),
    ],
    "dinner": [
        ("Grilled chicken + Veg salad", 500),
        ("Fish fry + rice", 520),
        ("Egg bhurji + roti", 480),
    ],
}


def generate_diet_plan(calories, diet_type):
    meals = veg_meals if diet_type == "Veg" else nonveg_meals
    plan = {}
    targets = {
        "breakfast": calories * 0.25,
        "lunch": calories * 0.35,
        "snack": calories * 0.10,
        "dinner": calories * 0.30,
    }
    for meal_time in ["breakfast", "lunch", "snack", "dinner"]:
        best = min(meals[meal_time], key=lambda x: abs(x[1] - targets[meal_time]))
        plan[meal_time] = best
    return plan


def activity_calorie_table(weight_kg):
    activities = [
        ("Walking (5 km/h)", 3.3),
        ("Jogging (8 km/h)", 7.0),
        ("Running (10 km/h)", 10.0),
        ("Cycling (moderate)", 6.8),
        ("Skipping rope", 11.0),
        ("Gym - weight training", 6.0),
        ("Football / Basketball", 8.0),
        ("Badminton", 5.5),
        ("Swimming (moderate)", 6.0),
        ("Yoga / Mobility", 3.0),
    ]
    rows = []
    for name, met in activities:
        kcal_30 = met * weight_kg * 0.5
        rows.append({"Activity (30 min)": name, "Approx kcal burned": int(round(kcal_30))})
    return pd.DataFrame(rows)


# ------------------ WEIGHT TRACKING ------------------

def get_user_weight_history(email):
    df = get_weights_df()
    return df[df["email"] == email].sort_values("week_index")


def add_weekly_weight(email, weight):
    df = get_weights_df()
    user_df = df[df["email"] == email]
    next_week = 1 if user_df.empty else int(user_df["week_index"].max()) + 1
    new_row = {
        "email": email,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "week_index": next_week,
        "weight_kg": weight,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_weights_df(df)
    return next_week


def smart_coaching_message(history_df, goal):
    if history_df is None or history_df.empty or len(history_df) < 2:
        return None
    last_two = history_df.tail(2)
    w_prev = last_two.iloc[0]["weight_kg"]
    w_curr = last_two.iloc[1]["weight_kg"]
    diff = w_curr - w_prev

    if goal == "Cut":
        if diff < -1.0:
            return "You're losing very fast. Add 100–150 kcal or reduce cardio slightly."
        elif diff < -0.3:
            return "Nice! You're on track for fat loss."
        elif diff > 0.3:
            return "Weight went up. Tighten diet or add 100–150 kcal worth of activity."
        else:
            return "Weight is stable. Drop ~100 kcal/day for faster loss."
    elif goal == "Bulk":
        if diff > 0.9:
            return "Gaining fast. Reduce 100–150 kcal to avoid extra fat."
        elif diff > 0.3:
            return "Good lean bulk pace. Keep going."
        elif diff < -0.2:
            return "You're losing while bulking. Add 150–200 kcal/day."
        else:
            return "Weight stable. Add ~100 kcal/day if you want faster muscle gain."
    elif goal == "Recomp":
        if diff < -0.5:
            return "Too much deficit for recomposition. Add 100–150 kcal."
        elif diff > 0.5:
            return "Gaining a bit fast for recomp. Reduce 100–150 kcal."
        else:
            return "Perfect recomposition pace. Slow change = good."
    else:  # Maintain
        if abs(diff) <= 0.3:
            return "You're maintaining well. Keep intake & activity similar."
        elif diff > 0.3:
            return "Slow gain. Slightly reduce calories or add activity."
        else:
            return "Slow loss. Add a snack or ~100 kcal/day to maintain."


# ------------------ AUTH UI ------------------

def signup_ui():
    st.subheader("SIGN UP")

    name = st.text_input("Name")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    gender = st.selectbox("Gender", ["male", "female"])
    age = st.number_input("Age", 16, 80, 20)
    height_cm = st.number_input("Height (cm)", 120, 230, 170)

    if st.button("Create account"):
        if not email or not password:
            st.error("Email and password required.")
            return
        users = get_users_df()
        if email in users["email"].values:
            st.error("User already exists.")
            return
        new_user = {
            "email": email,
            "password_hash": hash_password(password),
            "name": name if name else email.split("@")[0],
            "gender": gender,
            "age": age,
            "height_cm": height_cm,
        }
        users = pd.concat([users, pd.DataFrame([new_user])], ignore_index=True)
        save_users_df(users)
        st.success("Account created! Please log in.")
        st.session_state.logged_in = False


def login_ui():
    st.subheader("LOG IN")

    email = st.text_input("Email", key="login_email")
    password = st.text_input("Password", type="password", key="login_pw")

    if st.button("Log in"):
        users = get_users_df()
        row = users[users["email"] == email]
        if row.empty:
            st.error("No such user.")
            return
        if verify_password(password, row.iloc[0]["password_hash"]):
            st.session_state.logged_in = True
            st.session_state.user_email = email
            st.session_state.user_profile = {
                "name": row.iloc[0]["name"],
                "gender": row.iloc[0]["gender"],
                "age": int(row.iloc[0]["age"]),
                "height_cm": int(row.iloc[0]["height_cm"]),
            }
            st.rerun()
        else:
            st.error("Incorrect password.")


# ------------------ MAIN APP ------------------

def main_app():
    profile = st.session_state.user_profile
    email = st.session_state.user_email

    st.title("FIT & FLEX – ML BODY COACH")

    st.sidebar.markdown(f"**User:** {profile['name']}  ")
    if st.sidebar.button("Log out"):
        st.session_state.clear()
        st.rerun()

    # 1. Measurements
    st.header("1. BODY MEASUREMENTS")

    gender = profile["gender"]
    age = st.number_input("Age", 16, 80, profile["age"])
    height_cm = st.number_input("Height (cm)", 120, 230, profile["height_cm"])
    weight_kg = st.number_input("Weight (kg)", 30.0, 250.0, 70.0)
    neck_cm = st.number_input("Neck (cm)", 20.0, 60.0, 37.0)
    waist_cm = st.number_input("Waist (cm)", 50.0, 200.0, 80.0)
    hip_cm = st.number_input(
        "Hip (cm)" if gender == "female" else "Hip (cm) (optional)",
        60.0, 200.0, 95.0
    )

    # 2. Body type
    st.header("2. BODY TYPE")
    body_type = st.selectbox(
        "Choose body type:",
        ["Normal", "Athlete", "Bodybuilder (Stage Prep)"]
    )

    # 3. Activity
    st.header("3. ACTIVITY LEVEL")
    activity_label = st.selectbox(
        "How active are you?",
        [
            "Sedentary",
            "Light (1-3 days/week)",
            "Moderate (3-5 days/week)",
            "Very active (6-7 days/week)",
            "Athlete training",
        ],
    )
    activity_factor_map = {
        "Sedentary": 1.2,
        "Light (1-3 days/week)": 1.375,
        "Moderate (3-5 days/week)": 1.55,
        "Very active (6-7 days/week)": 1.725,
        "Athlete training": 1.9,
    }
    activity_factor = activity_factor_map[activity_label]

    # 4. Goal
    st.header("4. GOAL")
    goal = st.radio("Goal:", ["Maintain", "Bulk", "Cut", "Recomp"])
    cut_level = None
    if goal == "Cut":
        cut_level = st.radio("Cut intensity (kg/week):", [1, 2, 3])
    diet_type = st.selectbox("Diet Type:", ["Veg", "Non-Veg"])

    model = load_bodyfat_model()

    if st.button("CALCULATE BODYFAT & PLAN"):
        # --- Navy formula ---
        try:
            if gender == "male":
                diff = max(1.0, waist_cm - neck_cm)
                navy_bf = 86.010 * math.log10(diff) - 70.041 * math.log10(height_cm) + 36.76
            else:
                diff = max(1.0, waist_cm + hip_cm - neck_cm)
                navy_bf = 163.205 * math.log10(diff) - 97.684 * math.log10(height_cm) - 78.387
        except ValueError:
            navy_bf = 15.0  # fallback
        navy_bf = max(3.0, min(navy_bf, 50.0))

        # --- ML prediction ---
        gender_num = 1 if gender == "male" else 0
        X = np.array([[gender_num, age, height_cm, weight_kg, neck_cm, waist_cm, hip_cm]])
        ml_bf = float(model.predict(X)[0])
        ml_bf = max(3.0, min(ml_bf, 50.0))

        # --- Hybrid blend ---
        final_bf = (0.7 * navy_bf) + (0.3 * ml_bf)

        # --- Body type limits ---
        if body_type == "Normal":
            min_male, min_female = 8, 15
        elif body_type == "Athlete":
            min_male, min_female = 6, 12
        else:
            min_male, min_female = 3, 6

        if gender == "male":
            final_bf = max(final_bf, min_male)
        else:
            final_bf = max(final_bf, min_female)

        final_bf = min(final_bf, 50.0)

        st.subheader(f"Predicted Body Fat: **{final_bf:.2f}%**")

        # --- Masses & FFMI ---
        fat_mass, lean_mass, muscle_mass = fat_and_muscle_masses(weight_kg, final_bf)
        ffmi_val, ffmi_cat = compute_ffmi(lean_mass, height_cm)
        devine, robinson, miller = ideal_weights(height_cm, gender)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### COMPOSITION")
            st.write(f"Fat mass: **{fat_mass:.1f} kg**")
            st.write(f"Lean mass: **{lean_mass:.1f} kg**")
            st.write(f"Est. muscle mass: **{muscle_mass:.1f} kg**")
        with col2:
            st.markdown("### FFMI & IDEAL")
            if ffmi_val is not None:
                st.write(f"FFMI (corrected): **{ffmi_val:.1f}**")
                st.write(f"Category: **{ffmi_cat}**")
            st.write(f"Devine ideal: **{devine:.1f} kg**")
            st.write(f"Robinson ideal: **{robinson:.1f} kg**")
            st.write(f"Miller ideal: **{miller:.1f} kg**")

        # --- BMR & TDEE ---
        lean_m, bmr, tdee = calculate_bmr_tdee(weight_kg, final_bf, gender, activity_factor)
        st.markdown("### METABOLISM")
        st.write(f"BMR: **{bmr:.0f} kcal/day**")
        st.write(f"TDEE (maintenance): **{tdee:.0f} kcal/day**")

        # --- Calories based on goal ---
        if goal == "Maintain":
            target_cal = round(tdee)
            exercise = 0
        elif goal == "Bulk":
            target_cal = round(tdee + 300)
            exercise = 0
        elif goal == "Recomp":
            target_cal = recomposition_calories(tdee, final_bf, gender)
            exercise = 0
        else:
            target_cal, exercise, _ = cutting_plan(tdee, gender, cut_level)

        st.subheader(f"Daily Calories: **{target_cal} kcal/day**")
        if exercise > 0:
            st.warning(f"Also burn **{exercise} kcal/day** via cardio/workouts.")

        # --- Goal timeline ---
        target_bf = st.number_input(
            "Target body fat % (for timeline):",
            min_value=3.0,
            max_value=float(final_bf),
            value=max(3.0, final_bf - 5.0),
            step=0.5,
        )
        weeks = estimate_goal_timeline(final_bf, target_bf, goal, cut_level=cut_level)
        if weeks is not None:
            lo = int(round(weeks * 0.8))
            hi = int(round(weeks * 1.2))
            st.info(
                f"Estimated time from **{final_bf:.1f}% → {target_bf:.1f}%**: "
                f"≈ **{lo}–{hi} weeks** (depends on training, sleep, diet)."
            )

        # --- Diet plan ---
        st.header("DIET PLAN")
        plan = generate_diet_plan(target_cal, diet_type)
        for meal in plan:
            st.write(f"**{meal.capitalize()}** → {plan[meal][0]} ({plan[meal][1]} kcal)")

        # --- Activity calories ---
        st.header("ACTIVITY CALORIES (30 MIN)")
        act_df = activity_calorie_table(weight_kg)
        st.dataframe(act_df, use_container_width=True)

    # --- Weekly tracking ---
    st.header("WEEKLY PROGRESS")
    current_weight = st.number_input(
        "This week's weight (kg):",
        30.0, 250.0, value=weight_kg,
        key="weekly_weight",
    )
    if st.button("Save Weekly Weight"):
        week = add_weekly_weight(email, current_weight)
        st.success(f"Saved as week {week}!")
        st.rerun()

    history = get_user_weight_history(email)
    if not history.empty:
        st.subheader("Weight Trend")
        st.line_chart(history.set_index("week_index")["weight_kg"])
        coach_msg = smart_coaching_message(history, goal)
        if coach_msg:
            st.info(f"Coach note: {coach_msg}")


# ------------------ MAIN ENTRY ------------------

def main():
    st.set_page_config(
        page_title="Fit & Flex – ML Body Coach",
        page_icon="🏋️",
        layout="centered"
    )

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    # Apply Light Beast theme
    apply_theme()

    # Premium animated circular sidebar image
    sidebar_premium_image("Fit.jpg")

    # Sidebar header
    st.sidebar.markdown(
        """
        ### ☰ FIT & FLEX MENU
        ---
        """
    )
    st.sidebar.markdown("### ⚙ ACCOUNT")

    if not st.session_state.logged_in:
        mode = st.sidebar.radio("Choose:", ["Log in", "Sign up"])
        if mode == "Sign up":
            signup_ui()
        else:
            login_ui()
    else:
        main_app()


if __name__ == "__main__":
    main()
