
import streamlit as st
import pandas as pd
import hashlib
import os
import re

# User database file
USER_FILE = os.path.join(
    os.path.dirname(__file__),
    "users.csv"
)


# Password encryption
def hash_password(password):
    return hashlib.sha256(
        password.encode()
    ).hexdigest()


# Load users
def load_users():

    if not os.path.exists(USER_FILE):
        return pd.DataFrame(
            columns=["name", "email", "password"]
        )

    try:
        return pd.read_csv(USER_FILE)

    except Exception:
        return pd.DataFrame(
            columns=["name", "email", "password"]
        )


# Register new user
def register_user(name, email, password):

    users = load_users()

    name = name.strip()
    email = email.strip().lower()

    if email in users["email"].astype(str).str.lower().values:
        return False, "Email already registered."

    new_user = pd.DataFrame([{
        "name": name,
        "email": email,
        "password": hash_password(password)
    }])

    users = pd.concat(
        [users, new_user],
        ignore_index=True
    )

    users.to_csv(USER_FILE, index=False)

    return True, "Registration successful!"


# Verify login
def verify_login(email, password):

    users = load_users()

    email = email.strip().lower()

    if users.empty:
        return None

    matching_user = users[
        users["email"].astype(str).str.lower() == email
    ]

    if matching_user.empty:
        return None

    user = matching_user.iloc[0]

    if user["password"] == hash_password(password):
        return user["name"]

    return None


# Main authentication page
def authentication_page():

    # Session initialization
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if "username" not in st.session_state:
        st.session_state.username = ""

    if "auth_choice" not in st.session_state:
        st.session_state.auth_choice = "Register"
    
    if "auth_choice_radio" not in st.session_state:
        st.session_state.auth_choice_radio = st.session_state.auth_choice
    
    if st.session_state.pop("switch_to_login", False):
        st.session_state.auth_choice_radio = "Login"

    # Already logged in
    if st.session_state.logged_in:
        return True

    # Page heading
    st.markdown(
        """
        <h1 style="text-align:center;">
            Churn Prediction System
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <p style="text-align:center;">
            Welcome! Create an account or login to continue.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # Register first, Login second
    choice = st.radio(
        "Select an option",
        ["Register", "Login"],
        horizontal=True,
        key="auth_choice_radio"
    )

    # ---------------- REGISTER PAGE ----------------

    if choice == "Register":

        st.subheader("Create Your Account")

        with st.form("registration_form"):

            name = st.text_input("Full Name")

            email = st.text_input("Email Address")

            password = st.text_input(
                "Password",
                type="password"
            )

            confirm = st.text_input(
                "Confirm Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Register",
                use_container_width=True
            )

        if submitted:

            name = name.strip()
            email = email.strip().lower()

            if not name or not email or not password or not confirm:

                st.error("Please fill all mandatory fields.")

            elif not re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+",
                email
            ):

                st.error("Please enter a valid email address.")

            elif len(password) < 8:

                st.error("Password must contain at least 8 characters.")

            elif password != confirm:

                st.error("Passwords do not match.")

            else:

                success, message = register_user(
                    name,
                    email,
                    password
                )

                if success:

                    st.success(message)

                    # Automatically switch to Login
                    st.session_state.switch_to_login = True

                    st.rerun()

                else:

                    st.error(message)

    # ---------------- LOGIN PAGE ----------------

    else:

        st.subheader("Login to Your Account")

        with st.form("login_form"):

            email = st.text_input("Email Address")

            password = st.text_input(
                "Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if submitted:

            if not email.strip() or not password:

                st.error("Please enter email and password.")

            else:

                name = verify_login(
                    email,
                    password
                )

                if name:

                    st.session_state.logged_in = True
                    st.session_state.username = name

                    st.rerun()

                else:

                    st.error("Invalid email or password.")

    return False
