"""Dark-themed Streamlit authentication gate (Sign In, Create Account, Session Validation)."""

from typing import Any

import streamlit as st

from frontend.components.api_client import ResearchIQApiClient


def clear_auth_session() -> None:
    """Clear stored authentication token, user profile, and chat session ID."""
    for key in ("auth_token", "auth_user", "session_id", "selected_eval_run_id"):
        st.session_state.pop(key, None)


def render_auth_gate(backend_url: str) -> None:
    """Render the dark-themed ResearchIQ Sign In / Register screen."""
    st.markdown(
        """
        <div class="rq-hero" style="text-align: center; margin-bottom: 1.5rem;">
            <div class="rq-eyebrow">Secure Multi-User Workspace</div>
            <h1 class="rq-title">Sign in to ResearchIQ</h1>
            <p class="rq-subtitle" style="margin: 0 auto;">
                Your uploaded PDFs, vector embeddings, chat history, research reports, and
                evaluation runs are strictly isolated per account.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1.0, 1.5, 1.0])
    with center_col:
        with st.container(border=True):
            client = ResearchIQApiClient(backend_url)
            tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                with st.form("rq_login_form"):
                    identifier = st.text_input(
                        "Username or Email",
                        placeholder="researcher@example.com",
                        key="login_identifier",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                        key="login_password",
                    )
                    submitted = st.form_submit_button(
                        "Sign In",
                        type="primary",
                        use_container_width=True,
                    )

                if submitted:
                    with st.spinner("Signing in..."):
                        res = client.login(identifier=identifier, password=password)
                    if res.ok and res.data:
                        st.session_state["auth_token"] = res.data["access_token"]
                        st.session_state["auth_user"] = res.data["user"]
                        st.session_state.setdefault("notifications", []).append(
                            ("success", f"Welcome back, {res.data['user']['username']}!")
                        )
                        st.rerun()
                    else:
                        st.error(res.error or "Invalid credentials.")

            with tab_register:
                with st.form("rq_register_form"):
                    username = st.text_input(
                        "Username",
                        placeholder="ada_lovelace",
                        key="reg_username",
                    )
                    email = st.text_input(
                        "Email",
                        placeholder="ada@example.com",
                        key="reg_email",
                    )
                    reg_password = st.text_input(
                        "Password (min 8 characters)",
                        type="password",
                        placeholder="Choose a strong password",
                        key="reg_password",
                    )
                    reg_confirm = st.text_input(
                        "Confirm Password",
                        type="password",
                        placeholder="Re-enter your password",
                        key="reg_confirm",
                    )
                    reg_submitted = st.form_submit_button(
                        "Create Account",
                        type="primary",
                        use_container_width=True,
                    )

                if reg_submitted:
                    if reg_password != reg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        with st.spinner("Creating your private workspace..."):
                            res = client.register(
                                username=username,
                                email=email,
                                password=reg_password,
                            )
                        if res.ok and res.data:
                            st.session_state["auth_token"] = res.data["access_token"]
                            st.session_state["auth_user"] = res.data["user"]
                            st.session_state.setdefault("notifications", []).append(
                                ("success", f"Account created. Welcome to ResearchIQ, {res.data['user']['username']}!")
                            )
                            st.rerun()
                        else:
                            st.error(res.error or "Registration failed.")


def require_authenticated_client(
    backend_url: str,
) -> tuple[ResearchIQApiClient, dict[str, Any]] | None:
    """Return an authenticated API client + user profile, or render the auth screen and return None."""
    token = st.session_state.get("auth_token")
    user = st.session_state.get("auth_user")

    if not token or not backend_url:
        if backend_url:
            render_auth_gate(backend_url)
        return None

    client = ResearchIQApiClient(backend_url, access_token=str(token))

    # Refresh profile if missing or verify token hasn't expired/revoked
    if not user:
        me_res = client.get_me()
        if me_res.ok and me_res.data:
            user = me_res.data
            st.session_state["auth_user"] = user
        else:
            clear_auth_session()
            st.warning("Your session has expired. Please sign in again.")
            render_auth_gate(backend_url)
            return None

    return client, user
