import os

import httpx
import pandas as pd
import streamlit as st

BASE = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def request(path, body=None):
    try:
        response = httpx.request(
            "GET" if body is None else "POST",
            BASE + path,
            json=body,
            timeout=18,
            trust_env=False,
        )
        if response.is_error:
            st.error(response.json()["detail"])
            st.stop()
        return response.json()
    except (httpx.HTTPError, ValueError, KeyError):
        st.error("The API is unavailable. Start the backend and check API_URL.")
        st.stop()


def flash(message):
    st.session_state["notice"] = message
    st.rerun()


def session():
    health = request("/health")
    mode = health["generation"]
    st.sidebar.subheader("Demo environment")
    st.sidebar.info("Synthetic inputs only. No real accounts or payments.")
    st.sidebar.caption(f"Response mode · {mode.replace('_', ' ').upper()}")
    if mode == "llm":
        st.sidebar.warning("The API can send selected context to a language model.")
    st.sidebar.button("Refresh data")
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    return health


st.set_page_config(page_title="Support desk", page_icon="✉", layout="wide")
st.title("Support desk")
session()
st.caption(
    "Follow a synthetic request from classification to automated resolution or human review."
)
with st.sidebar.form("submit", clear_on_submit=True):
    st.subheader("New ticket")
    message = st.text_area(
        "Customer message", "How do I reset my password?", max_chars=1200, height=120
    )
    if st.form_submit_button("Submit ticket", type="primary"):
        ticket = request("/tickets", {"message": message})
        flash(f"{ticket['queue']} · " + (ticket["reply"] or "Routed for review."))
st.sidebar.caption(
    "Try a second ticket with 'My withdrawal is missing' to test the review queue."
)
stats = request("/analytics")
for col, key, label in zip(
    st.columns(4),
    ["total", "pending", "auto_resolved", "resolution_rate"],
    ["All tickets", "Awaiting review", "Auto-resolved", "Resolution rate"],
):
    col.metric(label, f"{stats[key]:.1%}" if key == "resolution_rate" else stats[key])
if stats["queues"]:
    queues = (
        pd.DataFrame(stats["queues"])
        .pivot(index="bucket", columns="status", values="count")
        .fillna(0)
    )
    st.subheader("Resolution by queue")
    st.bar_chart(queues, height=200, stack=True)
choice = st.selectbox("View tickets", ["All", "pending", "auto_resolved", "human_resolved"])
page = st.number_input(
    "Page (100 tickets per page)", min_value=1, value=1, step=1, key="page_" + choice
)
rows = request(
    f"/tickets?offset={(page - 1) * 100}" + ("&status=" + choice if choice != "All" else "")
)
if not rows:
    st.info(
        "No tickets on this page. Submit a message from the sidebar or choose a different view."
    )
else:
    frame = pd.DataFrame(rows)
    st.dataframe(
        frame[["created", "message", "queue", "confidence", "status", "reason"]],
        hide_index=True,
        width="stretch",
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )
    by_id = {r["id"]: r for r in rows}
    selected = by_id[
        st.selectbox(
            "Inspect ticket",
            list(by_id),
            format_func=lambda key: key[:8] + " · " + by_id[key]["message"][:65],
        )
    ]
    st.caption(
        f"Route · {selected['queue']}  |  Intent · {selected['intent']}  |  Confidence · {selected['confidence']:.1%}"
    )
    st.text(selected["message"])
    with st.expander("Decision history"):
        st.json(selected["history"])
    if selected["status"] == "pending":
        with st.form("review_" + selected["id"]):
            answer = st.text_area("Reviewer's resolution", max_chars=600)
            if st.form_submit_button("Resolve ticket", type="primary"):
                request("/tickets/" + selected["id"] + "/resolve", {"response": answer})
                flash("Ticket resolved by a reviewer.")
    else:
        st.subheader("Recorded response")
        st.text(selected["reply"])
