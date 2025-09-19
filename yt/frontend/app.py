import streamlit as st
import requests

st.set_page_config(page_title="Agentic YouTube QA", layout="wide")

# Initialize session state
if "page" not in st.session_state:
    st.session_state.page = "home"
if "url" not in st.session_state:
    st.session_state.url = ""


if st.session_state.page == "home":
    st.title("Agentic YouTube QA")

    url = st.text_input("Enter YouTube Video URL", value=st.session_state.url)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Get Transcript"):
            if not url:
                st.warning("Please provide a YouTube URL.")
            else:
                st.session_state.url = url
                try:
                    response = requests.get(
                        "http://127.0.0.1:8000/agent",
                        params={"url": url, "question": ""}
                    )
                    data = response.json()
                    if "response" in data:
                        st.subheader("Transcript")
                        st.text_area("Transcript", value=data["response"], height=300)
                    else:
                        st.error(data.get("detail", "Unknown error"))
                except Exception as e:
                    st.error(f"Error calling agent: {e}")

    with col2:
        if st.button("Ask Question"):
            if not url:
                st.warning("Please provide a YouTube URL.")
            else:
                st.session_state.url = url
                st.session_state.page = "qa"
                st.rerun()

# --- Page 2: QA ---
elif st.session_state.page == "qa":
    st.title("Ask a Question about the Video")

    st.markdown(f"**Video URL:** {st.session_state.url}")

    question = st.text_input("Enter your question")

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                response = requests.get(
                    "http://127.0.0.1:8000/agent",
                    params={"url": st.session_state.url, "question": question}
                )
                data = response.json()
                if "response" in data:
                    st.subheader("Answer from Agent")
                    st.write(data["response"])
                else:
                    st.error(data.get("detail", "Unknown error"))
            except Exception as e:
                st.error(f"Error calling agent: {e}")

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()
