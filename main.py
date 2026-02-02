from typing import List, Any, Dict

import streamlit as st
from backend.core import run_llm

def __format_sources(context_docs: List[Any])-> List[str]:
    return [
        str((meta.get("source") or "Unknown"))
        for doc in context_docs
        if (meta:= (getattr(doc,'metadata',None) or {})) is not None
    ]

st.set_page_config(page_title="Langchain Documentation Helper",layout="centered")
st.title("Langchain Documentation Helper")

with st.sidebar:
    st.subheader("Session")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.pop("messages",None)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "Assistant",
            "content": "Ask me anything about LangChain docs. I will retrieve relevant context and cite sources.",
            "sources": []
         }

    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

prompt = st.chat_input("Ask me anything about LangChain")
if prompt:
    st.session_state.messages.append(
        {"role":"user",
         "content": prompt,
         "sources": []
         })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving docs and generating answers....."):
                results = run_llm(prompt)
                answer = str(results.get("answer")).strip() or "(No answer returned.)"
                sources = __format_sources(results.get("context",[]))

                st.session_state.messages.append(
                    {"role": "assistant",
                     "content": answer,
                     "sources": sources
                     })

            st.markdown(answer)
            if (sources):
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"- {s}")

        except Exception as e:
            st.error("Failed to generate response")
            st.exception(e)

