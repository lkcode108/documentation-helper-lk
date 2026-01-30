import os
from pyexpat.errors import messages
from typing import Any, Dict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

# Initialize embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize Vector Store
vector_store = PineconeVectorStore(
    index_name="langchain-doc-index-26", embedding=embeddings
)

# Intialize Chat-Model
chat_model = init_chat_model(model="gpt-5.2", model_provider="openai")


@tool(response_format="content_and_artifact")
def retrieve_context(query):
    """Retrieve relevant documents from vector store to help in answering user queries related to langchain"""
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(input=query)
    serialized = "\n\n".join(
        f"Source: {doc.metadata.get('source','unknown')}\n\nContent: {doc.page_content}"
        for doc in retrieved_docs
    )

    return serialized, retrieved_docs


def run_llm(query):
    """
    Run the RAG pipeline to answer the query related to Langchain Documentation

    Args:
        query: the user's question
    Returns:
        answer: the answer of the query
        context: list of retrieved documents
    """
    system_prompt = (
        "You are a helpful AI assistant that answers queries related to langchain documentation."
        "You have access to a tool which retrieves related documentation."
        "Use the tool before answering the queries."
        "Always cite the source you use for answering the queries."
        "If you can't find the answer in the retrieved documents, please say so."
    )
    agent = create_agent(
        chat_model, tools=[retrieve_context], system_prompt=system_prompt
    )
    messages = [{"role": "user", "content": query}]
    response = agent.invoke({"messages": messages})
    answer = response["messages"][-1].content

    context_docs = []
    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)

    return {"answer": answer, "context": context_docs}


def main():
    results = run_llm("What is deep agent?")
    print(results)


if __name__ == "__main__":
    main()
