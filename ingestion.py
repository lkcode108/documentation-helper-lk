import asyncio
import os
import ssl
from logging import exception
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    chunk_size=50,
    show_progress_bar=True,
    retry_min_seconds=10,
)

vectorStore = PineconeVectorStore(
    index_name="langchain-doc-index-26", embedding=embeddings
)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()


async def index_documents_to_vectorstore_async(
    documents: List[Document], batch_size: int = 50
):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )
    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently

    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await vectorStore.aadd_documents(batch)
            log_success(
                f"Successfully embedded and stored batch {batch_num} /{len(batches)}  ({len(batch)} documents) into Vector Store"
            )
        except Exception as e:
            log_error(
                f"Failed to embed and store {batch_num} batch into Vector Store due to {e}"
            )
            return False
        return True

    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    successful = sum(1 for result in results if result == True)

    if successful == len(batches):
        log_success("Document Ingestion is complete successfully")
    else:
        log_warning(
            f"Document Ingestion is succeeded for {successful}/{len(batches)} batches of documents"
        )


async def main():
    """Main async function to orchestrate the entire process"""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        f"Tavily Crawl: Starting to crawl from https://python.langchain.com",
        Colors.PURPLE,
    )
    # Crawl the documentation site
    res = tavily_crawl.invoke(
        "https://python.langchain.com", max_depth=5, extract_depth="advanced"
    )
    all_docs = [
        Document(page_content=result["raw_content"], metadata={"source": result["url"]})
        for result in res["results"]
    ]
    log_success(
        f"Tavily Crawl: Successfully crawled {len(all_docs)} URLS from documentation Site"
    )

    log_header("DOCUMENTATION CHUNKING PHASE")

    log_info(
        f"Starting the chunking of {len(all_docs)} with chunk size of 4000 and chunk overlap of 200",
        Colors.YELLOW,
    )

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)

    log_success(
        f"Successfully chunked {len(splitted_docs)} documents from {len(all_docs)} documents "
    )

    log_header("EMBEDDING DOCUMENTS INTO VECTOR STORE CONCURRENTLY")

    log_info("Starting embedding documents into Vector store")

    print("Deleting previous records from pinecone index")
    PineconeVectorStore(
        embedding=embeddings, index_name="langchain-doc-index-26"
    ).delete(namespace="__default__", delete_all=True)

    # Process documents asynchronously
    await index_documents_to_vectorstore_async(splitted_docs, batch_size=100)

    log_header("INGESTION PIPELINE COMPLETE")
    log_success("Documentation ingestion is complete successfully")
    log_info("Summary:", Colors.BOLD)
    log_info(f" *URLs mapped: {len(res['results'])}")
    log_info(f" *Document extracted: {len(all_docs)}")
    log_info(f" *Chunk Created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())
