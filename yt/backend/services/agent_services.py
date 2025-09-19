from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

import os
import re

def chunking(text: str):
    txt_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200, 
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = txt_splitter.split_text(text)
    return chunks

def store_embedding(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = "youtube"
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=768,   # all-mpnet-base-v2 outputs 768-dim embeddings
            metric="cosine"
        )
    vector_store = PineconeVectorStore.from_texts(
    texts=chunks,
    embedding=embeddings,
    index_name=index_name
)
    
    return vector_store
def extract_video_id(url: str) -> str:
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(regex, url)
    if not match:
        raise ValueError("Invalid YouTube URL")
    return match.group(1)


def store_embeddings(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = "youtube"
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=768, 
            metric="cosine",
            spec=ServerlessSpec(
        cloud="aws",       
        region="us-east-1" 
    )
        )
    vector_store = PineconeVectorStore.from_texts(
        texts=chunks,
        embedding=embeddings,
        index_name=index_name
    )
    return vector_store

def fetch_transcript(video_url: str) -> str:
    video_id = extract_video_id(video_url)
    yt = YouTubeTranscriptApi()

    try:
        transcript_obj = yt.fetch(video_id, languages=["en"])
        text_list = [snippet.text for snippet in transcript_obj]
        transcript_text = " ".join(text_list)
        return transcript_text
    except TranscriptsDisabled:
        raise Exception("Transcripts are disabled for this video.")
    except NoTranscriptFound:
        raise Exception("No transcript available for this video.")
    except Exception as e:
        raise Exception(f"Error fetching transcript: {e}")

    
def qa(url: str, question: str):
    text = fetch_transcript(url)
    chunks = chunking(text)
    vector_store = store_embeddings(chunks)

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),  # top 4 chunks
        return_source_documents=True
    )

    result = qa_chain.invoke({"query": question})
    docs = result["source_documents"]

    context_text = "\n\n".join([doc.page_content for doc in docs])
    structure_prompt = f"""
You are an expert at creating precise from given context, structured answers.

Question:
{question}

Context: 
{context_text}

Answer only from given context.if not in context reply as "Info not found"
Provide a clear, structured, concise answer strictly based on the context above.
"""

    structured_result = llm.invoke(structure_prompt)
    return structured_result
