import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI


GEMINI_API_KEY = "AIzaSyDOAstGGJUTgAKs5KqTAsut7AE0E7V1luI"


# Step 1 - Sidebar: Upload PDF
with st.sidebar:
    st.title("📄 Your Documents")
    file = st.file_uploader(
        "Upload your PDF and start asking questions",
        type="pdf"
    )

st.title("🤖 PDF Chatbot (Gemini)")

# Step 2 - Always show chat input
user_question = st.text_input("Ask a question about your document:", key="question")

if file is None:
    st.info("👈 Please upload a PDF from the sidebar to get started.")

# Step 3 - Process PDF and answer
if file is not None:
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""

    # Step 4 - Chunk the text
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)

    # Step 5 - Embeddings (HuggingFace - free, no key needed)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Step 6 - Vector store
    vectorstore = FAISS.from_texts(chunks, embeddings)

    # Step 7 - Retriever
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # Step 8 - Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give a fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed.\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    # Step 9 - Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite-preview",
        google_api_key=GEMINI_API_KEY,
        temperature=0.7,
        max_output_tokens=1000
    )

    # Step 10 - RAG Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if user_question:
        with st.spinner("Thinking..."):
            response = chain.invoke(user_question)
        st.write(response)