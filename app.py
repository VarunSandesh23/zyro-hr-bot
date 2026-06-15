import streamlit as st
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Zyro Dynamics HR Bot", page_icon="🏢")

st.title("🚀 Zyro Dynamics HR Help Desk")
st.markdown("Ask me any HR policy-related questions! Powered by Llama 3.3 and LangChain.")

# Cache the data processing so the app stays lightning-fast
@st.cache_resource
def build_rag_pipeline():
    # Loads the PDFs from the dataset folder you uploaded to GitHub
    loader = PyPDFDirectoryLoader("./dataset") 
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20})
    
    template = """You are an intelligent HR Help Desk chatbot for Zyro Dynamics.
    Answer the employee's question based strictly on the following context. 

    GUARDRAILS:
    If the question is NOT related to HR, or if the answer is NOT explicitly found in the context below, you MUST refuse by stating EXACTLY: "I can only answer HR-related questions from Zyro Dynamics policy documents." Do not add any other text.

    Context: {context}
    Question: {question}
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# Initialize pipeline
with st.spinner("Initializing internal HR index..."):
    rag_chain = build_rag_pipeline()

# Chat History UI setup
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about maternity leave, appraisal cycle, etc..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consulting policies..."):
            answer = rag_chain.invoke(prompt)
            st.markdown(answer)
            
    st.session_state.messages.append({"role": "assistant", "content": answer})