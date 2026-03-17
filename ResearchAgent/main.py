import os 
import streamlit as st
import pickle
import time
# from langchain_openai import OpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_community.llms import LlamaCpp
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains import RetrievalQAWithSourcesChain
# from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

st.title("Finance Domain QA System")
st.sidebar.title("News Article URLs")

urls = []

for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

file_path = "faiss_index.pkl"

main_placeholder = st.empty()

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.7, max_output_tokens=500)

if process_url_clicked:
    # load data from URLs
    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Loading data from URLs...")
    data = loader.load()

    # split the documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".",","],
        chunk_size=1000, 
        chunk_overlap=200)
    main_placeholder.text("Splitting documents into chunks...")
    docs = text_splitter.split_documents(data)

    # create embeddings and save it to FAISS index
    # embeddings = OpenAIEmbeddings()
    embeddings = HuggingFaceEmbeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)
    main_placeholder.text("Creating and saving FAISS index...")
    time.sleep(2)
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

    main_placeholder.text("FAISS index created and saved successfully!")

query = st.text_input("Enter your question about the articles:")

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_llm(llm = llm, retriever=vectorstore.as_retriever())
            response = chain({"question": query}, return_only_outputs=True)
            # {'answer': '...', 'sources': '...'}
            st.header("Answer:")
            st.write(response['answer'])

            sources = response.get('sources')
            if sources:
                st.subheader("Sources:")
                sources_list = sources.split("\n")
                for source in sources_list:
                    st.write(source)
    