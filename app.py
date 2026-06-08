from collections import defaultdict
import streamlit as st
import tempfile
import os

from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq


# ==========================================
# LOAD ENV VARIABLES
# ==========================================
load_dotenv()


# ==========================================
# STREAMLIT PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Resume RAG Chatbot",
    layout="wide"
)

st.title("📄 AI Resume Screening Chatbot")
st.write("Upload resumes and search candidates")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def extract_name_from_filename(filename):
    name = os.path.splitext(filename)[0]
    name = name.replace("_", " ").replace("-", " ")
    return name.title()


def group_docs_by_source(docs):
    grouped = defaultdict(list)

    for d in docs:
        src = d.metadata.get("source", "Unknown")
        grouped[src].append(d)

    return grouped


def load_pdfs(files):
    documents = []

    for file in files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(file.read())
            pdf_path = tmp.name

        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        for d in docs:
            d.metadata["source"] = file.name

        documents.extend(docs)

        os.remove(pdf_path)

    return documents


def split_docs(docs):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_documents(docs)


@st.cache_resource
def create_vectorstore(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore


def answer_query(vectorstore, query):

    # ==========================================
    # RETRIEVE DOCUMENTS
    # ==========================================

    docs_with_score = vectorstore.similarity_search_with_score(
        query,
        k=30
    )

    filtered_docs = []

    for doc, score in docs_with_score:

        # lower score = better match
        if score < 1.2:
            doc.metadata["score"] = score
            filtered_docs.append(doc)

    # ==========================================
    # GROUP BY RESUME
    # ==========================================

    grouped_docs = group_docs_by_source(filtered_docs)

    # ==========================================
    # LOAD LLM
    # ==========================================

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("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")
    )

    # ==========================================
    # PROMPT TEMPLATE
    # ==========================================

    prompt = PromptTemplate(
        template="""
You are an HR assistant.

Answer ONLY from the resume content below.

Resume Content:
{context}

Question:
{question}

Instructions:
- Give concise answer
- Mention skills if available
- Mention experience if available
- If candidate does not match, say NOT MATCHED

Answer:
""",
        input_variables=["context", "question"],
    )

    results = []

    # ==========================================
    # PROCESS EACH RESUME
    # ==========================================

    for source, docs_list in grouped_docs.items():

        context = "\n\n".join(
            d.page_content for d in docs_list
        )

        scores = [
            d.metadata.get("score", 999)
            for d in docs_list
        ]

        best_score = min(scores)

        final_prompt = prompt.format(
            context=context,
            question=query
        )

        response = llm.invoke(final_prompt)

        results.append({
            "source": source,
            "answer": response.content,
            "score": best_score
        })

    # ==========================================
    # SORT RESULTS
    # ==========================================

    results.sort(
        key=lambda x: x["score"]
    )

    return results


# ==========================================
# FILE UPLOAD SECTION
# ==========================================

files = st.file_uploader(
    "Upload Resume PDFs",
    type="pdf",
    accept_multiple_files=True
)

if files:

    with st.spinner("Processing resumes..."):

        docs = load_pdfs(files)

        chunks = split_docs(docs)

        st.session_state.vectorstore = create_vectorstore(
            chunks
        )

    st.success("✅ Resumes indexed successfully")


# ==========================================
# QUERY SECTION
# ==========================================

if "vectorstore" in st.session_state:

    query = st.text_input(
        "Ask for candidates"
    )

    if query:

        with st.spinner("Searching resumes..."):

            results = answer_query(
                st.session_state.vectorstore,
                query
            )

        st.subheader("🎯 Matched Candidates")

        if not results:

            st.warning(
                "No matching resumes found."
            )

        else:

            for r in results:

                src = r["source"]

                name = extract_name_from_filename(src)

                score = round(r["score"], 3)

                st.markdown(f"## 👤 {name}")

                st.write("### AI Analysis")
                st.write(r["answer"])

                st.write(f"📄 Resume File: {src}")

                st.write(
                    f"📊 Match Score: {score}"
                )

                st.divider()