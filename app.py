
import hashlib
from pathlib import Path
import streamlit as st
from src.ingestion.ingestion_pipeline import ingest_document
from src.retrieval.retriever import create_bm25_retriever,decompose_query, retrieve_hybrid_multi_query

from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store
from src.generation.llm import get_llm
from src.generation.rag_pipeline import generate_answer
from src.analysis.investor_analysis import generate_investor_analysis



# 1. Application configuration
st.set_page_config(
    page_title="Investor Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("AI-Powered Investor Intelligence")
st.write("Upload your annual reports and explore them using AI.")


# 2. Define upload directory
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# 3. PDF upload component
uploaded_files = st.file_uploader(
    "Upload your annual reports (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)


# 4. Save uploaded documents
if st.button("Save Documents"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:
        for uploaded_file in uploaded_files:

            file_content = uploaded_file.getvalue()

            file_hash = hashlib.sha256(file_content).hexdigest()

            original_name = Path(
                uploaded_file.name.replace("\\", "/")
            ).name

            save_path = UPLOAD_DIR / f"{file_hash[:12]}_{original_name}"

            # Save PDF only if it doesn't already exist
            if not save_path.exists():
                save_path.write_bytes(file_content)
                st.success(f"Saved: {original_name}")
            else:
                st.info(f"Already saved: {original_name}")

            # Process and store document chunks
            with st.spinner(f"Processing {original_name}..."):
                chunks_count = ingest_document(str(save_path))

            st.success(f"Processed {chunks_count} chunks from {original_name}")


@st.cache_resource
def get_bm25_retriever(pdf_paths):

    all_chunks = []

    for pdf_path in pdf_paths:
        documents = load_document(pdf_path)
        chunks = split_documents(documents)
        all_chunks.extend(chunks)

    if not all_chunks:
        return None

    return create_bm25_retriever(all_chunks, k=5)


uploaded_pdf_paths = tuple(
    str(path) for path in sorted(UPLOAD_DIR.glob("*.pdf"))
)

print("Uploaded PDFs:", uploaded_pdf_paths)


bm25_retriever = get_bm25_retriever(uploaded_pdf_paths)

# Initialize vector database and LLM
@st.cache_resource
def initialize_resources():

    embedding_model = get_embedding_model()

    vector_store = get_vector_store(
        embedding_model,
        persist_directory="data/app_vector_store"
    )

    llm = get_llm()

    return vector_store, llm


vector_store, llm = initialize_resources()


st.divider()

st.subheader("📊 Generate Investor Analysis")

company = st.text_input(
    "Company name",
    placeholder="e.g. Tesla"
)

reporting_year = st.number_input(
    "Reporting year",
    min_value=2000,
    max_value=2035,
    value=2024,
    step=1
)

if st.button("Generate Analysis"):

    if not uploaded_pdf_paths:
        st.warning("Please upload and save annual reports first.")

    elif bm25_retriever is None:
        st.warning("No documents available for analysis.")

    elif not company.strip():
        st.warning("Please enter a company name.")

    else:
        with st.spinner("Generating investor analysis..."):

            analysis = generate_investor_analysis(
                company=company.strip(),
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                llm=llm,
                reporting_year=int(reporting_year)
            )

        st.session_state["investor_analysis"] = analysis
        st.success("Investor analysis generated successfully!")

if "investor_analysis" in st.session_state:

    analysis = st.session_state["investor_analysis"]
    st.subheader("Original LLM Answers")

    for metric in [
        "revenue",
        "net_income",
        "gross_profit",
        "operating_cash_flow",
        "total_assets",
        "total_liabilities"
    ]:
        with st.expander(metric.replace("_", " ").title()):
            st.write(analysis["results"][metric]["answer"])
    st.write("### Financial Metrics")
    st.json(analysis["financial_metrics"])

    st.write("### Financial Ratios")
    st.json(analysis["financial_ratios"])

    st.write("### Financial Risks")
    st.write(analysis["results"]["financial_risks"]["answer"])

    st.write("### Future Outlook")
    st.write(analysis["results"]["future_outlook"]["answer"])



st.divider()

st.subheader("Ask your documents")

query = st.text_input(
    "Enter your question",
    placeholder="What was Tesla's total revenue in 2024?"
)

if st.button("Get Answer"):

    if not uploaded_pdf_paths:
        st.warning("Please upload and save documents first.")

    elif not query.strip():
        st.warning("Please enter a question.")

    elif bm25_retriever is None:
        st.warning("No documents available for retrieval.")

    else:
        with st.spinner("Searching documents and generating answer..."):

            # Check BM25 index
            print("\n========== BM25 INDEX ==========")
            print("Total BM25 documents:", len(bm25_retriever.docs))

            print("\n========== BM25 RESULTS ==========")
            bm25_results = bm25_retriever.invoke(query)

            for doc in bm25_results:
                print("Source:", Path(doc.metadata.get("source", "")).name)
                print("Page:", doc.metadata.get("page_label"))
                print("Content:", doc.page_content[:300])
                print("-" * 50)


            # Check vector search
            print("\n========== VECTOR RESULTS ==========")
            vector_results = vector_store.similarity_search(query=query, k=5)




            
            # Step 1: Decompose the user's question
            queries = decompose_query(query, llm)

            print("\n========== GENERATED QUERIES ==========")
            for q in queries:
                print(q)

            # Step 2: Retrieve documents using multiple queries
            retrieved_docs = retrieve_hybrid_multi_query(
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                queries=queries,
                k=5
            )
            print("\n========== RETRIEVED DOCUMENTS ==========")

            for doc in retrieved_docs:
                print("Source:", Path(doc.metadata.get("source", "")).name)
                print("Page:", doc.metadata.get("page_label"))
                print("Content:", doc.page_content[:500])
                print("-" * 50)

            response = generate_answer(
                retrieved_docs=retrieved_docs,
                llm=llm,
                question=query
            )

        st.subheader("Answer")
        st.write(response["answer"])

        st.subheader("Sources")

        for i, doc in enumerate(response["sources"], start=1):

            source = doc.metadata.get("source", "Unknown document")
            page = doc.metadata.get("page_label", "Unknown page")
            document_name = Path(source).name

            with st.expander(f"Source {i}: {document_name} — Page {page}"):
                st.write(doc.page_content)