
import os
import re
from copy import copy

from rank_bm25 import BM25Okapi

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIGURATION
# ============================================================

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

SEMANTIC_K = 4
BM25_K = 4

MAX_CONTEXT_CHUNKS = 3
MAX_CONTEXT_CHARS = 6000


# ============================================================
# EMBEDDINGS
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# GLOBAL RAG STATE
# ============================================================

vector_store = None
retriever = None

pdf_chunks = []

uploads_dir = None

bm25 = None
bm25_documents = []

current_pdf = None


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_extracted_text(text):

    if not text:
        return ""

    text = str(text)

    text = re.sub(r"\r\n?", "\n", text)

    pattern = r"\b(?:[A-Za-z]\s+){3,}[A-Za-z]\b"

    def join_characters(match):

        return re.sub(r"\s+", "", match.group(0))

    text = re.sub(
        pattern,
        join_characters,
        text
    )

    text = re.sub(
        r"\s+([,.;:!?])",
        r"\1",
        text
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# DOCUMENT CLEANING
# ============================================================

def clean_documents(documents):

    cleaned_documents = []

    for document in documents:

        cleaned_text = clean_extracted_text(
            document.page_content
        )

        if not cleaned_text:
            continue

        document.page_content = cleaned_text

        cleaned_documents.append(document)

    return cleaned_documents


# ============================================================
# CREATE BM25 INDEX
# ============================================================

def rebuild_bm25():

    global bm25
    global bm25_documents

    if not pdf_chunks:

        bm25 = None
        bm25_documents = []

        return

    bm25_documents = list(pdf_chunks)

    tokenized_documents = [
        document.page_content.lower().split()
        for document in bm25_documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents
    )


# ============================================================
# LOAD ONE PDF
# ============================================================

def load_new_pdf(pdf_path, upload_folder):

    global vector_store
    global retriever
    global current_pdf
    global pdf_chunks
    global uploads_dir

    uploads_dir = upload_folder

    try:

        print("\nLoading PDF...")

        # Load PDF

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        if not documents:

            return "No text found in the PDF."

        # Clean extracted text

        documents = clean_documents(documents)

        if not documents:

            return (
                "No readable text found in the PDF. "
                "The file may contain only scanned images "
                "or unsupported content."
            )

        # Add metadata

        filename = os.path.basename(pdf_path)

        for document in documents:

            document.metadata["source"] = filename

            page = document.metadata.get(
                "page",
                0
            )

            # Convert zero-based PDF page index
            # into one-based PDF page number.

            document.metadata["page"] = page + 1

        # Split documents

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        chunks = splitter.split_documents(documents)

        if not chunks:

            return "No readable chunks were created from the PDF."

        # Store chunks

        pdf_chunks.extend(chunks)

        # Rebuild BM25

        rebuild_bm25()

        # Create or update Chroma

        if vector_store is None:

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings
            )

        else:

            vector_store.add_documents(chunks)

        # Create retriever

        retriever = vector_store.as_retriever(
            search_kwargs={
                "k": SEMANTIC_K
            }
        )

        current_pdf = pdf_path

        # Log

        print("\n====================================")
        print("PDF Ingested Successfully")
        print("PDF:", pdf_path)
        print("Total Pages:", len(documents))
        print("Total Chunks:", len(chunks))
        print("Vector Store: Chroma")
        print(
            "Embedding Model: "
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        print("====================================")

        return "PDF uploaded and processed successfully."

    except Exception as e:

        print("PDF Load Error:", e)

        return f"PDF Load Error: {e}"


# ============================================================
# REFRESH RAG
# ============================================================

def refresh_rag(upload_folder):

    global vector_store
    global retriever
    global pdf_chunks
    global uploads_dir
    global bm25
    global bm25_documents
    global current_pdf

    uploads_dir = upload_folder

    try:

        print("\n========== REFRESHING RAG ==========")

        # Clear old state

        vector_store = None
        retriever = None

        pdf_chunks = []

        bm25 = None
        bm25_documents = []

        current_pdf = None

        # Check upload directory

        if not os.path.exists(uploads_dir):

            os.makedirs(
                uploads_dir,
                exist_ok=True
            )

        # Find uploaded PDFs

        pdf_files = [
            filename
            for filename in os.listdir(uploads_dir)
            if filename.lower().endswith(".pdf")
        ]

        if not pdf_files:

            print("No PDFs found.")
            print("RAG is empty.")
            print("====================================")

            return (
                "RAG refreshed. "
                "No PDFs are currently available."
            )

        # Ingest every PDF

        for filename in pdf_files:

            pdf_path = os.path.join(
                uploads_dir,
                filename
            )

            load_new_pdf(
                pdf_path,
                uploads_dir
            )

        # Log current PDFs

        print("\nCurrent PDFs in RAG:")

        for filename in pdf_files:

            print("-", filename)

        print("Total chunks in RAG:", len(pdf_chunks))
        print("====================================")

        return "RAG refreshed successfully."

    except Exception as e:

        print("RAG Refresh Error:", e)

        return f"RAG Refresh Error: {e}"


# ============================================================
# PDF FILTER HELPER
# ============================================================

def normalize_pdf_names(pdf_name):

    if pdf_name is None:
        return None

    if isinstance(pdf_name, str):

        return [
            os.path.basename(pdf_name)
        ]

    if isinstance(pdf_name, list):

        result = []

        for name in pdf_name:

            if not name:
                continue

            result.append(
                os.path.basename(str(name))
            )

        return result if result else None

    return None


# ============================================================
# SEMANTIC SEARCH
# ============================================================

def semantic_search(
    question,
    selected_pdfs=None,
    page_number=None
):

    if vector_store is None:
        return []

    try:

        conditions = []

        # PDF filter

        if selected_pdfs:

            if len(selected_pdfs) == 1:

                conditions.append({
                    "source": selected_pdfs[0]
                })

            else:

                conditions.append({
                    "source": {
                        "$in": selected_pdfs
                    }
                })

        # Page filter

        if page_number is not None:

            conditions.append({
                "page": page_number
            })

        # Combine filters

        if len(conditions) == 0:

            filters = {}

        elif len(conditions) == 1:

            filters = conditions[0]

        else:

            filters = {
                "$and": conditions
            }

        # Search

        if filters:

            documents = vector_store.similarity_search(
                question,
                k=SEMANTIC_K,
                filter=filters
            )

        else:

            documents = vector_store.similarity_search(
                question,
                k=SEMANTIC_K
            )

        return documents

    except Exception as e:

        print("Semantic search error:", e)

        return []


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(
    question,
    selected_pdfs=None,
    page_number=None
):

    if bm25 is None:
        return []

    if not bm25_documents:
        return []

    try:

        question_tokens = question.lower().split()

        scores = bm25.get_scores(
            question_tokens
        )

        candidates = []

        # Filter documents

        for index, score in enumerate(scores):

            document = bm25_documents[index]

            if selected_pdfs:

                source = document.metadata.get("source")

                if source not in selected_pdfs:
                    continue

            if page_number is not None:

                page = document.metadata.get("page")

                if page != page_number:
                    continue

            candidates.append(
                (index, score)
            )

        # Sort by score

        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        # Return top results

        results = []

        for index, score in candidates[:BM25_K]:

            results.append(
                bm25_documents[index]
            )

        return results

    except Exception as e:

        print("BM25 search error:", e)

        return []


# ============================================================
# DOCUMENT DEDUPLICATION
# ============================================================

def deduplicate_documents(documents):

    unique_documents = []

    seen = set()

    for document in documents:

        key = (
            document.page_content,
            document.metadata.get("source"),
            document.metadata.get("page")
        )

        if key in seen:
            continue

        seen.add(key)

        unique_documents.append(document)

    return unique_documents


# ============================================================
# LIMIT CONTEXT
# ============================================================

def limit_context(documents):

    """
    Limit context sent to the LLM without modifying
    the original PDF chunks or their metadata.
    """

    selected = []

    total_chars = 0

    for document in documents:

        text = document.page_content

        if not text:
            continue

        remaining = MAX_CONTEXT_CHARS - total_chars

        if remaining <= 0:
            break

        # Create a separate document copy

        new_document = copy(document)

        # Truncate only the copied content

        new_document.page_content = text[:remaining]

        # Preserve original metadata

        new_document.metadata = dict(
            document.metadata
        )

        selected.append(new_document)

        total_chars += len(
            new_document.page_content
        )

        if len(selected) >= MAX_CONTEXT_CHUNKS:
            break

    return selected


# ============================================================
# SEARCH PDF
# ============================================================

def search_pdf(
    question,
    pdf_name=None,
    page_number=None
):

    try:

        if not pdf_chunks:

            return "Please upload a PDF first."

        if not question:

            return "Please provide a question."

        # Normalize PDF selection

        selected_pdfs = normalize_pdf_names(
            pdf_name
        )

        # Log retrieval

        print("\n========== RETRIEVAL ==========")
        print("Question:", question)

        if selected_pdfs:

            print("PDF filter:", selected_pdfs)

        else:

            print("PDF filter: ALL PDFs")

        if page_number is not None:

            print("Page filter:", page_number)

        # Semantic search

        semantic_docs = semantic_search(
            question=question,
            selected_pdfs=selected_pdfs,
            page_number=page_number
        )

        # BM25 search

        keyword_docs = bm25_search(
            question=question,
            selected_pdfs=selected_pdfs,
            page_number=page_number
        )

        # Merge

        all_documents = (
            semantic_docs + keyword_docs
        )

        # Deduplicate

        unique_documents = deduplicate_documents(
            all_documents
        )

        # Limit context without modifying originals

        unique_documents = limit_context(
            unique_documents
        )

        if not unique_documents:

            print("No relevant chunks found.")
            print("================================")

            return (
                "I couldn't find relevant "
                "information in the uploaded PDF."
            )

        # Print results

        print("Retrieved chunks:", len(unique_documents))

        for index, document in enumerate(
            unique_documents,
            1
        ):

            print(f"\n--- Retrieved Chunk {index} ---")

            print(
                "PDF:",
                document.metadata.get("source")
            )

            print(
                "Page:",
                document.metadata.get("page")
            )

            print(
                "Text:",
                document.page_content[:300]
            )

        print("================================")

        # Build context

        context_parts = []

        for document in unique_documents:

            source = document.metadata.get(
                "source",
                "Unknown PDF"
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            context_parts.append(
                f"[PDF: {source} | Page: {page}]\n"
                f"{document.page_content}"
            )

        context = "\n\n".join(context_parts)

        return (
            context
            + "\n\n(Note: This reflects the most relevant sections found "
            "via hybrid semantic + keyword search. Rewording this same "
            "question will not necessarily surface additional information.)"
        )

    except Exception as e:

        print("RAG Error:", e)

        return f"RAG Error: {e}"


# ============================================================
# SUMMARIZE PDF
# ============================================================

def summarize_pdf(pdf_name=None):

    """
    Retrieve representative chunks from uploaded PDFs
    without sending the entire PDF to the LLM.
    """

    try:

        if not pdf_chunks:

            return "Please upload a PDF first."

        selected_pdfs = normalize_pdf_names(
            pdf_name
        )

        # Select documents

        if selected_pdfs:

            documents = [
                document
                for document in pdf_chunks
                if document.metadata.get("source")
                in selected_pdfs
            ]

        else:

            documents = list(pdf_chunks)

        if not documents:

            return "I couldn't find the requested PDF."

        # Select representative chunks

        total = len(documents)

        if total <= MAX_CONTEXT_CHUNKS:

            selected = documents

        else:

            selected = []

            step = max(
                1,
                total // MAX_CONTEXT_CHUNKS
            )

            for index in range(
                0,
                total,
                step
            ):

                selected.append(
                    documents[index]
                )

                if len(selected) >= MAX_CONTEXT_CHUNKS:
                    break

        selected = limit_context(selected)

        # Build summary context

        context_parts = []

        for document in selected:

            source = document.metadata.get(
                "source",
                "Unknown PDF"
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            context_parts.append(
                f"[PDF: {source} | Page: {page}]\n"
                f"{document.page_content}"
            )

        context = "\n\n".join(context_parts)

        return (
            "The following are representative "
            "sections from the uploaded PDF. "
            "Use ONLY these sections when generating "
            "the answer and clearly state if the "
            "available sections are insufficient.\n\n"
            + context
        )

    except Exception as e:

        return f"PDF Summary Error: {e}"


# ============================================================
# TROUBLESHOOT PDF
# ============================================================

def troubleshoot_pdf(
    problem,
    pdf_name=None
):

    try:

        if not pdf_chunks:

            return "Please upload a PDF first."

        selected_pdfs = normalize_pdf_names(
            pdf_name
        )

        # Semantic search

        documents = semantic_search(
            question=problem,
            selected_pdfs=selected_pdfs
        )

        # BM25 search

        keyword_documents = bm25_search(
            question=problem,
            selected_pdfs=selected_pdfs
        )

        # Merge and deduplicate

        documents = deduplicate_documents(
            documents + keyword_documents
        )

        # Limit context safely

        documents = limit_context(documents)

        if not documents:

            return (
                "I couldn't find troubleshooting "
                "information in the uploaded PDF."
            )

        # Build context

        context_parts = []

        for document in documents:

            source = document.metadata.get(
                "source",
                "Unknown PDF"
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            context_parts.append(
                f"[PDF: {source} | Page: {page}]\n"
                f"{document.page_content}"
            )

        return "\n\n".join(context_parts)

    except Exception as e:

        return f"Troubleshooting Error: {e}"
