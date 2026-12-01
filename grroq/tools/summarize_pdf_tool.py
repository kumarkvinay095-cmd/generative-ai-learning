from langchain.tools import tool
from rag import summarize_pdf


@tool
def pdf_summarize(pdf_name: str | None = None):
    """
    Summarize an uploaded PDF.

    If a specific PDF is mentioned, provide its exact filename.
    """

    print(
        "pdf_summarize called:",
        "PDF:",
        pdf_name
    )

    return summarize_pdf(pdf_name)