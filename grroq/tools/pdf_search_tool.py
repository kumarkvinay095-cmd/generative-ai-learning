from contextvars import ContextVar

from langchain.tools import tool
from rag import search_pdf


# ============================================================
# PDF SEARCH CALL LIMIT
# ============================================================

_pdf_search_called = ContextVar(
    "pdf_search_called",
    default=False
)


def reset_pdf_search_limit():
    """
    Reset the PDF search limit for a new PDF-agent request.
    """

    _pdf_search_called.set(False)


# ============================================================
# PDF SEARCH TOOL
# ============================================================

@tool
def pdf_search(
    question: str,
    pdf_name: str | list[str] | None = None,
    page_number: int | None = None
):
    """
    Search one or more uploaded PDFs.

    Only ONE actual PDF search is allowed for each
    PDF-agent request.
    """

    # --------------------------------------------------------
    # HARD LIMIT: ONLY ONE SEARCH
    # --------------------------------------------------------

    if _pdf_search_called.get():

        print(
            "pdf_search BLOCKED: "
            "search already performed for this request."
        )

        return (
            "A PDF search has already been performed for this "
            "request. Use the previously retrieved PDF content "
            "to answer the user."
        )

    # Mark the search as used BEFORE performing the search.
    # This prevents another search from being executed.
    _pdf_search_called.set(True)

    print(
        "pdf_search called:",
        question,
        "PDF:",
        pdf_name,
        "page:",
        page_number
    )

    # --------------------------------------------------------
    # MULTIPLE PDFs
    # --------------------------------------------------------

    if isinstance(pdf_name, list):

        results = []

        for name in pdf_name:

            result = search_pdf(
                question,
                name,
                page_number
            )

            results.append(
                f"\n--- {name} ---\n{result}"
            )

        final_result = "\n".join(results)

        print("SEARCH RESULT:")
        print(final_result[:2000])

        return final_result

    # --------------------------------------------------------
    # SINGLE PDF
    # --------------------------------------------------------

    result = search_pdf(
        question,
        pdf_name,
        page_number
    )

    print("SEARCH RESULT:")
    print(result[:2000])

    return result