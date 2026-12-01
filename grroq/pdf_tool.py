from langchain_community.document_loaders import PyPDFLoader


def load_pdf(pdf_path):

    try:

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        text = ""

        for page in docs:
            text += page.page_content + "\n"

        return text

    except FileNotFoundError:

        return "Error: PDF file not found."

    except Exception as e:

        return f"PDF Error: {e}"