from langchain.tools import tool
from rag import troubleshoot_pdf

@tool
def pdf_troubleshoot(problem: str):
    """ Troubleshoot issues using the uploaded PDF.

    Use this tool for problems like:
    - missing salary
    - low balance
    - payment issues
    - transaction issues
    - account-related issues."""
    return troubleshoot_pdf(problem)