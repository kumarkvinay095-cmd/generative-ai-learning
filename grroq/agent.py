
import os
import re
import time
from urllib.parse import quote

import rag

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent
from langchain.tools import tool

from config import llm
from tools.weather_tool import get_weather
from pdf_agent import pdf_agent
from tools.pdf_search_tool import reset_pdf_search_limit


# ============================================================
# CITATION PATTERNS
# ============================================================

PDF_SOURCE_PATTERN = re.compile(
    r"\[PDF:\s*(.*?)\s*\|\s*Page:\s*(\d+)\]",
    re.IGNORECASE
)

PDF_LINK_PATTERN = re.compile(
    r"\[([^\]]+)\]\((/pdf/[^\s)]+)\)"
)


# ============================================================
# MESSAGE CONTENT HELPER
# ============================================================

def get_message_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):

                text_value = item.get("text")

                if text_value:
                    parts.append(str(text_value))

        return "\n".join(parts)

    return str(content) if content is not None else ""


# ============================================================
# EXTRACT CITATIONS FROM TOOL MESSAGES
# ============================================================

def extract_citations(messages):

    source_pages = set()
    citation_links = {}

    for message in messages:

        if getattr(message, "type", None) != "tool":
            continue

        content = get_message_text(
            getattr(message, "content", "")
        )

        if not content:
            continue

        # Extract PDF filename and page

        for filename, page in PDF_SOURCE_PATTERN.findall(content):

            filename = filename.strip()
            page = int(page)

            if filename and page > 0:

                source_pages.add(
                    (filename, page)
                )

        # Preserve existing Markdown links

        for label, url in PDF_LINK_PATTERN.findall(content):

            citation_links[url] = label.strip()

    return source_pages, citation_links


# ============================================================
# GENERATE PDF LINK
# ============================================================

def make_pdf_link(filename, page):

    encoded_filename = quote(
        filename,
        safe=""
    )

    url = (
        f"/pdf/{encoded_filename}"
        f"#page={page}"
    )

    label = f"{filename} — Page {page}"

    return f"[{label}]({url})", url


# ============================================================
# FORMAT INLINE CITATIONS
# ============================================================

def format_citations(answer, source_pages, citation_links):

    # Convert [PDF: filename | Page: number]
    # into clickable Markdown links.

    def replace_citation(match):

        filename = match.group(1).strip()
        page = int(match.group(2))

        citation = (filename, page)

        # Only link citations verified in tool results.

        if citation not in source_pages:

            return match.group(0)

        markdown_link, url = make_pdf_link(
            filename,
            page
        )

        citation_links[url] = (
            f"{filename} — Page {page}"
        )

        return markdown_link

    answer = PDF_SOURCE_PATTERN.sub(
        replace_citation,
        answer
    )

    return answer


# ============================================================
# REMOVE DUPLICATE SOURCES SECTION
# ============================================================

def remove_sources_section(answer):

    return re.sub(
        r"\n+#{1,6}\s*Sources\b[\s\S]*$",
        "",
        answer,
        flags=re.IGNORECASE
    ).strip()


# ============================================================
# ADD ONE CLICKABLE SOURCES SECTION
# ============================================================

def add_sources(answer, source_pages, citation_links):

    answer = remove_sources_section(answer)

    missing_links = []

    # Generate links from verified PDF metadata.

    for filename, page in sorted(source_pages):

        markdown_link, url = make_pdf_link(
            filename,
            page
        )

        citation_links.setdefault(
            url,
            f"{filename} — Page {page}"
        )

    # Add only links not already present in the answer.

    for url, label in citation_links.items():

        if url not in answer:

            missing_links.append(
                f"- [{label}]({url})"
            )

    if missing_links:

        answer += (
            "\n\n### Sources\n"
            + "\n".join(missing_links)
        )

    return answer


# ============================================================
# PDF AGENT TOOL
# ============================================================

@tool
def call_pdf_agent(question: str) -> str:

    """
    Answer questions using uploaded PDF documents.
    """

    available_pdfs = []

    if rag.uploads_dir and os.path.exists(rag.uploads_dir):

        available_pdfs = [

            filename

            for filename in os.listdir(rag.uploads_dir)

            if filename.lower().endswith(".pdf")

        ]

    if not available_pdfs:

        return "Please upload a PDF first."

    pdf_list = "\n".join(
        f"- {filename}"
        for filename in available_pdfs
    )

    request = f"""
User request:

{question}

Currently uploaded PDFs:

{pdf_list}

Answer using the uploaded PDF documents.

IMPORTANT RULES:

1. Use PDF search tools to retrieve information.
2. Do not answer from general knowledge.
3. Do not invent information.
4. Do not invent filenames.
5. Use exact uploaded PDF filenames.
6. Use relevant uploaded PDFs.
7. Preserve retrieved PDF source metadata.
8. Preserve exact page numbers returned by retrieval.
9. Include citations when source metadata is available.
10. Do not mention internal tools.

IMPORTANT CITATION RULE:

Use this exact format for source references:

[PDF: filename | Page: number]

Do not invent page numbers.
"""

    try:

        # Reset search limit

        reset_pdf_search_limit()

        # Invoke PDF agent

        response = pdf_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": request
                    }
                ]
            }
        )

        messages = response.get(
            "messages",
            []
        )

        if not messages:

            return "I couldn't generate an answer."

        # Get final AI answer

        answer = ""

        for message in reversed(messages):

            if getattr(message, "type", None) == "ai":

                answer = get_message_text(
                    getattr(message, "content", "")
                )

                if answer:
                    break

        if not answer:

            return "I couldn't generate an answer."

        # Extract verified sources from PDF tool results

        source_pages, citation_links = extract_citations(
            messages
        )

        # Convert inline citations

        answer = format_citations(
            answer,
            source_pages,
            citation_links
        )

        # Add one Sources section

        answer = add_sources(
            answer,
            source_pages,
            citation_links
        )

        return answer

    except Exception as e:

        print("PDF Agent Error:", e)

        return f"PDF Agent Error: {e}"


# ============================================================
# MAIN AGENT
# ============================================================

memory = MemorySaver()

agent = create_agent(

    model=llm,

    tools=[
        get_weather,
        call_pdf_agent
    ],

    system_prompt="""

You are the MAIN AGENT of an AI assistant.

AVAILABLE TOOLS:

1. get_weather
2. call_pdf_agent


============================================================
PDF QUESTIONS
============================================================

If the user's request relates to an uploaded PDF,
you MUST call call_pdf_agent.

Examples:

- Explain a topic from my PDF.
- Summarize my uploaded document.
- Find a definition in the PDF.
- Compare topics from uploaded PDFs.
- Answer questions using uploaded documents.

Do not answer PDF questions from general knowledge.


============================================================
PDF CITATION RULES
============================================================

1. Preserve PDF filenames.
2. Preserve retrieved page numbers.
3. Preserve Markdown citation links.
4. Do not convert links into plain text.
5. Do not invent page numbers.
6. Do not invent PDF filenames.
7. Do not create duplicate Sources sections.
8. Use only sources returned by the PDF tool.


============================================================
GENERAL RULES
============================================================

Use get_weather for weather-related questions.

Use call_pdf_agent for uploaded-PDF questions.

Do not invent information.

Do not mention internal tools or processing.

"""
)


# ============================================================
# ASK AGENT
# ============================================================

def ask_agent(question):

    try:

        start_time = time.time()

        response = agent.invoke(

            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            },

            config={
                "configurable": {
                    "thread_id": "user_session"
                }
            }

        )

        end_time = time.time()

        print(
            f"TOTAL RESPONSE TIME: "
            f"{end_time - start_time:.2f} seconds"
        )

        messages = response.get(
            "messages",
            []
        )

        # ====================================================
        # GET FINAL AI ANSWER
        # ====================================================

        answer = ""

        for message in reversed(messages):

            if isinstance(message, AIMessage):

                answer = get_message_text(
                    message.content
                )

                if answer:
                    break

        if not answer:

            return "I couldn't generate an answer."

        # ====================================================
        # EXTRACT SOURCES FROM MAIN AGENT TOOL RESULTS
        # ====================================================

        source_pages, citation_links = extract_citations(
            messages
        )

        # ====================================================
        # CONVERT INLINE CITATIONS
        # ====================================================

        answer = format_citations(
            answer,
            source_pages,
            citation_links
        )

        # ====================================================
        # ADD VERIFIED CLICKABLE SOURCES
        # ====================================================

        answer = add_sources(
            answer,
            source_pages,
            citation_links
        )

        return answer

    except Exception as e:

        print("Agent Error:", e)

        return f"Agent Error: {e}"
