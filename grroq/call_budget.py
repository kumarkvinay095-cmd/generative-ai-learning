from contextvars import ContextVar

MAX_PDF_TOOL_CALLS_PER_REQUEST = 2

_budget = ContextVar("pdf_tool_budget", default=None)


def reset_budget():
    _budget.set({"calls_made": 0})


def consume(tool_name="pdf_tool"):
    state = _budget.get()

    if state is None:
        return True

    if state["calls_made"] >= MAX_PDF_TOOL_CALLS_PER_REQUEST:
        print(
            f"PDF tool budget reached ({MAX_PDF_TOOL_CALLS_PER_REQUEST}). "
            f"Blocked: {tool_name}"
        )
        return False

    state["calls_made"] += 1

    print(
        f"PDF tool call {state['calls_made']}/"
        f"{MAX_PDF_TOOL_CALLS_PER_REQUEST}: {tool_name}"
    )

    return True