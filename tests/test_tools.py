"""Tool-layer tests: no API key, no network."""

from agentlab.tools import calculate, read_document


def test_calculator_arithmetic():
    assert calculate("12 * (3 + 4)") == "12 * (3 + 4) = 84"
    assert calculate("2 ** 10") == "2 ** 10 = 1024"
    assert calculate("-5 + 3") == "-5 + 3 = -2"


def test_calculator_rejects_code_execution():
    assert calculate("__import__('os').system('ls')").startswith("Error")
    assert calculate("open('/etc/passwd')").startswith("Error")
    assert calculate("6 / 0").startswith("Error")


def test_read_document_known_file():
    content = read_document("rag-pipeline.md")
    assert "Retrieval-augmented generation" in content


def test_read_document_blocks_path_traversal():
    assert "not allowed" in read_document("../../etc/passwd")
    assert "not allowed" in read_document("..\\..\\secrets.env")


def test_read_document_unknown_file_lists_available():
    result = read_document("nope.md")
    assert "no document named" in result
    assert "rag-pipeline.md" in result


def test_search_docs_tool_docstring_present():
    from agentlab.tools import search_docs

    assert search_docs.__doc__ and "top-k" in search_docs.__doc__
