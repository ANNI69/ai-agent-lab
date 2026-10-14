# The RAG Pipeline

Retrieval-augmented generation (RAG) answers a question by first retrieving
relevant passages from a knowledge base and then conditioning the language
model on those passages. The stages are: ingest, chunk, embed, index,
retrieve, generate.

In the PDF-RAG project, ingestion uses LangChain's PDFLoader to extract text
from uploaded PDFs. Extraction happens in a background BullMQ worker backed
by Redis, so the HTTP API never blocks on a large upload.

Chunking splits the extracted text into small passages. PDF-RAG uses
character-level chunks of 300 characters. Chunks are then embedded into
vectors and stored in a Qdrant collection.

At query time the user question is embedded with the same model, similarity
search returns the top-k most similar chunks, and those chunks are inserted
into the system prompt. The generator only sees the retrieved chunks plus
the question, which is what keeps answers grounded in the source document
rather than in the model's parametric memory.
