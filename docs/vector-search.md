# Vector Search

A vector database stores embedding vectors and answers nearest-neighbour
queries: given a query vector, return the k closest stored vectors. Because
exact search is too slow at scale, these systems use approximate nearest
neighbour indexes such as HNSW, which navigates a navigable small-world
graph of vectors.

Qdrant is the vector store used in PDF-RAG. Data is organized into
collections; each collection holds vectors of one dimensionality (1536 for
text-embedding-3-small) plus a payload of metadata such as the source
filename. LangChain's QdrantVectorStore wraps the store so it can be used as
a retriever: asRetriever(k=2) returns the two most similar chunks for every
query.

Top-k is the main retrieval lever. A small k (PDF-RAG uses k=2) keeps the
prompt tight and latency low but risks dropping the one chunk that contains
the answer. A larger k improves recall at the cost of prompt size and a
higher chance of distracting the model.

Retrieval quality is measured before generation quality: if the right chunk
is not in the top-k, no prompt can fix the answer. Metadata filtering
(narrowing by filename, date, or tags before similarity search) and
re-ranking the candidate chunks with a cross-encoder are the two common
ways to improve precision without changing the embedding model.
