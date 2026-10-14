# Chunking and Embeddings

Chunking trades context breadth against retrieval precision. Chunks that are
too large dilute the embedding (one vector must represent many topics);
chunks that are too small lose the surrounding sentence needed to answer a
question.

Fixed-size chunking splits on a character or token count, and overlap repeats
the tail of one chunk at the start of the next so a fact straddling a
boundary is retrievable from both sides. Recursive splitting follows
paragraph and sentence boundaries first. Semantic chunking groups passages
that embed similarly.

PDF-RAG configures a CharacterTextSplitter with a chunk size of 300
characters. ai-agent-lab uses 300-character chunks with 50 characters of
overlap, breaking on word boundaries so words are never split.

Embeddings map text to dense vectors where semantic similarity becomes
geometric proximity. The embedding model used in these projects is OpenAI's
text-embedding-3-small, which produces 1536-dimensional vectors. Cosine
similarity (the cosine of the angle between two vectors) is the standard
score for comparing a query vector with stored chunk vectors.
