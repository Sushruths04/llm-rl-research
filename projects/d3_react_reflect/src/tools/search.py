"""
projects/d3-react-reflect/src/tools/search.py — BM25 search over Wikipedia.
"""

from rank_bm25 import BM25Okapi


class BM25Search:
    """BM25 search over Wikipedia abstracts."""

    def __init__(self, documents=None, top_k=3):
        self.top_k = top_k
        if documents is not None:
            self.documents = documents
            self.tokenized = [doc.lower().split() for doc in documents]
            self.bm25 = BM25Okapi(self.tokenized)
        else:
            self.documents = []
            self.bm25 = None

    def search(self, query):
        """
        Search for query in documents.

        Returns: list of (title, snippet) tuples
        """
        if self.bm25 is None:
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self.top_k]

        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            title = doc[:100]  # First 100 chars as title
            snippet = doc[:500]
            results.append((title, snippet))

        return "\n".join(f"{title}: {snippet}" for title, snippet in results)

    def add_documents(self, documents):
        """Add documents to the index."""
        self.documents.extend(documents)
        self.tokenized = [doc.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized)
