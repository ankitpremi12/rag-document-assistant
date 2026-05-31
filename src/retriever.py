import numpy as np

class SemanticSearcher:
    def __init__(self, search_index, text_data, transformer_model="all-MiniLM-L6-v2"):
        self.search_index = search_index
        self.text_data = text_data
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as err:
            raise ModuleNotFoundError(
                "Missing 'sentence-transformers'. Please install it to enable search."
            ) from err
        self.encoder = SentenceTransformer(transformer_model)

    def search(self, search_term, limit=4):
        if not isinstance(search_term, str) or not search_term.strip():
            return []

        if hasattr(self.search_index, "ntotal") and self.search_index.ntotal == 0:
            return []

        if hasattr(self.search_index, "ntotal"):
            limit = min(limit, max(1, self.search_index.ntotal))

        term_vector = self.encoder.encode([search_term], normalize_embeddings=True)
        term_vector = np.array(term_vector, dtype=np.float32)

        similarities, pos_indices = self.search_index.search(term_vector, limit)

        matches = []
        for sim, position in zip(similarities[0], pos_indices[0]):
            if position != -1:
                matches.append({
                    "id": int(position),
                    "content": self.text_data[position],
                    "relevance": float(sim)
                })

        return matches
