import os
from src.embedder import load_vectordb
from src.retriever import Retriever
from src.generator import Generator


class RAGPipeline:
    def __init__(self, vectordb_dir, model_name="HuggingFaceH4/zephyr-7b-beta"):
        self.vectordb_dir = vectordb_dir
        self.model_name = model_name
        self.retriever = None
        self.generator = None
        self.num_chunks = 0

    def load(self):
        print("Loading vector database...")
        index, chunks, metadata, config = load_vectordb(self.vectordb_dir)
        self.num_chunks = len(chunks)
        self.retriever = Retriever(index, chunks, model_name=config["model_name"])
        print(f"Loaded {self.num_chunks} chunks from vector DB")

        print("Initializing generator...")
        self.generator = Generator(model_name=self.model_name)
        self.generator.load_model()
        print("Pipeline ready")

    def query_stream(self, question, top_k=4):
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        for token in self.generator.generate_stream(question, retrieved):
            yield token, retrieved

    def query(self, question, top_k=4):
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        answer = self.generator.generate(question, retrieved)
        return answer, retrieved
