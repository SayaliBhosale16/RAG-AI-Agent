from qdrant_client import QdrantClient
from qdrant_client.models import *

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs" , dim=384):
        self.client = QdrantClient(url=url, timeout=60)
        self.collections = collection
        if not self.client.collection_exists(self.collections):
            self.client.create_collection(
                collection_name=self.collections,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )

    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i],payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collections, points=points)


    def search(self, query_vector, top_k: int = 5):
        results = self.client.query_points(
            collection_name=self.collections,
            query=query_vector,
            with_payload=True,
            limit=top_k
        ).points

        contexts = []
        sources = set()

        for result in results:
            payload = getattr(result, 'payload', None) or {}
            text = payload.get('text', "")
            source = payload.get('source', "")
            if text:
                contexts.append(text)
                sources.add(source)
        return {"contexts": contexts, "sources": list(sources)}