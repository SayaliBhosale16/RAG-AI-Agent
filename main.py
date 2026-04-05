# For api (FASTAPI) - observability,AI operations-retry
# INNGEST DEV SERVER setup

from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import os
import datetime
import logging
import uuid
import tempfile
import shutil
from pydantic import BaseModel
from custom_types import RAGQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc

load_dotenv()

# Lazy-load heavy modules on first use
_llm = None
def get_llm():
    global _llm
    if _llm is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _llm = {
            "model": AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device),
            "tokenizer": AutoTokenizer.from_pretrained(model_name),
            "device": device,
        }
    return _llm

def generate_answer(context: str, question: str, max_new_tokens: int = 300) -> str:
    llm = get_llm()
    messages = [
        {"role": "system", "content": "You are a knowledgeable assistant. Answer the user's question using ONLY the provided context. Write a clear, well-structured answer in your own words. Do NOT copy raw text from the context. Be specific and detailed."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    text = llm["tokenizer"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = llm["tokenizer"](text, return_tensors="pt", truncation=True, max_length=2048).to(llm["device"])
    outputs = llm["model"].generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return llm["tokenizer"].decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

def _import_heavy():
    from data_loader import load_and_chunk_pdf, embed_texts
    from vector_db import QdrantStorage
    return load_and_chunk_pdf, embed_texts, QdrantStorage
inngest_client = inngest.Inngest(
    app_id="Rag-App",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event='rag/ingest_pdf')
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        load_and_chunk_pdf, _, _ = _import_heavy()
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunk=chunks, source_id=source_id)

    def _upsert(chunks_and_src) -> RAGUpsertResult:
        _, embed_texts, QdrantStorage = _import_heavy()
        chunks = chunks_and_src.chunk
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        _, embed_texts, QdrantStorage = _import_heavy()
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    def _answer(found: RAGSearchResult, question: str) -> dict:
        context_block = "\n\n---\n\n".join(found.contexts)
        answer = generate_answer(context_block, question)
        return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)
    result = await ctx.step.run("llm-answer", lambda: _answer(found, question))
    return result


app = FastAPI()

# Preload LLM in background thread so first query is fast
import threading
threading.Thread(target=get_llm, daemon=True).start()


# --- REST API endpoints for the frontend ---

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")


@app.delete("/api/documents")
async def clear_documents():
    _, _, QdrantStorage = _import_heavy()
    store = QdrantStorage()
    store.client.delete_collection(store.collections)
    # Recreate empty collection
    from qdrant_client.models import VectorParams, Distance
    store.client.create_collection(
        collection_name=store.collections,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )
    return {"status": "cleared"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        load_and_chunk_pdf, embed_texts, QdrantStorage = _import_heavy()
        chunks = load_and_chunk_pdf(tmp_path)
        vecs = embed_texts(chunks)
        source_id = file.filename
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return {"ingested": len(chunks), "source": source_id}
    finally:
        os.unlink(tmp_path)


@app.post("/api/query")
async def query_pdf(req: QueryRequest):
    _, embed_texts, QdrantStorage = _import_heavy()
    query_vec = embed_texts([req.question])[0]
    store = QdrantStorage()
    found = store.search(query_vec, req.top_k)

    context_block = "\n\n---\n\n".join(found["contexts"])
    answer = generate_answer(context_block, req.question)

    return {"answer": answer, "sources": found["sources"], "num_contexts": len(found["contexts"])}


app.mount("/static", StaticFiles(directory="static"), name="static")

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])