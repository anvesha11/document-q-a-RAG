from langchain_text_splitters import RecursiveCharacterTextSplitter
from gemini_llm import embed_texts_batch
from langchain_community.document_loaders import PyPDFLoader
import os
from pinecone import Pinecone
from config import PINECONE_API_KEY

def extract_text_from_pdf(pdf_path):
    print(f"📄 Loading PDF: {pdf_path}...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    loader = PyPDFLoader(pdf_path)
    data = loader.load()
    print(f"✅ PDF loaded ({len(data)} pages). Splitting into chunks...")
    text_chunks = text_splitter.split_documents(data)
    print(f"✅ Split into {len(text_chunks)} chunks.")
    return text_chunks

def tokenize_text(chunks):
    texts = [doc.page_content for doc in chunks]
    print(f"🔁 Sending {len(texts)} chunks to Gemini in batches (much faster!)...")
    embeddings = embed_texts_batch(texts)
    print("✅ All embeddings generated.")
    return embeddings

def upsert_to_pinecone(embeddings, chunks, batch_size=100):
    print("📤 Connecting to Pinecone and upserting vectors...")
    pc = Pinecone(api_key = PINECONE_API_KEY)
    index = pc.Index("company-vectors")

    records = []
    for i, vector in enumerate(embeddings):
        records.append({
    "id": str(i),
    "values": vector,
    "metadata": {
        "text": chunks[i].page_content
    }
})

    # Upsert in batches to stay under Pinecone's 4MB request limit
    total = len(records)
    for i in range(0, total, batch_size):
        batch = records[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"   📦 Upserted batch {i//batch_size + 1}/{(total + batch_size - 1)//batch_size} ({len(batch)} vectors)")

    print(f"✅ Upserted {total} vectors to Pinecone.")


def run_ingestion():
    pdf_path = "company_pdfs/in-sc-annual-report.pdf"
    print("🚀 Starting ingestion pipeline...")

    text_chunks = extract_text_from_pdf(pdf_path)

    text_embeddings = tokenize_text(text_chunks)

    upsert_to_pinecone(text_embeddings, text_chunks)
    print("🎉 Ingestion complete!")
if __name__=="__main__":
    run_ingestion()

