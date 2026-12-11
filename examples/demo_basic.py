from pathlib import Path
from ragflow.pipelines.ingestion import IngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline


def main():
    print("\n" + "=" * 60)
    print("🚀  ragFlow - Live End-to-End RAG Demonstration")
    print("=" * 60)

    # 1. Target test document
    doc_path = Path("tests/eval/sample_knowledge_doc.md")
    print(f"\n[1/3] Ingesting document: {doc_path} ...")
    
    ingestion = IngestionPipeline()
    chunks_indexed = ingestion.ingest_file(doc_path)
    print(f"✅ Ingestion complete: {chunks_indexed} chunks embedded & stored in Qdrant.")

    # 2. Initialize RAG pipeline connected to live Gemini
    print("\n[2/3] Initializing RAG Pipeline (Connecting to Google Gemini)...")
    rag = RAGQueryPipeline()

    # 3. Test queries
    test_queries = [
        "What is the p99 ingestion latency SLA target for the platform?",
        "What is the company holiday vacation policy for employees?",
    ]

    print("\n[3/3] Executing Queries:")
    for query in test_queries:
        print("\n" + "-" * 50)
        print(f"❓ Question: {query}")
        response = rag.query(query)

        if response.evidence_found:
            print(f"💡 Answer: {response.answer}")
            print(f"📚 Sources Cited: {[c.file_name for c in response.citations]}")
            print(f"⏱️  Latency: {response.telemetry.latency_ms} ms | Tokens: {response.telemetry.total_tokens}")
        else:
            print(f"🛑 Evidence Gate Triggered: {response.answer}")
            print("   (LLM was skipped to prevent hallucination)")
    
    print("\n" + "=" * 60)
    print("🎯 Demonstration complete.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
