"""
Phase 02 — Advanced Document Processing Demonstration.

Demonstrates:
1. AdvancedIngestionPipeline parsing structured Markdown with tables and sections.
2. Structure-aware chunking preserving tables atomically as TABLE chunks.
3. RAGQueryPipeline answering questions targeting tabular data and structured sections.
4. Strict evidence gating on out-of-domain queries.
"""
from pathlib import Path
from ragflow.pipelines.advanced_ingestion import AdvancedIngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline


def main():
    print("\n" + "=" * 65)
    print("🚀  ragFlow Phase 02 - Advanced Document Processing Demonstration")
    print("=" * 65)

    doc_path = Path("tests/eval/sample_knowledge_doc.md")
    print(f"\n[1/3] Ingesting document with AdvancedIngestionPipeline: {doc_path} ...")

    pipeline = AdvancedIngestionPipeline()
    chunks_indexed = pipeline.ingest_file(doc_path)
    print(f"✅ Ingestion complete: {chunks_indexed} structural chunks embedded & indexed in Qdrant.")

    print("\n[2/3] Initializing RAG Query Pipeline...")
    rag = RAGQueryPipeline()

    test_queries = [
        "What is the monthly cost of the Pro service tier?",
        "How much storage is included in the Enterprise plan?",
        "What is the p99 ingestion latency SLA target for the platform?",
        "What is the company holiday vacation policy for employees?",
    ]

    print("\n[3/3] Executing Queries (Targeting Text, Tables, and Out-of-Domain):")
    for query in test_queries:
        print("\n" + "-" * 55)
        print(f"❓ Question: {query}")
        response = rag.query(query)

        if response.evidence_found:
            print(f"💡 Answer: {response.answer}")
            print(f"📚 Sources Cited: {[c.file_name for c in response.citations]}")
            print(f"⏱️  Latency: {response.telemetry.latency_ms} ms | Tokens: {response.telemetry.total_tokens}")
        else:
            print(f"🛑 Evidence Gate Triggered: {response.answer}")
            print("   (LLM was skipped to prevent hallucination)")

    print("\n" + "=" * 65)
    print("🎯 Phase 02 Demonstration complete.")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
