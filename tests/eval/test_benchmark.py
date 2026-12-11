from pathlib import Path
from tests.eval.eval_harness import run_baseline_evaluation


def test_baseline_ai_evaluation_benchmark(tmp_path):
    golden_dataset = Path("tests/eval/golden_dataset.json")
    sample_doc = Path("tests/eval/sample_knowledge_doc.md")

    report = run_baseline_evaluation(
        eval_dataset_path=golden_dataset,
        test_doc_path=sample_doc,
        storage_dir=tmp_path / "eval_storage",
    )

    # Acceptance Gates for Phase 01 Definition of Done
    assert report["hit_at_3"] >= 0.80, f"Hit@3 score {report['hit_at_3']} is below 0.80 benchmark threshold"
    assert report["mrr"] >= 0.70, f"MRR score {report['mrr']} is below 0.70 benchmark threshold"
    assert report["negative_rejection_rate"] == 1.0, f"System failed to reject out-of-domain queries"
