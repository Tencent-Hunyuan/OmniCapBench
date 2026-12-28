from pathlib import Path

from omnicapbench_eval.mtss_metrics import evaluate_batch


def test_summary_and_detail_paths_are_distinct(tmp_path):
    import json

    examples = Path(__file__).resolve().parents[1] / "examples"
    for name in ("summary", "output.json.dir/results.json", "report.JSON"):
        output = tmp_path / name
        summary = evaluate_batch(
            str(examples / "eval_sample.jsonl"),
            str(examples / "prediction_sample.jsonl"),
            str(output),
            workers=2,
        )
        assert json.loads(output.read_text(encoding="utf-8"))["num_evaluated"] == 3
        detail = output.with_name(output.stem + "_detail.jsonl")
        rows = detail.read_text(encoding="utf-8").splitlines()
        assert len(rows) == summary["num_evaluated"]


def test_eval_metrics_sample_runs(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    gt_path = repo_root / "examples" / "eval_sample.jsonl"
    pred_path = repo_root / "examples" / "prediction_sample.jsonl"
    output_path = tmp_path / "metrics_summary.json"

    summary = evaluate_batch(str(gt_path), str(pred_path), str(output_path), workers=1)

    assert summary["num_evaluated"] == 3
    assert summary["num_errors"] == 0
    assert output_path.exists()
    assert (tmp_path / "metrics_summary_detail.jsonl").exists()
