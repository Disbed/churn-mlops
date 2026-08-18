from pipelines.pipeline import run_pipeline


def test_run_pipeline_returns_expected_shape():
    result = run_pipeline()

    assert result["status"] in ("Aprovado", "Reprovado")
    assert "experiment_id" in result
    assert "accuracy" in result["metrics"]
    assert "f1_score" in result["metrics"]

    if result["status"] == "Aprovado":
        assert result["model_version"] is not None
    else:
        assert result["model_version"] is None