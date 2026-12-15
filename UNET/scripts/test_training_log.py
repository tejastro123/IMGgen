from scripts.evaluate_training_log import summarize


def test_training_log_summary_uses_first_and_last_windows():
    rows = [
        {"optimizer_step": 1.0, "loss": 1.0, "grad_norm": 2.0, "learning_rate": 1e-4},
        {"optimizer_step": 2.0, "loss": 0.5, "grad_norm": 1.0, "learning_rate": 8e-5},
        {"optimizer_step": 3.0, "loss": 0.25, "grad_norm": 0.5, "learning_rate": 5e-5},
        {"optimizer_step": 4.0, "loss": 0.125, "grad_norm": 0.25, "learning_rate": 1e-5},
    ]
    result = summarize(rows, window=2)
    assert result["first_window_mean_loss"] == 0.75
    assert result["last_window_mean_loss"] == 0.1875
    assert result["last_step"] == 4
    assert result["last_learning_rate"] == 1e-5
