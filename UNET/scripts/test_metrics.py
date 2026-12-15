import torch
import pytest

from tools.metrics import knn_precision_recall


def test_identical_feature_sets_have_perfect_precision_recall():
    torch.manual_seed(7)
    features = torch.randn(40, 8)
    precision, recall = knn_precision_recall(features, features.clone(), k=3, chunk_size=11)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)


def test_separated_sets_have_lower_precision_and_recall():
    torch.manual_seed(11)
    real = torch.randn(80, 6)
    generated = torch.randn(80, 6) + 12.0
    precision, recall = knn_precision_recall(real, generated, k=3)
    assert precision < 0.1
    assert recall < 0.1


def test_rejects_too_few_samples():
    with pytest.raises(ValueError):
        knn_precision_recall(torch.randn(3, 4), torch.randn(3, 4), k=3)


def test_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        knn_precision_recall(torch.randn(10, 4), torch.randn(10, 5), k=2)
