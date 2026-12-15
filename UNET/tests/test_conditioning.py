"""Source tests for classifier-free conditioning helpers. Not executed here."""
import torch

from imagegen_ddim.conditioning import (
    classifier_free_guidance,
    drop_condition_labels,
)


def test_label_dropout_zero_and_one_probability():
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    unchanged = drop_condition_labels(labels, num_classes=10, drop_probability=0.0)
    dropped = drop_condition_labels(labels, num_classes=10, drop_probability=1.0)
    assert torch.equal(unchanged, labels)
    assert torch.equal(dropped, torch.full_like(labels, 10))


def test_classifier_free_guidance_scale_endpoints():
    unconditional = torch.zeros(2, 3, 32, 32)
    conditional = torch.ones_like(unconditional)
    assert torch.equal(classifier_free_guidance(unconditional, conditional, 0.0), unconditional)
    assert torch.equal(classifier_free_guidance(unconditional, conditional, 1.0), conditional)
    assert torch.equal(classifier_free_guidance(unconditional, conditional, 2.0), 2.0 * conditional)
