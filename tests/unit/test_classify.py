from pathlib import Path

import torch

from democracia.classify.model import (
    ProposalHead,
    ThemeHead,
    load_heads,
    save_heads,
)


def test_theme_head_forward_and_probabilities() -> None:
    batch_size = 4
    num_classes = 10
    head = ThemeHead(num_classes=num_classes)
    head.eval()

    inputs = torch.randn(batch_size, 1024)
    logits = head(inputs)
    assert logits.shape == (batch_size, num_classes)

    probs = head.predict_proba(inputs)
    assert probs.shape == (batch_size, num_classes)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)


def test_proposal_head_forward_and_probabilities() -> None:
    batch_size = 4
    head = ProposalHead()
    head.eval()

    inputs = torch.randn(batch_size, 1024)
    logits = head(inputs)
    assert logits.shape == (batch_size, 1)

    probs = head.predict_proba(inputs)
    assert probs.shape == (batch_size, 1)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)


def test_save_and_load_heads_roundtrip(tmp_path: Path) -> None:
    theme_to_idx = {"saude": 0, "educacao": 1, "seguranca": 2}
    theme_head = ThemeHead(num_classes=len(theme_to_idx), input_dim=512, hidden_dim=64)
    proposal_head = ProposalHead(input_dim=512, hidden_dim=32)
    save_path = tmp_path / "models" / "heads.pt"

    save_heads(theme_head, proposal_head, theme_to_idx, save_path)
    assert save_path.exists()

    loaded_theme, loaded_proposal, loaded_idx = load_heads(save_path, device="cpu")

    assert loaded_idx == theme_to_idx
    assert loaded_theme.num_classes == 3
    assert loaded_theme.input_dim == 512
    assert loaded_theme.hidden_dim == 64
    assert loaded_proposal.input_dim == 512
    assert loaded_proposal.hidden_dim == 32

    test_input = torch.randn(2, 512)
    theme_head.eval()
    proposal_head.eval()
    with torch.no_grad():
        orig_theme_out = theme_head(test_input)
        loaded_theme_out = loaded_theme(test_input)
        orig_proposal_out = proposal_head(test_input)
        loaded_proposal_out = loaded_proposal(test_input)

    assert torch.allclose(orig_theme_out, loaded_theme_out)
    assert torch.allclose(orig_proposal_out, loaded_proposal_out)


def test_inference_reproducibility() -> None:
    torch.manual_seed(42)
    theme_head = ThemeHead(num_classes=5)
    proposal_head = ProposalHead()
    theme_head.eval()
    proposal_head.eval()

    inputs = torch.randn(3, 1024)
    with torch.no_grad():
        out1_theme = theme_head.predict_proba(inputs)
        out2_theme = theme_head.predict_proba(inputs)
        out1_prop = proposal_head.predict_proba(inputs)
        out2_prop = proposal_head.predict_proba(inputs)

    assert torch.equal(out1_theme, out2_theme)
    assert torch.equal(out1_prop, out2_prop)
