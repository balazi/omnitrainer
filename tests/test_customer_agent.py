import pytest

from multimodal_moderation.agents.customer_agent import _customer_model_settings


@pytest.mark.parametrize("model_name", ["gemini-3.5-flash-lite", "gemini-4-hydrogen"])
def test_newer_gemini_models_do_not_use_legacy_thinking_budget(model_name):
    assert "google_thinking_config" not in _customer_model_settings(model_name)


def test_gemini_2_retains_existing_thinking_budget():
    assert _customer_model_settings("gemini-2.5-flash-lite") == {
        "google_thinking_config": {"thinking_budget": 0}
    }
