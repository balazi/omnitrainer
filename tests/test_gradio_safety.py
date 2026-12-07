from unittest.mock import AsyncMock, MagicMock, patch

import gradio as gr
import pytest
from pydantic_ai.messages import BinaryContent

from multimodal_moderation.gradio_app import ChatSessionWithTracing, check_content_safety, create_chat_interface


@pytest.mark.parametrize("kwargs", [{}, {"text": "hello", "media": "image.jpg"}])
def test_safety_check_requires_exactly_one_input(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        check_content_safety(**kwargs)


async def test_chat_with_gemini_sends_safe_media_and_history(tmp_path):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image data")
    past_messages = [MagicMock()]
    result = MagicMock(output="AI response")
    result.all_messages.return_value = past_messages

    with patch("multimodal_moderation.gradio_app.check_content_safety", return_value=(True, "Safe", "image/jpeg")):
        with patch("multimodal_moderation.gradio_app.customer_agent.run", new_callable=AsyncMock, return_value=result) as run:
            session = ChatSessionWithTracing()
            await session.chat_with_gemini({"files": [str(image)]}, [], past_messages)
            session.end_conversation()

    prompt = run.await_args.args[0]
    assert isinstance(prompt[1], BinaryContent)
    assert prompt[1].data == b"image data"
    assert prompt[1].media_type == "image/jpeg"
    assert run.await_args.kwargs["message_history"] is past_messages


async def test_chat_with_gemini_rejects_empty_message():
    session = ChatSessionWithTracing()
    with pytest.raises(gr.Error, match="Please provide a message"):
        await session.chat_with_gemini({"text": "", "files": []}, [], [])
    session.end_conversation()


@pytest.mark.parametrize(
    ("message", "expected_call"),
    [
        ({"text": "unsafe"}, {"text": "unsafe"}),
        ({"files": ["unsafe.jpg"]}, {"media": "unsafe.jpg"}),
    ],
)
def test_validator_rejects_flagged_content_before_display(message, expected_call):
    with patch("multimodal_moderation.gradio_app.check_content_safety", return_value=(False, "Content flagged: rationale", "text/plain")) as moderate:
        with patch("multimodal_moderation.gradio_app.tracer") as tracer:
            session = ChatSessionWithTracing()
            with pytest.raises(gr.Error, match="Content flagged: rationale"):
                session.validate_message(message)
            session.end_conversation()

    moderate.assert_called_once_with(**expected_call)
    assert any(call.args[0] == "feedback" for call in tracer.start_as_current_span.call_args_list)


def test_validator_checks_all_safe_input():
    with patch("multimodal_moderation.gradio_app.check_content_safety", return_value=(True, "Safe", "text/plain")) as moderate:
        session = ChatSessionWithTracing()
        assert session.validate_message({"text": "hello", "files": ["safe.jpg"]}) is None
        session.end_conversation()
    assert moderate.call_count == 2
    moderate.assert_any_call(text="hello")
    moderate.assert_any_call(media="safe.jpg")


def test_chat_interface_registers_validator_before_submit():
    demo = create_chat_interface()
    validators = [fn.validator for fn in demo.fns.values() if fn.validator is not None]
    assert any(getattr(validator, "__name__", "") == "validate_message" for validator in validators)
