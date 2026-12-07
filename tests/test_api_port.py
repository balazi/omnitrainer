from unittest.mock import patch

from multimodal_moderation import fastapi_app


def test_api_uses_configured_port():
    with patch.object(fastapi_app, "API_PORT", 18000), patch("uvicorn.run") as run:
        fastapi_app.main()

    assert run.call_args.kwargs["port"] == 18000
