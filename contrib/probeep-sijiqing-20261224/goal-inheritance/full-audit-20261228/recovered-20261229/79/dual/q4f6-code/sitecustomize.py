"""Activate only for the explicitly selected f6ade2cf prefill process."""
import os

if "Q4_IMAGE_PORT" in os.environ:
    try:
        from gain_patch import install
        install()
    except Exception as exc:
        raise SystemExit(f"Q4_F6_INSTALL_FAILED: {exc!r}") from exc
