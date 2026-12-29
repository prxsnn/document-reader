"""Start the service from environment variables.

uvicorn document_reader.app:from_environment --factory
"""

import logging
import os
from pathlib import Path

from .desk import Desk
from .engine import Engine
from .service import create_app


def from_environment():
    env = os.environ
    logging.basicConfig(level=env.get("LOG_LEVEL", "INFO"))
    vision = None
    if env.get("ADAPTER"):
        import torch

        from .vision import BASE, VisionReader

        vision = VisionReader(
            env.get("BASE", BASE), env["ADAPTER"], dtype=torch.float16, device_map="cuda"
        )
    engine = Engine(env.get("MODEL", "models/small"), vision)
    folder = Path(env.get("STATE", "files"))
    folder.mkdir(parents=True, exist_ok=True)
    if not env.get("SERVICE_KEY"):
        logging.warning("SERVICE_KEY is not set: everyone who reaches this service may use it")
    return create_app(
        engine,
        Desk(folder / "desk.db"),
        folder / "pdf",
        engine.limits,
        env.get("SERVICE_KEY", ""),
        float(env.get("CHECKED", "0.02")),
    )
