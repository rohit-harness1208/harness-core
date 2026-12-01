"""Start the notification scheduler service. No logic: load .env, set up
logging, Sentry and Langfuse, then build the app
(control_plane.api.scheduler.create_scheduler_app).

Copied from ``scheduler/main.py`` (its start-up part). Run with
``uvicorn control_plane.entrypoints.scheduler:app --port 8002`` from ``src/``.
Not deployed yet: ``scheduler/`` still runs in production.
"""

import dotenv
from libs.logging.logging import setup_logging
from libs.sentry import setup_sentry
from libs.workflow.langfuse_client import setup_langfuse

# As scheduler/main.py does: tenant images ship their settings in .env.
dotenv.load_dotenv()
setup_logging()
setup_sentry()
setup_langfuse()

# Imported only once .env is loaded: the old code it reaches reads the
# environment at import time.
from control_plane.api.scheduler import create_scheduler_app  # noqa: E402

app = create_scheduler_app()
