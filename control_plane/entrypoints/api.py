"""Start the HTTP API. No logic: load .env, set up logging, Sentry and
Langfuse, then build the app (control_plane.api.app.create_app).

Run with ``uvicorn control_plane.entrypoints.api:app`` from ``src/``.
Not deployed yet: src/app.py still serves production.
"""

import dotenv
from libs.logging.logging import setup_logging
from libs.sentry import setup_sentry
from libs.workflow.langfuse_client import setup_langfuse

# As src/app.py does: tenant images ship their settings in .env.
dotenv.load_dotenv()
setup_logging()
setup_sentry()
setup_langfuse()

# Imported only once .env is loaded: the old code it reaches reads the
# environment at import time.
from control_plane.api.app import create_app  # noqa: E402

app = create_app()
