"""The app's own HTTP middleware, as plain ASGI classes.

Each one calls the app inside it directly and wraps ``send`` at most once, so a request pays
no extra task and a streamed chunk is handed on as it comes. Starlette's
``BaseHTTPMiddleware`` (``@app.middleware("http")``) runs everything inside it in a task of
its own and passes every chunk through a queue. ``main.py`` adds them, and says in which order;
the request metrics are added by ``core.monitoring.automatos_metrics.setup_metrics``.
"""
