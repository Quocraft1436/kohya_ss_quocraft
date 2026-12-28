"""HTTP routes for the header status bar and the training-queue overlay."""

import json

from fastapi import HTTPException, Request
from fastapi.responses import Response

from .class_system_status import collect_system_status
from .class_training_queue import training_queue
from .custom_logging import setup_logging

log = setup_logging()


def _allowed(app, request: Request) -> bool:
    if (
        getattr(app, "auth", None) is None
        and getattr(app, "auth_dependency", None) is None
    ):
        return True
    cookie_id = getattr(app, "cookie_id", "")
    token = request.cookies.get(f"access-token-{cookie_id}") or request.cookies.get(
        f"access-token-unsecure-{cookie_id}"
    )
    return bool(token) and token in getattr(app, "tokens", {})


def _apply_action(action: str, row) -> str:
    if action == "start":
        ok, message = training_queue.start()
        if ok:
            log.info(message)
        else:
            log.error(message)
        return message
    if action == "stop":
        message = training_queue.request_stop()
        log.info(message)
        return message
    if action == "remove":
        message = training_queue.remove(row)
        log.info(message)
        return message
    if action == "up":
        message = training_queue.move(row, -1)
        log.info(message)
        return message
    if action == "down":
        message = training_queue.move(row, 1)
        log.info(message)
        return message
    if action == "clear":
        message = training_queue.clear_finished()
        log.info(message)
        return message
    return "Unknown queue action."


def install_kohya_routes(app) -> None:
    """Attach /kohya/system and /kohya/queue. Safe to call once per app."""
    if getattr(app, "_kohya_routes_installed", False):
        return
    app._kohya_routes_installed = True

    @app.get("/kohya/system")
    def kohya_system(request: Request):
        if not _allowed(app, request):
            raise HTTPException(status_code=401, detail="Not authenticated")
        return collect_system_status()

    @app.get("/kohya/queue")
    def kohya_queue(request: Request):
        if not _allowed(app, request):
            raise HTTPException(status_code=401, detail="Not authenticated")
        return {"rows": training_queue.rows()}

    @app.post("/kohya/queue/action")
    async def kohya_queue_action(request: Request):
        if not _allowed(app, request):
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        message = _apply_action(str(body.get("action") or ""), body.get("row"))
        return {"message": message, "rows": training_queue.rows()}

    @app.get("/kohya/queue/export")
    def kohya_queue_export(request: Request):
        if not _allowed(app, request):
            raise HTTPException(status_code=401, detail="Not authenticated")
        body = json.dumps(
            training_queue.export_document(), ensure_ascii=False, indent=2
        )
        return Response(
            content=body,
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="kohya-training-queue.json"'
            },
        )

    @app.post("/kohya/queue/import")
    async def kohya_queue_import(request: Request):
        if not _allowed(app, request):
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            document = await request.json()
        except Exception:
            document = None
        message = training_queue.import_jobs(document)
        if message.startswith("Imported 0") or not message.startswith("Imported"):
            log.error(message)
        else:
            log.info(message)
        return {"message": message, "rows": training_queue.rows()}


def install_kohya_route_hook() -> None:
    """Re-attach the routes whenever Gradio rebuilds its FastAPI app."""
    from gradio.routes import App

    current = App.create_app
    if getattr(current, "_kohya_wrapped", False):
        return

    def wrapped(*args, **kwargs):
        app = current(*args, **kwargs)
        install_kohya_routes(app)
        return app

    wrapped._kohya_wrapped = True
    App.create_app = staticmethod(wrapped)
