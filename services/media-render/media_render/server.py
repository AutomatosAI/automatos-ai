"""The media-render HTTP service (aiohttp, as the workspace worker is).

    GET  /health                     open: the image's versions, the queue and the signing counts
    POST /render                     a composition bundle -> 202 job | 422 findings | 400 | 429 | 502 | 503
    GET  /render/{id}                the job: status, check report, timings, outputs
    GET  /render/{id}/output/{name}  the rendered file (Range requests work)
    POST /tts                        Kokoro lines -> durations and voiced segments (WAVs on request, marked AI-made)
    POST /jpeg                       an image -> the same picture as a JPEG, keeping its AI mark

A WAV /tts hands out is marked AI-made after it is spoken and before the answer
is built (PRD-264 EUAI-06a, tts.mark_audio): one that cannot be marked is a 500
``voice_unmarked`` and no WAV goes out. Without ``include_audio`` no WAV leaves,
and none is marked.

Every marked file this service hands out is also signed with a C2PA manifest (EUAI-06b,
content_credentials.py): a render's outputs and each /tts line name their ``sha256``
and ``manifest_id``, and a marked /jpeg answer carries them as the ``X-Content-SHA256``
and ``X-C2PA-Manifest-Id`` headers. A file whose signing fails still goes out with its
XMP mark; /health counts those.

Every path but /health needs X-Internal-Token when one is configured, copied
from the worker (services/workspace-worker/main.py). Boot refuses production
without one (boot.token_problems).

POST /render answers once the job is staged, spoken, mixed and checked. A
composition `hyperframes check` refuses gets 422 with the findings and never
renders. A caller that closes the connection before the answer (its own timeout)
has its job dropped before the check, or before the render. A bundle with a
``preview`` gets snapshot frames and a short reel
instead of the full render (US-106), through the same check and the same
slots. A checked job waits for a render slot: two at once overall, one per
workspace, first come first served (lanes.py). Staging and the check have
their own, smaller lane, so the renders' limit is never exceeded by a check.

Admission comes first, and holds a job from the moment it is accepted until it
ends (checking, queued or rendering): at most MEDIA_RENDER_MAX_ACTIVE_JOBS
across the service (past it, 503 ``busy``) and at most
MEDIA_RENDER_MAX_ACTIVE_JOBS_PER_WORKSPACE for one workspace (past it, 429
``workspace_busy`` for that workspace alone), so one workspace's burst never
takes every slot and shuts the others out (P251W1-RVW-4). Both carry Retry-After.

Once the service is listening, the Kokoro model loads in a background thread
(PRD-262 US-053): /health answers at once, and the first render's voice step no
longer carries the model load.

The voices a render or /tts may name are those the image's voices file holds,
read when the app is made, at boot (PRD-262 US-052); any other voice is a 400.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AbstractSet, Any, AsyncIterator, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set

from aiohttp import web

from .bundle import parse_bundle
from .config import Settings
from .content_credentials import ContentSigner, MarkRecord, sign_converted
from .hyperframes import LOG_TAIL_CHARS
from .jpeg import JPEG_CONTENT_TYPE, JpegError, to_jpeg
from .jobs import DONE, FAILED, QUEUED, REJECTED, RENDERING, Job, JobStore, delete_files, job_json, remove_working_files, reset_work_dir
from .kokoro_tts import SpokenLine
from .lanes import Lane
from .music import Track, load_library
from .pipeline import CheckOutcome, Pipeline, PipelineError, RenderPipeline
from .provenance import CarriedMark, ProvenanceError, carry_mark
from .tts import Speaker, line_report, mark_audio, parse_tts_request
from .validate import BundleError
from .versions import read_versions
from .voices_build import voice_names

logger = logging.getLogger(__name__)

TOKEN_HEADER = "X-Internal-Token"
PUBLIC_PATHS = frozenset({"/health"})
# A marked /jpeg answer's record (EUAI-06b): the body is the JPEG itself.
SHA256_HEADER = "X-Content-SHA256"
MANIFEST_HEADER = "X-C2PA-Manifest-Id"
SOURCE_TYPE_HEADER = "X-Digital-Source-Type"
JPEG_SUFFIX = ".jpg"
# The error of a job whose caller hung up before POST /render answered.
CALLER_GONE = "caller_gone"


@dataclass
class ServiceState:
    settings: Settings
    store: JobStore
    pipeline: Pipeline
    speaker: Speaker
    library: Mapping[str, Track]
    voices: FrozenSet[str]
    check_lane: Lane
    render_lane: Lane
    versions: Mapping[str, str]
    signer: ContentSigner
    tasks: Set["asyncio.Task[None]"] = field(default_factory=set)


STATE = web.AppKey("media_render_state", ServiceState)


def output_path(job_id: str, name: str) -> str:
    return f"/render/{job_id}/output/{name}"


def _token_matches(supplied: str, expected: str) -> bool:
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def _error(status: int, code: str, message: str, *, headers: Optional[Dict[str, str]] = None, **extra: Any) -> web.Response:
    return web.json_response({"error": code, "message": message, **extra}, status=status, headers=headers)


def _retry_later(state: ServiceState, status: int, code: str, message: str) -> web.Response:
    """A refusal the caller may submit again after Retry-After."""
    retry = {"Retry-After": str(state.settings.busy_retry_after_seconds)}
    return _error(status, code, message, headers=retry)


def _workspace_refusal(state: ServiceState, workspace_id: str) -> Optional[web.Response]:
    """429 ``workspace_busy`` when the workspace already holds its share of the jobs; None when it may submit."""
    own = state.store.active_count(workspace_id)
    limit = state.settings.max_active_jobs_per_workspace
    if own < limit:
        return None
    logger.info("render refused for workspace %s: %d of its renders already in progress", workspace_id, own)
    message = (
        f"this workspace already has {own} renders in progress, the most one workspace may have at once; "
        "try again when one of them ends"
    )
    return _retry_later(state, 429, "workspace_busy", message)


def _job_body(state: ServiceState, job: Job) -> Dict[str, Any]:
    body = job_json(job, queue_position=state.render_lane.position(job.id) if job.status == QUEUED else None)
    for output in body["outputs"]:
        output["path"] = output_path(job.id, output["name"])
    return body


def _fail(state: ServiceState, job_id: str, code: str, message: str, detail: Optional[str] = None) -> Job:
    error = {"code": code, "message": message}
    if detail:
        error["detail"] = detail[-LOG_TAIL_CHARS:]
    logger.warning("render %s failed: %s: %s", job_id, code, message)
    return state.store.finish(job_id, FAILED, error=error)


def _require_caller(request: web.Request) -> None:
    """Stop a job whose caller closed the connection. It never learned the job's id, so nobody
    would fetch the file, and the job would hold its workspace's slot while a retry waits."""
    if request.transport is None or request.transport.is_closing():
        raise PipelineError(CALLER_GONE, "the caller closed the connection before the render was accepted", status=408)


async def _prepare_and_check(state: ServiceState, job: Job, request: web.Request) -> CheckOutcome:
    """Stage, speak, mix and check the job inside the check lane, while its caller is there to
    be answered: looked at when the job's turn comes, and again once it is checked."""
    granted = state.check_lane.submit(job.id, job.workspace_id)
    try:
        await granted
    except asyncio.CancelledError:
        if granted.cancelled():
            state.check_lane.withdraw(job.id)
        else:
            state.check_lane.release(job.workspace_id)
        raise
    try:
        _require_caller(request)
        outcome = await state.pipeline.prepare_and_check(job)
        _require_caller(request)
        return outcome
    finally:
        state.check_lane.release(job.workspace_id)


async def _render(state: ServiceState, job_id: str, workspace_id: str, granted: "asyncio.Future[None]", checked_at: float) -> None:
    try:
        await granted
    except asyncio.CancelledError:
        if granted.cancelled():
            state.render_lane.withdraw(job_id)
        else:
            state.render_lane.release(workspace_id)
        raise
    try:
        job = state.store.get(job_id)
        if job is None:
            return
        if job.status != RENDERING:
            job = state.store.update(job_id, status=RENDERING, started_at=state.store.now())
        result = await state.pipeline.render(job)
        timings = {
            **job.report.get("timings", {}),
            **result.timings,
            "queue_seconds": round(max(0.0, (job.started_at or checked_at) - checked_at), 3),
        }
        state.store.finish(job_id, DONE, outputs=result.outputs, report={**job.report, "timings": timings})
        timings_of = result.timings
        seconds = timings_of.get("render_seconds", timings_of.get("preview_seconds", timings_of.get("still_seconds", 0)))
        logger.info("render %s done for workspace %s in %.1f s", job_id, workspace_id, seconds)
    except PipelineError as exc:
        _fail(state, job_id, exc.code, str(exc), exc.detail)
    except Exception:
        logger.exception("render %s failed unexpectedly", job_id)
        _fail(state, job_id, "internal_error", "the render failed unexpectedly")
    finally:
        state.render_lane.release(workspace_id)
        current = state.store.get(job_id)
        if current is not None:
            remove_working_files(current, keep_outputs=current.status == DONE)


def _queue_render(state: ServiceState, job: Job, outcome: CheckOutcome) -> Job:
    granted = state.render_lane.submit(job.id, job.workspace_id)
    now = state.store.now()
    if granted.done():
        job = state.store.update(job.id, status=RENDERING, started_at=now, report=outcome.report)
    else:
        job = state.store.update(job.id, status=QUEUED, report=outcome.report)
    task = asyncio.create_task(_render(state, job.id, job.workspace_id, granted, now))
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return job


async def _read_json(request: web.Request) -> Any:
    try:
        return await request.json()
    except ValueError:
        raise web.HTTPBadRequest(
            text='{"error": "invalid_json", "message": "the body is not JSON"}', content_type="application/json"
        ) from None


async def get_music(request: web.Request) -> web.Response:
    """PRD-251B: the music library, for a post's music picker: each track's id, title, artist,
    style, length and whether it asks for credit, by title."""
    tracks = sorted(request.app[STATE].library.values(), key=lambda track: track.title.lower())
    return web.json_response({"tracks": [track.listing() for track in tracks]})


async def health(request: web.Request) -> web.Response:
    state = request.app[STATE]
    queue = {"running": state.render_lane.running, "queued": len(state.render_lane.waiting())}
    body = {
        "status": "healthy",
        "service": "media-render",
        "versions": state.versions,
        "renders": queue,
        "content_credentials": state.signer.counts(),
    }
    return web.json_response(body)


async def post_render(request: web.Request) -> web.Response:
    state = request.app[STATE]
    payload = await _read_json(request)
    active = state.store.active_count()
    if active >= state.settings.max_active_jobs:
        return _retry_later(state, 503, "busy", f"{active} renders are already in progress; try again shortly")
    try:
        bundle = parse_bundle(payload, state.settings, state.library, state.voices)
    except BundleError as exc:
        return _error(400, "invalid_bundle", str(exc))
    # No await from here to create(): the count and the admission are one step.
    refusal = _workspace_refusal(state, bundle.workspace_id)
    if refusal is not None:
        return refusal
    job = state.store.create(bundle)
    logger.info("render %s accepted for workspace %s (%s)", job.id, bundle.workspace_id, bundle.reference or "-")
    try:
        outcome = await _prepare_and_check(state, job, request)
    except PipelineError as exc:
        remove_working_files(_fail(state, job.id, exc.code, str(exc), exc.detail), keep_outputs=False)
        return _error(exc.status, exc.code, str(exc), id=job.id)
    except Exception:
        logger.exception("render %s: preparing failed unexpectedly", job.id)
        remove_working_files(_fail(state, job.id, "internal_error", "preparing the render failed"), keep_outputs=False)
        return _error(500, "internal_error", "preparing the render failed", id=job.id)
    if not outcome.ok:
        job = state.store.finish(job.id, REJECTED, report=outcome.report)
        remove_working_files(job, keep_outputs=False)
        errors = sum(1 for finding in outcome.findings if finding.get("severity") == "error")
        logger.info("render %s refused: %d error(s) in its check", job.id, errors)
        message = f"the composition failed its check with {errors} error(s); nothing was rendered"
        return _error(422, "check_failed", message, id=job.id, findings=list(outcome.findings), report=dict(outcome.report))
    job = _queue_render(state, job, outcome)
    return web.json_response(_job_body(state, job), status=202, headers={"Location": f"/render/{job.id}"})


async def get_render(request: web.Request) -> web.Response:
    state = request.app[STATE]
    job = state.store.get(request.match_info["job_id"])
    if job is None:
        return _error(404, "not_found", "no such render; finished renders expire")
    return web.json_response(_job_body(state, job))


async def get_output(request: web.Request) -> web.StreamResponse:
    state = request.app[STATE]
    job = state.store.get(request.match_info["job_id"])
    name = request.match_info["name"]
    if job is None or name not in {output["name"] for output in job.outputs}:
        return _error(404, "not_found", "no such output")
    path = job.output_dir / name
    if job.status != DONE or not path.is_file():
        return _error(410, "gone", "the output is no longer held")
    return web.FileResponse(path)


async def _mark_spoken(state: ServiceState, spoken: Sequence[SpokenLine]) -> Optional[List[MarkRecord]]:
    """EUAI-06a/b: mark and sign the WAVs a /tts answer will carry; ``None`` when one cannot be
    marked, so none leaves unmarked."""
    try:
        return await asyncio.to_thread(mark_audio, spoken, state.settings, state.signer)
    except ProvenanceError as exc:
        logger.error("tts: the spoken lines could not be marked as AI-made: %s", exc)
        return None


async def post_tts(request: web.Request) -> web.Response:
    state = request.app[STATE]
    payload = await _read_json(request)
    try:
        spec = parse_tts_request(payload, state.settings, state.voices)
    except BundleError as exc:
        return _error(400, "invalid_request", str(exc))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="media-render-tts-") as scratch:
        try:
            spoken = await state.speaker.speak(spec.lines, Path(scratch), voice=spec.voice, speed=spec.speed, lang=spec.lang)
        except ValueError as exc:  # Kokoro's refusal: an unknown voice, a line with nothing to say
            return _error(400, "voice_refused", f"Kokoro could not speak the lines: {exc}")
        records: Sequence[Optional[MarkRecord]] = [None] * len(spoken)
        if spec.include_audio:
            marked = await _mark_spoken(state, spoken)
            if marked is None:
                return _error(500, "voice_unmarked", "the spoken lines could not be marked as AI-made")
            records = marked
        lines = [
            line_report(line_id, said, include_audio=spec.include_audio, record=record)
            for (line_id, _), said, record in zip(spec.lines, spoken, records)
        ]
    body = {
        "voice": spec.voice,
        "speed": spec.speed,
        "lang": spec.lang,
        "lines": lines,
        "timings": {"tts_seconds": round(time.monotonic() - started, 3)},
    }
    return web.json_response(body)


async def _signed_jpeg(state: ServiceState, image: bytes, carried: CarriedMark) -> web.Response:
    """A marked JPEG signed (EUAI-06b), keeping the image's manifest as an ingredient only when
    this service signed it (FR-10, content_credentials.sign_converted); its record in the headers."""
    jpeg, record = await asyncio.to_thread(
        sign_converted, state.signer, carried.data, JPEG_SUFFIX, carried.kind,
        job="POST /jpeg", instance_id=carried.instance_id, source=image,
    )
    headers = {SHA256_HEADER: record.sha256, SOURCE_TYPE_HEADER: record.digital_source_type}
    if record.manifest_id is not None:
        headers[MANIFEST_HEADER] = record.manifest_id
    return web.Response(body=jpeg, content_type=JPEG_CONTENT_TYPE, headers=headers)


async def post_jpeg(request: web.Request) -> web.Response:
    """``POST /jpeg``: the image in the body, answered as a JPEG (US-303: Instagram
    takes JPEG only, and the stills are PNG). The conversion drops metadata, so the
    JPEG is given the AI mark the image carried, after its encode (PRD-264 EUAI-06a),
    and then signed (EUAI-06b)."""
    state = request.app[STATE]
    settings = state.settings
    image = await request.read()
    try:
        jpeg = await asyncio.to_thread(
            to_jpeg, image, ffmpeg_bin=settings.ffmpeg_bin, timeout_seconds=settings.probe_timeout_seconds
        )
    except JpegError as exc:
        return _error(400, "not_an_image", str(exc))
    try:
        carried = await asyncio.to_thread(
            carry_mark, image, jpeg, exiftool_bin=settings.exiftool_bin, timeout_seconds=settings.mark_timeout_seconds
        )
    except ProvenanceError as exc:
        logger.error("jpeg: the image's AI mark could not be carried to the JPEG: %s", exc)
        return _error(500, "mark_failed", "the JPEG could not be given the image's AI mark")
    if carried.kind is None:
        return web.Response(body=carried.data, content_type=JPEG_CONTENT_TYPE)
    return await _signed_jpeg(state, image, carried)


async def _sweep(state: ServiceState) -> None:
    while True:
        await asyncio.sleep(state.settings.sweep_interval_seconds)
        expired = state.store.expire(state.settings.job_ttl_seconds)
        if expired:
            await asyncio.to_thread(delete_files, expired)
            logger.info("expired %d finished render(s)", len(expired))


def _lifecycle(real_pipeline: Optional[RenderPipeline]) -> Callable[[web.Application], AsyncIterator[None]]:
    async def lifecycle(app: web.Application) -> AsyncIterator[None]:
        state = app[STATE]
        await asyncio.to_thread(reset_work_dir, Path(state.settings.work_dir))
        if real_pipeline is not None:
            await real_pipeline.start()
        sweeper = asyncio.create_task(_sweep(state))
        yield
        sweeper.cancel()
        for task in list(state.tasks):
            task.cancel()
        await asyncio.gather(sweeper, *state.tasks, return_exceptions=True)
        if real_pipeline is not None:
            await real_pipeline.close()

    return lifecycle


def create_app(
    settings: Settings,
    *,
    pipeline: Optional[Pipeline] = None,
    speaker: Optional[Speaker] = None,
    library: Optional[Mapping[str, Track]] = None,
    voices: Optional[AbstractSet[str]] = None,
    clock: Callable[[], float] = time.time,
    signer: Optional[ContentSigner] = None,
) -> web.Application:
    """The app. Tests pass a stub pipeline, speaker or signer; the service uses the real ones.

    The music library and the voices are read from the image unless given.
    """

    @web.middleware
    async def internal_token(request: web.Request, handler):
        if request.path in PUBLIC_PATHS:
            return await handler(request)
        if settings.internal_token and not _token_matches(
            request.headers.get(TOKEN_HEADER, ""), settings.internal_token
        ):
            return web.json_response({"error": "Unauthorized"}, status=401)
        return await handler(request)

    speaker = speaker or Speaker(settings)
    signer = signer or ContentSigner(settings)
    real_pipeline = RenderPipeline(settings, speaker, signer) if pipeline is None else None
    state = ServiceState(
        settings=settings,
        store=JobStore(Path(settings.work_dir), clock),
        pipeline=pipeline or real_pipeline,
        speaker=speaker,
        library=load_library(settings.music_dir) if library is None else library,
        voices=voice_names(settings.kokoro_voices_path) if voices is None else frozenset(voices),
        check_lane=Lane(settings.max_concurrent_checks, settings.max_checks_per_workspace),
        render_lane=Lane(settings.max_concurrent_renders, settings.max_renders_per_workspace),
        versions=read_versions(settings.versions_path),
        signer=signer,
    )
    app = web.Application(middlewares=[internal_token], client_max_size=settings.max_bundle_bytes)
    app[STATE] = state
    app.router.add_get("/health", health)
    app.router.add_get("/music", get_music)
    app.router.add_post("/render", post_render)
    app.router.add_get("/render/{job_id}", get_render)
    app.router.add_get("/render/{job_id}/output/{name}", get_output)
    app.router.add_post("/tts", post_tts)
    app.router.add_post("/jpeg", post_jpeg)
    app.cleanup_ctx.append(_lifecycle(real_pipeline))
    return app


async def _warm_voice(state: ServiceState) -> None:
    logger.info("kokoro: loading the voice model in the background")
    try:
        seconds = await state.speaker.warm()
    except Exception:
        logger.exception("kokoro: the voice model did not load in the background; the first line spoken loads it")
        return
    logger.info("kokoro: the voice model loaded in the background in %.2f s", seconds)


def warm_voice_in_background(app: web.Application) -> "asyncio.Task[None]":
    """Start loading the Kokoro model off the event loop; cleanup cancels the wait with the app's other tasks."""
    state = app[STATE]
    task = asyncio.create_task(_warm_voice(state))
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return task


def _on_listening(app: web.Application, settings: Settings) -> Callable[..., None]:
    """web.run_app calls its ``print`` once, after every site is listening: the voice model starts loading then."""

    def listening(*_message: object) -> None:
        logger.info("media-render listening on %s:%d", settings.bind_host, settings.port)
        warm_voice_in_background(app)

    return listening


def serve(settings: Settings) -> None:
    app = create_app(settings)
    web.run_app(
        app,
        host=settings.bind_host,
        port=settings.port,
        access_log=None,
        print=_on_listening(app, settings),
    )
