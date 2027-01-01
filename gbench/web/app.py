# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FastAPI server, security middleware, REST/SSE API, and CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import inspect
import os
import re
import sys
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from gbench.utils.redaction import register_secret
from gbench.web.cli_contract import (
    discover_catalog,
    hardware_snapshot,
    run_dry_run,
    run_preflight,
    validate_job_spec,
)
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.protocols import (
    PLUGIN_API_VERSION,
    ArtifactStream,
    Principal,
    ProviderBundle,
    SubmissionDecision,
    SubmissionRejectedError,
    load_plugin_bundle,
)
from gbench.web.queue_manager import QueueManager
from gbench.web.schemas import (
    AuthSessionRequest,
    AuthSessionResponse,
    JobCloneRequest,
    JobCreateRequest,
    JobReorderRequest,
    JobSpec,
)
from gbench.web.security import (
    CSRF_HEADER_NAME,
    PathSecurityError,
    SessionManager,
    SlidingWindowRateLimiter,
    ensure_loopback_bind,
    is_allowed_host_header,
    parse_allowed_hosts_csv,
    parse_allowed_origins_csv,
    security_headers_for_path,
    session_cookie_name,
    validate_allowed_hosts,
    validate_allowed_origins,
    validate_artifact_rel_path,
    validate_hosted_auth_token,
    validate_run_id,
)

_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SSE_KEEPALIVE_SECONDS: float = 15.0
_LOCAL_PRINCIPAL = Principal(
    id="local",
    display_name="Local Operator",
    roles=("admin",),
    badges=("local",),
)


class _SpaStaticFiles(StaticFiles):
    """StaticFiles(html=True) with client-side SPA fallback to index.html."""

    async def get_response(self, path: str, scope: Any) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not (
                path == "api" or path.startswith("api/")
            ):
                return await super().get_response("index.html", scope)
            raise


def _allowed_origins(port: int, allow_dev_origin: bool) -> List[str]:
    origins = [
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        f"https://127.0.0.1:{port}",
        f"https://localhost:{port}",
    ]
    if allow_dev_origin:
        origins.extend(
            [
                "http://127.0.0.1:5173",
                "http://localhost:5173",
            ]
        )
    return origins


_SAFE_FILENAME_STRIP_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_download_filename(raw_name: str) -> str:
    base = (raw_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    clean = _SAFE_FILENAME_STRIP_RE.sub("", base).lstrip(".")
    return clean or "artifact"


def _sanitize_media_type(raw_media_type: Optional[str]) -> str:
    if not raw_media_type or not isinstance(raw_media_type, str):
        return "application/octet-stream"
    if re.search(r"[\r\n\x00]", raw_media_type):
        return "application/octet-stream"
    clean = raw_media_type.strip()
    return clean or "application/octet-stream"


def _artifact_stream_to_response(stream: ArtifactStream) -> Response:
    safe_name = _sanitize_download_filename(stream.filename)
    media_type = _sanitize_media_type(stream.media_type)
    headers = {
        "Content-Disposition": f'attachment; filename="{safe_name}"',
        "X-Content-Type-Options": "nosniff",
    }
    if stream.content_bytes is not None:
        return Response(
            content=stream.content_bytes,
            media_type=media_type,
            headers=headers,
        )
    if stream.file_path is not None:
        return FileResponse(
            path=str(stream.file_path),
            filename=safe_name,
            media_type=media_type,
            content_disposition_type="attachment",
            headers={"X-Content-Type-Options": "nosniff"},
        )
    if stream.chunks is not None:
        return StreamingResponse(
            stream.chunks,
            media_type=media_type,
            headers=headers,
        )
    raise HTTPException(status_code=404, detail="Artifact not found")


def create_app(
    *,
    results_dir: Path | str = "./results",
    db_path: Optional[Path | str] = None,
    gcs_bucket: Optional[str] = None,
    gcs_prefix: str = "gbench-runs",
    auth_token: Optional[str] = None,
    port: int = 8765,
    tls_enabled: bool = False,
    allow_dev_origin: bool = False,
    allowed_hosts: Optional[Sequence[str]] = None,
    allowed_origins: Optional[Sequence[str]] = None,
    db: Optional[JobDatabase] = None,
    queue_manager: Optional[QueueManager] = None,
    gcs_sync: Optional[GcsSyncManager] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    static_dir: Optional[Path | str] = None,
    providers: Optional[ProviderBundle] = None,
    plugin_name: Optional[str] = None,
    remote_only: bool = False,
    local_serving_probe: Optional[
        Callable[[], Tuple[bool, Optional[str]]]
    ] = None,
) -> FastAPI:
    """Create and configure the gbench-web FastAPI application."""
    configured_allowed_hosts: Optional[Tuple[str, ...]] = (
        validate_allowed_hosts(allowed_hosts)
        if allowed_hosts is not None
        else None
    )
    configured_allowed_origins: Optional[Tuple[str, ...]] = (
        validate_allowed_origins(allowed_origins)
        if allowed_origins is not None
        else None
    )

    res_dir = Path(results_dir).resolve()
    res_dir.mkdir(parents=True, exist_ok=True)

    eff_providers = providers
    if eff_providers is None:
        eff_plugin = plugin_name or os.environ.get("GBENCH_WEB_PLUGIN")
        if eff_plugin:
            eff_providers = load_plugin_bundle(
                eff_plugin,
                context={
                    "results_dir": res_dir,
                    "db_path": db_path,
                    "gcs_bucket": gcs_bucket,
                    "gcs_prefix": gcs_prefix,
                    "port": port,
                    "tls_enabled": tls_enabled,
                    "remote_only": remote_only,
                },
            )
    elif eff_providers.api_version != PLUGIN_API_VERSION:
        raise RuntimeError(
            f"ProviderBundle api_version={eff_providers.api_version} "
            f"does not match host PLUGIN_API_VERSION={PLUGIN_API_VERSION}"
        )

    auth_provider = eff_providers.auth if eff_providers else None
    state_store = eff_providers.state_store if eff_providers else None
    ext_executor = eff_providers.executor if eff_providers else None
    policy = eff_providers.policy if eff_providers else None
    log_stream = eff_providers.log_stream if eff_providers else None
    ext_artifacts = eff_providers.artifacts if eff_providers else None
    catalog_ext = eff_providers.catalog_ext if eff_providers else None

    needs_local_db = (
        db is None and (state_store is None or ext_executor is None)
    )
    owns_db = needs_local_db
    eff_db: Optional[JobDatabase]
    if db is not None:
        eff_db = db
    elif needs_local_db:
        eff_db = JobDatabase(db_path or (res_dir / ".gbench_web.sqlite3"))
    else:
        eff_db = None

    eff_state: Any = state_store if state_store is not None else eff_db
    eff_gcs: Optional[GcsSyncManager] = None
    if gcs_sync is not None:
        eff_gcs = gcs_sync
    elif ext_artifacts is None:
        eff_gcs = GcsSyncManager(
            results_dir=res_dir,
            bucket=gcs_bucket,
            prefix=gcs_prefix,
            db=eff_db,
        )
    eff_artifacts: Any = (
        ext_artifacts if ext_artifacts is not None else eff_gcs
    )

    eff_qm: Optional[QueueManager] = None
    if ext_executor is None:
        assert eff_db is not None
        eff_qm = queue_manager or QueueManager(
            db=eff_db, results_dir=res_dir, gcs_sync=eff_gcs
        )
    eff_executor: Any = ext_executor if ext_executor is not None else eff_qm

    eff_auth_token = auth_token
    if eff_auth_token is not None and configured_allowed_hosts:
        eff_auth_token = validate_hosted_auth_token(eff_auth_token)

    sessions = SessionManager(bootstrap_token=eff_auth_token)
    if auth_provider is None or auth_provider.mode == "local_token":
        register_secret(sessions.bootstrap_token)
    limiter = rate_limiter or SlidingWindowRateLimiter()
    auth_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=20, window_seconds=60.0
    )
    cookie_name = session_cookie_name(tls_enabled=tls_enabled)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await eff_executor.start()
        if eff_providers and eff_providers.on_startup:
            await eff_providers.on_startup()
        try:
            yield
        finally:
            if eff_providers and eff_providers.on_shutdown:
                await eff_providers.on_shutdown()
            await eff_executor.stop()
            if owns_db and eff_db is not None:
                eff_db.close()

    app = FastAPI(
        title="gbench-web",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.sessions = sessions
    app.state.queue_manager = eff_qm
    app.state.executor = eff_executor
    app.state.gcs_sync = eff_gcs
    app.state.artifacts = eff_artifacts
    app.state.db = eff_db if eff_db is not None else eff_state
    app.state.state_store = eff_state
    app.state.providers = eff_providers

    ext_origins = (
        auth_provider.allowed_origins()
        if auth_provider is not None
        else None
    )
    if ext_origins is not None:
        cors_origins = list(ext_origins)
    else:
        base_origins = (
            []
            if (tls_enabled and configured_allowed_hosts)
            else _allowed_origins(port, allow_dev_origin)
        )
        if configured_allowed_origins:
            cors_origins = list(
                dict.fromkeys([*base_origins, *configured_allowed_origins])
            )
        else:
            cors_origins = base_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            CSRF_HEADER_NAME,
            "Last-Event-ID",
            "X-Requested-With",
        ],
    )

    _allowed_origin_set = {
        o.strip().lower().rstrip("/")
        for o in cors_origins
        if o and o.strip() != "*"
    }

    def _json_with_security_headers(
        path: str,
        *,
        status_code: int,
        content: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
    ) -> JSONResponse:
        resp = JSONResponse(
            content, status_code=status_code, headers=headers
        )
        for k, v in security_headers_for_path(
            path, tls_enabled=tls_enabled
        ).items():
            resp.headers[k] = v
        return resp

    def _verify_request_origin(
        request: Request, host_hdr: str
    ) -> Optional[JSONResponse]:
        origin = request.headers.get("origin")
        if origin is not None:
            norm_origin = origin.strip().lower().rstrip("/")
            fwd_proto = (
                (request.headers.get("x-forwarded-proto") or "")
                .split(",")[0]
                .strip()
                .lower()
            )
            if tls_enabled or fwd_proto == "https":
                req_scheme = "https"
            elif fwd_proto == "http":
                req_scheme = "http"
            else:
                req_scheme = request.url.scheme
            req_origin = (
                f"{req_scheme}://{host_hdr}".lower().rstrip("/")
                if host_hdr
                else ""
            )
            if norm_origin and (
                norm_origin == req_origin
                or norm_origin in _allowed_origin_set
            ):
                return None
            return _json_with_security_headers(
                request.url.path,
                status_code=403,
                content={"detail": "Forbidden: untrusted Origin"},
            )

        sec_fetch = request.headers.get("sec-fetch-site")
        if sec_fetch is not None:
            if sec_fetch.strip().lower() == "same-origin":
                return None
            return _json_with_security_headers(
                request.url.path,
                status_code=403,
                content={"detail": "Forbidden: cross-site request blocked"},
            )
        return None

    def _verify_external_csrf(
        request: Request, host_hdr: str
    ) -> Optional[JSONResponse]:
        if (
            request.headers.get("origin") is not None
            or request.headers.get("sec-fetch-site") is not None
        ):
            return _verify_request_origin(request, host_hdr)

        if request.headers.get(CSRF_HEADER_NAME) or request.headers.get(
            "x-requested-with"
        ):
            return None
        return _json_with_security_headers(
            request.url.path,
            status_code=403,
            content={
                "detail": (
                    "Forbidden: missing Origin, Sec-Fetch-Site, or CSRF header"
                )
            },
        )

    async def _resolve_local_principal(
        request: Request, *, enforce_csrf: bool
    ) -> Optional[Principal]:
        auth_hdr = request.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            token = auth_hdr[7:].strip()
            if sessions.verify_bootstrap(token) or sessions.verify_session(
                token
            ):
                return _LOCAL_PRINCIPAL
            if enforce_csrf:
                raise HTTPException(
                    status_code=401, detail="Invalid bearer token"
                )
            return None

        sid = request.cookies.get(cookie_name)
        if sid and sessions.verify_session(sid):
            if enforce_csrf and request.method in (
                "POST",
                "PUT",
                "PATCH",
                "DELETE",
            ):
                csrf = request.headers.get(CSRF_HEADER_NAME)
                if not sessions.verify_csrf(sid, csrf):
                    raise HTTPException(
                        status_code=403,
                        detail="Missing or invalid CSRF token",
                    )
            return _LOCAL_PRINCIPAL

        if enforce_csrf:
            raise HTTPException(
                status_code=401, detail="Authentication required"
            )
        return None

    @app.middleware("http")
    async def _security_middleware(
        request: Request, call_next: Any
    ) -> Response:
        host_hdr = request.headers.get("host", "")
        if auth_provider is not None:
            provider_hosts = auth_provider.allowed_hosts()
            if (
                auth_provider.mode == "local_token"
                and configured_allowed_hosts is not None
            ):
                eff_allowed_hosts: Optional[Sequence[str]] = tuple(
                    dict.fromkeys(
                        [*(provider_hosts or ()), *configured_allowed_hosts]
                    )
                )
            else:
                eff_allowed_hosts = provider_hosts
        else:
            eff_allowed_hosts = configured_allowed_hosts
        if not is_allowed_host_header(host_hdr, eff_allowed_hosts):
            msg = (
                "Forbidden: non-loopback Host header"
                if not eff_allowed_hosts
                else "Forbidden: disallowed Host header"
            )
            return _json_with_security_headers(
                request.url.path, status_code=403, content={"detail": msg}
            )

        if (
            request.method in ("POST", "PUT", "PATCH", "DELETE")
            and request.url.path.startswith("/api/")
        ):
            csrf_err = (
                _verify_external_csrf(request, host_hdr)
                if auth_provider is not None
                else _verify_request_origin(request, host_hdr)
            )
            if csrf_err is not None:
                return csrf_err

        if (
            request.url.path.startswith("/api/")
            and request.url.path != "/api/health"
        ):
            client_ip = (
                request.client.host if request.client else "127.0.0.1"
            )
            limiter_key = client_ip
            is_auth_post = (
                request.method == "POST"
                and request.url.path == "/api/auth/session"
            )
            if request.url.path != "/api/auth/session":
                principal: Optional[Principal] = getattr(
                    request.state, "principal", None
                )
                if principal is None:
                    if auth_provider is not None:
                        try:
                            principal = await auth_provider.authenticate(
                                request
                            )
                            request.state.principal = principal
                        except HTTPException:
                            principal = None
                    else:
                        principal = await _resolve_local_principal(
                            request, enforce_csrf=False
                        )
                if principal is not None and principal.id:
                    limiter_key = f"principal:{principal.id}"

            active_limiter = auth_limiter if is_auth_post else limiter
            allowed, retry_after = active_limiter.allow(limiter_key)
            if not allowed:
                return _json_with_security_headers(
                    request.url.path,
                    status_code=429,
                    content={"detail": "Too Many Requests"},
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        for k, v in security_headers_for_path(
            request.url.path, tls_enabled=tls_enabled
        ).items():
            response.headers[k] = v
        return response

    async def require_auth(request: Request) -> Principal:
        if auth_provider is not None:
            cached = getattr(request.state, "principal", None)
            if isinstance(cached, Principal):
                return cached
            principal = await auth_provider.authenticate(request)
            request.state.principal = principal
            return principal

        principal = await _resolve_local_principal(
            request, enforce_csrf=True
        )
        assert principal is not None
        request.state.principal = principal
        return principal

    def _is_paused() -> bool:
        if state_store is not None:
            return bool(state_store.get_paused())
        if ext_executor is not None:
            return bool(
                ext_executor.capacity_snapshot().get("paused", False)
            )
        return bool(eff_qm.paused) if eff_qm is not None else False

    def _with_progress(job: Dict[str, Any]) -> Dict[str, Any]:
        return {**job, "progress": eff_executor.job_progress(job)}

    def _validate_plugin_remote_endpoint(spec: JobSpec) -> None:
        if spec.remote_endpoint and catalog_ext is not None:
            err = catalog_ext.validate_remote_endpoint(spec.remote_endpoint)
            if err:
                raise HTTPException(status_code=422, detail=[err])

    def _validate_compute_profile(spec: JobSpec) -> None:
        if not spec.compute_profile or catalog_ext is None:
            return
        profiles = {p.id: p for p in catalog_ext.compute_profiles()}
        profile = profiles.get(spec.compute_profile)
        if profile is None:
            raise HTTPException(
                status_code=422,
                detail=[f"Unknown compute_profile {spec.compute_profile!r}"],
            )
        if not profile.available:
            reason = profile.reason or "unavailable"
            raise HTTPException(
                status_code=422,
                detail=[
                    f"compute_profile {spec.compute_profile!r} "
                    f"is unavailable: {reason}"
                ],
            )

    def _probe_local_serving() -> Tuple[bool, Optional[str]]:
        if remote_only:
            return (
                False,
                "Local vLLM serving is disabled (--remote-only / "
                "GBENCH_WEB_REMOTE_ONLY=true). Provide --remote-endpoint.",
            )
        if local_serving_probe is not None:
            return local_serving_probe()
        if ext_executor is not None:
            return (
                False,
                "Local vLLM serving is disabled when an external job "
                "executor is active.",
            )
        try:
            vllm_spec = importlib.util.find_spec("vllm")
        except Exception:  # noqa: BLE001
            vllm_spec = None
        if vllm_spec is None:
            return (
                False,
                "Local vLLM serving requires the vllm package, which is "
                "not installed in this environment. "
                "Provide --remote-endpoint.",
            )
        if eff_qm is not None:
            try:
                inv = eff_qm._gpu_provider()
            except Exception as exc:  # noqa: BLE001
                return (
                    False,
                    f"Local GPU probe failed ({exc}). "
                    "Provide --remote-endpoint.",
                )
            if inv is None:
                return (
                    False,
                    "No NVIDIA GPU / nvidia-smi detected on this host. "
                    "Provide --remote-endpoint.",
                )
            if len(inv) == 0:
                return (
                    False,
                    "No local GPUs detected on this host. "
                    "Provide --remote-endpoint.",
                )
        return (True, None)

    def _is_managed_compute() -> bool:
        return bool(
            catalog_ext is not None
            and catalog_ext.extra_features().get("managed_compute")
        )

    async def _require_serving_target(spec: JobSpec) -> None:
        if spec.remote_endpoint:
            return
        if remote_only:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Local vLLM serving is disabled (--remote-only / "
                    "GBENCH_WEB_REMOTE_ONLY=true). Provide --remote-endpoint."
                ),
            )
        if _is_managed_compute():
            return
        local_ok, reason = await asyncio.to_thread(_probe_local_serving)
        if not local_ok:
            raise HTTPException(
                status_code=422,
                detail=(
                    reason
                    or "Local vLLM serving is unavailable on this host. "
                    "Provide --remote-endpoint."
                ),
            )

    def _is_admin(principal: Principal) -> bool:
        if auth_provider is not None:
            return bool(auth_provider.is_admin(principal))
        return "admin" in principal.roles

    def _require_admin(principal: Principal) -> None:
        if not _is_admin(principal):
            raise HTTPException(
                status_code=403, detail="Admin privileges required"
            )

    def _decision_to_response(decision: SubmissionDecision) -> JSONResponse:
        code = decision.status_code
        status_code = code if 400 <= code < 600 else 400
        return JSONResponse(
            status_code=status_code,
            content={
                "detail": decision.message or decision.code,
                "code": decision.code,
                "existing_job_id": decision.existing_job_id,
                "existing_run_id": decision.existing_run_id,
                "dedup_key": decision.dedup_key,
                "idempotency_key": decision.idempotency_key,
            },
        )

    async def _enqueue_with_policy(
        spec: JobSpec,
        *,
        principal: Principal,
        priority: int = 0,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> Any:
        errors = validate_job_spec(spec)
        if errors:
            raise HTTPException(status_code=422, detail=errors)
        _validate_compute_profile(spec)
        _validate_plugin_remote_endpoint(spec)
        await _require_serving_target(spec)

        eff_force_rerun = bool(force_rerun and _is_admin(principal))
        decision: Optional[SubmissionDecision] = None
        if policy is not None:
            decision = await policy.evaluate(
                principal,
                spec,
                idempotency_key=idempotency_key,
                force_rerun=eff_force_rerun,
            )
            if not decision.allowed:
                return _decision_to_response(decision)

        try:
            if ext_executor is not None:
                created = await ext_executor.enqueue(
                    spec,
                    priority=priority,
                    principal=principal,
                    idempotency_key=idempotency_key,
                    force_rerun=eff_force_rerun,
                )
                if isinstance(created, SubmissionDecision):
                    if not created.allowed:
                        return _decision_to_response(created)
                    raise HTTPException(
                        status_code=500,
                        detail="Executor returned non-job decision",
                    )
            else:
                if eff_qm is None:
                    raise HTTPException(
                        status_code=501,
                        detail="Job executor is not configured",
                    )
                created = await eff_qm.enqueue(spec, priority=priority)
        except SubmissionRejectedError as exc:
            return _decision_to_response(exc.decision)
        except Exception:
            if (
                decision is not None
                and decision.allowed
                and state_store is not None
            ):
                release_fn = getattr(state_store, "release_submission", None)
                if callable(release_fn):
                    try:
                        res = release_fn(
                            idempotency_key=(
                                decision.idempotency_key or idempotency_key
                            ),
                            dedup_key=decision.dedup_key,
                            principal_id=principal.id,
                        )
                        if inspect.isawaitable(res):
                            await res
                    except Exception:  # noqa: BLE001
                        pass
            raise
        return _with_progress(created)

    @app.get("/api/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/capabilities")
    async def get_capabilities(
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        quota_obj = None
        if policy is not None:
            quota_obj = await policy.get_quota(principal)
        elif state_store is not None:
            quota_obj = state_store.get_quota(principal)

        profiles = (
            [asdict(p) for p in catalog_ext.compute_profiles()]
            if catalog_ext is not None
            else []
        )
        local_ok, local_reason = await asyncio.to_thread(_probe_local_serving)
        features = (
            dict(catalog_ext.extra_features())
            if catalog_ext is not None
            else {}
        )
        features["remote_only"] = bool(remote_only)
        features["local_serving"] = bool(local_ok)
        features["local_serving_reason"] = local_reason
        return {
            "api_version": PLUGIN_API_VERSION,
            "auth_mode": (
                auth_provider.mode
                if auth_provider is not None
                else "local_token"
            ),
            "principal": {
                "id": principal.id,
                "email": principal.email,
                "display_name": principal.display_name,
                "roles": list(principal.roles),
                "badges": list(principal.badges),
            },
            "quota": asdict(quota_obj) if quota_obj is not None else None,
            "compute_profiles": profiles,
            "features": features,
        }

    @app.post("/api/auth/session", response_model=AuthSessionResponse)
    async def create_auth_session(
        request: Request,
        response: Response,
        body: Optional[AuthSessionRequest] = None,
    ) -> AuthSessionResponse:
        if auth_provider is not None and auth_provider.mode != "local_token":
            raise HTTPException(
                status_code=401,
                detail="Local token auth disabled in external auth mode",
            )
        candidate = body.token if body else None
        if not candidate:
            auth_hdr = request.headers.get("authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                candidate = auth_hdr[7:].strip()
        if not sessions.verify_bootstrap(candidate):
            raise HTTPException(status_code=401, detail="Invalid auth token")
        rec = sessions.create_session()
        response.set_cookie(
            key=cookie_name,
            value=rec.session_id,
            httponly=True,
            samesite="strict",
            # TODO(security): Local HTTP loopback cannot round-trip Secure
            # cookies without TLS; tls_enabled=True sets Secure + __Host-.
            secure=tls_enabled,
            path="/",
            max_age=sessions.ttl_seconds,
        )
        return AuthSessionResponse(
            authenticated=True, csrf_token=rec.csrf_token
        )

    @app.get("/api/auth/session", response_model=AuthSessionResponse)
    async def get_auth_session(request: Request) -> AuthSessionResponse:
        if auth_provider is not None and auth_provider.mode != "local_token":
            raise HTTPException(
                status_code=401,
                detail="Local token auth disabled in external auth mode",
            )
        sid = request.cookies.get(cookie_name)
        rec = sessions.get_session(sid)
        if rec is None:
            raise HTTPException(
                status_code=401, detail="Authentication required"
            )
        return AuthSessionResponse(
            authenticated=True, csrf_token=rec.csrf_token
        )

    @app.post("/api/auth/logout")
    async def logout(
        request: Request,
        response: Response,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, bool]:
        sid = request.cookies.get(cookie_name)
        sessions.revoke_session(sid)
        auth_hdr = request.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            sessions.revoke_session(auth_hdr[7:].strip())
        response.delete_cookie(
            key=cookie_name,
            path="/",
            httponly=True,
            samesite="strict",
            secure=tls_enabled,
        )
        return {"logged_out": True}

    @app.get("/api/catalog")
    async def get_catalog(
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(discover_catalog)

    @app.get("/api/hardware")
    async def get_hardware(
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        if ext_executor is not None:
            cap = ext_executor.capacity_snapshot()
            hw = (
                cap["hardware"]
                if "hardware" in cap
                else await asyncio.to_thread(hardware_snapshot)
            )
            leases = cap.get(
                "leases",
                eff_state.list_leases() if eff_state is not None else [],
            )
            paused_val = bool(cap.get("paused", _is_paused()))
        else:
            hw = await asyncio.to_thread(hardware_snapshot)
            leases = eff_state.list_leases()
            paused_val = _is_paused()
        return {
            "hardware": hw,
            "leases": leases,
            "paused": paused_val,
            "gcs": eff_artifacts.status(),
        }

    @app.get("/api/jobs")
    async def list_jobs(
        status: Optional[str] = None,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        jobs = [_with_progress(j) for j in eff_state.list_jobs(status=status)]
        return {
            "jobs": jobs,
            "leases": eff_state.list_leases(),
            "paused": _is_paused(),
        }

    @app.post("/api/jobs", status_code=201)
    async def create_job(
        payload: JobCreateRequest,
        principal: Principal = Depends(require_auth),
    ) -> Any:
        return await _enqueue_with_policy(
            payload.spec,
            principal=principal,
            priority=payload.priority,
            idempotency_key=payload.idempotency_key,
            force_rerun=payload.force_rerun,
        )

    @app.post("/api/jobs/dry-run")
    async def dry_run_job(
        payload: JobCreateRequest,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _validate_compute_profile(payload.spec)
        _validate_plugin_remote_endpoint(payload.spec)
        if (
            "results_dir_override"
            in inspect.signature(run_dry_run).parameters
        ):
            return await run_dry_run(
                payload.spec, results_dir_override=str(res_dir)
            )
        return await run_dry_run(payload.spec)

    @app.post("/api/jobs/preflight")
    async def preflight_job(
        payload: JobCreateRequest,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _validate_compute_profile(payload.spec)
        _validate_plugin_remote_endpoint(payload.spec)
        await _require_serving_target(payload.spec)
        if (
            "results_dir_override"
            in inspect.signature(run_preflight).parameters
        ):
            return await run_preflight(
                payload.spec, results_dir_override=str(res_dir)
            )
        return await run_preflight(payload.spec)

    @app.post("/api/jobs/reorder")
    async def reorder_jobs(
        payload: JobReorderRequest,
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _require_admin(principal)
        queued = await eff_executor.reorder_jobs(payload.job_ids)
        return {"queued": [_with_progress(j) for j in queued]}

    @app.post("/api/queue/pause")
    async def pause_queue(
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, bool]:
        _require_admin(principal)
        if ext_executor is not None:
            await ext_executor.set_paused(True)
        else:
            if eff_qm is None:
                raise HTTPException(
                    status_code=501,
                    detail="Queue manager is not configured",
                )
            await eff_qm.pause_queue()
        return {"paused": True}

    @app.post("/api/queue/resume")
    async def resume_queue(
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, bool]:
        _require_admin(principal)
        if ext_executor is not None:
            await ext_executor.set_paused(False)
        else:
            if eff_qm is None:
                raise HTTPException(
                    status_code=501,
                    detail="Queue manager is not configured",
                )
            await eff_qm.resume_queue()
        return {"paused": False}

    @app.get("/api/jobs/{job_id}")
    async def get_job(
        job_id: str,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        job = eff_state.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _with_progress(job)

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(
        job_id: str,
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        job = eff_state.get_job(job_id) if eff_state is not None else None
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if not (
            _is_admin(principal)
            or (
                job.get("owner") is not None
                and job.get("owner") == principal.id
            )
        ):
            raise HTTPException(
                status_code=403,
                detail="Not authorized to cancel this job",
            )
        try:
            cancelled = await eff_executor.cancel_job(job_id)
            return _with_progress(cancelled)
        except KeyError:
            raise HTTPException(status_code=404, detail="Job not found")

    @app.post("/api/jobs/{job_id}/clone", status_code=201)
    async def clone_job(
        job_id: str,
        body: Optional[JobCloneRequest] = None,
        principal: Principal = Depends(require_auth),
    ) -> Any:
        enqueue = True if body is None else body.enqueue
        if not enqueue:
            try:
                return await eff_executor.clone_job(job_id, enqueue=False)
            except KeyError:
                raise HTTPException(status_code=404, detail="Job not found")

        existing = eff_state.get_job(job_id) if eff_state is not None else None
        priority = 0
        if existing is not None:
            raw_spec = existing["spec"]
            priority = int(existing.get("priority", 0))
        else:
            try:
                preview = await eff_executor.clone_job(job_id, enqueue=False)
            except KeyError:
                raise HTTPException(status_code=404, detail="Job not found")
            raw_spec = preview["spec"]
        try:
            spec = JobSpec.model_validate(raw_spec)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=[str(exc)])
        return await _enqueue_with_policy(
            spec,
            principal=principal,
            priority=priority,
            idempotency_key=None,
            force_rerun=False,
        )

    @app.get("/api/jobs/{job_id}/logs")
    async def stream_job_logs(
        job_id: str,
        request: Request,
        last_event_id: Optional[str] = Query(default=None),
        _principal: Principal = Depends(require_auth),
    ) -> StreamingResponse:
        if eff_state.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if log_stream is None and eff_qm is None:
            raise HTTPException(
                status_code=501,
                detail="Log streaming is not configured for this executor",
            )
        cursor = request.headers.get("last-event-id") or last_event_id

        async def _events() -> AsyncIterator[str]:
            if log_stream is not None:
                stream_iter = log_stream.subscribe_logs(
                    job_id, last_event_id=cursor
                )
            else:
                assert eff_qm is not None
                stream_iter = eff_qm.subscribe_log_events(
                    job_id, last_event_id=cursor
                )
            next_task: Optional[asyncio.Task[Any]] = None
            try:
                while True:
                    if next_task is None:
                        next_task = asyncio.create_task(
                            stream_iter.__anext__()
                        )
                    keepalive_s = _SSE_KEEPALIVE_SECONDS
                    if keepalive_s > 0:
                        done, _ = await asyncio.wait(
                            {next_task}, timeout=keepalive_s
                        )
                        if not done:
                            yield ": keepalive\n\n"
                            continue
                    try:
                        event = await next_task
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None
                    safe_id = re.sub(r"[\r\n]+", "", str(event.cursor))
                    safe_line = re.sub(r"[\r\n]+", " ", event.line)
                    yield f"id: {safe_id}\ndata: {safe_line}\n\n"
                yield "event: end\ndata: eof\n\n"
            finally:
                if next_task is not None:
                    if not next_task.done():
                        next_task.cancel()
                    elif not next_task.cancelled():
                        next_task.exception()
                    try:
                        await next_task
                    except (asyncio.CancelledError, StopAsyncIteration):
                        pass
                    except Exception:  # noqa: BLE001
                        pass
                aclose = getattr(stream_iter, "aclose", None)
                if callable(aclose):
                    await aclose()

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs")
    async def list_runs(
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        runs = await asyncio.to_thread(eff_artifacts.list_runs)
        return {
            "runs": runs,
            "gcs": eff_artifacts.status(),
            "results_dir": str(res_dir),
        }

    @app.get("/api/runs/compare")
    async def compare_runs(
        run_ids: str = Query(..., min_length=1),
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        raw_ids = [r.strip() for r in run_ids.split(",") if r.strip()]
        try:
            clean_ids = [validate_run_id(r) for r in raw_ids]
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if len(set(clean_ids)) != len(clean_ids):
            raise HTTPException(
                status_code=400, detail="Run IDs must be distinct"
            )
        return await asyncio.to_thread(eff_artifacts.compare_runs, clean_ids)

    @app.get("/api/runs/{run_id}")
    async def get_run_detail(
        run_id: str,
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        try:
            clean_id = validate_run_id(run_id)
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        detail = await asyncio.to_thread(
            eff_artifacts.get_run_detail, clean_id
        )
        if detail is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return detail

    @app.get("/api/runs/{run_id}/traces/{suite}")
    async def get_run_traces(
        run_id: str,
        suite: str,
        model: Optional[str] = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
        _principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        try:
            clean_id = validate_run_id(run_id)
            clean_suite = validate_run_id(suite)
            return await asyncio.to_thread(
                eff_artifacts.get_run_traces,
                clean_id,
                clean_suite,
                model=model,
                offset=offset,
                limit=limit,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc))

    @app.get("/api/runs/{run_id}/download/{file_path:path}")
    async def download_run_file(
        run_id: str,
        file_path: str,
        _principal: Principal = Depends(require_auth),
    ) -> Response:
        try:
            clean_id = validate_run_id(run_id)
            clean_path = validate_artifact_rel_path(file_path)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

        if ext_artifacts is not None:
            try:
                stream = await asyncio.to_thread(
                    ext_artifacts.open_artifact, clean_id, clean_path
                )
            except PathSecurityError as exc:
                raise HTTPException(status_code=403, detail=str(exc))
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            return _artifact_stream_to_response(stream)

        if eff_gcs is None:
            raise HTTPException(
                status_code=501, detail="Artifact store is not configured"
            )
        try:
            target = await asyncio.to_thread(
                eff_gcs.resolve_download_file, clean_id, clean_path
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return FileResponse(
            path=str(target),
            filename=target.name,
            content_disposition_type="attachment",
        )

    @app.post("/api/runs/{run_id}/sync")
    async def sync_run(
        run_id: str,
        principal: Principal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _require_admin(principal)
        try:
            clean_id = validate_run_id(run_id)
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        detail = await asyncio.to_thread(
            eff_artifacts.get_run_detail, clean_id
        )
        if detail is None or not detail.get("local_path"):
            raise HTTPException(status_code=404, detail="Local run not found")
        return await asyncio.to_thread(
            eff_artifacts.sync_run, detail["local_path"], run_id=clean_id
        )

    if catalog_ext is not None:
        ext_router = catalog_ext.router()
        if ext_router is not None:
            app.include_router(
                ext_router, dependencies=[Depends(require_auth)]
            )

    @app.api_route("/api/{rest:path}", methods=["GET", "POST"])
    async def api_not_found(rest: str) -> Response:
        raise HTTPException(
            status_code=404, detail=f"API route /api/{rest} not found"
        )

    eff_static = (
        Path(static_dir) if static_dir is not None else _DEFAULT_STATIC_DIR
    )
    if eff_static.is_dir() and (eff_static / "index.html").is_file():
        app.mount(
            "/",
            _SpaStaticFiles(directory=str(eff_static), html=True),
            name="spa",
        )

    return app


def _default_port() -> int:
    raw = os.environ.get("PORT", "8765").strip()
    try:
        port = int(raw)
        if 1 <= port <= 65535:
            return port
    except ValueError:
        pass
    return 8765


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gbench-web",
        description="Launch the gbench Web UI and job queue server.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "Bind host (default: 127.0.0.1; non-loopback refused unless an "
            "external AuthProvider sets requires_loopback_bind=False or both "
            "GBENCH_WEB_AUTH_TOKEN and --allowed-hosts are configured)."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_default_port(),
        help="TCP port to listen on (default: $PORT or 8765).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("./results"),
        help="Benchmark results directory (default: ./results).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help=(
            "SQLite database path "
            "(default: <results-dir>/.gbench_web.sqlite3)."
        ),
    )
    parser.add_argument(
        "--gcs-bucket",
        default=os.environ.get("GBENCH_GCS_BUCKET"),
        help="Optional private GCS bucket name for redacted run sync.",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=os.environ.get("GBENCH_GCS_PREFIX", "gbench-runs"),
        help="GCS object prefix (default: gbench-runs).",
    )
    parser.add_argument(
        "--plugin",
        default=os.environ.get("GBENCH_WEB_PLUGIN"),
        help="Optional registered gbench.web.plugins entry-point name.",
    )
    parser.add_argument(
        "--allowed-hosts",
        default=os.environ.get("GBENCH_WEB_ALLOWED_HOSTS"),
        help=(
            "Comma-separated allowed Host header hostnames, IPs, or "
            "wildcard suffixes (for example '*.run.app') for hosted "
            "local_token mode (default: $GBENCH_WEB_ALLOWED_HOSTS)."
        ),
    )
    parser.add_argument(
        "--allowed-origins",
        default=os.environ.get("GBENCH_WEB_ALLOWED_ORIGINS"),
        help=(
            "Comma-separated allowed CORS/Origin URLs for hosted "
            "local_token mode (default: $GBENCH_WEB_ALLOWED_ORIGINS)."
        ),
    )
    parser.add_argument(
        "--tls-enabled",
        action="store_true",
        default=os.environ.get("GBENCH_WEB_TLS_ENABLED", "").strip().lower()
        in ("1", "true", "yes"),
        help="Enable __Host- Secure session cookies and HSTS headers.",
    )
    parser.add_argument(
        "--remote-only",
        action="store_true",
        default=os.environ.get("GBENCH_WEB_REMOTE_ONLY", "").strip().lower()
        in ("1", "true", "yes"),
        help=(
            "Disable local vLLM serving and require --remote-endpoint for "
            "all jobs (default: $GBENCH_WEB_REMOTE_ONLY)."
        ),
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the Web UI URL in the default browser on startup.",
    )
    return parser


def cli_main(argv: Optional[List[str]] = None) -> int:
    """Entry point for the `gbench-web` CLI command."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    raw_token = os.environ.get("GBENCH_WEB_AUTH_TOKEN")
    configured_token: Optional[str] = None
    if raw_token is not None and raw_token != "":
        try:
            configured_token = validate_hosted_auth_token(raw_token)
        except ValueError as exc:
            parser.error(str(exc))

    parsed_allowed_hosts: Tuple[str, ...] = ()
    if args.allowed_hosts is not None and args.allowed_hosts != "":
        try:
            parsed_allowed_hosts = parse_allowed_hosts_csv(args.allowed_hosts)
        except ValueError as exc:
            parser.error(str(exc))

    parsed_allowed_origins: Tuple[str, ...] = ()
    if args.allowed_origins is not None and args.allowed_origins != "":
        try:
            parsed_allowed_origins = parse_allowed_origins_csv(
                args.allowed_origins
            )
        except ValueError as exc:
            parser.error(str(exc))

    providers: Optional[ProviderBundle] = None
    if args.plugin:
        providers = load_plugin_bundle(
            args.plugin,
            context={
                "results_dir": Path(args.results_dir).resolve(),
                "db_path": args.db_path,
                "gcs_bucket": args.gcs_bucket,
                "gcs_prefix": args.gcs_prefix,
                "port": args.port,
                "tls_enabled": args.tls_enabled,
                "remote_only": args.remote_only,
            },
        )

    auth_provider = providers.auth if providers else None
    requires_loopback = (
        auth_provider is None
        or auth_provider.mode == "local_token"
        or bool(auth_provider.requires_loopback_bind)
    )
    if requires_loopback:
        try:
            host = ensure_loopback_bind(args.host)
        except ValueError as exc:
            clean_host = (args.host or "").strip()
            if (
                auth_provider is None
                and clean_host
                and configured_token is not None
                and len(parsed_allowed_hosts) > 0
            ):
                host = clean_host
            else:
                if auth_provider is None:
                    parser.error(
                        f"{exc}; non-loopback bind requires either an "
                        "external gbench.web.plugins AuthProvider or setting "
                        "both GBENCH_WEB_AUTH_TOKEN (>= 32 chars) and "
                        "GBENCH_WEB_ALLOWED_HOSTS (--allowed-hosts)"
                    )
                parser.error(str(exc))
    else:
        host = (args.host or "").strip() or "0.0.0.0"

    app = create_app(
        results_dir=args.results_dir,
        db_path=args.db_path,
        gcs_bucket=args.gcs_bucket,
        gcs_prefix=args.gcs_prefix,
        auth_token=configured_token,
        port=args.port,
        tls_enabled=args.tls_enabled,
        allowed_hosts=parsed_allowed_hosts or None,
        allowed_origins=parsed_allowed_origins or None,
        providers=providers,
        remote_only=args.remote_only,
    )
    url = f"http://{host}:{args.port}"
    print(f"\ngbench-web listening on {url}")
    if auth_provider is None or auth_provider.mode == "local_token":
        if configured_token is not None:
            print(
                "Configured auth token active via GBENCH_WEB_AUTH_TOKEN "
                "(not printed to stdout).\n"
            )
        else:
            token = app.state.sessions.bootstrap_token
            print(f"Bootstrap auth token (not written to disk): {token}\n")
    else:
        print(
            f"External auth active (mode={auth_provider.mode}, "
            f"plugin={args.plugin})\n"
        )
    sys.stdout.flush()
    if args.open_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=host, port=args.port, log_level="warning")
    return 0
