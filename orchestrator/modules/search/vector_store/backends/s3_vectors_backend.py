"""
S3 Vectors Backend (PRD-42)
============================

AWS S3 Vectors backend for vector storage and retrieval.

The bucket may be shared across workspaces or templated per workspace
(``{workspace_id}`` placeholder) — both layouts are supported. Tenant
isolation does not depend on the layout: ``search()`` is fail-closed on
``workspace_id`` metadata (PRD-186 S1), and deletes are scoped to the
caller's own file keys. One index per bucket: dimension from
S3_VECTORS_DIMENSION, metric from S3_VECTORS_METRIC.

PRD-278: with ``AWS_USE_WORKLOAD_IDENTITY`` on the client gets no key pair (the
SDK's chain finds the pod's role). With ``S3_VECTORS_CREATE_IF_MISSING`` off core
never creates the bucket or the index: a missing index is an error, at start-up
for one shared bucket (``verify_vector_index``) and on first use otherwise.

A backend is cheap to build. What costs is kept for the life of the process and
shared by every backend built from the same settings: the AWS client
(``_kept_client``) and the fact that an index was found to be there
(``_checked_indexes``), so the bucket and index calls run once, not before every
search and write. Both are keyed by the credentials and region, and the index also
by its bucket, name and dimension, so a changed setting builds or checks anew.
Each worker keeps its own; an index deleted elsewhere is noticed by AWS's "not
found" answer and set up again (``_on_index``).
"""

import asyncio
import hashlib
import logging
import threading
from typing import Callable, List, Dict, Any, Optional, Tuple

import boto3
from botocore.exceptions import ClientError
from cachetools import LRUCache

from config import config

logger = logging.getLogger(__name__)

# GetIndex's answer for an index (or vector bucket) that is not there.
_INDEX_MISSING_CODES = frozenset({"NotFoundException", "ResourceNotFoundException"})
_WORKSPACE_PLACEHOLDER = "{workspace_id}"
# Start-up's limit for proving the index exists (PRD-278 US-104).
STARTUP_CHECK_TIMEOUT_SECONDS = 10.0
# Any id will do: a shared bucket has no placeholder, and the check reads no vectors.
_STARTUP_CHECK_WORKSPACE = "startup-check"
# The metadata client (PRD-282's health check), one per region, built once under the lock.
_metadata_lock = threading.Lock()
_metadata_clients: Dict[Optional[str], Any] = {}
# How many clients (one per region and credentials) and checked indexes a process keeps.
# With one bucket per workspace there is one index per workspace; the least recently used
# is dropped, and checked again on its next use.
CLIENTS_KEPT = 4
INDEXES_REMEMBERED = 2048
_kept_lock = threading.Lock()
_clients: LRUCache = LRUCache(maxsize=CLIENTS_KEPT)
_checked_indexes: LRUCache = LRUCache(maxsize=INDEXES_REMEMBERED)


class VectorIndexMissingError(RuntimeError):
    """``S3_VECTORS_CREATE_IF_MISSING`` is off and the index core looked for is not there.

    Core never creates one in that mode (PRD-278 US-104): an operator who makes the
    index with their own key gets an error for a setup mistake, not a second index.
    """

    def __init__(self, bucket: str, index: str) -> None:
        super().__init__(
            f"S3 Vectors index '{index}' was not found in vector bucket '{bucket}', and "
            "S3_VECTORS_CREATE_IF_MISSING is off, so core will not create it. Create the bucket "
            "and the index (S3_VECTORS_BUCKET, S3_VECTORS_INDEX_NAME, S3_VECTORS_DIMENSION), "
            "or turn S3_VECTORS_CREATE_IF_MISSING on."
        )


class VectorIndexCheckError(RuntimeError):
    """The index check was refused for a reason other than "not found" (PRD-278 US-104).

    Names the bucket, the index and AWS's error code only; AWS's own message stays out
    of the error and its traceback.
    """

    def __init__(self, bucket: str, index: str, code: str) -> None:
        super().__init__(
            f"S3 Vectors could not check index '{index}' in vector bucket '{bucket}': "
            f"AWS answered with error code {code or 'unknown'}."
        )


class IndexDimensionMismatchError(RuntimeError):
    """A populated S3 Vectors index reports a dimension different from config.

    Serving across the mismatch is silently wrong (vectors written or scored
    against a foreign geometry), so setup aborts instead of proceeding — and
    never deletes the index, which would destroy stored vectors (PRD-186 S2).
    """


class S3VectorsBackend:
    """
    AWS S3 Vectors document backend (the SaaS document plane).

    Implements search, add_documents, and delete_documents using the
    S3 Vectors API (boto3 s3vectors client).

    Configuration loaded from config.py (which reads from .env):
    - S3_VECTORS_BUCKET: Bucket name (supports {workspace_id} template)
    - S3_VECTORS_INDEX_NAME: Index name within bucket
    - S3_VECTORS_DIMENSION: Embedding dimension (must match embedding model)
    - S3_VECTORS_METRIC: Distance metric (cosine, euclidean, dot_product)
    - AWS_REGION: AWS region where S3 Vectors is deployed
    """

    def __init__(self, workspace_id: str, region: str = None):
        self.workspace_id = str(workspace_id)

        # Get bucket name from config (supports {workspace_id} template for multi-tenant)
        bucket_template = config.S3_VECTORS_BUCKET
        if not bucket_template:
            raise ValueError("S3_VECTORS_BUCKET not configured in .env")
        # A bucket name may be a single shared bucket, or carry a {workspace_id}
        # placeholder for physically per-workspace buckets — both are supported.
        # Tenant isolation does NOT depend on the bucket layout: search() is
        # fail-closed on workspace_id (it drops any hit whose metadata
        # workspace_id != this backend's, and returns [] on a mismatched filter),
        # so a shared bucket is still isolated at query time. PRD-172 F005 also
        # *required* per-workspace buckets as belt-and-suspenders; that hard
        # requirement broke a working shared-bucket deployment (2026-07-02) and is
        # dropped — the query-level filter is the enforced isolation guarantee.
        self.bucket_name = bucket_template.replace("{workspace_id}", self.workspace_id)

        # Get index configuration from config
        self.index_name = config.S3_VECTORS_INDEX_NAME
        self.index_dimension = config.S3_VECTORS_DIMENSION
        self.distance_metric = config.S3_VECTORS_METRIC

        # Get region from config
        self.region = region or config.AWS_REGION

        credentials = _credentials_version()
        self.client = _kept_client(self.region, credentials)
        self._index_key = (credentials, self.region, self.bucket_name, self.index_name, self.index_dimension)

        self._setup_complete = _is_checked(self._index_key)

    async def initialize(self) -> None:
        """Ensure bucket and index exist, off the event loop. Safe to call multiple times."""
        if self._setup_complete:
            return
        await asyncio.to_thread(self._ensure_setup)

    def _ensure_setup(self) -> None:
        """Make sure the bucket and index are there before a call uses them.

        ``S3_VECTORS_CREATE_IF_MISSING`` on (the default): create both when they
        don't already exist. Off (PRD-278 US-104): never create; a missing index
        raises ``VectorIndexMissingError``. Either way an existing index that
        reports a dimension different from the configured one raises
        ``IndexDimensionMismatchError`` (PRD-186 S2) — a populated index is never
        deleted or recreated from here. Once is enough: a backend, or another one
        for the same index in this process, that found it there does not ask again.
        """
        if self._setup_complete:
            return
        if config.S3_VECTORS_CREATE_IF_MISSING:
            self._create_if_missing()
        else:
            self._require_existing_index()

    def _found(self, dimension_read: bool) -> None:
        """The index is there. Only one whose dimension AWS reported is remembered for other
        backends, so a refused or throttled read never switches the dimension check off."""
        self._setup_complete = True
        if dimension_read:
            _remember_checked(self._index_key)

    def _on_index(self, call: Callable[..., Dict[str, Any]], **request: Any) -> Dict[str, Any]:
        """``call`` (a method of the client) on this backend's bucket and index.

        An index deleted since it was checked answers "not found": it is set up again, as on
        a first use, and the call is made once more.
        """
        target = {"vectorBucketName": self.bucket_name, "indexName": self.index_name}
        try:
            return call(**target, **request)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in _INDEX_MISSING_CODES:
                raise
        logger.warning("S3 Vectors index %s/%s is gone; setting it up again", self.bucket_name, self.index_name)
        self._setup_complete = False
        _forget_checked(self._index_key)
        self._ensure_setup()
        return call(**target, **request)

    def _require_existing_index(self) -> None:
        """Check the index is there, then its dimension; create nothing (PRD-278 US-104).

        A refusal raises ``VectorIndexMissingError`` ("not found")
        or ``VectorIndexCheckError`` (any other code), without AWS's exception as its cause;
        the code and the exception's class are logged once.
        """
        try:
            self.client.get_index(vectorBucketName=self.bucket_name, indexName=self.index_name)
        except ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            logger.error("S3 Vectors index check failed for %s/%s: %s [%s]",
                         self.bucket_name, self.index_name, code, type(e).__name__)
            failure: RuntimeError = (VectorIndexMissingError(self.bucket_name, self.index_name)
                                     if code in _INDEX_MISSING_CODES
                                     else VectorIndexCheckError(self.bucket_name, self.index_name, code))
        else:
            self._found(self._assert_index_dimension())
            return
        raise failure from None

    def _create_if_missing(self) -> None:
        """Create bucket and index if they don't already exist (the default)."""
        # Create bucket
        try:
            self.client.create_vector_bucket(vectorBucketName=self.bucket_name)
            logger.info(f"Created S3 vector bucket: {self.bucket_name}")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("BucketAlreadyExists", "BucketAlreadyOwnedByYou", "ConflictException"):
                logger.debug(f"S3 vector bucket already exists: {self.bucket_name}")
            else:
                raise

        # Create index (with dimension mismatch detection)
        dimension_read = True
        try:
            self.client.create_index(
                vectorBucketName=self.bucket_name,
                indexName=self.index_name,
                dimension=self.index_dimension,
                dataType="float32",
                distanceMetric=self.distance_metric,
            )
            logger.info(f"Created S3 vector index: {self.index_name} (dimension={self.index_dimension})")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("ConflictException", "ResourceAlreadyExistsException"):
                # Index exists — its dimension must match config, loudly
                dimension_read = self._assert_index_dimension()
            else:
                raise

        self._found(dimension_read)

    def _assert_index_dimension(self) -> bool:
        """Raise on a confirmed index-vs-config dimension mismatch (PRD-186 S2).

        True when the index could be read, False when it could not.

        Never deletes or recreates — that destroys stored vectors. A mismatch
        that can't be confirmed (index unreadable) only warns: reachability
        problems surface elsewhere; this guard is for confirmed wrong geometry,
        which previously was logged and served through.
        """
        try:
            response = self.client.get_index(
                vectorBucketName=self.bucket_name,
                indexName=self.index_name,
            )
        except ClientError as e:
            logger.warning(f"Could not verify S3 vector index: {e}")
            return False

        existing_dim = (
            response.get("dimension")
            or (response.get("index", {}) or {}).get("dimension")
            or 0
        )
        if existing_dim and existing_dim != self.index_dimension:
            raise IndexDimensionMismatchError(
                f"S3 Vectors index '{self.index_name}' in bucket "
                f"'{self.bucket_name}' reports dimension {existing_dim} but "
                f"config.S3_VECTORS_DIMENSION is {self.index_dimension}. "
                "Refusing to write/query mismatched geometry. Fix the "
                "configured dimension, or re-embed into a correctly-"
                "dimensioned index (scripts/migrate_to_s3_vectors.py) — this "
                "index is never auto-deleted."
            )
        logger.info(
            f"S3 vector index exists: {self.index_name} "
            f"(dimension={existing_dim or 'unreported'}, config={self.index_dimension})"
        )
        return True

    def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        min_score: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search vectors by cosine similarity.

        Returns list of dicts with keys: key, score, metadata.

        PRD-172 F005: the ``filters`` param is now enforced. Isolation on S3
        Vectors previously rested entirely on a per-workspace bucket name; if a
        deploy ever pointed multiple workspaces at one bucket (no
        ``{workspace_id}`` placeholder), search leaked cross-workspace chunk
        text into LLM context. We ALWAYS post-filter on the backend's own
        ``workspace_id`` and, when a ``workspace_id`` filter is supplied, on that
        too — dropping any hit whose metadata ``workspace_id`` does not match.
        """
        self._ensure_setup()

        # Fail-closed workspace scope: the backend is bound to exactly one
        # workspace at construction; every hit must carry that workspace_id.
        # An explicit filters['workspace_id'] must agree with it.
        required_ws = str(self.workspace_id)
        if filters:
            filter_ws = filters.get("workspace_id")
            if filter_ws is not None and str(filter_ws) != required_ws:
                # A caller asked to search a different workspace through a
                # workspace-bound backend — refuse rather than silently widen.
                logger.warning(
                    "S3 Vectors search: filter workspace_id=%s != backend "
                    "workspace_id=%s — returning no results",
                    filter_ws, required_ws,
                )
                return []

        try:
            response = self._on_index(
                self.client.query_vectors,
                queryVector={"float32": query_embedding},
                topK=limit,
                returnMetadata=True,
                returnDistance=True,
            )

            results = []
            for match in response.get("vectors", []):
                score = match.get("distance", 0.0)
                # S3 Vectors cosine returns distance; convert to similarity
                similarity = 1.0 - score if score <= 1.0 else 0.0
                if similarity < min_score:
                    continue

                metadata = match.get("metadata", {})
                # PRD-172 F005 + PRD-186 S1: drop any hit not PROVEN scoped to
                # this workspace — mismatched OR unlabeled. On a shared bucket
                # an unstamped chunk must never reach another tenant's context,
                # so isolation cannot depend on every writer remembering to
                # stamp; legitimate chunks are stamped by add_documents.
                hit_ws = metadata.get("workspace_id")
                if hit_ws is None or str(hit_ws) != required_ws:
                    continue

                results.append({
                    "key": match.get("key", ""),
                    "score": similarity,
                    "metadata": metadata,
                    "content": metadata.get("chunk_text", ""),
                    "source": metadata.get("app_name", ""),
                    "file_name": metadata.get("file_name", ""),
                    "file_path": metadata.get("file_path", ""),
                    "external_file_id": metadata.get("external_file_id", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                })

            return results

        except ClientError as e:
            logger.error(f"S3 Vectors search failed: {e}", exc_info=True)
            return []
        except Exception as e:
            logger.error(f"S3 Vectors search unexpected error: {e}", exc_info=True)
            return []

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
    ) -> List[str]:
        """
        Add documents with embeddings to S3 Vectors.

        Each document dict should contain:
            - external_file_id: str
            - chunk_index: int
            - chunk_text: str (first 500 chars for preview)
            - app_name: str
            - file_name: str
            - file_path: str

        Returns list of vector keys that were stored.
        """
        self._ensure_setup()

        vector_objects = []
        keys = []
        for doc, embedding in zip(documents, embeddings):
            external_id = doc.get("external_file_id", "unknown")
            chunk_idx = doc.get("chunk_index", 0)
            key = f"doc_{external_id}_chunk_{chunk_idx}"

            metadata = {
                "external_file_id": str(external_id),
                "chunk_index": chunk_idx,
                "chunk_text": doc.get("chunk_text", "")[:500],
                "app_name": doc.get("app_name", ""),
                "workspace_id": self.workspace_id,
                "file_name": doc.get("file_name", ""),
                "file_path": doc.get("file_path", ""),
            }

            vector_objects.append({
                "key": key,
                "data": {"float32": embedding},
                "metadata": metadata,
            })
            keys.append(key)

        if not vector_objects:
            return []

        # Batch puts to stay under S3 Vectors max request size (~10MB).
        # At the configured dimension (config.S3_VECTORS_DIMENSION, live 2048
        # → ~8KB float32 each) + metadata, 50 vectors per batch is safe.
        BATCH_SIZE = 50
        try:
            for i in range(0, len(vector_objects), BATCH_SIZE):
                batch = vector_objects[i:i + BATCH_SIZE]
                self._on_index(self.client.put_vectors, vectors=batch)
                if len(vector_objects) > BATCH_SIZE:
                    logger.info(
                        f"Stored batch {i // BATCH_SIZE + 1}/{(len(vector_objects) + BATCH_SIZE - 1) // BATCH_SIZE} "
                        f"({len(batch)} vectors) in {self.bucket_name}/{self.index_name}"
                    )
            logger.info(
                f"Stored {len(vector_objects)} vectors in {self.bucket_name}/{self.index_name}"
            )
            return keys

        except ClientError as e:
            logger.error(f"S3 Vectors put failed: {e}")
            raise  # Re-raise to propagate error to caller

    def delete_documents(self, external_file_id: str) -> int:
        """Delete all vectors for a given document without unsupported ``keyPrefix``."""
        self._ensure_setup()
        deleted, _errors = self.delete_workspace_files([str(external_file_id)])
        return deleted

    def delete_keys(self, keys: List[str]) -> tuple[int, int]:
        """Delete exact S3 Vectors keys in 500-key batches without calling ``list_vectors``.

        Never calls ``_ensure_setup()`` (so purging a workspace whose index was
        never created neither creates an orphaned AWS index nor fails permanently).
        Returns ``(deleted_count, error_count)``.
        """
        deleted = 0
        errors = 0
        missing_codes = frozenset({"NotFoundException", "ResourceNotFoundException", "NoSuchBucket", "404"})
        unique_keys = [k for k in dict.fromkeys(keys) if k]
        for i in range(0, len(unique_keys), 500):
            batch = unique_keys[i : i + 500]
            try:
                self.client.delete_vectors(
                    vectorBucketName=self.bucket_name,
                    indexName=self.index_name,
                    keys=batch,
                )
                deleted += len(batch)
            except ClientError as exc:
                code = str((exc.response or {}).get("Error", {}).get("Code", ""))
                if code in missing_codes:
                    logger.info(
                        "S3 Vectors index %s/%s not found during purge; nothing to delete",
                        self.bucket_name, self.index_name,
                    )
                    return deleted, errors
                logger.error("S3 Vectors batch delete failed: %s", exc)
                errors += 1
            except Exception as exc:  # noqa: BLE001 — count any S3 Vectors failure without swallowing
                logger.error("S3 Vectors batch delete failed: %s", exc)
                errors += 1
        return deleted, errors

    def _matching_workspace_keys(self, vectors: List[Dict[str, Any]], prefixes: tuple[str, ...]) -> List[str]:
        matched: List[str] = []
        for vec in vectors:
            key = vec.get("key")
            if not (isinstance(key, str) and key.startswith(prefixes)):
                continue
            meta = vec.get("metadata")
            meta_ws = meta.get("workspace_id") if isinstance(meta, dict) else None
            if meta_ws and self.workspace_id and str(meta_ws) != str(self.workspace_id):
                continue
            matched.append(key)
        return matched

    def delete_workspace_files(self, external_file_ids: List[str]) -> tuple[int, int]:
        """Paginated, error-reporting vector deletion for workspace purge fallback.

        AWS S3 Vectors ``ListVectors`` does not accept ``keyPrefix``, so when
        exact chunk keys are unavailable we paginate the index once without
        ``keyPrefix`` and filter keys client-side by ``doc_{id}_chunk_``.
        Never calls ``_ensure_setup()``; returns ``(deleted_count, error_count)``.
        """
        prefixes = tuple(f"doc_{fid}_chunk_" for fid in external_file_ids if fid)
        if not prefixes:
            return 0, 0
        deleted = 0
        errors = 0
        missing_codes = frozenset({"NotFoundException", "ResourceNotFoundException", "NoSuchBucket", "404"})
        next_token: Optional[str] = None
        try:
            while True:
                params: Dict[str, Any] = {
                    "vectorBucketName": self.bucket_name,
                    "indexName": self.index_name,
                    "returnMetadata": True,
                }
                if next_token:
                    params["nextToken"] = next_token
                response = self.client.list_vectors(**params)
                matched = self._matching_workspace_keys(response.get("vectors", []), prefixes)
                if matched:
                    batch_del, batch_err = self.delete_keys(matched)
                    deleted += batch_del
                    errors += batch_err
                next_token = response.get("nextToken")
                if not next_token:
                    break
        except ClientError as exc:
            code = str((exc.response or {}).get("Error", {}).get("Code", ""))
            if code in missing_codes:
                logger.info(
                    "S3 Vectors index %s/%s not found during purge; nothing to delete",
                    self.bucket_name, self.index_name,
                )
                return deleted, errors
            logger.error("S3 Vectors purge listing failed: %s", exc)
            errors += 1
        except Exception as exc:  # noqa: BLE001 — count any S3 Vectors failure without swallowing
            logger.error("S3 Vectors purge listing failed: %s", exc)
            errors += 1
        return deleted, errors

    def delete_for_files(self, external_file_ids: List[str]) -> int:
        """
        Delete vectors for the given cloud documents, file by file.

        Used when disconnecting a cloud storage provider with
        delete_vectors=true. Replaces the index-wide sweep its predecessor
        (``delete_all_for_connection``) performed: on a shared bucket, listing
        the whole index reaches EVERY tenant's vectors, so deletes must stay
        scoped to the caller's own file ids — each one a workspace-checked
        CloudDocument, deleted via the key-prefix pattern (PRD-186 S1).
        """
        deleted = 0
        for external_file_id in external_file_ids:
            deleted += self.delete_documents(str(external_file_id))
        logger.info(
            f"Deleted {deleted} vectors across {len(external_file_ids)} files "
            "for connection cleanup"
        )
        return deleted

    def search_in_documents(
        self,
        query_embedding: List[float],
        document_ids: List[int],
        limit: int = 10,
        min_score: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """``search`` within these documents only, through the query's metadata filter.

        F311 (night 9): agents' reports filled every search's hits and the owner's own
        documents were not among them (ledger L85, L99); the RAG service now searches
        the owner's documents on their own too (``modules.rag.owner_leg``). The filter
        names this workspace and the documents' ids (``external_file_id``, stored as
        text); every hit is still checked against the workspace, as in ``search``.
        A failed query is logged and gives ``[]``, as ``search`` does.
        """
        ids = sorted({str(doc_id) for doc_id in document_ids})
        if not ids:
            return []
        self._ensure_setup()
        required_ws = str(self.workspace_id)
        try:
            response = self._on_index(
                self.client.query_vectors,
                queryVector={"float32": query_embedding}, topK=limit,
                filter={"$and": [{"workspace_id": {"$eq": required_ws}}, {"external_file_id": {"$in": ids}}]},
                returnMetadata=True, returnDistance=True,
            )
        except Exception:  # noqa: BLE001 — same posture as search(): logged, no hits
            logger.error("S3 Vectors search within documents failed", exc_info=True)
            return []
        hits = (_hit_from_match(match, required_ws, min_score) for match in response.get("vectors", []))
        return [hit for hit in hits if hit is not None]

    async def close(self) -> None:
        """No-op — the client is shared and kept."""
        pass


def _hit_from_match(match: Dict[str, Any], required_ws: str, min_score: float) -> Optional[Dict[str, Any]]:
    """One query match in ``search``'s result shape; None below ``min_score`` or when
    it is not proven to be this workspace's (F311, the same checks as ``search``)."""
    distance = match.get("distance", 0.0)
    similarity = 1.0 - distance if distance <= 1.0 else 0.0
    metadata = match.get("metadata", {}) or {}
    if similarity < min_score or str(metadata.get("workspace_id")) != required_ws:
        return None
    return {
        "key": match.get("key", ""), "score": similarity, "metadata": metadata,
        "content": metadata.get("chunk_text", ""), "source": metadata.get("app_name", ""),
        "file_name": metadata.get("file_name", ""), "file_path": metadata.get("file_path", ""),
        "external_file_id": metadata.get("external_file_id", ""), "chunk_index": metadata.get("chunk_index", 0),
    }


def _credentials_version() -> str:
    """A fingerprint of the credentials a client is built with, never the credentials themselves."""
    return hashlib.sha256(repr(sorted(_credential_kwargs().items())).encode()).hexdigest()


def _kept_client(region: Optional[str], credentials: str) -> Any:
    """The S3 Vectors client for this region and these credentials, built on first use.

    boto3 clients may be shared between threads; building one from boto3's default session
    may not, so it is built from a session of its own, under the lock.
    """
    key = (region, credentials)
    with _kept_lock:
        client = _clients.get(key)
        if client is None:
            client = boto3.session.Session().client("s3vectors", region_name=region, **_credential_kwargs())
            _clients[key] = client
        return client


def _is_checked(index_key: Tuple) -> bool:
    with _kept_lock:
        return _checked_indexes.get(index_key) is not None


def _remember_checked(index_key: Tuple) -> None:
    with _kept_lock:
        _checked_indexes[index_key] = True


def _forget_checked(index_key: Tuple) -> None:
    with _kept_lock:
        _checked_indexes.pop(index_key, None)


def reset_kept_clients() -> None:
    """Drop the kept clients and what is known of the indexes (tests; a restart does the same)."""
    with _kept_lock:
        _clients.clear()
        _checked_indexes.clear()


def metadata_client() -> Any:
    """One S3 Vectors client for metadata calls (GET /health's search index check, PRD-282),
    built once and kept. It has a boto3 session of its own, so it is never built from the
    shared default session while another thread builds there, and the storage factory's
    fast-fail profile (core/storage/s3.FAST_FAIL): one attempt, short connect and read
    timeouts. The client searches and writes use is another one (``_kept_client``)."""
    region = config.AWS_REGION
    client = _metadata_clients.get(region)
    if client is not None:
        return client
    with _metadata_lock:
        client = _metadata_clients.get(region)
        if client is None:
            client = _fast_fail_session_client(region)
            _metadata_clients[region] = client
    return client


def _fast_fail_session_client(region: Optional[str]) -> Any:
    from botocore.config import Config as BotoConfig

    from core.storage.s3 import FAST_FAIL

    fast_fail = BotoConfig(retries={"max_attempts": FAST_FAIL.max_attempts},
                           connect_timeout=FAST_FAIL.connect_timeout, read_timeout=FAST_FAIL.read_timeout)
    return boto3.session.Session().client("s3vectors", region_name=region, config=fast_fail, **_credential_kwargs())


def _credential_kwargs() -> Dict[str, Any]:
    """The key pair as config holds it, or none with ``AWS_USE_WORKLOAD_IDENTITY`` on
    (PRD-278 US-101): the SDK's own chain then finds the pod's role."""
    if config.AWS_USE_WORKLOAD_IDENTITY:
        return {}
    return {"aws_access_key_id": config.AWS_ACCESS_KEY_ID, "aws_secret_access_key": config.AWS_SECRET_ACCESS_KEY}


async def verify_vector_index() -> None:
    """Start-up (PRD-278 US-104): with ``S3_VECTORS_CREATE_IF_MISSING`` off, prove the index exists.

    Runs only when S3 Vectors is on, creation is off and ``S3_VECTORS_BUCKET`` is one
    shared bucket. A ``{workspace_id}`` bucket has no single index to look at before a
    workspace uses it, so each one is checked on its first use instead. The check runs
    off the event loop, inside ``STARTUP_CHECK_TIMEOUT_SECONDS``; a missing index
    raises ``VectorIndexMissingError`` and aborts boot.
    """
    if not config.S3_VECTORS_ENABLED or config.S3_VECTORS_CREATE_IF_MISSING:
        return
    if _WORKSPACE_PLACEHOLDER in (config.S3_VECTORS_BUCKET or ""):
        logger.info("S3 Vectors: per-workspace buckets; each index is checked on its workspace's first use")
        return
    try:
        await asyncio.wait_for(asyncio.to_thread(_check_shared_index), timeout=STARTUP_CHECK_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        message = (f"S3 Vectors index '{config.S3_VECTORS_INDEX_NAME}' in vector bucket "
                   f"'{config.S3_VECTORS_BUCKET}' gave no answer within {STARTUP_CHECK_TIMEOUT_SECONDS:g} seconds.")
        logger.error(message)
        raise RuntimeError(message) from None


def _check_shared_index() -> None:
    """Build a backend on the shared bucket and check its index. Runs in a worker thread."""
    S3VectorsBackend(workspace_id=_STARTUP_CHECK_WORKSPACE)._require_existing_index()
