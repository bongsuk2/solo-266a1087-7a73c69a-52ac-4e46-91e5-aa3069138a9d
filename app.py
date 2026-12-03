"""Flask UI: resumable chunked upload of both exports, then a bounded join.

Upload model
------------
A *batch* owns the two staged originals (entry log / upstream log) of one
intended query.  At creation the client registers each file's full length; the
batch directory holds one ``.part`` file per slot, extended one chunk at a
time.  Every chunk is verified and durable before its bytes are acknowledged,
so the acknowledged length is always a contiguous prefix of the declared
file, and it survives a server restart:

* a chunk re-sent byte-for-byte at an already acknowledged position is a
  no-op (idempotent retransmission is charged only once);
* a chunk whose offset leaves a gap before the acknowledged prefix is
  refused, and progress does not move;
* a retransmitted chunk whose bytes differ from what was stored is refused,
  likewise without moving progress;
* a write that fails or a chunk that would cross the shared temp-disk budget
  leaves the acknowledged prefix untouched.

Both slots draw on the batch's single temp budget (the join index/spool and
the unpublished result live in the same directory and are measured against
the same limit).  A query can only start once both files are complete; the
join reads the staged originals in place -- no whole-file copy -- and one
batch can start at most one query.
"""

from __future__ import annotations

import builtins
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field

from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

import joinlog
from joinlog import Config, InputError, JoinEngine, TempSpaceExceeded, human_bytes

DEFAULT_MEMORY_RECORDS = 100_000
DEFAULT_TEMP_MB = 256
# Hard HTTP ceiling for a single chunk (protects the process; the batch
# budget is the real, shared limit enforced per write).
HTTP_CHUNK_CAP = 16 * 1024 * 1024
STATE_NAME = "batch.json"
ENTRIES_NAME = "entries.csv"
UPSTREAM_NAME = "upstream.csv"
SLOT_FILES = {"entries": ENTRIES_NAME, "upstream": UPSTREAM_NAME}

# Indirection so tests can simulate disk write failures at this boundary.
_open = builtins.open


class UploadError(Exception):
    """A chunk/batch request violates the resumable-upload contract."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --- batch state -----------------------------------------------------------

@dataclass
class FileSlot:
    name: str
    part_name: str
    declared: int
    confirmed: int = 0

    def to_meta(self) -> dict:
        return {"part": self.part_name, "declared": self.declared,
                "confirmed": self.confirmed}

    @classmethod
    def from_meta(cls, name: str, meta: dict) -> "FileSlot":
        return cls(name=name, part_name=meta["part"],
                   declared=int(meta["declared"]),
                   confirmed=int(meta["confirmed"]))

    @property
    def complete(self) -> bool:
        return self.confirmed == self.declared


@dataclass
class Batch:
    id: str
    directory: str
    memory_records: int
    temp_bytes: int
    slots: dict[str, FileSlot]
    state: str = "uploading"          # uploading | ready | running | done | failed | abandoned
    error: str | None = None
    run_id: str | None = None
    created: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    budget: joinlog.Budget | None = field(default=None, repr=False, compare=False)

    # -- persistence --------------------------------------------------------
    def to_meta(self) -> dict:
        return {
            "id": self.id,
            "memory_records": self.memory_records,
            "temp_bytes": self.temp_bytes,
            "state": self.state,
            "error": self.error,
            "run_id": self.run_id,
            "created": self.created,
            "slots": {name: slot.to_meta() for name, slot in self.slots.items()},
        }

    @classmethod
    def from_meta(cls, directory: str, meta: dict) -> "Batch":
        slots = {
            name: FileSlot.from_meta(name, smeta)
            for name, smeta in meta["slots"].items()
        }
        batch = cls(
            id=meta["id"],
            directory=directory,
            memory_records=int(meta["memory_records"]),
            temp_bytes=int(meta["temp_bytes"]),
            slots=slots,
            state=meta["state"],
            error=meta.get("error"),
            run_id=meta.get("run_id"),
            created=float(meta.get("created", time.time())),
        )
        batch.budget = joinlog.Budget(directory, batch.temp_bytes)
        return batch

    def save(self) -> None:
        """Atomically persist the batch state (survives a process restart)."""
        tmp = os.path.join(self.directory, STATE_NAME + ".tmp")
        with _open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_meta(), fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, os.path.join(self.directory, STATE_NAME))
        _fsync_dir(self.directory)

    def part_path(self, slot_name: str) -> str:
        return os.path.join(self.directory, self.slots[slot_name].part_name)

    def complete(self) -> bool:
        return all(slot.complete for slot in self.slots.values())

    def snapshot(self, temp_peak: int = 0) -> dict:
        slots = {
            name: {
                "declared": slot.declared,
                "confirmed": slot.confirmed,
                "complete": slot.complete,
                "declared_human": human_bytes(slot.declared),
                "confirmed_human": human_bytes(slot.confirmed),
            }
            for name, slot in self.slots.items()
        }
        return {
            "id": self.id,
            "state": self.state,
            "error": self.error,
            "run_id": self.run_id,
            "memory_records": self.memory_records,
            "temp_bytes": self.temp_bytes,
            "temp_bytes_human": human_bytes(self.temp_bytes),
            "temp_peak": temp_peak,
            "temp_peak_human": human_bytes(temp_peak),
            "slots": slots,
            "complete": self.complete(),
        }

    # -- chunk handling -----------------------------------------------------
    def put_chunk(self, slot_name: str, offset: int, data: bytes) -> FileSlot:
        """Validate, durably append and acknowledge one chunk.

        Only a contiguous extension of the confirmed prefix is accepted.
        Retransmission of an already stored range is idempotent when the
        bytes match; any gap or content mismatch is refused without changing
        the confirmed length.
        """
        with self.lock:
            slot = self.slots[slot_name]
            length = len(data)
            if length == 0:
                raise UploadError("空分块无法接收")
            if offset < 0 or offset > slot.confirmed:
                raise UploadError(
                    "分块起点 %d 越过已确认位置 %d，存在缺口，进度保持在 %d 字节"
                    % (offset, slot.confirmed, slot.confirmed),
                    status=409,
                )
            if offset + length > slot.declared:
                raise UploadError(
                    "分块会超过登记长度 %s（终点 %d 字节）"
                    % (human_bytes(slot.declared), offset + length)
                )

            path = self.part_path(slot_name)
            overlap = slot.confirmed - offset
            if overlap > 0:
                # A retransmission covering bytes already acknowledged: the
                # overlapping prefix must be byte-for-byte identical, and only
                # the new suffix is appended.  Re-sent bytes are never charged
                # or written twice.
                if length <= overlap:
                    self._verify_overlap(path, offset, data)
                    return slot
                self._verify_overlap(path, offset, data[:overlap])
                suffix = data[overlap:]
                write_at = slot.confirmed
            else:
                suffix = data
                write_at = offset

            if suffix:
                # Both slots share this one budget; charge before touching
                # the disk so a refusal never overruns the allowance.
                self.budget.charge(len(suffix))
                try:
                    with _open(path, "ab") as out:
                        out.write(suffix)
                        out.flush()
                        os.fsync(out.fileno())
                except OSError as exc:
                    # The write failed: reconcile the measured size so the
                    # budget reflects reality and keep the old prefix.
                    self.budget.refresh()
                    raise UploadError("写入暂存失败：%s，进度保持在 %d 字节"
                                      % (exc, slot.confirmed), status=500) from exc
                slot.confirmed = write_at + len(suffix)
                self.save()
                self.budget.refresh()
            return slot

    def _verify_overlap(self, path: str, offset: int, data: bytes) -> None:
        with _open(path, "rb") as existing:
            existing.seek(offset)
            stored = existing.read(len(data))
        if stored != data:
            raise UploadError(
                "重传内容与已保存的字节不一致，进度保持在原处",
                status=409,
            )


class BatchRegistry:
    """Batches on disk, recoverable after a restart; one running query at a time."""

    def __init__(self, batches_dir: str) -> None:
        self.batches_dir = batches_dir
        self._lock = threading.Lock()
        self._batches: dict[str, Batch] = {}
        self._running_id: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            names = os.listdir(self.batches_dir)
        except FileNotFoundError:
            return
        for name in names:
            directory = os.path.join(self.batches_dir, name)
            state_path = os.path.join(directory, STATE_NAME)
            if not os.path.isfile(state_path):
                continue
            try:
                with open(state_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                batch = Batch.from_meta(directory, meta)
            except (OSError, ValueError, KeyError):
                continue
            self._reconcile(batch)
            self._batches[batch.id] = batch
            if batch.state == "running":
                # The worker died with the process; the batch keeps its
                # staged originals and is surfaced as failed, never auto-run.
                batch.state = "failed"
                batch.error = "服务在查询执行期间重启，该批次未完成；原件仍保留，可清理后重新发起。"
                batch.save()

    @staticmethod
    def _reconcile(batch: Batch) -> None:
        """Trust only contiguous bytes actually present on disk.

        Uploading batches have ``.part`` files; a batch that crashed after the
        query started (state ``running``) already had its parts promoted to
        their final names, so those are accepted as the full prefix too.
        """
        for slot_name, slot in batch.slots.items():
            part_path = os.path.join(batch.directory, slot.part_name)
            final_path = os.path.join(
                batch.directory, SLOT_FILES[slot_name])
            size = 0
            for candidate in (part_path, final_path):
                try:
                    size = max(size, os.path.getsize(candidate))
                except OSError:
                    pass
            slot.confirmed = min(slot.confirmed, size, slot.declared)

    def create(self, cfg: Config, entry_len: int, upstream_len: int) -> Batch:
        with self._lock:
            total = entry_len + upstream_len
            if total > cfg.temp_bytes:
                raise UploadError(
                    "登记的两份文件共 %s，超过本次临时盘上限 %s"
                    % (human_bytes(total), human_bytes(cfg.temp_bytes)),
                    status=507,
                )
            batch_id = uuid.uuid4().hex
            directory = os.path.join(self.batches_dir, batch_id)
            os.makedirs(directory, exist_ok=False)
            slots = {
                "entries": FileSlot("entries", ENTRIES_NAME + ".part", entry_len),
                "upstream": FileSlot("upstream", UPSTREAM_NAME + ".part", upstream_len),
            }
            batch = Batch(id=batch_id, directory=directory,
                          memory_records=cfg.memory_records,
                          temp_bytes=cfg.temp_bytes, slots=slots)
            batch.budget = joinlog.Budget(directory, cfg.temp_bytes)
            batch.save()
            self._batches[batch_id] = batch
            return batch

    def get(self, batch_id: str) -> Batch | None:
        return self._batches.get(batch_id)

    def require(self, batch_id: str) -> Batch:
        batch = self.get(batch_id)
        if batch is None:
            abort(404, description="批次不存在或已清理")
        return batch

    def running(self) -> Batch | None:
        with self._lock:
            batch = self._batches.get(self._running_id) if self._running_id else None
            return batch if batch and batch.state == "running" else None

    def claim_for_run(self, batch: Batch) -> str | None:
        """Atomically start the batch's one query. None means a conflict."""
        with self._lock:
            if self._running_id is not None:
                running = self._batches.get(self._running_id)
                if running is not None and running.state == "running":
                    return None
            if batch.state == "running":
                return None
            run_id = uuid.uuid4().hex
            batch.run_id = run_id
            batch.state = "running"
            batch.error = None
            batch.save()
            self._running_id = batch.id
            return run_id

    def finish_run(self, batch: Batch, state: str, error: str | None) -> None:
        with self._lock:
            batch.state = state
            batch.error = error
            batch.save()
            if self._running_id == batch.id:
                self._running_id = None

    def abandon(self, batch: Batch) -> None:
        with self._lock:
            if batch.state == "running":
                raise UploadError("查询正在执行，不能清理该批次", status=409)
            shutil.rmtree(batch.directory, ignore_errors=True)
            self._batches.pop(batch.id, None)
            if self._running_id == batch.id:
                self._running_id = None


# --- run state (in-memory progress of the one active query) ----------------

@dataclass
class RunState:
    id: str
    batch_id: str
    workdir: str = ""
    phase: str = "queued"
    done: bool = False
    error: str | None = None
    stats: dict[str, int] = field(default_factory=dict)
    result_bytes: int = 0
    temp_peak: int = 0
    temp_limit: int = 0
    memory_records: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "batch_id": self.batch_id,
                "phase": self.phase,
                "done": self.done,
                "error": self.error,
                "stats": dict(self.stats),
                "result_bytes": self.result_bytes,
                "temp_peak": self.temp_peak,
                "temp_limit": self.temp_limit,
                "memory_records": self.memory_records,
                "started": self.started,
                "finished": self.finished,
                "elapsed": round((self.finished or time.time()) - self.started, 2),
                "result_human": human_bytes(self.result_bytes),
                "temp_peak_human": human_bytes(self.temp_peak),
                "temp_limit_human": human_bytes(self.temp_limit),
            }

    def set(self, **kwargs) -> None:
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)


class RunRegistry:
    """The currently executing query; a published result survives failures."""

    def __init__(self, published_dir: str) -> None:
        self.published_dir = published_dir
        self._lock = threading.Lock()
        self._active: RunState | None = None
        self._published: dict | None | bool = False  # False = not loaded yet

    def _load(self) -> None:
        if self._published is not False:
            return
        self._published = None
        meta_path = os.path.join(self.published_dir, "meta.json")
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            return
        filename = meta.get("filename")
        if not filename:
            return
        if not os.path.isfile(os.path.join(self.published_dir, filename)):
            return
        self._published = meta

    def published(self) -> dict | None:
        with self._lock:
            self._load()
            return dict(self._published) if self._published else None

    def published_path(self) -> tuple[dict, str] | None:
        with self._lock:
            self._load()
            if not self._published:
                return None
            meta = dict(self._published)
        return meta, os.path.join(self.published_dir, meta["filename"])

    def active(self) -> RunState | None:
        with self._lock:
            return self._active

    def start(self, run_id: str, batch_id: str, workdir: str, cfg: Config) -> RunState:
        run = RunState(id=run_id, batch_id=batch_id, workdir=workdir,
                       temp_limit=cfg.temp_bytes,
                       memory_records=cfg.memory_records, phase="排队")
        with self._lock:
            self._active = run
        return run

    def finish(self, run: RunState) -> None:
        with self._lock:
            if self._active is run:
                self._active = None

    def published_for(self, run_id: str) -> dict | None:
        with self._lock:
            self._load()
            meta = self._published
            if not meta or meta.get("run_id") != run_id:
                return None
            return dict(meta)

    def publish(self, meta: dict) -> None:
        with self._lock:
            self._load()
            previous = self._published
            self._published = meta
        if previous:
            _remove_quiet(os.path.join(self.published_dir, previous["filename"]))
        write_meta(self.published_dir, meta)


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def create_app(data_root: str | None = None) -> Flask:
    data_root = data_root or os.environ.get("JOINLOG_DATA_DIR", "/data")
    batches_dir = os.path.join(data_root, "batches")
    published_dir = os.path.join(data_root, "results")
    os.makedirs(batches_dir, exist_ok=True)
    os.makedirs(published_dir, exist_ok=True)

    app = Flask(__name__)
    # One chunk request may carry at most this many bytes; the shared batch
    # budget is still enforced per write inside Batch.put_chunk.
    app.config["MAX_CONTENT_LENGTH"] = HTTP_CHUNK_CAP
    app.config["MAX_FORM_MEMORY_SIZE"] = 1 << 20
    app.config["BATCHES_DIR"] = batches_dir
    app.config["PUBLISHED_DIR"] = published_dir
    batches = BatchRegistry(batches_dir)
    registry = RunRegistry(published_dir)
    app.extensions["batches"] = batches
    app.extensions["registry"] = registry

    @app.template_filter("filesize")
    def filesize(value) -> str:
        return human_bytes(int(value or 0))

    def render_index(error: str | None = None, status: int = 200,
                     memory: object = None, temp_mb: object = None):
        body = render_template(
            "index.html",
            published=registry.published(),
            running=batches.running(),
            default_memory=DEFAULT_MEMORY_RECORDS if memory in (None, "") else memory,
            default_temp=DEFAULT_TEMP_MB if temp_mb in (None, "") else temp_mb,
            error=error,
        )
        return body, status

    @app.get("/")
    def index():
        return render_index()

    # -- resumable upload API ----------------------------------------------
    @app.post("/batches")
    def create_batch():
        memory_form = request.form.get("memory_records", "")
        temp_form = request.form.get("temp_mb", "")
        try:
            cfg = Config.from_form(memory_form, temp_form)
            entry_len = _parse_length(request.form.get("entries_length"))
            upstream_len = _parse_length(request.form.get("upstream_length"))
        except InputError as exc:
            return _json_error(str(exc), 400)
        except UploadError as exc:
            return _json_error(str(exc), exc.status)
        if entry_len == 0 or upstream_len == 0:
            return _json_error("两份文件都必须非空，并在开始时登记完整长度", 400)
        try:
            batch = batches.create(cfg, entry_len, upstream_len)
        except UploadError as exc:
            return _json_error(str(exc), exc.status)
        except OSError as exc:
            return _json_error("建立批次失败：%s" % exc, 500)
        return jsonify(batch.snapshot()), 201

    @app.get("/batches/<batch_id>")
    def batch_status(batch_id: str):
        batch = batches.require(batch_id)
        with batch.lock:
            peak = joinlog.dir_size(batch.directory)
            return jsonify(batch.snapshot(temp_peak=peak))

    @app.put("/batches/<batch_id>/chunks/<slot_name>")
    def upload_chunk(batch_id: str, slot_name: str):
        if slot_name not in SLOT_FILES:
            return _json_error("未知的文件槽：%s" % slot_name, 404)
        batch = batches.require(batch_id)
        try:
            offset = _parse_length(request.args.get("offset"))
        except UploadError as exc:
            return _json_error(str(exc), exc.status)
        with batch.lock:
            if batch.state == "abandoned":
                return _json_error("该批次已清理", 404)
            if batch.state in ("ready", "running", "done", "failed"):
                return _json_error("该批次文件已收齐或查询已开始，不再接收分块", 409)
            data = request.get_data(cache=False)
            if not data:
                return _json_error("空分块无法接收", 400)
            try:
                batch.put_chunk(slot_name, offset, data)
                if batch.complete():
                    batch.state = "ready"
                    batch.save()
                peak = joinlog.dir_size(batch.directory)
                return jsonify(batch.snapshot(temp_peak=peak))
            except UploadError as exc:
                peak = joinlog.dir_size(batch.directory)
                resp = jsonify({"error": str(exc),
                                "batch": batch.snapshot(temp_peak=peak)})
                resp.status_code = exc.status
                return resp
            except TempSpaceExceeded as exc:
                # Budget refusal: nothing was written, progress stands.
                peak = joinlog.dir_size(batch.directory)
                resp = jsonify({"error": "%s，进度保持在 %s"
                                % (exc, human_bytes(peak)),
                                "batch": batch.snapshot(temp_peak=peak)})
                resp.status_code = 507
                return resp

    @app.post("/batches/<batch_id>/start")
    def start_batch(batch_id: str):
        batch = batches.require(batch_id)
        with batch.lock:
            if batch.state == "abandoned":
                return _json_error("该批次已清理", 404)
            if not batch.complete():
                missing = {
                    name: slot.declared - slot.confirmed
                    for name, slot in batch.slots.items()
                    if not slot.complete
                }
                return _json_error("两份文件尚未收齐，缺少 %r，不能开始查询" % missing, 409)
            if batch.state in ("running", "done", "failed"):
                # One batch starts at most one query.
                return _json_error("该批次已经启动过查询（状态：%s），不能重复开始"
                                   % batch.state, 409)
        run_id = batches.claim_for_run(batch)
        if run_id is None:
            return _json_error("已有查询正在执行，请等待它完成后再点开始；已收齐的原件会保留。", 409)
        cfg = Config(batch.memory_records, batch.temp_bytes)
        run = registry.start(run_id, batch.id, batch.directory, cfg)
        threading.Thread(
            target=run_join,
            args=(batches, registry, run, batch, cfg),
            daemon=True,
        ).start()
        return jsonify({"run_id": run_id,
                        "status_url": url_for("run_status", run_id=run_id)}), 202

    @app.post("/batches/<batch_id>/abandon")
    def abandon_batch(batch_id: str):
        batch = batches.require(batch_id)
        try:
            batches.abandon(batch)
        except UploadError as exc:
            return _json_error(str(exc), exc.status)
        return jsonify({"ok": True})

    # -- query progress / download (original entry points preserved) --------
    @app.get("/runs/<run_id>/status")
    def run_status(run_id: str):
        run = registry.active()
        if run is None or run.id != run_id:
            # The in-memory run is gone (process restart or finished long ago):
            # fall back to the durable batch record when we can identify it.
            return _status_from_batch(run_id)
        snapshot = run.snapshot()
        if request.args.get("format") == "json" or (
            request.accept_mimetypes.best == "application/json"
            and request.accept_mimetypes["application/json"]
            > request.accept_mimetypes["text/html"]
        ):
            return snapshot
        return render_template("status.html", run=snapshot,
                               published=registry.published())

    @app.get("/runs/<run_id>/result")
    def run_result(run_id: str):
        meta = registry.published_for(run_id)
        if meta is None:
            abort(404)
        path = os.path.join(published_dir, meta["filename"])
        if not os.path.isfile(path):
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True,
                         download_name=meta.get("download_name", "join-result.csv"),
                         max_age=0)

    @app.get("/results/latest")
    def latest_result():
        found = registry.published_path()
        if found is None:
            abort(404)
        meta, path = found
        if not os.path.isfile(path):
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True,
                         download_name=meta.get("download_name", "join-result.csv"),
                         max_age=0)

    def _status_from_batch(run_id: str):
        batch = next((b for b in batches._batches.values()
                      if b.run_id == run_id), None)
        if batch is None or batch.state == "abandoned":
            abort(404, description="该查询不存在或已结束，请重新发起")
        meta = registry.published_for(run_id)
        result_bytes = meta["result_bytes"] if meta else 0
        peak = joinlog.dir_size(batch.directory)
        snapshot = {
            "id": run_id,
            "batch_id": batch.id,
            "phase": {"done": "完成", "failed": "失败"}.get(batch.state, batch.state),
            "done": batch.state in ("done", "failed"),
            "error": batch.error,
            "stats": meta.get("stats", {}) if meta else {},
            "result_bytes": result_bytes,
            "temp_peak": peak,
            "temp_limit": batch.temp_bytes,
            "memory_records": batch.memory_records,
            "started": batch.created,
            "finished": None,
            "elapsed": 0,
            "result_human": human_bytes(result_bytes),
            "temp_peak_human": human_bytes(peak),
            "temp_limit_human": human_bytes(batch.temp_bytes),
        }
        if request.args.get("format") == "json":
            return jsonify(snapshot)
        return render_template("status.html", run=snapshot,
                               published=registry.published())

    @app.errorhandler(UploadError)
    def upload_error(exc: UploadError):
        return _json_error(str(exc), exc.status)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        return _json_error("单个分块超过服务器允许的大小上限（%s）"
                           % human_bytes(HTTP_CHUNK_CAP), 413)

    return app


# --- helpers ---------------------------------------------------------------

def _parse_length(value: object) -> int:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError, AttributeError) as exc:
        raise UploadError("长度参数必须是非负整数") from exc
    if n < 0:
        raise UploadError("长度参数不能为负数")
    return n


def _json_error(message: str, status: int):
    resp = jsonify({"error": message})
    resp.status_code = status
    return resp


def write_meta(directory: str, meta: dict) -> None:
    tmp = os.path.join(directory, "meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(directory, "meta.json"))


def _remove_quiet(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def run_join(batches: BatchRegistry, registry: RunRegistry, run: RunState,
             batch: Batch, cfg: Config) -> None:
    """Worker thread: finalize the staged originals, join, publish atomically."""
    engine: JoinEngine | None = None
    entry_path = os.path.join(batch.directory, ENTRIES_NAME)
    upstream_path = os.path.join(batch.directory, UPSTREAM_NAME)
    try:
        with batch.lock:
            # Promote the completed .part files to their final names in place:
            # a rename inside one directory, no whole-file copy on temp disk.
            os.replace(batch.part_path("entries"), entry_path)
            os.replace(batch.part_path("upstream"), upstream_path)

        run.set(phase="建立索引")
        # The engine's temp root is the batch directory itself, so the staged
        # originals, the request index, the call spool and the not-yet-
        # published result all share (and are measured against) one budget.
        engine = JoinEngine(batch.directory, cfg)
        with open(entry_path, "rb") as fh:
            engine.load_entries(fh)
        engine.finish()
        run.set(phase="读取上游", stats=engine.stats.as_dict(),
                temp_peak=engine.stats.temp_peak)
        with open(upstream_path, "rb") as fh:
            engine.load_upstream(fh)
        engine.finish()
        run.set(phase="写出结果", stats=engine.stats.as_dict(),
                temp_peak=engine.stats.temp_peak)

        result_name = "result-%s.csv" % run.id
        result_tmp = os.path.join(batch.directory, result_name)
        result_bytes = 0
        with open(result_tmp, "wb") as out:
            for chunk in joinlog.iter_csv(engine):
                # The unpublished result occupies the same temp budget.
                engine.budget.charge(len(chunk))
                result_bytes += len(chunk)
                out.write(chunk)
                progress = engine.stats.as_dict()
                progress["temp_peak"] = max(progress["temp_peak"], engine.budget.peak)
                run.set(stats=progress, result_bytes=result_bytes,
                        temp_peak=engine.budget.peak)
        engine.finish()
        stats = engine.stats.as_dict()
        peak = engine.stats.temp_peak
        engine.close()
        engine = None

        final_path = os.path.join(registry.published_dir, result_name)
        shutil.move(result_tmp, final_path)
        # The query is published: drop only the engine's intermediate files.
        # The staged originals stay in the batch directory, untouched.
        for artifact in ("index.sqlite", "calls.spool"):
            _remove_quiet(os.path.join(batch.directory, artifact))
        meta = {
            "run_id": run.id,
            "batch_id": batch.id,
            "filename": result_name,
            "download_name": "join-result-%s.csv" % run.id[:8],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "result_bytes": result_bytes,
            "temp_peak": peak,
            "temp_limit": cfg.temp_bytes,
            "memory_records": cfg.memory_records,
            "stats": stats,
        }
        registry.publish(meta)
        run.set(done=True, phase="完成", stats=stats, result_bytes=result_bytes,
                temp_peak=peak, finished=time.time())
        batches.finish_run(batch, "done", None)
    except TempSpaceExceeded as exc:
        _fail(batches, registry, run, batch, engine,
              "%s。本次查询失败，已收齐的原件仍保留。" % exc)
    except InputError as exc:
        _fail(batches, registry, run, batch, engine,
              "输入文件无法处理：%s。已收齐的原件仍保留，可清理后重新发起。" % exc)
    except Exception as exc:  # pragma: no cover - defensive
        _fail(batches, registry, run, batch, engine,
              "处理失败：%s。已收齐的原件仍保留。" % exc)
    finally:
        if engine is not None:
            engine.finish()
            engine.close()
        registry.finish(run)


def _fail(batches: BatchRegistry, registry: RunRegistry, run: RunState,
          batch: Batch, engine: JoinEngine | None, message: str) -> None:
    peak = engine.stats.temp_peak if engine else 0
    run.set(done=True, phase="失败", error=message,
            stats=engine.stats.as_dict() if engine else {},
            temp_peak=peak, finished=time.time())
    # Keep the staged originals and the batch directory; remove only the
    # join's own intermediate artifacts and any half-rendered result.
    for artifact in ("index.sqlite", "calls.spool"):
        _remove_quiet(os.path.join(batch.directory, artifact))
    for name in os.listdir(batch.directory):
        if name.startswith("result-") and name.endswith(".csv"):
            _remove_quiet(os.path.join(batch.directory, name))
    # Restore the originals to their .part names so the durable batch record
    # (whose slots point at the parts) stays internally consistent.
    for slot_name, final_name in SLOT_FILES.items():
        final_path = os.path.join(batch.directory, final_name)
        part_path = batch.part_path(slot_name)
        if os.path.isfile(final_path) and not os.path.exists(part_path):
            os.replace(final_path, part_path)
    batches.finish_run(batch, "failed", message)


if __name__ == "__main__":  # pragma: no cover
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True)
