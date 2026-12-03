import csv
import io
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module
from app import create_app
import joinlog


@pytest.fixture()
def client(tmp_path):
    application = create_app(str(tmp_path / "data"))
    application.config.update(TESTING=True)
    with application.test_client() as c:
        c.app = application
        c.data_root = str(tmp_path / "data")
        yield c


# --- helpers ---------------------------------------------------------------

def create_batch(client, entries_len, upstream_len, memory="10", temp_mb="64"):
    res = client.post(
        "/batches",
        data={"memory_records": memory, "temp_mb": temp_mb,
              "entries_length": str(entries_len),
              "upstream_length": str(upstream_len)},
    )
    assert res.status_code == 201, res.get_data(as_text=True)
    return res.get_json()


def put_chunk(client, batch_id, slot, offset, data):
    return client.put(
        f"/batches/{batch_id}/chunks/{slot}?offset={offset}",
        data=data,
        content_type="application/octet-stream",
    )


def upload_in_chunks(client, batch_id, slot, payload, chunk_size, base_offset=0):
    for rel in range(0, len(payload), chunk_size):
        off = base_offset + rel
        res = put_chunk(client, batch_id, slot, off, payload[rel:rel + chunk_size])
        assert res.status_code == 200, res.get_data(as_text=True)
    return client.get(f"/batches/{batch_id}").get_json()


def wait_run(client, run_id):
    status_url = f"/runs/{run_id}/status"
    for _ in range(300):
        res = client.get(status_url + "?format=json")
        if res.status_code != 200:
            return res
        data = res.get_json()
        if data["done"]:
            return data
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def start_and_wait(client, batch_id):
    res = client.post(f"/batches/{batch_id}/start")
    assert res.status_code == 202, res.get_data(as_text=True)
    run_id = res.get_json()["run_id"]
    data = wait_run(client, run_id)
    assert not isinstance(data, type(res)), data
    return data


ENTRIES = "req-1\nreq-2\nreq-3\n".encode("utf-8")
UPSTREAM = ("req-1,gw-1,200\nreq-1,gw-2,502\nreq-3,gw-3,201\n"
            "orphan,gw-9,404\n").encode("utf-8")


# --- happy path ------------------------------------------------------------

def test_chunked_upload_join_and_download(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    upload_in_chunks(client, bid, "entries", ENTRIES, chunk_size=7)
    state = upload_in_chunks(client, bid, "upstream", UPSTREAM, chunk_size=13)
    assert state["complete"] is True
    assert state["state"] == "ready"
    assert state["slots"]["entries"]["confirmed"] == len(ENTRIES)
    assert state["slots"]["upstream"]["confirmed"] == len(UPSTREAM)

    data = start_and_wait(client, bid)
    assert data["error"] is None
    assert data["stats"]["entry_rows"] == 3
    assert data["stats"]["upstream_rows"] == 4
    assert data["stats"]["unmatched_entries"] == 1

    result = client.get(f"/runs/{data['id']}/result")
    assert result.status_code == 200
    rows = list(csv.reader(io.StringIO(result.get_data(as_text=True))))
    assert rows == [
        ["request", "call_no", "instance", "status"],
        ["req-1", "1", "gw-1", "200"],
        ["req-1", "2", "gw-2", "502"],
        ["req-2", "", "", ""],
        ["req-3", "1", "gw-3", "201"],
    ]
    published = client.get("/results/latest")
    assert published.status_code == 200
    assert published.data == result.data


def test_no_whole_file_copy_originals_used_in_place(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    upload_in_chunks(client, bid, "entries", ENTRIES, 1 << 20)
    upload_in_chunks(client, bid, "upstream", UPSTREAM, 1 << 20)
    data = start_and_wait(client, bid)
    assert data["error"] is None
    bdir = os.path.join(client.data_root, "batches", bid)
    # The originals keep their exact bytes under the final names; no .part
    # leftovers and no duplicate whole-file copies.
    with open(os.path.join(bdir, "entries.csv"), "rb") as fh:
        assert fh.read() == ENTRIES
    with open(os.path.join(bdir, "upstream.csv"), "rb") as fh:
        assert fh.read() == UPSTREAM
    leftovers = [n for n in os.listdir(bdir) if n.endswith(".part")]
    assert leftovers == []
    copies = [n for n in os.listdir(bdir)
              if n not in ("entries.csv", "upstream.csv", "batch.json")]
    assert copies == []  # result was moved out; no spool/index remains


# --- resumability ----------------------------------------------------------

def test_interrupted_upload_resumes_at_confirmed_offset(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    # Simulate a connection drop after the first chunk of each file.
    res = put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    assert res.status_code == 200
    assert res.get_json()["slots"]["entries"]["confirmed"] == 7
    res = put_chunk(client, bid, "upstream", 0, UPSTREAM[:13])
    assert res.status_code == 200

    state = client.get(f"/batches/{bid}").get_json()
    assert state["slots"]["entries"]["confirmed"] == 7
    assert state["slots"]["upstream"]["confirmed"] == 13
    assert state["complete"] is False

    # The operator comes back and continues from the acknowledged offsets.
    upload_in_chunks(client, bid, "entries", ENTRIES[7:], chunk_size=5,
                     base_offset=7)
    state = upload_in_chunks(client, bid, "upstream", UPSTREAM[13:],
                             chunk_size=11, base_offset=13)
    assert state["complete"] is True

    data = start_and_wait(client, bid)
    assert data["error"] is None
    rows = list(csv.reader(io.StringIO(
        client.get(f"/runs/{data['id']}/result").get_data(as_text=True))))
    assert len(rows) == 5


def test_progress_survives_server_restart(client, tmp_path):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    put_chunk(client, bid, "upstream", 0, UPSTREAM[:13])

    # A brand-new app instance over the same data directory: the registry
    # rebuilds batch state from the durable batch.json + .part files.
    restarted = create_app(client.data_root)
    with restarted.test_client() as c2:
        state = c2.get(f"/batches/{bid}").get_json()
        assert state["slots"]["entries"]["confirmed"] == 7
        assert state["slots"]["upstream"]["confirmed"] == 13
        assert state["state"] == "uploading"
        upload_in_chunks(c2, bid, "entries", ENTRIES[7:], chunk_size=5,
                         base_offset=7)
        state = upload_in_chunks(c2, bid, "upstream", UPSTREAM[13:],
                                 chunk_size=11, base_offset=13)
        assert state["complete"] is True
        data = start_and_wait(c2, bid)
        assert data["error"] is None


def test_identical_retransmission_is_idempotent_and_charged_once(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM), temp_mb="1")
    bid = batch["id"]
    first = put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    assert first.status_code == 200
    peak_after_first = first.get_json()["temp_peak"]
    # Re-send the exact same bytes at the same offset, several times.
    for _ in range(3):
        again = put_chunk(client, bid, "entries", 0, ENTRIES[:7])
        assert again.status_code == 200
        assert again.get_json()["slots"]["entries"]["confirmed"] == 7
        assert again.get_json()["temp_peak"] == peak_after_first
    # An overlapping retransmission whose new suffix extends the prefix works:
    res = put_chunk(client, bid, "entries", 0, ENTRIES[:10])
    assert res.status_code == 200
    assert res.get_json()["slots"]["entries"]["confirmed"] == 10
    with open(os.path.join(client.data_root, "batches", bid,
                           "entries.csv.part"), "rb") as fh:
        assert fh.read() == ENTRIES[:10]


def test_changed_retransmission_is_rejected_without_moving_progress(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    tampered = b"X" + ENTRIES[1:10]
    res = put_chunk(client, bid, "entries", 0, tampered)
    assert res.status_code == 409
    body = res.get_json()
    assert "不一致" in body["error"]
    assert body["batch"]["slots"]["entries"]["confirmed"] == 7
    with open(os.path.join(client.data_root, "batches", bid,
                           "entries.csv.part"), "rb") as fh:
        assert fh.read() == ENTRIES[:7]


def test_gap_is_rejected_and_progress_stands(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    res = put_chunk(client, bid, "entries", 9, ENTRIES[9:14])
    assert res.status_code == 409
    body = res.get_json()
    assert "缺口" in body["error"]
    assert body["batch"]["slots"]["entries"]["confirmed"] == 7


def test_cannot_start_until_both_files_complete(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    upload_in_chunks(client, bid, "entries", ENTRIES, 1 << 20)
    res = client.post(f"/batches/{bid}/start")
    assert res.status_code == 409
    assert "尚未收齐" in res.get_json()["error"]


# --- budget ----------------------------------------------------------------

def test_shared_temp_budget_blocks_oversize_chunk_keeps_progress(client):
    # Declared totals just fit the 2 MiB batch budget at creation, but after
    # the entry slot (and batch.json) is saved, the upstream chunk no longer
    # fits in what remains of the shared budget.
    limit = 2 * 1024 * 1024
    big = b"u" * (limit - 100)
    batch = create_batch(client, len(ENTRIES), len(big), temp_mb="2")
    bid = batch["id"]
    put_chunk(client, bid, "entries", 0, ENTRIES)
    res = put_chunk(client, bid, "upstream", 0, big)
    assert res.status_code == 507
    body = res.get_json()
    assert "临时盘" in body["error"]
    # The refused chunk wrote nothing; the other slot's progress is intact.
    state = client.get(f"/batches/{bid}").get_json()
    assert state["slots"]["entries"]["confirmed"] == len(ENTRIES)
    assert state["slots"]["upstream"]["confirmed"] == 0
    part = os.path.join(client.data_root, "batches", bid, "upstream.csv.part")
    assert (not os.path.exists(part)) or os.path.getsize(part) == 0


def test_batch_creation_over_budget_is_refused(client):
    res = client.post(
        "/batches",
        data={"memory_records": "10", "temp_mb": "1",
              "entries_length": str(2 * 1024 * 1024),
              "upstream_length": "10"},
    )
    assert res.status_code == 507
    assert "临时盘" in res.get_json()["error"]


def test_write_failure_keeps_confirmed_prefix(client, monkeypatch):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    put_chunk(client, bid, "entries", 0, ENTRIES[:7])
    # Capture the original opener as bound before any monkeypatching; pytest's
    # assertion rewriting itself wraps the built-in open.
    real_open = app_module._open

    def flaky_open(path, *args, **kwargs):
        fh = real_open(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "")
        if str(path).endswith("entries.csv.part") and "a" in mode:
            class Broken:
                def __init__(self, inner): self._inner = inner
                def write(self, _data): raise OSError("disk on fire")
                def flush(self): pass
                def __enter__(self): return self
                def __exit__(self, *a): self._inner.close()
            return Broken(fh)
        return fh

    monkeypatch.setattr(app_module, "_open", flaky_open)
    res = put_chunk(client, bid, "entries", 7, ENTRIES[7:12])
    assert res.status_code == 500
    assert "写入暂存失败" in res.get_json()["error"]
    monkeypatch.undo()
    state = client.get(f"/batches/{bid}").get_json()
    assert state["slots"]["entries"]["confirmed"] == 7
    # And the batch is still usable afterwards.
    upload_in_chunks(client, bid, "entries", ENTRIES[7:], 1 << 20,
                     base_offset=7)
    upload_in_chunks(client, bid, "upstream", UPSTREAM, 1 << 20)
    data = start_and_wait(client, bid)
    assert data["error"] is None


# --- query lifecycle -------------------------------------------------------

def test_one_query_at_a_time_but_ready_batch_is_retained(client):
    first = create_batch(client, len(ENTRIES), len(UPSTREAM))
    upload_in_chunks(client, first["id"], "entries", ENTRIES, 1 << 20)
    upload_in_chunks(client, first["id"], "upstream", UPSTREAM, 1 << 20)

    second = create_batch(client, len(b"a\n"), len(b"a,i,200\n"))
    upload_in_chunks(client, second["id"], "entries", b"a\n", 1 << 20)
    upload_in_chunks(client, second["id"], "upstream", b"a,i,200\n", 1 << 20)

    # Block the first join inside its worker thread so the batch stays in
    # the running state while we exercise the one-query-at-a-time rule.
    gate = app_module.threading.Event()
    entered = app_module.threading.Event()
    original_finish = joinlog.JoinEngine.finish

    def blocked_finish(self):
        if not entered.is_set():
            entered.set()
            gate.wait(timeout=10)
        return original_finish(self)

    joinlog.JoinEngine.finish = blocked_finish
    try:
        res = client.post(f"/batches/{first['id']}/start")
        assert res.status_code == 202
        first_run = res.get_json()["run_id"]
        assert entered.wait(timeout=5)
        # While the first query runs, the second (fully uploaded) batch keeps
        # its originals and cannot start a second query.
        conflict = client.post(f"/batches/{second['id']}/start")
        assert conflict.status_code == 409
        assert "已有查询正在执行" in conflict.get_json()["error"]
        state = client.get(f"/batches/{second['id']}").get_json()
        assert state["state"] == "ready"
        bdir = os.path.join(client.data_root, "batches", second["id"])
        assert os.path.getsize(os.path.join(bdir, "entries.csv.part")) == 2
        gate.set()
    finally:
        joinlog.JoinEngine.finish = original_finish

    data = wait_run(client, first_run)
    assert data["done"] is True
    # Now the retained batch can start its own query.
    second_data = start_and_wait(client, second["id"])
    assert second_data["error"] is None


def test_same_batch_starts_only_once(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    upload_in_chunks(client, bid, "entries", ENTRIES, 1 << 20)
    upload_in_chunks(client, bid, "upstream", UPSTREAM, 1 << 20)
    first = client.post(f"/batches/{bid}/start")
    assert first.status_code == 202
    run_id = first.get_json()["run_id"]
    again = client.post(f"/batches/{bid}/start")
    assert again.status_code == 409
    assert "已经启动过" in again.get_json()["error"]
    data = wait_run(client, run_id)
    assert data["error"] is None
    # Even after completion the batch cannot start a second query.
    third = client.post(f"/batches/{bid}/start")
    assert third.status_code == 409


def test_failed_join_keeps_originals_and_previous_result(client):
    ok = create_batch(client, len(b"a\n"), len(b"a,i,200\n"))
    upload_in_chunks(client, ok["id"], "entries", b"a\n", 1 << 20)
    upload_in_chunks(client, ok["id"], "upstream", b"a,i,200\n", 1 << 20)
    first = start_and_wait(client, ok["id"])
    assert first["error"] is None
    first_bytes = client.get("/results/latest").data

    bad_entries = b"hot\n"
    bad_upstream = "".join("hot,inst-%d,200\n" % i for i in range(60000)).encode()
    failing = create_batch(client, len(bad_entries), len(bad_upstream),
                           memory="2", temp_mb="2")
    bid = failing["id"]
    upload_in_chunks(client, bid, "entries", bad_entries, 1 << 20)
    upload_in_chunks(client, bid, "upstream", bad_upstream, 1 << 20)
    result = start_and_wait(client, bid)
    assert result["error"]
    assert "临时盘空间不足" in result["error"]

    # Originals are retained inside the failed batch directory …
    bdir = os.path.join(client.data_root, "batches", bid)
    with open(os.path.join(bdir, "entries.csv.part"), "rb") as fh:
        assert fh.read() == bad_entries
    with open(os.path.join(bdir, "upstream.csv.part"), "rb") as fh:
        assert fh.read() == bad_upstream
    # … no result from the failed run is downloadable …
    assert client.get(f"/runs/{result['id']}/result").status_code == 404
    # … and the previously published result survives.
    assert client.get("/results/latest").data == first_bytes

    # The operator can abandon the failed batch to reclaim the temp space.
    cleaned = client.post(f"/batches/{bid}/abandon")
    assert cleaned.status_code == 200
    assert not os.path.exists(bdir)
    assert client.get(f"/batches/{bid}").status_code == 404


def test_running_batch_cannot_be_abandoned(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    upload_in_chunks(client, bid, "entries", ENTRIES, 1 << 20)
    upload_in_chunks(client, bid, "upstream", UPSTREAM, 1 << 20)

    gate = app_module.threading.Event()
    entered = app_module.threading.Event()
    original_finish = joinlog.JoinEngine.finish

    def blocked_finish(self):
        if not entered.is_set():
            entered.set()
            gate.wait(timeout=10)
        return original_finish(self)

    joinlog.JoinEngine.finish = blocked_finish
    try:
        res = client.post(f"/batches/{bid}/start")
        assert res.status_code == 202
        run_id = res.get_json()["run_id"]
        assert entered.wait(timeout=5)
        blocked = client.post(f"/batches/{bid}/abandon")
        assert blocked.status_code == 409
        gate.set()
    finally:
        joinlog.JoinEngine.finish = original_finish
    assert wait_run(client, run_id)["error"] is None


# --- validation / misc -----------------------------------------------------

def test_form_validation(client):
    res = client.post(
        "/batches",
        data={"memory_records": "0", "temp_mb": "8",
              "entries_length": "1", "upstream_length": "1"},
    )
    assert res.status_code == 400
    assert "内存记录数" in res.get_json()["error"]


def test_zero_length_file_is_rejected(client):
    res = client.post(
        "/batches",
        data={"memory_records": "10", "temp_mb": "8",
              "entries_length": "0", "upstream_length": "1"},
    )
    assert res.status_code == 400


def test_chunk_beyond_declared_length_is_rejected(client):
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    res = put_chunk(client, bid, "entries", 0, ENTRIES + b"extra")
    assert res.status_code == 400
    assert "登记长度" in res.get_json()["error"]


def test_unknown_batch_and_slot_404(client):
    assert client.get("/batches/nope").status_code == 404
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    res = put_chunk(client, batch["id"], "sidecar", 0, b"x")
    assert res.status_code == 404


def test_running_batch_recovers_as_failed_after_restart_and_keeps_originals(client):
    # Hand-craft a batch directory whose durable state says "running": this
    # is exactly what is on disk when the process dies mid-query after the
    # .part files were promoted to their final names.
    batches = client.app.extensions["batches"]
    batch = create_batch(client, len(ENTRIES), len(UPSTREAM))
    bid = batch["id"]
    bdir = os.path.join(client.data_root, "batches", bid)
    upload_in_chunks(client, bid, "entries", ENTRIES, 1 << 20)
    upload_in_chunks(client, bid, "upstream", UPSTREAM, 1 << 20)
    os.replace(os.path.join(bdir, "entries.csv.part"),
               os.path.join(bdir, "entries.csv"))
    os.replace(os.path.join(bdir, "upstream.csv.part"),
               os.path.join(bdir, "upstream.csv"))
    live = batches.get(bid)
    run_id = "dead-run-id"
    live.run_id = run_id
    live.state = "running"
    live.save()

    restarted = create_app(client.data_root)
    with restarted.test_client() as c2:
        state = c2.get(f"/batches/{bid}").get_json()
        assert state["state"] == "failed"
        assert "重启" in state["error"]
        # Originals are retained, and the batch never auto-restarts.
        with open(os.path.join(bdir, "entries.csv"), "rb") as fh:
            assert fh.read() == ENTRIES
        with open(os.path.join(bdir, "upstream.csv"), "rb") as fh:
            assert fh.read() == UPSTREAM
        # A failed batch cannot be started again; the operator abandons it.
        refused = c2.post(f"/batches/{bid}/start")
        assert refused.status_code == 409
        cleaned = c2.post(f"/batches/{bid}/abandon")
        assert cleaned.status_code == 200
        assert not os.path.exists(bdir)


def test_index_page_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    text = res.get_data(as_text=True)
    assert "断点续传" in text
    assert "继续上传" in text
