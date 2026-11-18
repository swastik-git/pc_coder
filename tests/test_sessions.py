import json
import sqlite3
import time
from pathlib import Path

from fakes import FakeAdapter, text

from pcoder import wiring
from pcoder.agent.loop import PLAN_PREFIX, AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.bm25 import BM25, tokenize
from pcoder.cli import format_sessions, pick_session
from pcoder.config import LLMConfig
from pcoder.ledger import Ledger
from pcoder.session import (
    SCHEMA_VERSION,
    ActiveSession,
    SessionStore,
    archive_messages,
    load_session,
    make_title,
    save_session,
    session_path,
)
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace
from pcoder.ui_tui import PcoderApp, PromptBox


def convo(first, reply="ok"):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": first},
            {"role": "assistant", "content": reply}]


# ---------- the store ----------

def test_round_trip_keeps_messages_usage_and_mode(tmp_path):
    store = SessionStore(tmp_path)
    root = tmp_path / "proj"
    root.mkdir()
    sid = store.save(root, convo("fix the bug"), {"prompt": 5, "completion": 2}, mode="plan")
    loaded = store.load(root, sid)
    assert loaded.messages == convo("fix the bug") and loaded.usage == {"prompt": 5, "completion": 2}
    assert loaded.mode == "plan" and loaded.id == sid


def test_many_conversations_per_folder_newest_first(tmp_path):
    store = SessionStore(tmp_path)
    root = tmp_path / "p"
    root.mkdir()
    a = store.save(root, convo("first task"), session_id="aaa")
    time.sleep(1.1)  # timestamps have one-second resolution
    b = store.save(root, convo("second task"), session_id="bbb")
    listed = store.list_sessions(root)
    assert [s.id for s in listed] == [b, a]
    assert [s.title for s in listed] == ["second task", "first task"]
    assert listed[0].message_count == 3
    assert store.load(root).id == b  # the newest by default
    assert store.load(root, a).messages[1]["content"] == "first task"
    other = tmp_path / "other"
    other.mkdir()
    assert store.list_sessions(other) == [] and store.load(other) is None


def test_saving_without_an_id_updates_the_newest_session(tmp_path):
    store = SessionStore(tmp_path)
    root = tmp_path / "p"
    root.mkdir()
    sid = store.save(root, convo("one"))
    assert store.save(root, convo("one", "longer reply")) == sid
    assert len(store.list_sessions(root)) == 1


def test_titles_skip_the_plan_prefix_and_truncate():
    assert make_title(convo(PLAN_PREFIX + "add caching")) == "add caching"
    assert make_title(convo("x" * 200)).endswith("…") and len(make_title(convo("x" * 200))) == 71
    assert make_title([{"role": "system", "content": "s"}]) == "(empty conversation)"


def test_delete_removes_the_session_and_its_archive(tmp_path):
    store = SessionStore(tmp_path)
    root = tmp_path / "p"
    root.mkdir()
    store.save(root, convo("x"), session_id="gone")
    store.archive("gone", convo("old"))
    store.delete("gone")
    assert store.load(root, "gone") is None and store.archive_count("gone") == 0


def test_an_old_database_is_upgraded_in_place(tmp_path):
    conn = sqlite3.connect(tmp_path / "sessions.sqlite")  # a version-1 database
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, root TEXT NOT NULL, title TEXT NOT NULL"
                 " DEFAULT '', created TEXT NOT NULL, updated TEXT NOT NULL, messages TEXT NOT NULL,"
                 " usage TEXT NOT NULL)")
    conn.execute("CREATE TABLE archive (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,"
                 " ts TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL)")
    root = tmp_path / "p"
    root.mkdir()
    conn.execute("INSERT INTO sessions VALUES ('old1', ?, 'old task', 't', 't', ?, '{}')",
                 (str(root.resolve()), json.dumps(convo("old task"))))
    conn.commit()
    conn.close()
    store = SessionStore(tmp_path)
    assert store.schema_version() == SCHEMA_VERSION
    loaded = store.load(root, "old1")
    assert loaded.mode == "execute" and loaded.messages[1]["content"] == "old task"


def test_json_sessions_from_older_versions_are_imported_once(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    legacy = session_path(root, tmp_path)
    legacy.write_text(json.dumps({"version": 1, "root": str(root), "messages": convo("legacy task"),
                                  "usage": {"prompt": 9, "completion": 1}}), encoding="utf-8")
    legacy.with_suffix(".archive.jsonl").write_text(
        json.dumps({"role": "user", "content": "archived legacy detail about widgets"}) + "\n",
        encoding="utf-8")
    store = SessionStore(tmp_path)
    loaded = store.load(root)
    assert loaded.messages[1]["content"] == "legacy task" and loaded.usage["prompt"] == 9
    assert store.search_archive(loaded.id, "widgets")
    assert not legacy.exists() and legacy.with_suffix(".json.imported").exists()
    assert len(SessionStore(tmp_path).list_sessions(root)) == 1  # a second look does not import again


def test_compatibility_helpers_still_work(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    save_session(root, convo("hello"), {"prompt": 1, "completion": 2}, base=tmp_path)
    assert load_session(root, base=tmp_path) == (convo("hello"), {"prompt": 1, "completion": 2})
    archive_messages(root, convo("lost detail about zebras"), base=tmp_path)
    sid = SessionStore(tmp_path).load(root).id
    assert SessionStore(tmp_path).search_archive(sid, "zebras")


# ---------- archive and recall ----------

def test_archive_search_ranks_and_reads_chunks(tmp_path):
    store = SessionStore(tmp_path)
    store.archive("s1", [
        {"role": "assistant", "content": "I fixed the parseConfig function in config.py"},
        {"role": "tool", "content": "pytest output: 3 passed in test_fib.py"},
        {"role": "user", "content": "please also update the README"},
    ])
    hits = store.search_archive("s1", "parse config")
    assert hits and "parseConfig" in hits[0].snippet
    assert store.search_archive("s1", "zebra") == []
    assert store.search_archive("other session", "config") == []
    assert "pytest output" in store.read_archive("s1", hits[0].id + 1)
    assert store.read_archive("s1", 9999) is None
    store.archive("s1", [{"role": "tool", "content": "z" * 7000}])
    long_id = store.archive_count("s1")  # the newest row has the highest id
    assert "more characters" in store.read_archive("s1", long_id)


def test_tool_calls_are_archived_as_searchable_text(tmp_path):
    store = SessionStore(tmp_path)
    store.archive("s", [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path": "billing.py"}'}}]}])
    assert store.search_archive("s", "billing")


def test_active_session_recall_messages(tmp_path):
    active = ActiveSession(tmp_path, base=tmp_path / "db")
    assert "not been summarised" in active.recall("anything")
    active.archive([{"role": "user", "content": "the deploy script lives in ops/deploy.sh"}])
    assert "ops/deploy.sh" in active.recall("deploy script")
    assert "nothing archived matches" in active.recall("zebra")
    assert "deploy script" in active.read_chunk(1)
    assert "no archived chunk #99" in active.read_chunk(99)


def test_recall_tools_are_available_and_allowed_in_plan_mode(tmp_path):
    active = ActiveSession(tmp_path, base=tmp_path / "db")
    active.archive([{"role": "user", "content": "remember the secret handshake protocol"}])
    tools = {t.name: t for t in build_tools(Workspace(tmp_path), lambda c, t, r: None, archive=active)}
    assert "handshake" in tools["recall_context"].handler({"query": "handshake"})
    assert "handshake" in tools["read_context_chunk"].handler({"id": 1})
    assert {"recall_context", "read_context_chunk"} <= READ_ONLY_TOOLS
    assert tools["recall_context"].read_only and tools["recall_context"].untrusted


async def test_compaction_writes_removed_messages_to_the_archive(tmp_path):
    active = ActiveSession(tmp_path, base=tmp_path / "db")
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("## Goal\nship it")]), base_delay=0),
                     context_limit=200, on_compact=active.archive)
    for i in range(12):
        loop.messages.append({"role": "user", "content": f"old question {i} about invoices " * 8})
        loop.messages.append({"role": "assistant", "content": f"reply {i} " * 8})
    await loop._compact()
    assert active.store.archive_count(active.id) > 0
    assert "invoices" in active.recall("invoices")


# ---------- ranking helper ----------

def test_tokenizer_splits_camel_and_snake_case_but_keeps_the_whole_name():
    tokens = tokenize("getUserName parse_config the")
    assert {"get", "user", "name", "getusername", "parse", "config"} <= set(tokens)
    assert "the" not in tokens


def test_bm25_prefers_documents_with_rarer_matching_terms():
    docs = ["invoice total calculation", "user login and logout", "calculation of tax and invoice tax"]
    ranked = BM25(docs).top("tax calculation", k=3)
    assert ranked[0][0] == 2 and {i for i, _ in ranked} == {0, 2}
    assert BM25(docs).top("zebra") == [] and BM25([]).top("x") == []


# ---------- runtime and interfaces ----------

def fake_cfg():
    return LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)


def test_runtime_saves_resumes_and_starts_new_conversations(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "Ledger", lambda: Ledger(tmp_path / "ledger.sqlite"))
    root = tmp_path / "proj"
    root.mkdir()
    session = ActiveSession(root, base=tmp_path / "db")
    rt = wiring.build_runtime(fake_cfg(), root, None, None, session)
    rt.loop.messages += [{"role": "user", "content": "build the thing"},
                         {"role": "assistant", "content": "done"}]
    rt.loop.usage_total["prompt"] = 123
    rt.loop.enter_plan_mode()
    rt.save()
    first = session.id

    rt2 = wiring.build_runtime(fake_cfg(), root, None, None, ActiveSession(root, base=tmp_path / "db"))
    assert rt2.resume()
    assert rt2.session.id == first and rt2.loop.messages[-1]["content"] == "done"
    assert rt2.loop.usage_total["prompt"] == 123 and rt2.loop.mode == "plan"

    rt2.new_conversation()
    assert rt2.session.id != first and len(rt2.loop.messages) == 1 and rt2.loop.mode == "execute"
    assert not rt2.resume("no-such-id")
    rt2.close()


def test_session_list_formatting_and_picking():
    from pcoder.session import SessionInfo

    items = [SessionInfo("abc111", "/p", "newest", "t", "2026-11-18T10:00:00", 4, "execute"),
             SessionInfo("def222", "/p", "older", "t", "2026-11-17T09:00:00", 9, "plan")]
    shown = format_sessions(items, "def222")
    lines = shown.splitlines()
    assert "newest" in lines[0] and not lines[0].startswith("*")
    assert "older" in lines[1] and lines[1].startswith("*")  # current one is marked
    assert pick_session(items, "") == "abc111" and pick_session(items, "2") == "def222"
    assert pick_session(items, "def") == "def222" and pick_session(items, "9") is None
    assert pick_session([], "") is None and "no saved conversations" in format_sessions([], "x")


async def test_full_screen_sessions_resume_and_history_redraw(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    base = tmp_path / "db"
    session = ActiveSession(root, base=base)

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([text("first answer"), text("second answer")]),
                                     base_delay=0), [])

    app = PcoderApp(make_loop, model_label="M", root=root, session_budget=10**6,
                    daily_budget=10**6, session=session)
    async with app.run_test(size=(110, 40)) as pilot:
        async def say(message):
            app.query_one(PromptBox).text = message
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause(0.2)

        await say("hello there")
        first_id = session.id
        await say("/reset")
        assert session.id != first_id and len(app.loop.messages) == 1
        await say("another topic")
        await pilot.pause(1.1)  # timestamps have one-second resolution
        await say("/sessions")
        listing = next(line for line in app.plain_log if "msgs" in line)
        assert "hello there" in listing and "another topic" in listing
        await say("/resume 2")  # the older conversation is listed second
        assert session.id == first_id
        assert any(line == "> hello there" for line in app.plain_log)
        assert any("first answer" in line for line in app.plain_log)
        assert any(m["content"] == "hello there" for m in app.loop.messages if m["role"] == "user")
        await say("/resume 99")
        assert any("no such saved conversation" in line for line in app.plain_log)


async def test_resume_latest_flag_restores_on_startup(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    store = SessionStore(tmp_path / "db")
    sid = store.save(root, convo("earlier work", "earlier answer"), {"prompt": 7, "completion": 1})
    session = ActiveSession(root, base=tmp_path / "db")

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([text("x")]), base_delay=0), [])

    app = PcoderApp(make_loop, model_label="M", root=root, session_budget=1, daily_budget=1,
                    session=session, resume_latest=True)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause(0.5)
        assert session.id == sid
        assert app.loop.usage_total["prompt"] == 7
        assert any("earlier answer" in line for line in app.plain_log)


def test_session_files_live_where_expected(tmp_path):
    assert Path(SessionStore(tmp_path)._db).name == "sessions.sqlite"
