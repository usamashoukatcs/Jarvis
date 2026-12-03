from datetime import datetime, timedelta

from jarvis.memory.retrieval import BM25, tokenize
from jarvis.scheduler import ReminderScheduler


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The meetings are on Fridays") == ["meeting", "friday"]


def test_bm25_ranks_relevant_document_first():
    docs = [
        "my ielts exam is on march 12",
        "i like green tea",
        "the sop deadline for tu munich is january 15",
    ]
    index = BM25(docs)
    assert index.top_k("when is the ielts exam", 1)[0][0] == 0
    assert index.top_k("deadline munich", 1)[0][0] == 2
    assert index.top_k("quantum chromodynamics") == []


def test_bm25_rare_terms_weigh_more():
    index = BM25(["exam exam", "exam ielts", "coffee"])
    scores = index.scores("ielts")
    assert scores[1] > 0 and scores[0] == 0


def test_store_remember_recall_forget(store):
    a = store.remember("Passport expires in 2028", "documents")
    store.remember("Favourite colour is blue")
    hits = store.recall("when does my passport expire")
    assert hits and hits[0].id == a
    assert store.forget(a) is True
    assert store.forget(a) is False
    assert [m.text for m in store.all_memories()] == ["Favourite colour is blue"]


def test_scheduler_fires_only_due_reminders(store):
    now = datetime(2026, 1, 1, 12, 0)
    store.add_reminder("past", now - timedelta(minutes=1))
    store.add_reminder("future", now + timedelta(hours=1))
    fired = []
    sched = ReminderScheduler(store, fired.append, clock=lambda: now)
    assert sched.tick() == 1
    assert fired == ["Reminder: past"]
    assert sched.tick() == 0
    assert [r.message for r in store.pending_reminders()] == ["future"]


def test_stats(store):
    store.log_turn("user", "hi", "offline")
    assert store.stats() == {"memories": 0, "pending_reminders": 0, "turns": 1}
