"""Encrypted SQLite vault. Text payloads are Fernet-encrypted at rest.

Raw capture text has a TTL; approved records remain for reproducibility.
Everything is local — there is no network code in this module.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .config import Config
from .crypto import Keyring
from .history_sources import HISTORY_SOURCES, SOURCE_PLACEHOLDERS
from .models import ACTIVITY_PAYLOAD_FIELDS, TASK_OUTCOMES, CaptureEvent, now_utc
from .privacy import CODE_BLOCK_REMOVED, redact


def merge_history_activity(previous, current):
    if not previous:
        return current
    # Keep observations from partial exports and distinguish repeated calls
    # with different inputs when both transcripts saved the arguments.
    def label(step):
        return step["type"], step["text"]

    previous_counts = Counter(map(label, previous))
    current_counts = Counter(map(label, current))
    ambiguous = {name for name in previous_counts.keys() & current_counts.keys()
                 if name[0] == "tool_call" and max(previous_counts[name], current_counts[name]) > 1}
    with_inputs = ambiguous - {label(step) for step in (*previous, *current) if "input" not in step}

    def signature(steps):
        return [(*label(step), step.get("input") if label(step) in with_inputs else None) for step in steps]

    merged = []
    matcher = SequenceMatcher(None, signature(previous), signature(current), autojunk=False)
    for operation, left, left_end, right, right_end in matcher.get_opcodes():
        if operation != "equal":
            merged.extend(previous[left:left_end])
            merged.extend(current[right:right_end])
            continue
        for old, new in zip(previous[left:left_end], current[right:right_end]):
            step = old | new
            if new.get("status") in ("cancelled", "aborted", "rejected", "denied", "skipped", "declined"):
                step.pop("is_error", None)
            elif old.get("output") is not None and new.get("status") in ("pending", "running", "partial", "requested"):
                if old.get("status") is None:
                    step.pop("status", None)
                else:
                    step["status"] = old["status"]
            elif "status" not in new and any(key in new for key in ("output", "is_error", "exit_code")):
                step.pop("status", None)
            for field in ACTIVITY_PAYLOAD_FIELDS:
                if field in new and old.get(field) != new[field] and f"{field}_hold" not in new:
                    step.pop(f"{field}_hold", None)
            merged.append(step)
    return merged


class Vault:
    def __init__(self, vault_dir: Path, keys: Keyring):
        vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.keys = keys
        self.path = vault_dir / "vault.db"
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self._schema()

    def _schema(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS captures (
              id TEXT PRIMARY KEY, source TEXT, surface TEXT, role TEXT,
              conversation_id TEXT, turn_index INTEGER, model_hint TEXT,
              timestamp TEXT, raw_hash TEXT, consent TEXT,
              text_enc BLOB, redacted_enc BLOB, redactions TEXT,
              quarantine_reason TEXT, metadata TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_captures_consent ON captures(consent);
            CREATE INDEX IF NOT EXISTS idx_captures_conv ON captures(conversation_id);
            CREATE TABLE IF NOT EXISTS history_imports (turn_key TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS history_activity (
              capture_id TEXT PRIMARY KEY, turn_key TEXT NOT NULL UNIQUE, data_enc BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS history_outcomes (
              capture_id TEXT PRIMARY KEY, status TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS delete_history_activity AFTER DELETE ON captures
            BEGIN
              DELETE FROM history_activity WHERE capture_id=OLD.id;
            END;
            CREATE TRIGGER IF NOT EXISTS delete_history_outcome AFTER DELETE ON captures
            BEGIN
              DELETE FROM history_outcomes WHERE capture_id=OLD.id;
            END;
            CREATE TABLE IF NOT EXISTS disabled_chats (
              conversation_id TEXT PRIMARY KEY, source TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS records (
              id TEXT PRIMARY KEY, source_tier TEXT, data_enc BLOB,
              raw_hash TEXT, created TEXT
            );
            CREATE TABLE IF NOT EXISTS consent_events (
              id TEXT PRIMARY KEY, ts TEXT, source TEXT, decision TEXT,
              policy_version TEXT, receipt_enc BLOB
            );
            CREATE TABLE IF NOT EXISTS audit (
              seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, event TEXT,
              detail_hash TEXT, policy_version TEXT
            );
            CREATE TABLE IF NOT EXISTS publish_log (
              id TEXT PRIMARY KEY, ts TEXT, repo TEXT, commit_sha TEXT,
              manifest_sha TEXT, count INTEGER
            );
            """
        )
        self.db.commit()

    # ---- captures -------------------------------------------------------
    def add_capture(self, event: CaptureEvent) -> None:
        with self.db:
            self._insert_capture(event)
        self.log_audit("capture", event.id, "consent-v3")

    def history_imported(self, turn_key: str) -> bool:
        return self.db.execute("SELECT 1 FROM history_imports WHERE turn_key=?", (turn_key,)).fetchone() is not None

    def add_history_pair(self, turn_key: str, prompt: CaptureEvent, response: CaptureEvent, *,
                         unfinished_id: str = "") -> str:
        """Claim and store both halves atomically when the conversation is enabled."""
        with self.db:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO history_imports "
                "SELECT ? WHERE NOT EXISTS (SELECT 1 FROM disabled_chats WHERE conversation_id=?)",
                (turn_key, prompt.conversation_id),
            )
            if not inserted.rowcount:
                if self.history_imported(turn_key):
                    return "already_imported"
                return "disabled_skipped"
            self._insert_capture(prompt)
            self._insert_capture(response)
            activity = response.activity
            if unfinished_id:
                previous = self.get_history_activity(unfinished_id)
                activity = merge_history_activity(previous, activity)
                self.db.execute("DELETE FROM captures WHERE id=? AND role='activity'", (unfinished_id,))
            if activity:
                self.db.execute("INSERT INTO history_activity VALUES (?,?,?)",
                                (response.id, turn_key, self.keys.encrypt(json.dumps(activity))))
        self.log_audit("history:import", turn_key, "consent-v3")
        return "imported"

    def save_unfinished_history(self, event: CaptureEvent) -> bool:
        """Store tool activity from turns without a reply in the encrypted local vault."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            blocked = self.db.execute(
                "SELECT 1 FROM disabled_chats WHERE conversation_id=? UNION ALL "
                "SELECT 1 FROM captures WHERE conversation_id=? AND turn_index=? AND role='response'",
                (event.conversation_id, event.conversation_id, event.turn_index + 1),
            ).fetchone()
            if blocked:
                return False
            self._insert_capture(event)
            previous = self.get_history_activity(event.id) or []
            activity = merge_history_activity(previous, event.activity)
            if previous == activity:
                return False
            self.db.execute(
                "INSERT INTO history_activity VALUES (?,?,?) "
                "ON CONFLICT(turn_key) DO UPDATE SET data_enc=excluded.data_enc",
                (event.id, event.id, self.keys.encrypt(json.dumps(activity))),
            )
        return True

    def get_history_activity(self, turn_key: str) -> list[dict[str, str]] | None:
        row = self.db.execute("SELECT data_enc FROM history_activity WHERE turn_key=?", (turn_key,)).fetchone()
        return json.loads(self.keys.decrypt(row[0])) if row is not None else None

    def add_history_activity(self, turn_key: str, conversation_id: str, activity: list[dict[str, str]], *,
                             previous: list[dict[str, str]] | None = None) -> bool:
        """Backfill activity on existing imports and require review of the added text."""
        previous_ciphertext = None
        if previous is not None:
            row = self.db.execute("SELECT data_enc FROM history_activity WHERE turn_key=?", (turn_key,)).fetchone()
            if row is None or json.loads(self.keys.decrypt(row[0])) != previous:
                return False
            previous_ciphertext = row[0]
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO history_activity (capture_id, turn_key, data_enc) "
                "SELECT id, ?, ? FROM captures WHERE conversation_id=? AND role='response' "
                "AND consent!='rejected' "
                "AND json_extract(metadata, '$.history_turn')=? AND NOT EXISTS ("
                "SELECT 1 FROM disabled_chats WHERE disabled_chats.conversation_id=captures.conversation_id) "
                "ON CONFLICT(turn_key) DO UPDATE SET data_enc=excluded.data_enc WHERE history_activity.data_enc=?",
                (turn_key, self.keys.encrypt(json.dumps(activity)), conversation_id, turn_key, previous_ciphertext),
            )
            if not inserted.rowcount:
                return False
            self.db.execute("UPDATE captures SET consent='pending' WHERE consent IN ('approved','redacted') "
                            "AND quarantine_reason IS NULL "
                            "AND id=(SELECT capture_id FROM history_activity WHERE turn_key=?)", (turn_key,))
        self.log_audit("history:activity", turn_key, "consent-v3")
        return True

    def disabled_history_chats(self, source: str) -> frozenset[str]:
        rows = self.db.execute("SELECT conversation_id FROM disabled_chats WHERE source=?", (source,))
        return frozenset(row["conversation_id"] for row in rows)

    def set_history_chat_enabled(self, conversation_id: str, enabled: bool) -> bool:
        with self.db:
            if enabled:
                result = self.db.execute(
                    "DELETE FROM disabled_chats WHERE conversation_id=?", (conversation_id,),
                )
            else:
                result = self.db.execute(
                    "INSERT OR IGNORE INTO disabled_chats "
                    "SELECT conversation_id, source FROM captures "
                    f"WHERE conversation_id=? AND source IN ({SOURCE_PLACEHOLDERS}) LIMIT 1",
                    (conversation_id, *HISTORY_SOURCES),
                )
        if result.rowcount:
            self.log_audit("chat:on" if enabled else "chat:off", conversation_id, "consent-v3")
        return bool(result.rowcount)

    def history_chats(self, conversation_id: str | None = None) -> list[dict]:
        """Count approved pairs only when both sides of the same turn passed review."""
        restriction = "AND conversation_id=?" if conversation_id is not None else ""
        ids = (conversation_id,) if conversation_id is not None else ()
        rows = self.db.execute(
            f"""
            WITH turns AS (
                SELECT conversation_id, source, COUNT(*) AS messages,
                       SUM(consent='pending' AND quarantine_reason IS NULL) AS pending,
                       MAX(role='prompt' AND consent IN ('approved','redacted') AND quarantine_reason IS NULL)
                       * SUM(role='response' AND consent IN ('approved','redacted') AND quarantine_reason IS NULL)
                           AS approved,
                       SUM(quarantine_reason IS NOT NULL AND consent!='rejected') AS quarantined,
                       MAX(rowid) AS latest,
                       MAX(CASE WHEN role='activity' THEN json_extract(metadata, '$.history_activity_origin') END)
                           AS activity_origin
                FROM captures WHERE source IN ({SOURCE_PLACEHOLDERS}) {restriction}
                GROUP BY conversation_id, source, json_extract(metadata, '$.history_turn')
            ), sessions AS (
                SELECT conversation_id, source, SUM(messages) AS messages, SUM(pending) AS pending,
                       SUM(approved) AS approved, SUM(quarantined) AS quarantined,
                       MAX(latest) AS latest, MAX(activity_origin) AS activity_origin
                FROM turns GROUP BY conversation_id, source
                UNION ALL
                SELECT conversation_id, source, 0, 0, 0, 0, 0, NULL FROM disabled_chats AS d
                WHERE NOT EXISTS (
                    SELECT 1 FROM captures AS c WHERE c.conversation_id=d.conversation_id
                ) {restriction}
            )
            SELECT sessions.*, d.conversation_id IS NULL AS enabled, (
                SELECT redacted_enc FROM captures AS c
                WHERE c.conversation_id=sessions.conversation_id AND c.role IN ('prompt', 'activity')
                  AND c.quarantine_reason IS NULL AND c.consent!='rejected'
                  AND (c.role='prompt' OR c.raw_hash!='')
                ORDER BY c.role!='prompt', c.turn_index, c.rowid LIMIT 1
            ) AS preview
            FROM sessions LEFT JOIN disabled_chats AS d USING (conversation_id, source)
            ORDER BY latest DESC, conversation_id
            """,
            (*HISTORY_SOURCES, *ids, *ids),
        )
        chats = []
        for row in rows:
            chat = dict(row)
            preview = chat.pop("preview")
            chat["title"] = " ".join(self.keys.decrypt(preview).split())[:140] if preview else ""
            chats.append(chat)
        return chats

    def history_messages(self, conversation_id: str, *, enabled_only: bool = False) -> list[CaptureEvent]:
        rows = self.db.execute(
            "SELECT captures.*, history_activity.data_enc AS activity_enc, history_outcomes.status AS task_outcome "
            "FROM captures "
            "LEFT JOIN history_activity ON history_activity.capture_id=captures.id "
            "LEFT JOIN history_outcomes ON history_outcomes.capture_id=captures.id "
            f"WHERE conversation_id=? AND source IN ({SOURCE_PLACEHOLDERS}) "
            "AND (NOT ? OR NOT EXISTS (SELECT 1 FROM disabled_chats "
            "WHERE disabled_chats.conversation_id=captures.conversation_id)) ORDER BY turn_index, captures.rowid",
            (conversation_id, *HISTORY_SOURCES, enabled_only),
        )
        return [self._row_to_event(row) for row in rows]

    def history_review_snapshot(self, messages: list[CaptureEvent]) -> tuple[str, list[str]]:
        pending = [(event.id, event.redacted_text, event.activity) for event in messages
                   if event.consent == "pending" and not event.quarantine_reason and event.redacted_text]
        if not pending:
            return "", []
        return self.keys.tag(json.dumps(pending)), [capture_id for capture_id, _, _ in pending]

    @staticmethod
    def history_outcome_target(messages: list[CaptureEvent]) -> CaptureEvent | None:
        reviewable = [event for event in messages if event.consent in ("pending", "approved", "redacted")
                      and not event.quarantine_reason and (event.redacted_text or "").strip()]
        prompts = {event.metadata.get("history_turn") for event in reviewable if event.role == "prompt"}
        return next((event for event in reversed(reviewable) if event.role == "response"
                     and event.metadata.get("history_turn") in prompts), None)

    def approve_history_chat(self, conversation_id: str, snapshot: str, *,
                             outcome: str | None = None, outcome_target: str = "") -> bool:
        if outcome is not None and outcome not in TASK_OUTCOMES and outcome != "unspecified":
            return False
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            disabled = self.db.execute("SELECT 1 FROM disabled_chats WHERE conversation_id=?",
                                       (conversation_id,)).fetchone()
            messages = self.history_messages(conversation_id)
            current, capture_ids = self.history_review_snapshot(messages)
            if disabled or not secrets.compare_digest(current.encode(), snapshot.encode()):
                return False
            if outcome is not None:
                target = self.history_outcome_target(messages)
                if target is None or target.id != outcome_target:
                    return False
                if outcome == "unspecified":
                    self.db.execute("DELETE FROM history_outcomes WHERE capture_id=?", (target.id,))
                else:
                    self.db.execute("INSERT INTO history_outcomes VALUES (?,?) "
                                    "ON CONFLICT(capture_id) DO UPDATE SET status=excluded.status", (target.id, outcome))
            if capture_ids:
                self.db.executemany("UPDATE captures SET consent='approved' WHERE id=?",
                                    ((capture_id,) for capture_id in capture_ids))
            elif outcome is None:
                return False
        self.log_audit("history:approve" if capture_ids else "history:outcome", conversation_id, "consent-v3")
        return True

    def approve_history_chats(self, chat_ids: list[str] | tuple[str, ...], *, source: str = "") -> int:
        """Approve pending, redacted messages in the selected enabled chats."""
        if not chat_ids:
            return 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows = self.db.execute(
                "SELECT id, redacted_enc FROM captures "
                f"WHERE source IN ({SOURCE_PLACEHOLDERS}) AND (? = '' OR source = ?) "
                "AND conversation_id IN (SELECT value FROM json_each(?)) "
                "AND consent='pending' AND quarantine_reason IS NULL AND redacted_enc IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM disabled_chats "
                "WHERE disabled_chats.conversation_id=captures.conversation_id)",
                (*HISTORY_SOURCES, source, source, json.dumps(chat_ids)),
            )
            capture_ids = [(row["id"],) for row in rows if self.keys.decrypt(row["redacted_enc"]).strip()]
            if capture_ids:
                self.db.executemany("UPDATE captures SET consent='approved' WHERE id=?", capture_ids)
                self.log_audit("history:approve-selected", json.dumps(capture_ids), "consent-v3")
        return len(capture_ids)

    def latest_decision(self, source: str, version: str) -> str | None:
        row = self.db.execute(
            "SELECT decision, policy_version FROM consent_events WHERE source=? ORDER BY rowid DESC LIMIT 1",
            (source,),
        ).fetchone()
        return row["decision"] if row and row["policy_version"] == version else None

    def _insert_capture(self, event: CaptureEvent) -> None:
        self.db.execute(
            """INSERT OR IGNORE INTO captures
               (id, source, surface, role, conversation_id, turn_index, model_hint,
                timestamp, raw_hash, consent, text_enc, redacted_enc, redactions,
                quarantine_reason, metadata)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                event.id, event.source, event.surface, event.role,
                event.conversation_id, event.turn_index, event.model_hint,
                event.timestamp, event.raw_hash, event.consent,
                self.keys.encrypt(event.text),
                self.keys.encrypt(event.redacted_text or ""),
                json.dumps(event.redactions), event.quarantine_reason,
                json.dumps(event.metadata),
            ),
        )

    def _row_to_event(self, row: sqlite3.Row) -> CaptureEvent:
        return CaptureEvent(
            id=row["id"], source=row["source"], surface=row["surface"],
            role=row["role"], conversation_id=row["conversation_id"],
            turn_index=row["turn_index"], model_hint=row["model_hint"],
            timestamp=row["timestamp"], raw_hash=row["raw_hash"],
            consent=row["consent"],
            text=self.keys.decrypt(row["text_enc"]),
            redacted_text=self.keys.decrypt(row["redacted_enc"]) if row["redacted_enc"] else None,
            redactions=json.loads(row["redactions"] or "[]"),
            quarantine_reason=row["quarantine_reason"],
            metadata=json.loads(row["metadata"] or "{}"),
            activity=(json.loads(self.keys.decrypt(row["activity_enc"]))
                      if "activity_enc" in row.keys() and row["activity_enc"] else []),
            task_outcome=row["task_outcome"] if "task_outcome" in row.keys() else None,
        )

    def list_captures(self, consent: str | None = None, limit: int = 500,
                      *, include_history: bool = True) -> list[CaptureEvent]:
        history_filter = "" if include_history else f"AND source NOT IN ({SOURCE_PLACEHOLDERS})"
        history_args = () if include_history else HISTORY_SOURCES
        if consent:
            rows = self.db.execute(
                f"SELECT * FROM captures WHERE consent=? {history_filter} ORDER BY timestamp LIMIT ?",
                (consent, *history_args, limit),
            ).fetchall()
        else:
            rows = self.db.execute(
                f"SELECT * FROM captures WHERE 1=1 {history_filter} ORDER BY timestamp LIMIT ?",
                (*history_args, limit),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def approved_captures(self, conversation_id: str | None = None, *,
                          conversation_ids: tuple[str, ...] | None = None) -> list[CaptureEvent]:
        chat_ids = json.dumps(conversation_ids) if conversation_ids is not None else None
        rows = self.db.execute(
            "SELECT captures.*, history_activity.data_enc AS activity_enc, history_outcomes.status AS task_outcome "
            "FROM captures "
            "LEFT JOIN history_activity ON history_activity.capture_id=captures.id "
            "LEFT JOIN history_outcomes ON history_outcomes.capture_id=captures.id "
            "WHERE consent IN ('approved','redacted') AND (? IS NULL OR conversation_id=?) "
            "AND (? IS NULL OR conversation_id IN (SELECT value FROM json_each(?))) "
            "AND quarantine_reason IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM disabled_chats WHERE disabled_chats.conversation_id=captures.conversation_id"
            ") ORDER BY timestamp, captures.rowid",
            (conversation_id, conversation_id, chat_ids, chat_ids),
        )
        return [self._row_to_event(row) for row in rows]

    def get_capture(self, capture_id: str) -> CaptureEvent | None:
        row = self.db.execute("SELECT * FROM captures WHERE id=?", (capture_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def update_consent(self, capture_id: str, decision: str) -> None:
        self.db.execute("UPDATE captures SET consent=? WHERE id=? AND role!='activity'", (decision, capture_id))
        self.db.commit()
        self.log_audit(f"consent:{decision}", capture_id, "consent-v3")

    def set_redaction(self, capture_id: str, text: str, redactions: list, reason: str | None) -> None:
        self.db.execute(
            "UPDATE captures SET redacted_enc=?, redactions=?, quarantine_reason=? WHERE id=?",
            (self.keys.encrypt(text), json.dumps(redactions), reason, capture_id),
        )
        self.db.commit()

    def restore_code_blocks(self, config: Config) -> dict[str, int]:
        """Restore unchanged captures from their encrypted originals and re-review changes."""
        counts = {"restored": 0, "quarantined": 0, "skipped": 0}
        rows = self.db.execute(
            "SELECT id, text_enc, redacted_enc FROM captures "
            "WHERE consent NOT IN ('rejected','local') AND quarantine_reason IS NULL AND redacted_enc IS NOT NULL"
        ).fetchall()
        updates = []
        for row in rows:
            current = self.keys.decrypt(row["redacted_enc"])
            if CODE_BLOCK_REMOVED not in current:
                continue
            original = self.keys.decrypt(row["text_enc"])
            if redact(original, config, keep_code=False).text != current:
                counts["skipped"] += 1
                continue
            prepared = redact(original, config, keep_code=True)
            if prepared.text == current:
                counts["skipped"] += 1
                continue
            updates.append((prepared, row))
        with self.db:
            for prepared, row in updates:
                updated = self.db.execute(
                    "UPDATE captures SET redacted_enc=?, redactions=?, quarantine_reason=?, consent='pending' "
                    "WHERE id=? AND redacted_enc=? AND consent!='rejected' AND quarantine_reason IS NULL",
                    (self.keys.encrypt(prepared.text), json.dumps(prepared.redactions), prepared.quarantine_reason,
                     row["id"], row["redacted_enc"]),
                )
                if updated.rowcount:
                    counts["quarantined" if prepared.quarantine_reason else "restored"] += 1
                else:
                    counts["skipped"] += 1
        if updates:
            self.log_audit("review:restore-code", json.dumps(counts), "consent-v3")
        return counts

    def edit_capture(self, capture_id: str, text: str) -> None:
        """Reviewer-edited final text replaces the redacted snapshot."""
        self.db.execute(
            "UPDATE captures SET redacted_enc=?, consent='redacted' WHERE id=? AND role!='activity'",
            (self.keys.encrypt(text), capture_id),
        )
        self.db.commit()
        self.log_audit("review:edit", capture_id, "consent-v3")

    def ttl_cleanup(self, days: int) -> int:
        from datetime import datetime, timedelta, timezone
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        cur = self.db.execute(
            "DELETE FROM captures WHERE consent='pending' AND timestamp < ?", (cutoff,)
        )
        self.db.commit()
        if cur.rowcount:
            self.log_audit("retention:purge", str(cur.rowcount), "consent-v3")
        return cur.rowcount

    # ---- records --------------------------------------------------------
    def add_record(self, record) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO records (id, source_tier, data_enc, raw_hash, created) "
            "VALUES (?,?,?,?,?)",
            (record.id, record.source_tier, self.keys.encrypt(json.dumps(record.to_dict())),
             record.raw_hash, now_utc()),
        )
        self.db.commit()

    def list_records(self, source_tier: str | None = None) -> list:
        from .models import DatasetRecord
        if source_tier:
            rows = self.db.execute(
                "SELECT data_enc FROM records WHERE source_tier=?", (source_tier,)
            ).fetchall()
        else:
            rows = self.db.execute("SELECT data_enc FROM records").fetchall()
        return [DatasetRecord.from_dict(json.loads(self.keys.decrypt(r["data_enc"]))) for r in rows]

    # ---- audit / receipts / logs ---------------------------------------
    def log_audit(self, event: str, detail: str, policy_version: str) -> None:
        digest = self.keys.tag(f"{event}:{detail}")
        self.db.execute(
            "INSERT INTO audit (ts, event, detail_hash, policy_version) VALUES (?,?,?,?)",
            (now_utc(), event, digest, policy_version),
        )
        self.db.commit()

    def add_consent_event(self, source: str, decision: str, receipt: str) -> None:
        from .models import ulid
        self.db.execute(
            "INSERT INTO consent_events VALUES (?,?,?,?,?,?)",
            (ulid(), now_utc(), source, decision, "consent-v3", self.keys.encrypt(receipt)),
        )
        self.db.commit()

    def add_publish(self, repo: str, commit_sha: str | None, manifest_sha: str, count: int) -> None:
        from .models import ulid
        self.db.execute(
            "INSERT INTO publish_log VALUES (?,?,?,?,?,?)",
            (ulid(), now_utc(), repo, commit_sha, manifest_sha, count),
        )
        self.db.commit()

    def stats(self) -> dict:
        def count(table: str, where: str = "") -> int:
            sql = f"SELECT COUNT(*) AS n FROM {table}" + (f" WHERE {where}" if where else "")
            return self.db.execute(sql).fetchone()["n"]
        return {
            "captures_total": count("captures"),
            "captures_pending": count("captures", "consent='pending'"),
            "captures_approved": count("captures", "consent IN ('approved','redacted')"),
            "captures_quarantined": count("captures", "quarantine_reason IS NOT NULL"),
            "records_clean": count("records", "source_tier='clean'"),
            "records_restricted": count("records", "source_tier='restricted'"),
            "publishes": count("publish_log"),
        }

    def purge(self) -> None:
        """Emergency wipe of all captured data and logs (keys remain until re-init)."""
        for table in ("captures", "records", "consent_events", "audit", "publish_log", "history_imports",
                      "disabled_chats"):
            self.db.execute(f"DELETE FROM {table}")
        self.db.commit()

    def close(self) -> None:
        self.db.close()
