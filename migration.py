"""One-time conversion of card-based installations, before the server starts."""
import json
import sqlite3
from pathlib import Path
from uuid import uuid4


def migrate_legacy_chats(db: sqlite3.Connection, chat_schema: str):
    def columns(table):
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}

    users = columns("Users")
    chats = columns("ChatHistory")
    if not users or ("is_default" in users and "CharacterID" not in chats):
        return

    root = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent
    version = uuid4().hex
    backup = root / f"before-migration-{version}.db"
    snapshot = sqlite3.connect(backup)
    try:
        db.backup(snapshot)
    finally:
        snapshot.close()
    print(f"Original database saved to {backup}")

    with db:
        db.execute("BEGIN IMMEDIATE")
        if "is_default" not in users:
            db.execute("ALTER TABLE Users ADD COLUMN is_default INTEGER DEFAULT 0")
        if "access_all_characters" in users:
            db.execute("""UPDATE Users SET is_default = 1 WHERE id = (
                SELECT id FROM Users WHERE access_all_characters = 1 OR id = 1
                ORDER BY access_all_characters DESC, id LIMIT 1)""")
            db.execute("ALTER TABLE Users DROP COLUMN access_all_characters")
        db.execute("""UPDATE Users SET profile_description = ''
                      WHERE profile_description = 'Default user with access to all characters.'""")
        if "CharacterID" in chats:
            target = root / "Chats" / version
            target.mkdir(parents=True)
            indexes = db.execute("""SELECT sql FROM sqlite_master WHERE type='index'
                                    AND tbl_name='ChatHistory' AND sql IS NOT NULL""").fetchall()
            seq = db.execute("SELECT seq FROM sqlite_sequence WHERE name='ChatHistory'").fetchone()
            db.execute("ALTER TABLE ChatHistory RENAME TO LegacyHistory")
            db.execute(chat_schema)
            title = "Title" if "Title" in chats else "'New Chat'"
            updated = "UpdatedAt" if "UpdatedAt" in chats else "CURRENT_TIMESTAMP"
            rows = db.execute(f"SELECT ChatID, UserID, {title}, ChatFile, {updated} FROM LegacyHistory")
            for chat_id, owner, name, source, timestamp in rows:
                payload = json.loads(Path(source).read_text(encoding="utf-8-sig"))
                messages = payload.get("messages") if isinstance(payload, dict) else payload
                if not isinstance(messages, list) or not all(
                    isinstance(m, dict) and "role" in m for m in messages
                ):
                    raise ValueError(f"Invalid transcript in {source}. Original data retained.")
                if messages and messages[0]["role"] == "system":
                    messages[0] = {"role": "system", "content": "You are a helpful assistant."}
                path = target / f"chat_{chat_id}.json"
                relative = path.relative_to(root.parent).as_posix()
                data = dict(ChatID=chat_id, UserID=owner, Title=name, ChatFile=relative, messages=messages)
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
                db.execute("INSERT INTO ChatHistory (ChatID,UserID,Title,ChatFile,UpdatedAt) VALUES (?,?,?,?,?)",
                           (chat_id, owner, name, relative, timestamp))
            db.execute("DROP TABLE LegacyHistory")
            if seq:
                db.execute("DELETE FROM sqlite_sequence WHERE name='ChatHistory'")
                db.execute("INSERT INTO sqlite_sequence VALUES ('ChatHistory', ?)", seq)
            for (sql,) in indexes:
                if "characterid" not in sql.lower():
                    db.execute(sql)
        db.execute("DROP TABLE IF EXISTS UserCharacters")
        db.execute("DROP TABLE IF EXISTS Characters")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Migration aborted due to invalid user references.")
