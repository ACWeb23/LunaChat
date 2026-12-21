
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional, Sequence


class DB_Connector:
    def __init__(self, db_name: str = "LunaChatDB.db",
                 data_dir: str = "Data"):
        self.db_name = db_name
        self.data_dir = Path(data_dir)
        self.Path = self.data_dir / self.db_name

        # Create the directory if it does not exist.
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.conn: Optional[sqlite3.Connection] = None
        self.cursor: Optional[sqlite3.Cursor] = None

        self.connect()

    def connect(self) -> None:
        """Open the database connection if it is not already open."""
        with self._lock:
            if self.conn is None:
                self.conn = sqlite3.connect(self.Path, check_same_thread=False)
                self.cursor = self.conn.cursor()

    def execute_insert(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> int:
        """
        Execute an INSERT statement and return the last inserted row ID.
        """
        with self._lock:
            self.connect()
            try:
                assert self.conn is not None
                cur = self.conn.cursor()
                try:
                    if params is None:
                        cur.execute(query)
                    else:
                        cur.execute(query, params)
                    self.conn.commit()
                    return cur.lastrowid or 0
                finally:
                    cur.close()
            except sqlite3.Error:
                if self.conn is not None:
                    self.conn.rollback()
                raise

    def fetch_one_dict(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> Optional[dict[str, Any]]:
        """Execute a SELECT query and return one row as a dict."""
        with self._lock:
            self.connect()
            assert self.conn is not None
            cur = self.conn.cursor()
            try:
                cur.execute(query, params or ())
                row = cur.fetchone()
                if row is None or cur.description is None:
                    return None
                columns = [col[0] for col in cur.description]
                return dict(zip(columns, row))
            finally:
                cur.close()

    def fetch_all_dicts(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> list[dict[str, Any]]:
        """Execute a SELECT query and return all matching rows as dicts."""
        with self._lock:
            self.connect()
            assert self.conn is not None
            cur = self.conn.cursor()
            try:
                cur.execute(query, params or ())
                rows = cur.fetchall()
                if not rows or cur.description is None:
                    return []
                columns = [col[0] for col in cur.description]
                return [dict(zip(columns, r)) for r in rows]
            finally:
                cur.close()

    def close(self) -> None:
        """Close the cursor and database connection safely."""
        with self._lock:
            if self.cursor is not None:
                self.cursor.close()
                self.cursor = None

            if self.conn is not None:
                self.conn.close()
                self.conn = None

    def execute_query(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> int:
        """
        Execute INSERT, UPDATE, DELETE, CREATE, or other SQL statements.

        Returns:
            int: Number of affected rows, when available.

        Raises:
            sqlite3.Error: If the SQL operation fails.
        """
        with self._lock:
            self.connect()

            try:
                assert self.conn is not None
                cur = self.conn.cursor()
                try:
                    if params is None:
                        cur.execute(query)
                    else:
                        cur.execute(query, params)

                    self.conn.commit()
                    return cur.rowcount
                finally:
                    cur.close()

            except sqlite3.Error:
                if self.conn is not None:
                    self.conn.rollback()
                raise

    def fetch_one(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> Optional[tuple]:
        """Execute a SELECT query and return one row."""
        with self._lock:
            self.connect()
            assert self.conn is not None
            cur = self.conn.cursor()
            try:
                cur.execute(query, params or ())
                return cur.fetchone()
            finally:
                cur.close()

    def fetch_all(
        self,
        query: str,
        params: Optional[Sequence[Any]] = None
    ) -> list[tuple]:
        """Execute a SELECT query and return all matching rows."""
        with self._lock:
            self.connect()
            assert self.conn is not None
            cur = self.conn.cursor()
            try:
                cur.execute(query, params or ())
                return cur.fetchall()
            finally:
                cur.close()

    def check_database(self) -> bool:
        """Check whether the database file exists."""
        return self.Path.is_file()

    def create_database(self) -> None:
        """
        Create the database file if it does not exist.
        SQLite creates the file when a connection is opened.
        """
        if self.check_database():
            print(f"Database {self.db_name} already exists.")
            return

        self.connect()
        print(f"Database {self.db_name} created successfully.")

    def __enter__(self):
        """Allow use with the 'with' statement."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Commit successful operations or roll back on failure,
        then release database resources.
        """
        try:
            if self.conn is not None:
                if exc_type is None:
                    self.conn.commit()
                else:
                    self.conn.rollback()
        finally:
            self.close()

        return False
