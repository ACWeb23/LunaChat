import os
import hashlib
import json
from pathlib import Path
from DB_Connector import DB_Connector


DEFAULT_COMFY_WORKFLOW = {
    "3": {
        "inputs": {
            "seed": "{{seed}}",
            "steps": 20,
            "cfg": 7.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0]
        },
        "class_type": "KSampler",
        "_meta": {"title": "KSampler"}
    },
    "4": {
        "inputs": {
            "ckpt_name": "v1-5-pruned-emaonly.safetensors"
        },
        "class_type": "CheckpointLoaderSimple",
        "_meta": {"title": "Load Checkpoint"}
    },
    "5": {
        "inputs": {
            "width": "{{width}}",
            "height": "{{height}}",
            "batch_size": 1
        },
        "class_type": "EmptyLatentImage",
        "_meta": {"title": "Empty Latent Image"}
    },
    "6": {
        "inputs": {
            "text": "{{prompt}}",
            "clip": ["4", 1]
        },
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "CLIP Text Encode (Positive Prompt)"}
    },
    "7": {
        "inputs": {
            "text": "{{negative_prompt}}",
            "clip": ["4", 1]
        },
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "CLIP Text Encode (Negative Prompt)"}
    },
    "8": {
        "inputs": {
            "samples": ["3", 0],
            "vae": ["4", 2]
        },
        "class_type": "VAEDecode",
        "_meta": {"title": "VAE Decode"}
    },
    "9": {
        "inputs": {
            "filename_prefix": "LunaChat",
            "images": ["8", 0]
        },
        "class_type": "SaveImage",
        "_meta": {"title": "Save Image"}
    }
}


class App:
    # Default application class for LunaChat, managing database and workflows.
    def __init__(self):
        self.name = "LunaChat"
        self.DB = "LunaChatDB.db"
        self.DB_Connector = DB_Connector(
            db_name=self.DB,
            data_dir="Data"
        )
        self.workflows_dir = Path("Workflows")

        self.workflows_dir.mkdir(parents=True, exist_ok=True)

    def check_database(self) -> bool:
        """Check whether the database file exists."""
        return self.DB_Connector.check_database()

    def create_database(self):
        """Create the database if it does not already exist."""
        self.DB_Connector.create_database()

    def _ensure_column(self, table: str, column: str, definition: str):
        """Ensure a column exists in an existing SQLite table."""
        rows = self.DB_Connector.fetch_all(f"PRAGMA table_info({table})")
        existing_cols = {row[1] for row in rows}
        if column not in existing_cols:
            self.DB_Connector.execute_query(
                f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
            )

    def create_Tables(self):
        queries = [
            """
            CREATE TABLE IF NOT EXISTS Users (
                is_default INTEGER DEFAULT 0,
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                profile_picture TEXT DEFAULT '',
                profile_description TEXT DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS ChatHistory (
                ChatID INTEGER PRIMARY KEY AUTOINCREMENT,
                UserID INTEGER NOT NULL,
                Title TEXT DEFAULT 'New Chat',
                ChatFile TEXT NOT NULL,
                UpdatedAt TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (UserID) REFERENCES Users(id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS ComfyWorkflows (
                WorkflowID INTEGER PRIMARY KEY AUTOINCREMENT,
                Name TEXT NOT NULL,
                FilePath TEXT NOT NULL UNIQUE,
                IsDefault INTEGER DEFAULT 0
            )
            """
        ]

        from migration import migrate_legacy_chats
        migrate_legacy_chats(self.DB_Connector.conn, queries[1])
        for query in queries:
            self.DB_Connector.execute_query(query)

        # Safe column migrations for pre-existing tables
        self._ensure_column("ChatHistory", "Title", "TEXT DEFAULT 'New Chat'")
        self._ensure_column("ChatHistory", "UpdatedAt", "TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

        print("Tables created successfully.")

    def Check_Users(self) -> bool:
        """Check whether at least one user exists."""
        user = self.DB_Connector.fetch_one(
            "SELECT id FROM Users LIMIT 1"
        )
        return user is not None

    def create_User(
        self,
        username: str,
        password: str,
        profile_picture: str = "",
        profile_description: str = "",
    ) -> str:
        """
        Create a user.

        Args:
            username: Username for the new account.
            password: Password hash, not the plaintext password.
        """
        self.DB_Connector.execute_query(
            """
            INSERT INTO Users (username, password, profile_picture, profile_description)
            VALUES (?, ?, ?, ?)
            """,
            (username, password, profile_picture, profile_description)
        )

        return f"User {username} created successfully."

    def create_Default_User(self) -> int:
        """Create a default user if none exists and return the user ID."""
        existing = self.DB_Connector.fetch_one("SELECT id FROM Users ORDER BY is_default DESC, id LIMIT 1")
        if existing:
            return existing[0]
        default_pw_hash = hashlib.sha256(b"default").hexdigest()
        user_id = self.DB_Connector.execute_insert(
            """
            INSERT INTO Users (username, password, profile_picture, profile_description)
            VALUES (?, ?, ?, ?)
            """,
            ("User", default_pw_hash, "", "")
        )
        return user_id

    def sync_comfy_workflows(self):
        """Ensure a default ComfyUI workflow exists in Workflows/ and sync with the database."""
        default_wf_path = self.workflows_dir / "default_txt2img.json"
        if not default_wf_path.is_file():
            with open(default_wf_path, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_COMFY_WORKFLOW, f, indent=2)

        for wf_file in sorted(self.workflows_dir.glob("*.json")):
            wf_path_str = wf_file.as_posix()
            existing = self.DB_Connector.fetch_one(
                "SELECT WorkflowID FROM ComfyWorkflows WHERE FilePath = ?",
                (wf_path_str,)
            )
            if not existing:
                is_default = 1 if wf_file.name == "default_txt2img.json" else 0
                self.DB_Connector.execute_insert(
                    "INSERT INTO ComfyWorkflows (Name, FilePath, IsDefault) VALUES (?, ?, ?)",
                    (wf_file.stem, wf_path_str, is_default)
                )

        # Ensure at least one workflow is marked default
        active = self.DB_Connector.fetch_one(
            "SELECT WorkflowID FROM ComfyWorkflows WHERE IsDefault = 1 LIMIT 1"
        )
        if not active:
            first_wf = self.DB_Connector.fetch_one(
                "SELECT WorkflowID FROM ComfyWorkflows ORDER BY WorkflowID ASC LIMIT 1"
            )
            if first_wf:
                self.DB_Connector.execute_query(
                    "UPDATE ComfyWorkflows SET IsDefault = 1 WHERE WorkflowID = ?",
                    (first_wf[0],)
                )

    def initalize(self):
        """Initialize the database schema and default data."""
        print(f"{self.name} is initializing.")

        self.create_database()
        self.create_Tables()

        self.create_Default_User()
        self.sync_comfy_workflows()

    def chat(self, host: str = "127.0.0.1", port: int = 8000):
        """Start the chat web application."""
        from Interface import Interface
        interface = Interface(app_instance=self)
        interface.run(host=host, port=port)

    def run(self, host: str = "127.0.0.1", port: int = 8000):
        """Initialize and run the application."""
        try:
            self.initalize()
            print(f"Starting {self.name} on {host}:{port}")
            self.chat(host=host, port=port)
        finally:
            self.DB_Connector.close()


if __name__ == "__main__":
    """MAIN FUNCTION!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"""
    app = App()
    app.run(host=os.getenv("LUNACHAT_HOST", "127.0.0.1"))
