import json
import os
from typing import Any, Optional

from DB_Connector import DB_Connector


class User:
    def __init__(self, user_id: Optional[int] = None):
        self.name = ""
        self.ID = 0

        self.profile = {
            "profile_picture": "",
            "profile_description": ""
        }

        self.DB_Connector = DB_Connector(
            db_name="LunaChatDB.db",
            data_dir="Data"
        )

        if user_id is not None:
            self.load_User(user_id)
        else:
            self.load_default_user()

    def load_default_user(self) -> bool:
        row = self.DB_Connector.fetch_one(
            """
            SELECT id FROM Users
            ORDER BY is_default DESC, id ASC
            LIMIT 1
            """
        )
        if row:
            return self.load_User(row[0])
        return False

    def load_User(self, user_id: int) -> bool:
        """
        Load a user and their profile information from the database.

        Args:
            user_id: The ID of the user to load.

        Returns:
            bool: True if the user was found, otherwise False.
        """
        user_data = self.DB_Connector.fetch_one(
            """
            SELECT id, username, profile_picture, profile_description
            FROM Users
            WHERE id = ?
            """,
            (user_id,)
        )

        if user_data is None:
            self.ID = 0
            self.name = ""
            self.profile = {
                "profile_picture": "",
                "profile_description": ""
            }
            return False

        self.ID = user_data[0]
        self.name = user_data[1]
        self.profile["profile_picture"] = user_data[2] or ""
        self.profile["profile_description"] = user_data[3] or ""

        return True

    def fetch_Users_ChatIDs(self) -> list[int]:
        """
        Fetch all chat IDs associated with the user.

        Returns:
            list: A list of chat IDs.
        """
        chat_ids = self.DB_Connector.fetch_all(
            "SELECT ChatID FROM ChatHistory WHERE UserID = ? ORDER BY UpdatedAt DESC, ChatID DESC",
            (self.ID,)
        )
        return [chat_id[0] for chat_id in chat_ids]

    def fetch_User_Chats(self) -> list[dict[str, Any]]:
        return self.DB_Connector.fetch_all_dicts(
            """
            SELECT ch.ChatID, ch.UserID, ch.Title, ch.ChatFile, ch.UpdatedAt
            FROM ChatHistory ch
            WHERE ch.UserID = ?
            ORDER BY ch.UpdatedAt DESC, ch.ChatID DESC
            """,
            (self.ID,)
        )

    def load_chat(self, chat_id: int) -> Optional[dict[str, Any]]:
        """
        Load a specific chat for the user from disk and database metadata.

        Args:
            chat_id: The ID of the chat to load.
        """
        record = self.DB_Connector.fetch_one_dict(
            """
            SELECT ch.ChatID, ch.UserID, ch.Title, ch.ChatFile, ch.UpdatedAt
            FROM ChatHistory ch
            WHERE ch.ChatID = ? AND ch.UserID = ?
            """,
            (chat_id, self.ID)
        )
        if not record:
            return None

        chat_file = record.get("ChatFile", "")
        messages = []
        if chat_file and os.path.isfile(chat_file):
            try:
                with open(chat_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        messages = data.get("messages", [])
                    elif isinstance(data, list):
                        messages = data
            except (OSError, json.JSONDecodeError):
                messages = []

        record["messages"] = messages
        return record

    def return_Profile(self) -> dict[str, Any]:
        """
        Return the user's profile information.
        """
        return {
            "id": self.ID,
            "name": self.name,
            "profile_picture": self.profile["profile_picture"],
            "profile_description": self.profile["profile_description"],
        }

    def update_Profile(
        self,
        name: Optional[str] = None,
        profile_picture: Optional[str] = None,
        profile_description: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Update the user's profile fields both in memory and in the database.

        Args:
            name: Optional new display username.
            profile_picture: Path or URL to the profile picture.
            profile_description: Text describing the user.

        Returns:
            dict: The updated profile.
        """
        if name is not None and name.strip():
            self.name = name.strip()

        if profile_picture is not None:
            self.profile["profile_picture"] = profile_picture

        if profile_description is not None:
            self.profile["profile_description"] = profile_description

        if self.ID:
            self.DB_Connector.execute_query(
                """
                UPDATE Users
                SET username = ?, profile_picture = ?, profile_description = ?
                WHERE id = ?
                """,
                (
                    self.name,
                    self.profile["profile_picture"],
                    self.profile["profile_description"],
                    self.ID
                )
            )

        return self.return_Profile()

    def close(self):
        """Close the database connection."""
        self.DB_Connector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
