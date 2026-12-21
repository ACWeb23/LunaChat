import asyncio
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from App import App
from Interface import GenerateImageModel, Interface, RuntimeConfigModel


class AssistantTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        shutil.copytree(Path(__file__).resolve().parent / "Adapters", "Adapters")
        self.app = App()
        self.addCleanup(self.app.DB_Connector.close)
        self.db = self.app.DB_Connector.conn

    def start(self):
        self.app.initalize()
        api = Interface(self.app)
        self.addCleanup(api.user.close)
        self.addCleanup(api.chat_manager.DB_Connector.close)
        self.addCleanup(api.executor.shutdown)
        api.chat_manager.query_local_llm = Mock(return_value={"success": True, "content": "OK"})
        return api

    def test_blank_chat(self):
        api = self.start()
        routes = {r.name: r for r in api.fastapi.routes}
        self.assertFalse(any("character" in r.path for r in routes.values()))
        chat = asyncio.run(routes["create_chat"].endpoint())
        self.assertEqual([m["role"] for m in chat["messages"]], ["system"])
        self.assertFalse(Path("Characters").exists())
        cid = chat["ChatID"]
        manager = api.chat_manager
        manager.send_chat_message(cid, "Hello")
        self.assertEqual(asyncio.run(routes["list_chats"].endpoint())[0]["Title"], "Hello")
        manager.edit_chat_message(cid, 1, "Hello again", regenerate=True)
        manager.regenerate_assistant_message(cid, 2)
        self.assertEqual(manager.load_chat_session(cid)["messages"][2]["content"], "OK")
        manager._generate_image_prompt_via_llm = Mock(return_value="")
        self.assertEqual(manager.build_image_prompt("custom", "a lake"), "a lake")
        manager.generate_image_comfyui = Mock(return_value={"success": True, "image_url": "/lake.png"})
        image = manager.generate_manual_chat_image(cid, "custom", "a lake")
        self.assertEqual(image["prompt"], "a lake")
        manager.regenerate_message_image_same_prompt(cid, image["message_index"])
        self.assertTrue(manager._mcp_image_generation_callback("a lake")["success"])
        manager.generate_image_comfyui.assert_called_with(positive_prompt="a lake")
        self.assertIn("helpful assistant", api._get_preview_with_user())
        self.assertTrue(manager.delete_chat_session(cid))

    def test_image_modes(self):
        config = Path("Data/config.json")
        config.write_text(json.dumps({"image_case_prompts": {
            "face": "obsolete", "full_body": "obsolete", "custom": "Draw {{request}}"
        }}))
        manager = self.start().chat_manager
        self.assertEqual(set(manager.image_case_prompts), {"context", "custom"})
        self.assertEqual(manager.image_case_prompts["custom"], "Draw {{request}}")
        manager.save_persisted_config()
        self.assertNotIn("obsolete", config.read_text())
        self.assertEqual(GenerateImageModel().mode, "context")
        mcp = manager.mcp_manager
        tool = next(t for t in mcp.get_internal_tools() if t["name"] == "generate_image")
        self.assertEqual(tool["inputSchema"]["properties"]["shot_type"]["enum"], ["scene", "custom"])
        mcp.approvals.ask = Mock(return_value=False)
        for mode in ("face", "full_body"):
            with self.assertRaises(ValueError):
                GenerateImageModel(mode=mode)
            with self.assertRaises(ValueError):
                RuntimeConfigModel(image_case_prompts={mode: "obsolete"})
            self.assertFalse(mcp.call_tool("generate_image", {"shot_type": mode})["success"])
        mcp.approvals.ask.assert_not_called()

    def legacy(self):
        self.db.executescript("""
            CREATE TABLE Users(id INTEGER PRIMARY KEY AUTOINCREMENT, username, password,
                               profile_picture, profile_description, access_all_characters);
            INSERT INTO Users VALUES(1,'First','','','',0),(2,'Owner','','','',1);
            CREATE TABLE Characters(CharacterID INTEGER PRIMARY KEY);
            CREATE TABLE UserCharacters(UserID, CharacterID);
            CREATE TABLE ChatHistory(ChatID INTEGER PRIMARY KEY AUTOINCREMENT, UserID,
                CharacterID INTEGER NOT NULL REFERENCES Characters(CharacterID), Title, ChatFile, UpdatedAt);
            INSERT INTO ChatHistory VALUES(8,2,1,'Saved','old.json','2025'),(9,1,2,'Other','other.json','2026');
        """)
        Path("old.json").write_text(json.dumps({"CharacterID": 1, "messages": [
            {"role": "system", "content": "old persona"},
            {"role": "assistant", "content": "Greeting", "image": "photo.png"}]}))

    def test_upgrade_and_restart(self):
        self.legacy()
        Path("other.json").write_text("[]")
        api = self.start()
        self.app.initalize()
        self.assertEqual(api.user.ID, 2)
        self.assertEqual(api.user.fetch_Users_ChatIDs(), [8])
        self.assertIsNone(api.chat_manager.load_chat_session(9))
        self.assertFalse(api.chat_manager.delete_chat_session(9))
        chat = api.chat_manager.load_chat_session(8)
        self.assertEqual(chat["Title"], "Saved")
        self.assertNotIn("old persona", str(chat))
        self.assertEqual(chat["messages"][1]["image"], "photo.png")
        self.assertNotIn("CharacterID", chat)
        self.assertIn("old persona", Path("old.json").read_text())
        self.assertEqual(len(list(Path("Data").glob("before-migration-*.db"))), 1)
        api.chat_manager.send_chat_message(8, "Continue")
        self.assertEqual(api.chat_manager.load_chat_session(8)["Title"], "Saved")
        self.assertEqual(api.chat_manager.load_chat_session(8)["messages"][-1]["content"], "OK")

    def test_missing_transcript_rolls_back(self):
        self.legacy()
        with self.assertRaises(FileNotFoundError):
            self.app.initalize()
        self.assertEqual(self.db.execute("SELECT CharacterID FROM ChatHistory ORDER BY ChatID").fetchall(),
                         [(1,), (2,)])
