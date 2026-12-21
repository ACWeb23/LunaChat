import asyncio
import base64
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from App import App
from Interface import Interface
from MCPManager import MCPManager


class MCPTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.manager = MCPManager()
        self.manager.approvals.timeout = 2
        self.manager.load_from_config({"mcp_servers": [{
            "name": "Example", "id": "example", "transport": "http",
            "url": "https://example.org/mcp?key=secret", "headers": {"Key": "secret"},
            "env": {"TOKEN": "secret"}, "tools": [{"name": "write_note"}]
        }]})
        self.run_tool = Mock(return_value={"success": True})
        self.manager._call_external_server_tool = self.run_tool

    def test_permissions_and_rpc_isolation(self):
        m = self.manager
        self.assertNotIn("secret", json.dumps(m.get_status_summary()))
        self.assertFalse(m.call_tool("write_note", {})["success"])
        self.assertNotIn("write_note", str(m.get_openai_tools_spec()))
        m.set_grant("example", "write_note", True)
        other = MCPManager()
        other.load_from_config(m.export_for_config())
        self.assertIn("write_note", str(other.get_openai_tools_spec()))
        rpc = dict(jsonrpc="2.0", id=1, method="tools/call", params={"name": "write_note"})
        self.assertEqual(m.handle_internal_jsonrpc(rpc)["error"]["code"], -32602)
        self.run_tool.assert_not_called()

    def test_approval_denial_and_revocation(self):
        m = self.manager
        for allow, revoke in [(False, False), (True, True), (True, False)]:
            m.set_grant("example", "write_note", True)
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(m.call_tool, "write_note", {"text": "private payload"})
                while not m.approvals.list() and not result.done():
                    time.sleep(0.005)
                key = m.approvals.list()[0]["id"]
                if revoke:
                    m.set_grant("example", "write_note", False)
                self.assertTrue(m.approvals.decide(key, allow))
                self.assertFalse(m.approvals.decide(key, True))
                self.assertEqual(result.result()["success"], allow and not revoke)
        self.run_tool.assert_called_once()
        log = Path("Data/mcp.log").read_text()
        self.assertIn("outcome=denied", log)
        self.assertNotIn("private payload", log)

    def test_timeout_and_command_import(self):
        m = self.manager
        m.approvals.timeout = 0
        m.image_generator_callback = Mock()
        self.assertFalse(m.call_tool("generate_image", {"scene_description": "a lake"})["success"])
        m.image_generator_callback.assert_not_called()
        with patch("MCPManager.subprocess.Popen") as spawn:
            server = m.add_servers_from_json('{"mcpServers":{"local":{"command":"example"}}}')[0]
            with self.assertRaises(ValueError):
                m.refresh_external_server(server["id"])
            spawn.assert_not_called()

    def test_http(self):
        app = App()
        self.addCleanup(app.DB_Connector.close)
        app.initalize()
        with patch.dict(os.environ, LUNACHAT_PASSWORD="demo", LUNACHAT_MCP_TOKEN="client"):
            ui = Interface(app)
        self.addCleanup(ui.user.close)
        self.addCleanup(ui.chat_manager.DB_Connector.close)
        self.addCleanup(ui.executor.shutdown)

        async def request(path, auth="", method="GET", payload=None, host="127.0.0.1", scheme="http"):
            sent = []
            received = False

            async def receive():
                nonlocal received
                if received:
                    await asyncio.Event().wait()
                received = True
                return {"type": "http.request", "body": json.dumps(payload).encode()}

            async def send(message):
                sent.append(message)

            scope = dict(type="http", method=method, scheme=scheme, path=path, query_string=b"",
                         client=(host, 1234), headers=[(b"host", host.encode()),
                         (b"authorization", auth.encode()), (b"content-type", b"application/json")])
            await ui.fastapi(scope, receive, send)
            return sent[0]["status"], b"".join(s.get("body", b"") for s in sent)

        def check(*args, **kwargs):
            return asyncio.run(request(*args, **kwargs))

        basic = "Basic " + base64.b64encode(b"luna:demo").decode()
        self.assertEqual(check("/api/mcp/servers")[0], 401)
        self.assertEqual(check("/api/mcp/servers", basic)[0], 200)
        self.assertEqual(check("/api/mcp/servers", basic, host="192.168.0.1")[0], 403)
        self.assertEqual(check("/api/mcp/servers", basic, host="192.168.0.1", scheme="https")[0], 200)
        self.assertEqual(check("/mcp", basic)[0], 401)
        self.assertEqual(check("/mcp", "Bearer wrong")[0], 401)
        self.assertEqual(check("/api/mcp/approvals", "Bearer client")[0], 401)
        status, body = check("/mcp", "Bearer client", "POST",
                             dict(jsonrpc="2.0", id=5, method="tools/call",
                                  params=dict(name="math_calculate", arguments=dict(expression="2+3"))))
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["result"]["isError"])
        ui.chat_manager.mcp_manager.load_from_config(self.manager.export_for_config())
        status, body = check("/api/mcp/servers/example/grant", basic, "POST",
                             {"name": "write_note", "allow": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"secret", body)
        self.assertEqual(json.loads(Path("Data/config.json").read_text())["mcp_servers"][0]["grants"],
                         ["write_note"])
        self.assertEqual(check("/mcp", "Bearer client", "POST", "x" * 1_048_576)[0], 413)
