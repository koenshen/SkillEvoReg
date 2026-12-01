"""Check the wire payload and native counters without opening a network socket."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark/third_party/SkillOpt"))
from skillopt.model import azure_openai as backend


class FixedChatTest(unittest.TestCase):
    def test_each_entrypoint_obeys_its_role_limit(self):
        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "wire-model", "choices": [{
                    "index": 0, "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            })

        with tempfile.TemporaryDirectory() as tmp, OpenAI(
            base_url="https://gateway.invalid/v1", api_key="offline-placeholder",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client:
            audit = Path(tmp) / "usage.jsonl"
            env = {"SKILLEVOREG_OPENAI_COMPATIBLE": "1", "SKILLEVOREG_CHAT_AUDIT_PATH": str(audit),
                   "OPENAI_COMPATIBLE_MODEL": "wire-model", "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "12000",
                   "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "131072"}
            tracker = backend.TokenTracker()
            with patch.dict("os.environ", env), patch.object(backend, "tracker", tracker), \
                    patch.object(backend, "get_target_client", return_value=client), \
                    patch.object(backend, "get_optimizer_client", return_value=client):
                messages = [{"role": "user", "content": "offline prompt"}]
                backend.chat_target("system", "user", max_completion_tokens=16)
                backend.chat_target_messages(messages, max_completion_tokens=32)
                backend.chat_optimizer("system", "user", max_completion_tokens=8)
                backend.chat_optimizer_messages(messages, tools=[
                    {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
                ], tool_choice="auto", return_message=True)
                backend.chat_with_deployment("codex-mini", "system", "user")
                backend.chat_messages_with_deployment("codex-mini", messages)

            self.assertEqual([body["max_tokens"] for body in requests], [12000]*2 + [131072]*4)
            self.assertTrue(all(body["model"] == "wire-model" for body in requests))
            self.assertTrue(all("max_completion_tokens" not in body for body in requests))
            self.assertEqual(requests[3]["tool_choice"], "auto")
            events = [json.loads(row) for row in audit.read_text().splitlines()]
            self.assertEqual([row["role"] for row in events], ["target"]*2 + ["optimizer"]*4)
            self.assertEqual([row["max_tokens"] for row in events], [body["max_tokens"] for body in requests])
            self.assertTrue(all(row["finish_reason"] == "length" for row in events))
            self.assertTrue(all(row["missing_usage"] is False for row in events))
            self.assertEqual(sum(row["total_tokens"] for row in events), tracker.summary()["_total"]["total_tokens"])
            self.assertNotIn("offline prompt", audit.read_text())


if __name__ == "__main__":
    unittest.main()
