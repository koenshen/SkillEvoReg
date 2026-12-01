"""Offline coverage of the remote semantic retriever's ordering and accounting."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from skillopt.regularization.semantic_retrieval import _remote_embedder, cosine_similarity_matrix


MODEL = "BAAI/bge-m3"
ENDPOINT = "https://example.test/v1/embeddings"


class RemoteEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.audit = Path(self.directory.name) / "usage.jsonl"
        self.env = patch.dict(os.environ, {
            "EMBEDDING_BASE_URL": ENDPOINT, "EMBEDDING_API_KEY": "unused-credential",
            "EMBEDDING_MODEL": MODEL, "SKILLEVOREG_EMBEDDING_AUDIT_PATH": str(self.audit),
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        _remote_embedder.cache_clear()

    def similarity(self, left, right):
        return cosine_similarity_matrix(left, right, model_id_or_path=MODEL)

    def test_batch_order_normalization_cache_and_usage(self):
        def respond(url, *, headers, json, timeout):
            self.assertEqual(url, ENDPOINT)
            self.assertEqual(json["model"], MODEL)
            self.assertEqual(headers["Authorization"], "Bearer unused-credential")
            rows = []
            for index, text in enumerate(json["input"]):
                vector = [0.] * 1024
                vector[int(text)] = 5.
                rows.append({"index": index, "embedding": vector})
            return httpx.Response(200, request=httpx.Request("POST", url),
                                  json={"data": rows[::-1], "model": MODEL,
                                        "usage": {"prompt_tokens": len(rows), "total_tokens": len(rows)}})

        left = [str(i) for i in range(18)]
        with patch("httpx.post", side_effect=respond) as send:
            out = self.similarity(left, ["17", "4", "0", "4", ""])
            self.assertEqual(out[:, :4].argmax(axis=0).tolist(), [17, 4, 0, 4])
            np.testing.assert_allclose(out.max(axis=0), [1., 1., 1., 1., 0.])
            self.assertEqual(self.similarity([" 4 ", "4"], ["4"]).tolist(), [[1.], [1.]])
            self.assertEqual(send.call_count, 2)
        rows = [json.loads(line) for line in self.audit.read_text().splitlines()]
        self.assertEqual([r["input_count"] for r in rows], [16, 2])
        self.assertEqual(sum(r["usage"]["total_tokens"] for r in rows), 18)
        self.assertNotIn("unused-credential", self.audit.read_text())

    def test_rejects_invalid_response_and_does_not_cache_it(self):
        with patch("httpx.post") as post:
            for data in ([], [{"index": 1, "embedding": [1.]*1024}],
                         [{"index": 0, "embedding": [1.]*768}],
                         [{"index": 0, "embedding": [0.]*1024}]):
                post.return_value = httpx.Response(200, request=httpx.Request("POST", ENDPOINT),
                                                   json={"data": data, "model": MODEL})
                with self.assertRaises(ValueError):
                    self.similarity(["rule"], ["rule"])
            self.assertEqual(post.call_count, 4)

    def test_retries_only_temporary_server_errors(self):
        responses = [httpx.Response(s, request=httpx.Request("POST", ENDPOINT)) for s in (429, 401)]
        with patch("httpx.post", side_effect=responses), patch("time.sleep") as sleep:
            with self.assertRaises(httpx.HTTPStatusError):
                self.similarity(["new rule"], ["new rule"])
            sleep.assert_called_once_with(1)
        rows = [json.loads(line) for line in self.audit.read_text().splitlines()]
        self.assertEqual([r["status"] for r in rows], [429, 401])


if __name__ == "__main__":
    unittest.main()
