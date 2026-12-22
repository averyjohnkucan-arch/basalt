"""Request-private direction, from HTTP input to a particular native process."""
import http.client
import json
import unittest
from unittest.mock import patch

from serve.api import responses
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun
from serve.frontend import openai_to_messages
from serve.handler import serve
from serve.models.deepseek41 import DeepSeek41, DeepseekTemplate
from serve.reasoning_vector import DecodeRequest, bind_vector, resolve_vector_effort
from serve.service import Service
from serve.util.text import ByteTokenizer


class Effort(unittest.TestCase):
    def test_shared_input_and_explicit_override(self):
        shared = {"effort": "refusal", "budget": 128}
        first = {"reasoning": shared}
        second = {"reasoning": shared, "reasoning_effort": "high"}
        active = resolve_vector_effort(first)
        neutral = resolve_vector_effort(second)
        self.assertIsInstance(active, DecodeRequest)
        self.assertNotIsInstance(neutral, DecodeRequest)
        self.assertFalse(neutral["experimental_speed_projection"])
        self.assertEqual(active["reasoning"], {"effort": "high", "budget": 128})
        self.assertEqual(shared, {"effort": "refusal", "budget": 128})
        self.assertNotIn("experimental_speed_projection", second)

    def test_render_and_budget(self):
        for budget in (-1, 1024, 16384):
            for nested in (None, "high", "refusal"):
                req = {"reasoning_effort": " RefUSal ", "reasoning_budget": budget,
                       "messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"reasoning_effort": 75}}
                if nested:
                    req["reasoning"] = {"effort": nested, "summary": "auto"}
                original = json.dumps(req)
                out = resolve_vector_effort(req)
                self.assertEqual(json.dumps(req), original)
                self.assertIsInstance(out, DecodeRequest)
                messages, tools, kw = openai_to_messages(out)
                template = DeepseekTemplate()
                self.assertEqual(template.render(messages, tools, **kw),
                                 template.render(messages, tools, reasoning_effort="high"))
                self.assertEqual(responses.template_kwargs(out), {"reasoning_effort": "high"})
                self.assertEqual(out["reasoning_budget"], budget)
                if nested:
                    self.assertEqual(out["reasoning"]["summary"], "auto")

    def test_generic_ordinary_and_forged_fields(self):
        for req in ({}, {"reasoning_effort": "high"}, {"reasoning_effort": "unknown"},
                    {"decode_cvec": 1, "private_direction": True, "reasoning_effort": "high"}):
            self.assertIs(resolve_vector_effort(req), req)
            self.assertNotIn(" cvec=", ProcessEngine.sampling_keys(bind_vector(req, {"decode_cvec": 1})))
        for enabled in (False, True):
            req = {"reasoning_effort": "high", "experimental_speed_projection": enabled}
            self.assertIn(f" cvec={int(enabled)}", ProcessEngine.sampling_keys(resolve_vector_effort(req)))

    def test_lazy_restart_and_missing_capability(self):
        req = resolve_vector_effort({"reasoning_effort": "refusal", "experimental_speed_projection": True})
        engine = ProcessEngine("unused", [], lazy=True)
        def keys():
            return engine.sampling_keys(bind_vector(req, engine.info))
        def start():
            engine._run = EngineRun(ended=False)
        with patch.object(engine, "close"), patch.object(engine, "_start", start):
            for _ in range(2):
                engine.info["decode_cvec"] = 1
                self.assertIn(" cvec=1", keys())
                engine.restart()
                self.assertNotIn("decode_cvec", engine.info)
                with self.assertLogs("serve.reasoning_vector") as logs:
                    self.assertIn(" cvec=0", keys())
                    self.assertIn("reason=missing", logs.output[0])
                for capability in (0, 2, True, "1"):
                    engine.info["decode_cvec"] = capability
                    with self.assertLogs("serve.reasoning_vector"):
                        self.assertIn(" cvec=0", keys())

    def test_routes(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Done.</think>ok", max_context=4096)
        calls = []
        def generate(ids, max_new, sampling, cancel, **kwargs):
            calls.append(isinstance(sampling, DecodeRequest))
            yield from MockEngine.generate(engine, ids, max_new, sampling, cancel, **kwargs)
        engine.generate = generate
        svc = Service(engine, tok, DeepseekTemplate(), dialect=DeepSeek41())
        svc.reasoning_effort = "low"
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(path, **kw):
            body = {"model": "basalt", "reasoning_effort": "refusal"}
            if path == "/v1/responses":
                body["input"] = "hello"
            else:
                body["messages"] = [{"role": "user", "content": "hello"}]
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            try:
                c.request("POST", path, body=json.dumps({**body, **kw}), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                data = r.read().decode()
                return r.status, data if kw.get("stream") else json.loads(data)
            finally:
                c.close()

        for route in ("/apply-template", "/v1/chat/completions", "/v1/responses"):
            for conflict in ({"reasoning_budget": 0}, {"reasoning_budget": True}, {"enable_thinking": False},
                             {"reasoning": {"enabled": False}}, {"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "medium"}}, {"reasoning": []},
                             {"experimental_speed_projection": False}, {"reasoning_effort": "bogus", "reasoning": {"effort": "refusal"}},
                             *({"chat_template_kwargs": {k: v}} for k, v in (("enable_thinking", False), ("thinking", False),
                                ("reasoning_effort", "max"), ("reasoning_effort", "low"), ("reasoning_effort", "medium"), ("reasoning_effort", "refusal")))):
                code, error = post(route, **conflict)
                self.assertEqual(code, 400, (route, conflict, error))
        with patch.object(svc, "load", side_effect=AssertionError("template loaded the model")):
            a = post("/apply-template")
            self.assertEqual(a[0], 200, a)
            self.assertEqual(a, post("/apply-template", reasoning_effort="high"))
        self.assertFalse(calls)
        self.assertEqual(post("/v1/chat/completions")[0], 200)
        self.assertEqual(post("/v1/chat/completions", reasoning_effort="high")[0], 200)
        code, response = post("/v1/responses")
        self.assertEqual(code, 200, response)
        self.assertEqual(response["reasoning"]["effort"], "high")
        code, stream = post("/v1/responses", stream=True, reasoning={"effort": "high", "summary": "auto"})
        self.assertEqual(code, 200)
        records = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")]
        self.assertEqual(records[-1]["type"], "response.completed")
        for record in (records[0], records[-1]):
            self.assertEqual(record["response"]["reasoning"], {"effort": "high", "summary": "auto"})
        # The mock ends while thinking. Both the thinking pass and the forced answer inherit the request.
        self.assertEqual(calls, [True, True, False, False, True, True, True, True])

    def test_refusal_max_alias(self):
        shared = {"effort": "refusal-max", "budget": 256}
        active = resolve_vector_effort({"reasoning": shared})
        neutral = resolve_vector_effort({"reasoning": shared, "reasoning_effort": "max"})
        self.assertIsInstance(active, DecodeRequest)
        self.assertNotIsInstance(neutral, DecodeRequest)
        self.assertFalse(neutral["experimental_speed_projection"])
        self.assertEqual(active["reasoning"], {"effort": "max", "budget": 256})
        self.assertEqual(active["reasoning_effort"], "max")
        self.assertEqual(shared, {"effort": "refusal-max", "budget": 256})
        self.assertIn(" cvec=1", ProcessEngine.sampling_keys(bind_vector(active, {"decode_cvec": 1})))
        self.assertIn(" cvec=0", ProcessEngine.sampling_keys(bind_vector(active, {"decode_cvec": 0})))

        for tpl_effort in ("max", "100", 100):
            req = {
                "reasoning_effort": " Refusal-Max ",
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"reasoning_effort": tpl_effort},
            }
            out = resolve_vector_effort(req)
            self.assertIsInstance(out, DecodeRequest)
            messages, tools, kw = openai_to_messages(out)
            template = DeepseekTemplate()
            self.assertEqual(template.render(messages, tools, **kw),
                             template.render(messages, tools, reasoning_effort="max"))
            self.assertEqual(responses.template_kwargs(out), {"reasoning_effort": "max"})

        for conflict in (
            {"reasoning_effort": "refusal-max", "reasoning": {"effort": "high"}},
            {"reasoning_effort": "refusal-max", "reasoning": {"effort": "refusal"}},
            {"reasoning_effort": "refusal", "reasoning": {"effort": "refusal-max"}},
            {"reasoning_effort": "high", "reasoning": {"effort": "refusal-max"}},
            {"reasoning_effort": "refusal-max", "chat_template_kwargs": {"reasoning_effort": "high"}},
            {"reasoning_effort": "refusal-max", "chat_template_kwargs": {"reasoning_effort": 75}},
        ):
            with self.assertRaises(ValueError):
                resolve_vector_effort(conflict)
