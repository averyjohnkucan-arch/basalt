import unittest

from serve.reasoning_vector import resolve_vector_effort


class Effort(unittest.TestCase):
    def test_per_request(self):
        first = {"reasoning": {"effort": "refusal"}}
        other = {"reasoning_effort": "high"}
        mapped = resolve_vector_effort(first, True)
        self.assertEqual(mapped["reasoning"]["effort"], "high")
        self.assertTrue(mapped["experimental_speed_projection"])
        self.assertEqual(first, {"reasoning": {"effort": "refusal"}})
        for req in (other, {}, {"reasoning_effort": "none"}):
            self.assertFalse(resolve_vector_effort(req, True)["experimental_speed_projection"])
            self.assertNotIn("experimental_speed_projection", req)
            self.assertIs(resolve_vector_effort(req, False), req)
        self.assertTrue(resolve_vector_effort({"reasoning_effort": "refusal"}, True)["experimental_speed_projection"])

    def test_missing(self):
        mapped = resolve_vector_effort({"reasoning_effort": "refusal"}, False)
        self.assertEqual(mapped["reasoning_effort"], "high")
        self.assertFalse(mapped["experimental_speed_projection"])

    def test_shared_input_and_explicit_override(self):
        shared = {"effort": "refusal", "budget": 128}
        first = {"reasoning": shared}
        second = {"reasoning": shared, "reasoning_effort": "high"}
        active = resolve_vector_effort(first, True)
        neutral = resolve_vector_effort(second, True)
        self.assertTrue(active["experimental_speed_projection"])
        self.assertFalse(neutral["experimental_speed_projection"])
        self.assertEqual(active["reasoning"], {"effort": "high", "budget": 128})
        self.assertEqual(shared, {"effort": "refusal", "budget": 128})
        self.assertNotIn("experimental_speed_projection", second)

    def test_passthrough_without_alias(self):
        for enabled in (False, True):
            req = {"reasoning_effort": "high", "experimental_speed_projection": enabled}
            self.assertEqual(resolve_vector_effort(req, True), req)
