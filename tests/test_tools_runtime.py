import unittest

from tools.runtime import parse_tool_calls, run_tool


class ToolRuntimeTests(unittest.TestCase):
    def test_parses_allowlisted_call(self):
        calls = parse_tool_calls(
            '<tool_call>{"name":"web_search","arguments":'
            '{"query":"actueel nieuws","count":2}}</tool_call>'
        )
        self.assertEqual(
            calls,
            [{"name": "web_search", "arguments": {
                "query": "actueel nieuws", "count": 2,
            }}],
        )

    def test_parses_openai_function_shape(self):
        calls = parse_tool_calls(
            '<tool_call>{"function":{"name":"web_search",'
            '"arguments":"{\\"query\\":\\"Nederland\\",\\"count\\":1}"}}</tool_call>'
        )
        self.assertEqual(calls[0]["arguments"], {"query": "Nederland", "count": 1})

    def test_rejects_malformed_and_excess_calls(self):
        with self.assertRaises(ValueError):
            parse_tool_calls("<tool_call>{broken}</tool_call>")
        request = '<tool_call>{"name":"web_search","arguments":{}}</tool_call>'
        with self.assertRaises(ValueError):
            parse_tool_calls(request * 4)

    def test_rejects_unallowlisted_tools(self):
        with self.assertRaisesRegex(ValueError, "not allow-listed"):
            run_tool("shell", {})

    def test_validates_search_before_network_access(self):
        with self.assertRaisesRegex(ValueError, "non-empty query"):
            run_tool("web_search", {"query": " "})
        with self.assertRaisesRegex(ValueError, "between 1 and 5"):
            run_tool("web_search", {"query": "news", "count": 6})


if __name__ == "__main__":
    unittest.main()
