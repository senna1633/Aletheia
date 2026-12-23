"""Strictly allow-listed, user-approved web search tools for Aletheia."""

import json
import os
import re
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_MAX_CALLS = 3
_MAX_QUERY_CHARS = 500
_MAX_RESULTS = 5


def parse_tool_calls(text):
    calls = []
    for match in _CALL.finditer(text):
        if len(calls) >= _MAX_CALLS:
            raise ValueError("assistant requested too many tool calls in one reply")
        if len(match.group(1)) > 8192:
            raise ValueError("tool-call payload is too large")
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise ValueError("tool-call payload is not valid JSON") from exc
        payloads = payload if isinstance(payload, list) else [payload]
        for item in payloads:
            if not isinstance(item, dict):
                raise ValueError("each tool call must be a JSON object")
            function = item.get("function")
            if isinstance(function, dict):
                name = function.get("name")
                arguments = function.get("arguments", {})
            else:
                name = item.get("name")
                arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("tool arguments are not valid JSON") from exc
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise ValueError("tool call requires a name and an arguments object")
            calls.append({"name": name, "arguments": arguments})
            if len(calls) > _MAX_CALLS:
                raise ValueError("assistant requested too many tool calls in one reply")
    return calls


def _web_search(arguments):
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("web_search requires a non-empty query")
    query = query.strip()
    if len(query) > _MAX_QUERY_CHARS:
        raise ValueError(f"search query cannot exceed {_MAX_QUERY_CHARS} characters")
    count = arguments.get("count", _MAX_RESULTS)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("web_search count must be an integer")
    if not 1 <= count <= _MAX_RESULTS:
        raise ValueError(f"web_search count must be between 1 and {_MAX_RESULTS}")

    api_key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not api_key:
        raise RuntimeError("set BRAVE_SEARCH_API_KEY before enabling web search")
    url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({
        "q": query,
        "count": count,
    })
    request = Request(url, headers={
        "Accept": "application/json",
        "X-Subscription-Token": api_key,
        "User-Agent": "Aletheia/1.0",
    })
    try:
        with urlopen(request, timeout=15) as response:
            result = json.load(response)
    except URLError as exc:
        raise RuntimeError(f"Brave Search request failed: {exc.reason}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Brave Search returned an unexpected response")
    web = result.get("web", {})
    if not isinstance(web, dict):
        raise RuntimeError("Brave Search returned an invalid web-results object")
    rows = web.get("results", [])
    if not isinstance(rows, list):
        raise RuntimeError("Brave Search returned an invalid results list")
    output = []
    for row in rows[:count]:
        if not isinstance(row, dict):
            raise RuntimeError("Brave Search returned an invalid result item")
        output.append({
            "title": str(row.get("title", ""))[:300],
            "url": str(row.get("url", ""))[:2000],
            "description": str(row.get("description", ""))[:800],
        })
    return {"query": query, "results": output}


def run_tool(name, arguments):
    if name != "web_search":
        raise ValueError(f"tool {name!r} is not allow-listed")
    return _web_search(arguments)
