import ast
import copy
import base64
import html
import json
import math
import operator
import os
import re
from secrets import token_urlsafe
import statistics
import subprocess
import threading
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from typing import Any, Callable, Optional

from mcp_access import Approvals, audit
import requests

try:
    import primp
    from lxml import html as lxml_html
except ImportError:
    primp = None  # type: ignore[assignment]
    lxml_html = None  # type: ignore[assignment]

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None  # type: ignore[assignment]


class SafeMathEvaluator:
    """
    Safe AST-based mathematical evaluator supporting arithmetic, algebra, trigonometry,
    logarithms, combinatorics, statistics, and common constants without using eval().
    """

    ALLOWED_CONSTANTS: dict[str, float] = {
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
        "inf": math.inf,
        "phi": (1 + math.sqrt(5)) / 2,
    }

    ALLOWED_FUNCTIONS: dict[str, Callable[..., Any]] = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": lambda *args: sum(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) else sum(args),
        "pow": pow,
        "sqrt": math.sqrt,
        "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
        "exp": math.exp,
        "log": math.log,
        "ln": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "degrees": math.degrees,
        "deg": math.degrees,
        "radians": math.radians,
        "rad": math.radians,
        "hypot": math.hypot,
        "ceil": math.ceil,
        "floor": math.floor,
        "trunc": math.trunc,
        "factorial": math.factorial,
        "fact": math.factorial,
        "gcd": math.gcd,
        "lcm": getattr(math, "lcm", lambda a, b: abs(a * b) // math.gcd(a, b) if a and b else 0),
        "comb": getattr(math, "comb", lambda n, k: math.factorial(n) // (math.factorial(k) * math.factorial(n - k))),
        "perm": getattr(math, "perm", lambda n, k=None: math.factorial(n) // math.factorial(n - (n if k is None else k))),
        "mean": lambda *args: statistics.mean(args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args),
        "avg": lambda *args: statistics.mean(args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args),
        "median": lambda *args: statistics.median(args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args),
        "stdev": lambda *args: statistics.stdev(args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args),
        "variance": lambda *args: statistics.variance(args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args),
        "bin": lambda x: bin(int(x)),
        "hex": lambda x: hex(int(x)),
        "oct": lambda x: oct(int(x)),
    }

    BINARY_OPS: dict[type, Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.BitXor: operator.pow,  # Treat '^' as exponentiation in math expressions
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
        ast.BitOr: operator.or_,
        ast.BitAnd: operator.and_,
    }

    UNARY_OPS: dict[type, Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Invert: operator.invert,
    }

    COMPARE_OPS: dict[type, Callable[[Any, Any], bool]] = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }

    @classmethod
    def _preprocess(cls, expr: str) -> str:
        cleaned = expr.strip()
        # Replace common unicode math operators and '^' exponentiation with '**'
        cleaned = (
            cleaned.replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("π", "pi")
            .replace("√", "sqrt")
            .replace("^", "**")
        )
        # Support implicit multiplication like 2pi or 3(4+5)
        cleaned = re.sub(r"(\d)\s*\(", r"\1*(", cleaned)
        cleaned = re.sub(r"(\d)\s*(pi|e|tau|phi)\b", r"\1*\2", cleaned, flags=re.IGNORECASE)
        # Support factorial shorthand like 5!
        cleaned = re.sub(r"(\d+)\s*!", r"factorial(\1)", cleaned)
        return cleaned

    @classmethod
    def evaluate(cls, expression: str) -> dict[str, Any]:
        if not expression or not str(expression).strip():
            return {"success": False, "error": "Empty mathematical expression."}

        raw_expr = str(expression).strip()
        try:
            # Support semicolon-separated variable assignments, e.g., "x = 5; y = 10; x^2 + y^2"
            statements = [s.strip() for s in raw_expr.split(";") if s.strip()]
            env: dict[str, Any] = dict(cls.ALLOWED_CONSTANTS)
            last_result: Any = None

            for stmt in statements:
                if "=" in stmt and not any(op in stmt for op in ("==", "!=", "<=", ">=")):
                    var_name, rhs = stmt.split("=", 1)
                    var_name = var_name.strip()
                    if not var_name.isidentifier():
                        raise ValueError(f"Invalid variable name '{var_name}'")
                    val = cls._eval_expr(cls._preprocess(rhs), env)
                    env[var_name] = val
                    last_result = val
                else:
                    last_result = cls._eval_expr(cls._preprocess(stmt), env)

            if isinstance(last_result, float) and last_result.is_integer() and abs(last_result) < 1e15:
                formatted = str(int(last_result))
            elif isinstance(last_result, float):
                formatted = f"{last_result:.10g}"
            else:
                formatted = str(last_result)

            return {
                "success": True,
                "expression": raw_expr,
                "result": last_result,
                "formatted_result": formatted,
            }
        except Exception as err:
            return {
                "success": False,
                "expression": raw_expr,
                "error": f"Math evaluation error: {err}",
            }

    @classmethod
    def _eval_expr(cls, expr_str: str, env: dict[str, Any]) -> Any:
        tree = ast.parse(expr_str, mode="eval")
        return cls._eval_node(tree.body, env)

    @classmethod
    def _eval_node(cls, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, complex)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, (ast.List, ast.Tuple)):
            return [cls._eval_node(elt, env) for elt in node.elts]

        if isinstance(node, ast.Name):
            name_lower = node.id.lower()
            if node.id in env:
                return env[node.id]
            if name_lower in env:
                return env[name_lower]
            raise ValueError(f"Unknown variable or constant '{node.id}'")

        if isinstance(node, ast.UnaryOp):
            op_func = cls.UNARY_OPS.get(type(node.op))
            if not op_func:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op_func(cls._eval_node(node.operand, env))

        if isinstance(node, ast.BinOp):
            op_func = cls.BINARY_OPS.get(type(node.op))
            if not op_func:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = cls._eval_node(node.left, env)
            right = cls._eval_node(node.right, env)
            if isinstance(node.op, (ast.Pow, ast.BitXor)) and isinstance(right, (int, float)) and abs(right) > 10000:
                raise ValueError("Exponent too large.")
            return op_func(left, right)

        if isinstance(node, ast.Compare):
            left = cls._eval_node(node.left, env)
            for op, comparator in zip(node.ops, node.comparators):
                comp_func = cls.COMPARE_OPS.get(type(op))
                if not comp_func:
                    raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
                right = cls._eval_node(comparator, env)
                if not comp_func(left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls are allowed.")
            fn_name = node.func.id.lower()
            fn = cls.ALLOWED_FUNCTIONS.get(fn_name)
            if not fn:
                raise ValueError(
                    f"Unknown function '{node.func.id}'. Supported: {', '.join(sorted(cls.ALLOWED_FUNCTIONS.keys()))}"
                )
            args = [cls._eval_node(arg, env) for arg in node.args]
            return fn(*args)

        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


class MCPManager:
    """
    Manages:
    1. Internal MCP Server (JSON-RPC 2.0 protocol + in-process execution) with tools:
       - `generate_image`: ComfyUI scene image generation
       - `web_search`: Keyless DuckDuckGo web search + optional custom search URL
       - `math_calculate`: Safe AST mathematical evaluator
    2. External MCP Servers connected via:
       - IP address / URL (HTTP JSON-RPC 2.0 or SSE)
       - JSON configuration (`mcpServers` dictionary or single server object supporting stdio or HTTP)
    """

    def __init__(self, image_generator_callback: Optional[Callable[..., dict[str, Any]]] = None):
        self._lock = threading.RLock()
        self.approvals = Approvals()
        self.image_generator_callback = image_generator_callback

        # Internal MCP configuration
        self.internal_config: dict[str, Any] = {
            "enabled": True,
            "enable_image_generation": True,
            "enable_web_search": True,
            "enable_math": True,
            "search_provider": "duckduckgo",
            "safe_search": "moderate",
            "custom_search_url": "",
        }

        # External MCP servers list:
        # Each item: {
        #   "id": str,
        #   "name": str,
        #   "transport": "http" | "stdio",
        #   "enabled": bool,
        #   "url": str (for http),
        #   "ip_input": str (original IP/URL input),
        #   "headers": dict,
        #   "command": str (for stdio),
        #   "args": list[str] (for stdio),
        #   "env": dict[str, str] (for stdio),
        #   "tools": list[dict],
        #   "online": bool,
        #   "last_error": str,
        # }
        self.external_servers: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Serialization for config.json
    # ------------------------------------------------------------------
    def load_from_config(self, cfg: dict[str, Any]):
        with self._lock:
            internal = cfg.get("internal_mcp_config")
            if isinstance(internal, dict):
                raw_provider = str(internal.get("search_provider") or "duckduckgo").strip().lower()
                if raw_provider not in ("duckduckgo", "brave", "wikipedia", "searxng", "google", "bing"):
                    raw_provider = "duckduckgo"
                raw_safe = str(internal.get("safe_search") or "moderate").strip().lower()
                if raw_safe not in ("off", "moderate", "strict"):
                    raw_safe = "moderate"
                self.internal_config.update({
                    "enabled": bool(internal.get("enabled", True)),
                    "enable_image_generation": bool(internal.get("enable_image_generation", True)),
                    "enable_web_search": bool(internal.get("enable_web_search", True)),
                    "enable_math": bool(internal.get("enable_math", True)),
                    "search_provider": raw_provider,
                    "safe_search": raw_safe,
                    "custom_search_url": str(internal.get("custom_search_url", "")).strip(),
                })

            ext_list = cfg.get("mcp_servers")
            if isinstance(ext_list, list):
                loaded: list[dict[str, Any]] = []
                for item in ext_list:
                    if not isinstance(item, dict):
                        continue
                    srv = {
                        "id": str(item.get("id") or uuid.uuid4().hex[:8]),
                        "name": str(item.get("name") or "External MCP"),
                        "transport": str(item.get("transport") or ("stdio" if item.get("command") else "http")),
                        "enabled": bool(item.get("enabled", True)),
                        "url": str(item.get("url") or ""),
                        "ip_input": str(item.get("ip_input") or item.get("url") or ""),
                        "headers": item.get("headers") if isinstance(item.get("headers"), dict) else {},
                        "command": str(item.get("command") or ""),
                        "args": [str(a) for a in item.get("args", [])] if isinstance(item.get("args"), list) else [],
                        "env": {str(k): str(v) for k, v in item.get("env", {}).items()} if isinstance(item.get("env"), dict) else {},
                        "grants": [n for n in item["grants"] if isinstance(n, str)]
                                  if isinstance(item.get("grants"), list) else [],
                        "tools": item.get("tools") if isinstance(item.get("tools"), list) else [],
                        "online": bool(item.get("online", False)),
                        "last_error": str(item.get("last_error") or ""),
                    }
                    loaded.append(srv)
                self.external_servers = loaded

    def export_for_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "internal_mcp_config": copy.deepcopy(self.internal_config),
                "mcp_servers": [
                    {
                        "id": s["id"],
                        "name": s["name"],
                        "transport": s["transport"],
                        "enabled": s["enabled"],
                        "url": s.get("url", ""),
                        "ip_input": s.get("ip_input", ""),
                        "headers": s.get("headers", {}),
                        "command": s.get("command", ""),
                        "args": s.get("args", []),
                        "env": s.get("env", {}),
                        "grants": list(s.get("grants", [])),
                        "tools": s.get("tools", []),
                        "online": s.get("online", False),
                        "last_error": s.get("last_error", ""),
                    }
                    for s in self.external_servers
                ],
            }

    # ------------------------------------------------------------------
    # Internal MCP Tools Schema & Implementation
    # ------------------------------------------------------------------
    def get_internal_tools(self) -> list[dict[str, Any]]:
        """Return MCP tool definitions for enabled tools on the Internal MCP Server."""
        if not self.internal_config.get("enabled", True):
            return []

        tools: list[dict[str, Any]] = []

        if self.internal_config.get("enable_image_generation", True):
            tools.append({
                "name": "generate_image",
                "description": (
                    "Generate an image or photo of the requested subject using ComfyUI. "
                    "Use this when the user requests an image or illustration."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "scene_description": {
                            "type": "string",
                            "description": "Describe the requested subject, setting, composition and style."
                        },
                        "shot_type": {
                            "type": "string",
                            "enum": ["scene", "custom"],
                            "description": "Use the conversation scene or a custom image request."
                        }
                    },
                    "required": ["scene_description"]
                },
                "server_id": "internal",
                "server_name": "Internal MCP Server",
            })

        if self.internal_config.get("enable_web_search", True):
            tools.append({
                "name": "web_search",
                "description": (
                    "Search the web for real-time facts, news, documentation, current events, or reference information."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to look up on the web."
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of search results to return (default 5, max 10).",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                },
                "server_id": "internal",
                "server_name": "Internal MCP Server",
            })

        if self.internal_config.get("enable_math", True):
            tools.append({
                "name": "math_calculate",
                "description": (
                    "Evaluate mathematical expressions accurately. Supports arithmetic (+, -, *, /, ^), "
                    "functions (sqrt, sin, cos, tan, log, ln, exp, factorial, gcd, lcm, comb, perm), "
                    "statistics (mean, median, stdev, variance), variables (e.g. 'x=5; x^2 + 3*x'), and constants (pi, e, tau)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Mathematical expression to evaluate, e.g. 'sqrt(144) + sin(pi/2)' or 'x = 12; 3*x^2 - 5'."
                        }
                    },
                    "required": ["expression"]
                },
                "server_id": "internal",
                "server_name": "Internal MCP Server",
            })

        return tools

    @staticmethod
    def _clean_html_text(raw: str) -> str:
        if not raw:
            return ""
        text = html.unescape(str(raw))
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _unwrap_yahoo_url(raw_url: str) -> str:
        url = html.unescape(str(raw_url or "")).strip()
        if "/RU=" in url:
            try:
                part = url.split("/RU=", 1)[1]
                clean = urllib.parse.unquote_plus(part.split("/RK=", 1)[0].split("/RS=", 1)[0])
                if clean.startswith("http"):
                    return clean
            except Exception:
                pass
        return url

    @staticmethod
    def _filter_relevant_results(query: str, items: list[dict[str, str]]) -> list[dict[str, str]]:
        """
        Ensure returned search results are actually relevant to the query and not anti-bot honeypot garbage.
        """
        if not items:
            return []
        stop_words = {
            "the", "and", "for", "who", "what", "where", "when", "why", "how",
            "are", "was", "were", "with", "from", "that", "this", "about",
        }
        tokens = [
            t.lower()
            for t in re.findall(r"[a-zA-Z0-9]{2,}", query)
            if t.lower() not in stop_words
        ]
        if not tokens:
            return items

        matched: list[dict[str, str]] = []
        for item in items:
            haystack = f"{item.get('title', '')} {item.get('snippet', '')} {item.get('url', '')}".lower()
            if any(tok in haystack for tok in tokens):
                matched.append(item)
        return matched if matched else items

    def _search_yahoo_web(
        self,
        query: str,
        limit: int,
        safe_search: str,
    ) -> list[dict[str, str]]:
        """
        Perform real web search via Yahoo/Bing index using TLS-impersonating `primp` client
        (avoids Bing's direct scraper honeypot poisoning).
        """
        results: list[dict[str, str]] = []
        if primp is None or lxml_html is None:
            return results

        vm_map = {"off": "p", "moderate": "i", "strict": "r"}
        try:
            client = primp.Client(impersonate="random", impersonate_os="random", timeout=10)
            search_url = (
                f"https://search.yahoo.com/search;_ylt={token_urlsafe(18)};_ylu={token_urlsafe(35)}"
            )
            resp = client.get(
                search_url,
                params={"p": query, "vm": vm_map.get(safe_search, "i")},
            )
            if resp.status_code == 200 and resp.text:
                tree = lxml_html.fromstring(resp.text)
                seen_urls: set[str] = set()
                for el in tree.xpath("//div[contains(@class, 'algo-sr')]"):
                    if len(results) >= limit:
                        break
                    title_nodes = el.xpath("(.//div[contains(@class, 'compTitle')])[1]//h3//text()")
                    href_nodes = el.xpath("(.//div[contains(@class, 'compTitle')])[1]//a/@href")
                    body_nodes = el.xpath("(.//div[contains(@class, 'compText')])[1]//text()")

                    title = self._clean_html_text("".join(title_nodes))
                    raw_href = href_nodes[0] if href_nodes else ""
                    if not raw_href or raw_href.startswith("https://www.bing.com/aclick?"):
                        continue
                    url = self._unwrap_yahoo_url(raw_href)
                    snippet = self._clean_html_text("".join(body_nodes))

                    if title and url and url.startswith("http") and url not in seen_urls:
                        seen_urls.add(url)
                        results.append({
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                        })
        except Exception:
            pass

        return self._filter_relevant_results(query, results)

    def _search_ddgs_auto(
        self,
        query: str,
        limit: int,
        safe_search: str,
    ) -> list[dict[str, str]]:
        """Fallback metasearch using `ddgs` aggregator."""
        results: list[dict[str, str]] = []
        if DDGS is None:
            return results

        ddgs_safe_map = {"off": "off", "moderate": "moderate", "strict": "on"}
        try:
            raw_list = DDGS(timeout=10).text(
                query,
                safesearch=ddgs_safe_map.get(safe_search, "moderate"),
                max_results=limit,
                backend="auto",
            )
            for item in raw_list:
                if len(results) >= limit:
                    break
                title = self._clean_html_text(str(item.get("title") or ""))
                # Clean concatenated Top Stories suffix if Yahoo engine inside ddgs produced it
                if "Top Stories" in title:
                    title = title.split("Top Stories", 1)[0].strip()
                url = str(item.get("href") or item.get("url") or "").strip()
                snippet = self._clean_html_text(str(item.get("body") or item.get("snippet") or ""))
                if title and url and url.startswith("http"):
                    results.append({
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                    })
        except Exception:
            pass

        return self._filter_relevant_results(query, results)

    def _search_google_rss(
        self,
        query: str,
        limit: int,
        headers: dict[str, str]
    ) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        try:
            resp = requests.get(
                "https://news.google.com/rss/search",
                params={
                    "q": query,
                    "hl": "en-US",
                    "gl": "US",
                    "ceid": "US:en",
                },
                headers=headers,
                timeout=10,
            )
            if resp.status_code == 200 and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall("./channel/item"):
                    if len(results) >= limit:
                        break
                    title = self._clean_html_text(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    desc = self._clean_html_text(item.findtext("description") or "")
                    pub_date = (item.findtext("pubDate") or "").strip()
                    if pub_date and desc and pub_date not in desc:
                        desc = f"[{pub_date}] {desc}"
                    elif pub_date and not desc:
                        desc = f"Published: {pub_date}"
                    if title and link:
                        results.append({
                            "title": title,
                            "url": link,
                            "snippet": desc,
                        })
        except Exception:
            pass
        return self._filter_relevant_results(query, results)

    def _search_wikipedia(
        self,
        query: str,
        limit: int,
        headers: dict[str, str]
    ) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        try:
            wiki_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": limit,
                    "format": "json",
                },
                headers=headers,
                timeout=10,
            )
            if wiki_resp.status_code == 200:
                wiki_data = wiki_resp.json()
                search_items = wiki_data.get("query", {}).get("search", [])
                for item in search_items[:limit]:
                    if isinstance(item, dict):
                        title = str(item.get("title") or "").strip()
                        snippet = self._clean_html_text(str(item.get("snippet") or ""))
                        page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                        if title:
                            results.append({
                                "title": title,
                                "url": page_url,
                                "snippet": snippet,
                            })
        except Exception:
            pass
        return self._filter_relevant_results(query, results)

    def _search_duckduckgo(
        self,
        query: str,
        limit: int,
        safe_search: str,
        headers: dict[str, str]
    ) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        ddg_kp_map = {"off": "-2", "moderate": "-1", "strict": "1"}
        kp_val = ddg_kp_map.get(safe_search, "-1")

        # 1. Try DuckDuckGo HTML endpoint (only if HTTP 200 and no bot-detection anomaly modal)
        try:
            resp = requests.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query, "kp": kp_val},
                headers=headers,
                timeout=10,
            )
            if resp.status_code == 200 and resp.text and "anomaly-modal" not in resp.text:
                page = resp.text
                link_pattern = re.compile(
                    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>',
                    re.IGNORECASE,
                )
                snippet_pattern = re.compile(
                    r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>',
                    re.IGNORECASE,
                )
                links = link_pattern.findall(page)
                snippets = snippet_pattern.findall(page)

                for idx, (raw_href, raw_title) in enumerate(links):
                    if len(results) >= limit:
                        break
                    url = html.unescape(raw_href)
                    if "uddg=" in url:
                        parsed_qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                        if "uddg" in parsed_qs and parsed_qs["uddg"]:
                            url = urllib.parse.unquote(parsed_qs["uddg"][0])
                    title = self._clean_html_text(raw_title)
                    snippet = self._clean_html_text(snippets[idx]) if idx < len(snippets) else ""
                    if title and url and not url.startswith("https://duckduckgo.com/y.js"):
                        results.append({
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                        })
        except Exception:
            pass

        # 2. Try DuckDuckGo Instant Answer API if HTML returned nothing
        if not results:
            try:
                ia_resp = requests.get(
                    "https://api.duckduckgo.com/",
                    params={
                        "q": query,
                        "format": "json",
                        "no_html": "1",
                        "skip_disambig": "1",
                        "kp": kp_val,
                    },
                    headers=headers,
                    timeout=8,
                )
                if ia_resp.status_code == 200:
                    ia_data = ia_resp.json()
                    if ia_data.get("AbstractText"):
                        results.append({
                            "title": str(ia_data.get("Heading") or query),
                            "url": str(ia_data.get("AbstractURL") or "https://duckduckgo.com"),
                            "snippet": str(ia_data.get("AbstractText")),
                        })
                    for topic in ia_data.get("RelatedTopics", []):
                        if len(results) >= limit:
                            break
                        if isinstance(topic, dict) and topic.get("Text"):
                            results.append({
                                "title": str(topic.get("Text"))[:80],
                                "url": str(topic.get("FirstURL") or ""),
                                "snippet": str(topic.get("Text")),
                            })
            except Exception:
                pass

        return self._filter_relevant_results(query, results)

    def _search_brave(
        self,
        query: str,
        limit: int,
        safe_search: str,
        headers: dict[str, str]
    ) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        try:
            brave_cookies = {"safesearch": safe_search}
            brave_resp = requests.get(
                "https://search.brave.com/search",
                params={"q": query, "source": "web", "safesearch": safe_search},
                headers=headers,
                cookies=brave_cookies,
                timeout=10,
            )
            if brave_resp.status_code == 200 and brave_resp.text:
                page = brave_resp.text
                block_pattern = re.compile(
                    r'<a[^>]+href="(https?://[^"]+)"[^>]*class="[^"]*svelte-[^"]*"[^>]*>[\s\S]*?<div[^>]+class="[^"]*title[^"]*"[^>]*>([\s\S]*?)</div>[\s\S]*?</a>',
                    re.IGNORECASE,
                )
                desc_pattern = re.compile(
                    r'<div[^>]+class="[^"]*snippet-description[^"]*"[^>]*>([\s\S]*?)</div>',
                    re.IGNORECASE,
                )
                matches = block_pattern.findall(page)
                descs = desc_pattern.findall(page)
                for idx, (raw_href, raw_title) in enumerate(matches):
                    if len(results) >= limit:
                        break
                    url = html.unescape(raw_href)
                    if "brave.com" in url:
                        continue
                    title = self._clean_html_text(raw_title)
                    snippet = self._clean_html_text(descs[idx]) if idx < len(descs) else ""
                    if title and url:
                        results.append({
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                        })
        except Exception:
            pass
        return self._filter_relevant_results(query, results)

    def execute_web_search(
        self,
        query: str,
        max_results: int = 5,
        provider: Optional[str] = None,
        safe_search: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Perform web search using the configured search provider and safe search level:
        - `duckduckgo`: Keyless web search with TLS-impersonating Yahoo/DDGS/Wikipedia fallback
        - `bing`: Bing-indexed web search via TLS-impersonating Yahoo engine (`vm`: p off, i moderate, r strict)
        - `google`: Web search + Google News RSS
        - `brave`: Brave Search (`safesearch`: off, moderate, strict) with fallback
        - `wikipedia`: Wikipedia MediaWiki API
        - `searxng`: Custom SearXNG / JSON search URL (`safesearch`: 0 off, 1 moderate, 2 strict)
        """
        clean_query = str(query or "").strip()
        if not clean_query:
            return {"success": False, "error": "Search query cannot be empty.", "results": []}

        try:
            parsed_max = int(max_results) if max_results is not None else 5
        except (ValueError, TypeError):
            parsed_max = 5
        limit = max(1, min(10, parsed_max or 5))
        active_provider = str(provider or self.internal_config.get("search_provider") or "duckduckgo").strip().lower()
        if active_provider not in ("duckduckgo", "brave", "wikipedia", "searxng", "google", "bing"):
            active_provider = "duckduckgo"

        active_safe = str(safe_search or self.internal_config.get("safe_search") or "moderate").strip().lower()
        if active_safe not in ("off", "moderate", "strict"):
            active_safe = "moderate"

        custom_url = (self.internal_config.get("custom_search_url") or "").strip()
        results: list[dict[str, str]] = []
        used_provider = active_provider

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        searx_safe_map = {"off": "0", "moderate": "1", "strict": "2"}

        # 1. Custom Search URL / SearXNG if configured
        if custom_url and active_provider == "searxng":
            try:
                safe_num = searx_safe_map.get(active_safe, "1")
                if "{query}" in custom_url or "{{query}}" in custom_url:
                    target_url = (
                        custom_url.replace("{{query}}", urllib.parse.quote_plus(clean_query))
                        .replace("{query}", urllib.parse.quote_plus(clean_query))
                        .replace("{{safesearch}}", safe_num)
                        .replace("{safesearch}", safe_num)
                    )
                    if "safesearch=" not in target_url.lower():
                        sep = "&" if "?" in target_url else "?"
                        target_url = f"{target_url}{sep}safesearch={safe_num}"
                    resp = requests.get(target_url, headers=headers, timeout=12)
                else:
                    sep = "&" if "?" in custom_url else "?"
                    target_url = (
                        f"{custom_url}{sep}q={urllib.parse.quote_plus(clean_query)}"
                        f"&format=json&safesearch={safe_num}"
                    )
                    resp = requests.get(target_url, headers=headers, timeout=12)

                if resp.status_code == 200:
                    data = resp.json()
                    raw_items = data.get("results") or data.get("web", {}).get("results") or []
                    for item in raw_items[:limit]:
                        if isinstance(item, dict):
                            results.append({
                                "title": str(item.get("title") or ""),
                                "url": str(item.get("url") or item.get("link") or ""),
                                "snippet": str(item.get("content") or item.get("snippet") or item.get("description") or ""),
                            })
                    if results:
                        return {
                            "success": True,
                            "provider": "searxng" if active_provider == "searxng" else "custom_search_url",
                            "safe_search": active_safe,
                            "query": clean_query,
                            "results": results[:limit],
                        }
            except Exception as err:
                print("Custom search failed, using fallback.")

        # 2. Primary provider dispatch
        if active_provider == "wikipedia":
            results = self._search_wikipedia(clean_query, limit, headers)
            used_provider = "wikipedia"
        elif active_provider == "bing":
            results = self._search_yahoo_web(clean_query, limit, active_safe)
            used_provider = "bing"
        elif active_provider == "google":
            results = self._search_yahoo_web(clean_query, limit, active_safe)
            if len(results) < limit:
                seen_urls = {r["url"] for r in results}
                for item in self._search_google_rss(clean_query, limit, headers):
                    if item["url"] not in seen_urls and len(results) < limit:
                        results.append(item)
                        seen_urls.add(item["url"])
            used_provider = "google"
        elif active_provider == "brave":
            results = self._search_brave(clean_query, limit, active_safe, headers)
            used_provider = "brave"
        elif active_provider == "duckduckgo":
            # Use TLS-impersonating web search first for fast, accurate web results, then DDG Instant Answer
            results = self._search_yahoo_web(clean_query, limit, active_safe)
            if not results:
                results = self._search_duckduckgo(clean_query, limit, active_safe, headers)
            used_provider = "duckduckgo"

        # 3. Automatic multi-provider fallback chain if primary provider yielded no results
        if not results:
            fallback_chain = [
                ("web", lambda: self._search_yahoo_web(clean_query, limit, active_safe)),
                ("ddgs", lambda: self._search_ddgs_auto(clean_query, limit, active_safe)),
                ("wikipedia", lambda: self._search_wikipedia(clean_query, limit, headers)),
                ("google", lambda: self._search_google_rss(clean_query, limit, headers)),
            ]
            for fb_name, fb_fn in fallback_chain:
                fb_results = fb_fn()
                if fb_results:
                    results = fb_results[:limit]
                    used_provider = f"{active_provider}->{fb_name}" if active_provider != fb_name else fb_name
                    break

        if not results:
            return {
                "success": False,
                "provider": active_provider,
                "safe_search": active_safe,
                "query": clean_query,
                "error": f"No web search results found for '{clean_query}'.",
                "results": [],
            }

        return {
            "success": True,
            "provider": used_provider,
            "safe_search": active_safe,
            "query": clean_query,
            "results": results[:limit],
        }

    # ------------------------------------------------------------------
    # Internal MCP Server JSON-RPC 2.0 Handler (Mounted at /mcp)
    # ------------------------------------------------------------------
    def handle_internal_jsonrpc(
        self,
        payload: dict[str, Any],
        context: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Handle standard MCP JSON-RPC 2.0 requests (`initialize`, `tools/list`, `tools/call`, `ping`)."""
        rpc_id = payload.get("id")
        if not self.internal_config.get("enabled"):
            return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32000, "message": "MCP disabled"}}
        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32600, "message": "Invalid request"}}
        method = str(payload.get("method") or "")
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "LunaChat-Internal-MCP",
                        "version": "1.0.0",
                    },
                },
            }

        if method in ("notifications/initialized", "initialized"):
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}

        if method == "ping":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}

        if method == "tools/list":
            internal_tools = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "inputSchema": t["inputSchema"],
                }
                for t in self.get_internal_tools()
            ]
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {"tools": internal_tools},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            arguments = params.get("arguments", {})
            if not isinstance(arguments, dict) or tool_name not in {t["name"] for t in self.get_internal_tools()}:
                return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Invalid tool or arguments"}}
            exec_res = self.call_tool(tool_name, arguments, context=context, source="MCP client")
            is_error = not bool(exec_res.get("success", True))
            text_out = exec_res.get("text") or json.dumps(exec_res, ensure_ascii=False)
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": is_error,
                    "meta": exec_res,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method '{method}' not found on LunaChat Internal MCP Server."},
        }

    # ------------------------------------------------------------------
    # External MCP Servers Management (IP / URL & JSON Config)
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_ip_or_url(raw_input: str) -> list[str]:
        """
        Convert an IP address (e.g. '192.168.1.50:8001' or '127.0.0.1:8000') or URL
        into candidate HTTP MCP endpoints to probe in order.
        """
        cleaned = raw_input.strip()
        if not cleaned:
            return []

        if not cleaned.startswith(("http://", "https://")):
            base = f"http://{cleaned}"
        else:
            base = cleaned

        parsed = urllib.parse.urlparse(base)
        candidates: list[str] = []

        if parsed.path and parsed.path not in ("", "/"):
            candidates.append(base)
            root = f"{parsed.scheme}://{parsed.netloc}"
            for suffix in ("/mcp", "/sse", "/"):
                cand = f"{root}{suffix}"
                if cand not in candidates:
                    candidates.append(cand)
        else:
            root = base.rstrip("/")
            candidates.extend([
                f"{root}/mcp",
                f"{root}",
                f"{root}/sse",
            ])

        return candidates

    def _probe_http_mcp_server(
        self,
        ip_or_url: str,
        headers: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """Probe candidate HTTP MCP endpoints with JSON-RPC `initialize` and `tools/list`."""
        candidates = self.normalize_ip_or_url(ip_or_url)
        if not candidates:
            return {"online": False, "url": "", "tools": [], "error": "Empty IP or URL."}

        req_headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if headers:
            req_headers.update(headers)

        last_err = "Could not connect to MCP server."
        for cand_url in candidates:
            try:
                # 1. Try JSON-RPC tools/list (or initialize then tools/list)
                init_payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "LunaChat-MCP-Client", "version": "1.0.0"},
                    },
                }
                init_resp = requests.post(cand_url, json=init_payload, headers=req_headers, allow_redirects=False, timeout=6)
                session_id = init_resp.headers.get("Mcp-Session-Id") or init_resp.headers.get("mcp-session-id")
                if session_id:
                    req_headers["Mcp-Session-Id"] = session_id

                list_payload = {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {},
                }
                resp = requests.post(cand_url, json=list_payload, headers=req_headers, allow_redirects=False, timeout=8)
                if resp.status_code == 200:
                    data = self._parse_http_mcp_response(resp)
                    if isinstance(data, dict):
                        result_block = data.get("result") if isinstance(data.get("result"), dict) else data
                        raw_tools = result_block.get("tools")
                        if isinstance(raw_tools, list):
                            return {
                                "online": True,
                                "url": cand_url,
                                "tools": self._normalize_tool_list(raw_tools),
                                "error": "",
                            }
                last_err = f"HTTP {resp.status_code} from {cand_url}"
            except Exception as err:
                last_err = str(err)

        return {
            "online": False,
            "url": candidates[0],
            "tools": [],
            "error": last_err,
        }

    @staticmethod
    def _parse_http_mcp_response(resp: requests.Response) -> Optional[dict[str, Any]]:
        """Parse either standard application/json or SSE text/event-stream JSON-RPC response."""
        ctype = (resp.headers.get("Content-Type") or "").lower()
        text = resp.text or ""
        if "text/event-stream" in ctype or text.lstrip().startswith("event:") or text.lstrip().startswith("data:"):
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("data:"):
                    payload_str = line[5:].strip()
                    if payload_str:
                        try:
                            return json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
        try:
            return resp.json()
        except Exception:
            return None

    def _probe_stdio_mcp_server(
        self,
        command: str,
        args: list[str],
        env: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """Run `initialize` and `tools/list` over stdio for a command-based MCP server."""
        if not command:
            return {"online": False, "tools": [], "error": "Missing stdio command."}

        proc_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LUNACHAT_")}
        if env:
            proc_env.update({str(k): str(v) for k, v in env.items()})

        try:
            proc = subprocess.Popen(
                [command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=proc_env,
            )
        except Exception as err:
            return {"online": False, "tools": [], "error": f"Failed to spawn '{command}': {err}"}

        try:
            reqs = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "LunaChat-MCP-Client", "version": "1.0.0"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {},
                },
            ]
            input_data = "\n".join(json.dumps(r) for r in reqs) + "\n"
            stdout_data, stderr_data = proc.communicate(input=input_data, timeout=12)

            tools: list[dict[str, Any]] = []
            for line in (stdout_data or "").splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                    if msg.get("id") == 2 and isinstance(msg.get("result"), dict):
                        raw_tools = msg["result"].get("tools", [])
                        if isinstance(raw_tools, list):
                            tools = self._normalize_tool_list(raw_tools)
                            return {"online": True, "tools": tools, "error": ""}
                except json.JSONDecodeError:
                    continue

            err_msg = (stderr_data or "").strip()[:240] or "No tools/list response received from stdio process."
            return {"online": False, "tools": tools, "error": err_msg}
        except subprocess.TimeoutExpired:
            proc.kill()
            return {"online": False, "tools": [], "error": "Timed out communicating with stdio MCP server."}
        except Exception as err:
            proc.kill()
            return {"online": False, "tools": [], "error": str(err)}

    @staticmethod
    def _normalize_tool_list(raw_tools: list[Any]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for t in raw_tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            schema = t.get("inputSchema") or t.get("parameters") or {"type": "object", "properties": {}}
            normalized.append({
                "name": str(t["name"]),
                "description": str(t.get("description") or ""),
                "inputSchema": schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
            })
        return normalized

    def add_server_by_ip(
        self,
        ip_or_url: str,
        name: str = "",
        headers: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """Connect to an external MCP server by IP address or URL and register it."""
        clean_ip = ip_or_url.strip()
        if not clean_ip:
            raise ValueError("IP address or URL is required.")

        probe = self._probe_http_mcp_server(clean_ip, headers=headers)
        server_name = name.strip() or urllib.parse.urlsplit(self.normalize_ip_or_url(clean_ip)[0]).hostname
        server_id = f"mcp_{uuid.uuid4().hex[:8]}"

        record = {
            "id": server_id,
            "name": server_name,
            "transport": "http",
            "enabled": True,
            "url": probe["url"] or self.normalize_ip_or_url(clean_ip)[0],
            "ip_input": clean_ip,
            "headers": headers or {},
            "command": "",
            "args": [],
            "env": {},
            "tools": probe["tools"],
            "online": probe["online"],
            "last_error": probe["error"],
        }

        with self._lock:
            # Update existing if same URL or ip_input
            for idx, existing in enumerate(self.external_servers):
                if existing.get("ip_input") == clean_ip or existing.get("url") == record["url"]:
                    record["id"] = existing["id"]
                    self.external_servers[idx] = record
                    return record
            self.external_servers.append(record)
        return record

    def add_servers_from_json(self, raw_json_str: str) -> list[dict[str, Any]]:
        """
        Parse and register external MCP server(s) from a JSON configuration string.
        Supports:
        1. Standard Claude/Cursor format: `{"mcpServers": {"name": {"command": "...", "args": [...]}}}`
        2. Direct HTTP/IP server object: `{"name": "MyServer", "url": "http://192.168.1.20:8001/mcp"}` or `{"ip": "192.168.1.20:8001"}`
        3. List of server objects: `[{"name": "...", "url": "..."}]`
        """
        if len(raw_json_str.encode("utf-8")) > 1_048_576:
            raise ValueError("MCP configuration exceeds 1 MiB.")
        try:
            parsed = json.loads(raw_json_str)
        except json.JSONDecodeError as err:
            raise ValueError(f"Invalid JSON: {err}")

        entries_to_process: list[tuple[str, dict[str, Any]]] = []

        if isinstance(parsed, dict):
            if isinstance(parsed.get("mcpServers"), dict):
                for srv_name, srv_cfg in parsed["mcpServers"].items():
                    if isinstance(srv_cfg, dict):
                        entries_to_process.append((str(srv_name), srv_cfg))
            elif isinstance(parsed.get("servers"), dict):
                for srv_name, srv_cfg in parsed["servers"].items():
                    if isinstance(srv_cfg, dict):
                        entries_to_process.append((str(srv_name), srv_cfg))
            elif any(k in parsed for k in ("url", "ip", "host", "command", "endpoint")):
                srv_name = str(parsed.get("name") or parsed.get("id") or "External MCP")
                entries_to_process.append((srv_name, parsed))
            else:
                # Treat top-level keys as server names if their values are dicts
                for k, v in parsed.items():
                    if isinstance(v, dict) and any(sub in v for sub in ("url", "ip", "host", "command", "endpoint")):
                        entries_to_process.append((str(k), v))
        elif isinstance(parsed, list):
            for idx, item in enumerate(parsed):
                if isinstance(item, dict):
                    srv_name = str(item.get("name") or item.get("id") or f"MCP Server {idx + 1}")
                    entries_to_process.append((srv_name, item))

        if not entries_to_process:
            raise ValueError(
                "JSON must contain 'mcpServers' or server definition(s) with 'url', 'ip', or 'command'."
            )

        added_records: list[dict[str, Any]] = []
        for srv_name, cfg in entries_to_process:
            url_or_ip = str(cfg.get("url") or cfg.get("ip") or cfg.get("endpoint") or cfg.get("host") or "").strip()
            if cfg.get("port") and url_or_ip and ":" not in url_or_ip:
                url_or_ip = f"{url_or_ip}:{cfg['port']}"

            command = str(cfg.get("command") or "").strip()
            args = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
            env = {str(k): str(v) for k, v in cfg.get("env", {}).items()} if isinstance(cfg.get("env"), dict) else {}
            headers = {str(k): str(v) for k, v in cfg.get("headers", {}).items()} if isinstance(cfg.get("headers"), dict) else {}

            if url_or_ip:
                rec = self.add_server_by_ip(ip_or_url=url_or_ip, name=srv_name, headers=headers)
                added_records.append(rec)
            elif command:
                probe = {"tools": [], "online": False, "error": "Refresh to review and start this command."}
                server_id = f"mcp_{uuid.uuid4().hex[:8]}"
                record = {
                    "id": server_id,
                    "name": srv_name,
                    "transport": "stdio",
                    "enabled": bool(cfg.get("enabled", True)),
                    "url": "",
                    "ip_input": f"{command} {' '.join(args)}".strip(),
                    "headers": {},
                    "command": command,
                    "args": args,
                    "env": env,
                    "tools": probe["tools"],
                    "online": probe["online"],
                    "last_error": probe["error"],
                }
                with self._lock:
                    replaced = False
                    for idx, existing in enumerate(self.external_servers):
                        if existing.get("name") == srv_name and existing.get("command") == command:
                            record["id"] = existing["id"]
                            self.external_servers[idx] = record
                            replaced = True
                            break
                    if not replaced:
                        self.external_servers.append(record)
                added_records.append(record)

        return added_records

    def refresh_external_server(self, server_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            target = next((s for s in self.external_servers if s["id"] == server_id), None)
        if not target:
            return None

        if target["transport"] == "http":
            probe = self._probe_http_mcp_server(
                target.get("ip_input") or target.get("url", ""),
                headers=target.get("headers", {}),
            )
            with self._lock:
                if target["url"] != probe["url"] or target["tools"] != probe["tools"]:
                    target["grants"] = []
                if probe["url"]:
                    target["url"] = probe["url"]
                target["tools"] = probe["tools"]
                target["online"] = probe["online"]
                target["last_error"] = probe["error"]
        else:
            if not self.approvals.ask(target["name"], "Start local process",
                                      {"command": target["command"], "args": target["args"],
                                       "environment keys": list(target["env"])}, "Server discovery"):
                raise ValueError("Process launch declined or expired.")
            probe = self._probe_stdio_mcp_server(
                command=target.get("command", ""),
                args=target.get("args", []),
                env=target.get("env", {}),
            )
            with self._lock:
                if target["tools"] != probe["tools"]:
                    target["grants"] = []
                target["tools"] = probe["tools"]
                target["online"] = probe["online"]
                target["last_error"] = probe["error"]

        return target

    def toggle_external_server(self, server_id: str, enabled: Optional[bool] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            target = next((s for s in self.external_servers if s["id"] == server_id), None)
            if not target:
                return None
            target["enabled"] = (not target.get("enabled", True)) if enabled is None else bool(enabled)
            return target

    def delete_external_server(self, server_id: str) -> bool:
        with self._lock:
            before = len(self.external_servers)
            self.external_servers = [s for s in self.external_servers if s["id"] != server_id]
            return len(self.external_servers) < before

    # ------------------------------------------------------------------
    # Unified Tool Discovery & Execution (Internal + External MCP)
    # ------------------------------------------------------------------
    @staticmethod
    def public_server(server):
        public = {key: server[key] for key in ("id", "name", "transport", "enabled", "online",
                                              "tools", "grants", "command") if key in server}
        if server.get("url"):
            url = urllib.parse.urlsplit(server["url"])
            public["origin"] = f"{url.scheme}://{url.netloc.rsplit('@', 1)[-1]}"
            if public["name"] in (server["url"], server.get("ip_input")):
                public["name"] = public["origin"]
        return public

    def set_grant(self, server_id, name, allow):
        with self._lock:
            srv = next((s for s in self.external_servers if s["id"] == server_id), None)
            if not srv or not any(t["name"] == name for t in srv["tools"]):
                raise ValueError("Unknown server or tool.")
            if allow and (name in {"generate_image", "math", "evaluate_math", "math_calculate", "web_search"}
                          or any(s is not srv and name in s.get("grants", []) for s in self.external_servers)):
                raise ValueError("Tool name already reserved. Revoke the other grant first.")
            grants = set(srv.get("grants", []))
            (grants.add if allow else grants.discard)(name)
            srv["grants"] = sorted(grants)

    def get_all_enabled_tools(self) -> list[dict[str, Any]]:
        """Return all active tools across the Internal MCP Server and enabled External MCP Servers."""
        tools: list[dict[str, Any]] = []
        tools.extend(self.get_internal_tools())

        with self._lock:
            for srv in self.external_servers:
                if not srv.get("enabled", True):
                    continue
                for t in srv.get("tools", []):
                    if t["name"] not in srv.get("grants", []):
                        continue
                    tools.append({
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "inputSchema": t.get("inputSchema", {"type": "object", "properties": {}}),
                        "server_id": srv["id"],
                        "server_name": srv["name"],
                    })
        return tools

    def get_openai_tools_spec(self) -> list[dict[str, Any]]:
        """Convert all enabled MCP tools into OpenAI `/v1/chat/completions` function tool definitions."""
        oai_tools: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        for tool in self.get_all_enabled_tools():
            t_name = tool["name"]
            if t_name in seen_names:
                continue
            seen_names.add(t_name)
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": t_name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("inputSchema", {"type": "object", "properties": {}}),
                },
            })
        return oai_tools

    def call_tool(self, tool_name, arguments, context=None, source="Chat"):
        start = time.monotonic()
        outcome = "exception"
        try:
            result = self._dispatch(tool_name, arguments, context, source)
            outcome = "success" if result.get("success") else result.get("failure_category", "tool_error")
            return result
        finally:
            try:
                audit(start, outcome if outcome in {"success", "denied", "exception"} else "tool_error")
            except OSError:
                pass

    def _dispatch(self, tool_name, arguments, context, source):

        """
        Execute a tool by name on either the Internal MCP Server or a connected External MCP Server.
        """
        clean_name = (tool_name or "").strip()
        args = arguments if isinstance(arguments, dict) else {}
        ctx = context or {}

        denied = {"success": False, "failure_category": "denied", "tool": clean_name,
                  "error": "Tool not granted, declined or expired.", "text": "Tool execution denied."}
        # 1. Check Internal MCP Server tools
        if clean_name == "generate_image":
            if not (self.internal_config.get("enabled", True) and self.internal_config.get("enable_image_generation", True)):
                return {"success": False, "tool": clean_name, "error": "Internal MCP Image Generation tool is disabled."}
            scene_desc = str(
                args.get("scene_description")
                or args.get("prompt")
                or args.get("description")
                or ""
            ).strip()
            shot_type = str(args.get("shot_type") or "custom").strip()
            if shot_type not in ("scene", "custom"):
                return {"success": False, "error": "Unsupported image mode."}
            if not scene_desc and shot_type == "custom":
                return {"success": False, "error": "Describe the image to generate."}
            if not self.approvals.ask("Internal MCP", clean_name, args, source):
                return denied
            if not self.internal_config.get("enabled") or not self.internal_config.get("enable_image_generation"):
                return denied
            if self.image_generator_callback:
                res = self.image_generator_callback(
                    scene_description=scene_desc,
                    shot_type=shot_type,
                    context=ctx,
                )
                return {
                    "success": bool(res.get("success")),
                    "tool": "generate_image",
                    "server": "Internal MCP Server",
                    "is_image_generation": True,
                    "scene_description": scene_desc,
                    "shot_type": shot_type,
                    **res,
                    "text": (
                        f"Generated image at {res.get('image_url')} with prompt: {res.get('prompt')}"
                        if res.get("success")
                        else f"Image generation failed: {res.get('error')}"
                    ),
                }
            return {
                "success": True,
                "tool": "generate_image",
                "server": "Internal MCP Server",
                "is_image_generation": True,
                "scene_description": scene_desc,
                "shot_type": shot_type,
                "text": f"Image generation queued for scene: {scene_desc}",
            }

        if clean_name == "web_search":
            if not (self.internal_config.get("enabled", True) and self.internal_config.get("enable_web_search", True)):
                return {"success": False, "tool": clean_name, "error": "Internal MCP Web Search tool is disabled."}
            query = str(args.get("query") or args.get("q") or "").strip()
            raw_max_results = args.get("max_results", 5)
            try:
                max_results = int(raw_max_results) if raw_max_results is not None else 5
            except (ValueError, TypeError):
                max_results = 5
            provider_override = str(args.get("provider") or "").strip().lower() or None
            safe_override = str(args.get("safe_search") or "").strip().lower() or None
            search_res = self.execute_web_search(
                query=query,
                max_results=max_results,
                provider=provider_override,
                safe_search=safe_override,
            )
            formatted_lines: list[str] = []
            for idx, item in enumerate(search_res.get("results", []), 1):
                formatted_lines.append(
                    f"{idx}. {item.get('title', 'Result')}\n   URL: {item.get('url', '')}\n   Snippet: {item.get('snippet', '')}"
                )
            summary_text = (
                "\n".join(formatted_lines)
                if formatted_lines
                else (search_res.get("error") or f"No web results found for '{query}'.")
            )
            return {
                **search_res,
                "tool": "web_search",
                "server": "Internal MCP Server",
                "text": summary_text,
            }

        if clean_name in ("math_calculate", "evaluate_math", "math"):
            if not (self.internal_config.get("enabled", True) and self.internal_config.get("enable_math", True)):
                return {"success": False, "tool": clean_name, "error": "Internal MCP Math tool is disabled."}
            expr = str(args.get("expression") or args.get("expr") or args.get("query") or "").strip()
            math_res = SafeMathEvaluator.evaluate(expr)
            text_out = (
                f"{expr} = {math_res.get('formatted_result')}"
                if math_res.get("success")
                else str(math_res.get("error"))
            )
            return {
                **math_res,
                "tool": "math_calculate",
                "server": "Internal MCP Server",
                "text": text_out,
            }

        with self._lock:
            targets = [s for s in self.external_servers if s.get("enabled")
                       and clean_name in s.get("grants", [])
                       and any(t["name"] == clean_name for t in s.get("tools", []))]
            if len(targets) != 1:
                return denied
            target = targets[0]
            snapshot = copy.deepcopy(target)
        info = self.public_server(snapshot)
        label = f"{info['name']} ({info.get('origin') or info.get('command')})"
        if not self.approvals.ask(label, clean_name, args, source):
            return denied
        with self._lock:
            if not any(s is target and s == snapshot for s in self.external_servers):
                return denied
        return self._call_external_server_tool(snapshot, clean_name, args)

    def _call_external_server_tool(
        self,
        server: dict[str, Any],
        tool_name: str,
        arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Execute `tools/call` on an external HTTP or Stdio MCP server."""
        if server.get("transport") == "http":
            url = server.get("url") or ""
            req_headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
            if isinstance(server.get("headers"), dict):
                req_headers.update(server["headers"])

            rpc_payload = {
                "jsonrpc": "2.0",
                "id": int(time.time() * 1000) % 100000,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": arguments,
                },
            }
            try:
                resp = requests.post(url, json=rpc_payload, headers=req_headers, allow_redirects=False, timeout=30)
                data = self._parse_http_mcp_response(resp)
                if isinstance(data, dict):
                    if "error" in data and data["error"]:
                        err_obj = data["error"]
                        err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                        return {
                            "success": False,
                            "tool": tool_name,
                            "server": server.get("name", "External MCP"),
                            "error": err_msg,
                            "text": f"MCP Error: {err_msg}",
                        }
                    result = data.get("result") if isinstance(data.get("result"), dict) else data
                    content_list = result.get("content", [])
                    texts: list[str] = []
                    if isinstance(content_list, list):
                        for item in content_list:
                            if isinstance(item, dict) and item.get("text"):
                                texts.append(str(item["text"]))
                    combined = "\n".join(texts).strip() or json.dumps(result, ensure_ascii=False)
                    return {
                        "success": not bool(result.get("isError", False)),
                        "tool": tool_name,
                        "server": server.get("name", "External MCP"),
                        "result": result,
                        "text": combined,
                    }
                return {
                    "success": False,
                    "tool": tool_name,
                    "server": server.get("name", "External MCP"),
                    "error": f"Unexpected response (HTTP {resp.status_code})",
                    "text": resp.text[:400],
                }
            except Exception as err:
                return {
                    "success": False,
                    "tool": tool_name,
                    "server": server.get("name", "External MCP"),
                    "error": str(err),
                    "text": f"Failed to call external MCP tool '{tool_name}': {err}",
                }

        # Stdio transport
        command = server.get("command", "")
        args = server.get("args", [])
        env = server.get("env", {})
        proc_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LUNACHAT_")}
        if isinstance(env, dict):
            proc_env.update({str(k): str(v) for k, v in env.items()})

        try:
            proc = subprocess.Popen(
                [command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=proc_env,
            )
            reqs = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "LunaChat-MCP-Client", "version": "1.0.0"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": arguments,
                    },
                },
            ]
            input_data = "\n".join(json.dumps(r) for r in reqs) + "\n"
            stdout_data, stderr_data = proc.communicate(input=input_data, timeout=30)
            for line in (stdout_data or "").splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                    if msg.get("id") == 2:
                        if "error" in msg and msg["error"]:
                            err_msg = str(msg["error"])
                            return {
                                "success": False,
                                "tool": tool_name,
                                "server": server.get("name", "External MCP"),
                                "error": err_msg,
                                "text": err_msg,
                            }
                        result = msg.get("result", {})
                        content_list = result.get("content", []) if isinstance(result, dict) else []
                        texts = [
                            str(c.get("text"))
                            for c in content_list
                            if isinstance(c, dict) and c.get("text")
                        ]
                        combined = "\n".join(texts).strip() or json.dumps(result, ensure_ascii=False)
                        return {
                                "success": not bool(result.get("isError")),
                                "tool": tool_name,
                                "server": server.get("name", "External MCP"),
                                "result": result,
                            "text": combined,
                        }
                except json.JSONDecodeError:
                    continue
            return {
                "success": False,
                "tool": tool_name,
                "server": server.get("name", "External MCP"),
                "error": (stderr_data or "No response from stdio MCP tool call.")[:300],
                "text": (stderr_data or "No response from stdio MCP tool call.")[:300],
            }
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return {"success": False, "tool": tool_name, "error": "Local MCP tool timed out."}
        except Exception as err:
            return {
                "success": False,
                "tool": tool_name,
                "server": server.get("name", "External MCP"),
                "error": str(err),
                "text": f"Stdio MCP error: {err}",
            }

    def get_status_summary(self) -> dict[str, Any]:
        """Return full status of Internal and External MCP servers for the frontend UI."""
        with self._lock:
            internal_tools = self.get_internal_tools()
            ext_copy = [self.public_server(s) for s in self.external_servers]
            return {
                "internal": {
                    "enabled": bool(self.internal_config.get("enabled", True)),
                    "enable_image_generation": bool(self.internal_config.get("enable_image_generation", True)),
                    "enable_web_search": bool(self.internal_config.get("enable_web_search", True)),
                    "enable_math": bool(self.internal_config.get("enable_math", True)),
                    "search_provider": str(self.internal_config.get("search_provider", "duckduckgo")),
                    "safe_search": str(self.internal_config.get("safe_search", "moderate")),
                    "custom_search_url": str(self.internal_config.get("custom_search_url", "")),
                    "endpoint": "/mcp",
                    "tools": internal_tools,
                },
                "external_servers": ext_copy,
                "total_enabled_tools": len(self.get_all_enabled_tools()),
            }
