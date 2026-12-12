"""Generic Programmatic Tool Calling (PTC) runtime over Node.js TypeScript."""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PTC_TOOL_NAME = "execute_ptc"
DEFAULT_PTC_TIMEOUT = 120
DEFAULT_MAX_OUTPUT_CHARS = 16000


PTC_TOOL_DEFINITION: dict = {
    "type": "function",
    "function": {
        "name": PTC_TOOL_NAME,
        "description": (
            "在受控运行环境中执行一段 TypeScript 程序（Programmatic Tool Calling）。"
            "程序可通过全局 async 对象 `tools.<工具名>(参数)` 或 `callTool(工具名, 参数)` 组织多个工具调用、"
            "执行循环、筛选与汇总，并通过 `console.log(...)` 仅将必要的精简结果返回模型。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "要执行的 TypeScript 代码正文（运行在 async 函数体内，可直接使用 await）。"
                        "使用 `await tools.<toolName>(args)` 调用业务工具，并用 `console.log(...)` 输出最终摘要。"
                    ),
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}


def _schema_to_ts_type(schema: dict) -> str:
    if not isinstance(schema, dict):
        return "any"
    if "enum" in schema and isinstance(schema["enum"], list):
        return " | ".join(json.dumps(v, ensure_ascii=False) for v in schema["enum"])
    kind = schema.get("type")
    if kind == "string":
        return "string"
    if kind in ("integer", "number"):
        return "number"
    if kind == "boolean":
        return "boolean"
    if kind == "array":
        item_type = _schema_to_ts_type(schema.get("items", {}))
        return f"Array<{item_type}>"
    if kind == "object":
        props = schema.get("properties") or {}
        if not props:
            return "Record<string, never>"
        required = set(schema.get("required") or [])
        fields = []
        for key, prop_schema in props.items():
            opt = "" if key in required else "?"
            fields.append(f"{key}{opt}: {_schema_to_ts_type(prop_schema)}")
        return "{ " + "; ".join(fields) + " }"
    return "any"


def generate_ts_declarations(tool_definitions: list[dict]) -> str:
    """Auto-generate TypeScript declarations from any OpenAI-format tool definitions."""
    lines = [
        "declare function callTool<T = any>(name: string, args?: Record<string, unknown>): Promise<T>;",
        "declare const tools: {",
    ]
    for item in tool_definitions:
        fn = item.get("function") or {}
        name = fn.get("name")
        if not name or name == PTC_TOOL_NAME:
            continue
        desc = (fn.get("description") or "").replace("\n", " ").strip()
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        required = params.get("required") or []
        ts_arg_type = _schema_to_ts_type(params)
        arg_sig = f"args: {ts_arg_type}" if required else f"args?: {ts_arg_type}"
        if desc:
            lines.append(f"  /** {desc} */")
        lines.append(f"  {name}({arg_sig}): Promise<any>;")
    lines.append("};")
    return "\n".join(lines)


def build_ptc_system_prompt(tool_definitions: list[dict]) -> str:
    """Build generic PTC mode instructions and auto-generated TypeScript tool API."""
    declarations = generate_ts_declarations(tool_definitions)
    return (
        "\n\n【PTC 程序化工具调用模式】\n"
        "当前运行在 PTC（Programmatic Tool Calling）模式。你只能调用唯一工具 `execute_ptc`，"
        "通过编写 TypeScript 程序在执行环境中调用业务工具，完成循环、筛选、聚合和格式化，再将精简结果通过 `console.log(...)` 返回。\n"
        "使用规则：\n"
        "1. 在单次 `execute_ptc` 调用中组织所需的全部业务工具调用（例如循环遍历多个对象依次调用同一单类工具），避免为探测字段重复执行同一批量调用。\n"
        "2. 业务工具的完整报告与明细由工具内部自动保存；你的 TypeScript 程序应直接按工具说明提取回答所需字段（剔除 `audit_samples`、`coordinates_sample` 等大数组明细），并通过 `console.log(JSON.stringify(...))` 输出精简摘要。\n"
        "3. 代码运行在 async 函数体内，可直接使用 `await tools.<工具名>(参数)`，无需 import；只使用标准 ECMAScript/TypeScript 语法，避免依赖第三方 npm 包。\n"
        "4. 所有可用业务工具的 TypeScript 声明如下：\n"
        "```ts\n"
        f"{declarations}\n"
        "```"
    )


def _node_binary() -> str:
    node = os.environ.get("PTC_NODE_BIN") or shutil.which("node")
    if not node:
        raise RuntimeError("未找到 Node.js 运行时（node），无法执行 PTC TypeScript 程序。")
    return node


def _build_runtime_script(user_code: str, port: int, token: str, tool_names: list[str]) -> str:
    tool_entries = ",\n".join(
        f"  {json.dumps(name)}: (args: Record<string, unknown> = {{}}) => callTool({json.dumps(name)}, args)"
        for name in tool_names
    )
    return (
        f"const __PTC_URL = 'http://127.0.0.1:{port}/call';\n"
        f"const __PTC_TOKEN = {json.dumps(token)};\n"
        "async function callTool<T = any>(name: string, args: Record<string, unknown> = {}): Promise<T> {\n"
        "  const res = await fetch(__PTC_URL, {\n"
        "    method: 'POST',\n"
        "    headers: {\n"
        "      'Content-Type': 'application/json',\n"
        "      'Authorization': 'Bearer ' + __PTC_TOKEN,\n"
        "    },\n"
        "    body: JSON.stringify({ name, arguments: args ?? {} }),\n"
        "  });\n"
        "  const data: any = await res.json();\n"
        "  if (!res.ok || !data.ok) {\n"
        "    throw new Error(data.error || ('Tool call failed: ' + name));\n"
        "  }\n"
        "  return data.result as T;\n"
        "}\n"
        "const tools: Record<string, (args?: Record<string, unknown>) => Promise<any>> = {\n"
        f"{tool_entries}\n"
        "};\n"
        "(async () => {\n"
        f"{user_code}\n"
        "})().catch((err: any) => {\n"
        "  const msg = err && err.stack ? err.stack : String(err);\n"
        "  console.error(msg);\n"
        "  process.exitCode = 1;\n"
        "});\n"
    )


def run_ptc_program(
    code: str,
    *,
    tool_definitions: list[dict],
    execute_fn: Callable[[str, dict], dict],
    timeout_seconds: int = DEFAULT_PTC_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """Execute a TypeScript PTC program with a local HTTP bridge to Python tools."""
    if not isinstance(code, str) or not code.strip():
        return {
            "status": "failed",
            "error": "PTC 代码不能为空。",
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "inner_calls": [],
            "duration_ms": 0,
        }

    node_bin = _node_binary()
    token = secrets.token_hex(16)
    tool_names = [
        item["function"]["name"]
        for item in tool_definitions
        if isinstance(item, dict) and item.get("function", {}).get("name") not in (None, PTC_TOOL_NAME)
    ]
    inner_calls: list[dict] = []
    call_lock = threading.Lock()
    call_seq = 0

    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            nonlocal call_seq
            if self.path != "/call":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            if self.headers.get("Authorization") != f"Bearer {token}":
                self._send_json(403, {"ok": False, "error": "Unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                name = req.get("name")
                arguments = req.get("arguments")
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    self._send_json(400, {"ok": False, "error": "Invalid tool call payload"})
                    return
                with call_lock:
                    call_seq += 1
                    cid = f"ptc-call-{call_seq}"
                result = execute_fn(name, arguments)
                record = {
                    "id": cid,
                    "name": name,
                    "arguments": arguments,
                    "status": result.get("status", "completed"),
                    **({"error": result["error"]} if result.get("error") else {}),
                }
                with call_lock:
                    inner_calls.append(record)
                if result.get("status") == "failed":
                    self._send_json(200, {"ok": False, "error": result.get("error", "Tool failed")})
                else:
                    self._send_json(200, {"ok": True, "result": result})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), BridgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    started = time.monotonic()
    script_path: Path | None = None
    try:
        script_source = _build_runtime_script(code, port, token, tool_names)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".ts", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(script_source)
            script_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [node_bin, "--no-warnings", "--experimental-strip-types", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            exit_code = int(proc.returncode)
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            stderr = (stderr + f"\nPTC 执行超时（>{timeout_seconds}s）。").strip()
            exit_code = 124
            timed_out = True

        duration_ms = round((time.monotonic() - started) * 1000)
        truncated = False
        if len(stdout) > max_output_chars:
            stdout = stdout[:max_output_chars] + f"\n... [输出已截断，原始长度 {len(stdout)} 字符]"
            truncated = True
        if len(stderr) > 4000:
            stderr = stderr[:4000] + "\n... [错误输出已截断]"

        status = "completed" if exit_code == 0 and not timed_out else "failed"
        payload: dict = {
            "status": status,
            "exit_code": exit_code,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "truncated": truncated,
            "duration_ms": duration_ms,
            "business_tool_calls_count": len(inner_calls),
            "inner_calls": inner_calls,
        }
        if status == "failed":
            payload["error"] = stderr.strip() or f"PTC 程序以退出码 {exit_code} 结束。"
        return payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if script_path is not None:
            script_path.unlink(missing_ok=True)
