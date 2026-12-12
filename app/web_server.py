#!/usr/bin/env python3
"""Small HTTP interface for the existing MovieLens agent and its artifacts."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent import MovieLensAgent, conversation_history
from kg import GraphError, build_graph
from kg_tools import ToolError, graph_neighbors, graph_status
from versions import RUNTIME, STORE, Selection, VersionError
from workspace import artifacts, overview, public_artifacts

APP_DIR = Path(__file__).resolve().parent
WEB = Path(os.environ.get("WEB_DIR", str(APP_DIR.parent / "frontend" / "dist")))
if not WEB.is_dir():
    WEB = APP_DIR.parent / "frontend" / "dist"
SESSIONS = RUNTIME / "sessions"
SESSIONS.mkdir(parents=True, exist_ok=True)
POOL = ThreadPoolExecutor(max_workers=3)
LOCK = threading.RLock()
JOBS: dict[str, dict] = {}
JOB_CONDS: dict[str, threading.Condition] = {}
SESSION_ID = re.compile(r"^[0-9a-f]{32}$")


def job_condition(job_id: str) -> threading.Condition:
    return JOB_CONDS.setdefault(job_id, threading.Condition(LOCK))


def job_notify(job_id: str) -> None:
    job = JOBS.get(job_id)
    if job is not None:
        job["seq"] = job.get("seq", 0) + 1
    cond = JOB_CONDS.get(job_id)
    if cond is not None:
        cond.notify_all()


def job_snapshot(job_id: str) -> tuple[int, str, dict] | None:
    job = JOBS.get(job_id)
    if not job:
        return None
    snap = dict(job)
    if snap.get("state") == "running":
        snap["stage"] = current_stage(snap)
    if "thinking_steps" in snap:
        snap["thinking_steps"] = [
            {k: (list(v) if k == "calls" else v) for k, v in step.items() if not k.startswith("_")}
            for step in snap["thinking_steps"]
        ]
    seq = int(snap.pop("seq", 0))
    return seq, snap["state"], snap


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_session(session: dict) -> None:
    path = SESSIONS / f"{session['id']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def get_session(session_id: str) -> dict | None:
    if not SESSION_ID.fullmatch(session_id):
        return None
    path = SESSIONS / f"{session_id}.json"
    return read_json(path) if path.is_file() else None


def list_sessions() -> list[dict]:
    sessions = []
    for path in SESSIONS.glob("*.json"):
        try:
            session = read_json(path)
            sessions.append({key: session.get(key) for key in ("id", "title", "created_at")}
                            | {"message_count": len(session.get("messages", []))})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(sessions, key=lambda item: item.get("created_at") or "", reverse=True)


def bootstrap() -> dict:
    snapshot = overview(STORE)
    return {**snapshot, "sessions": list_sessions(),
            "graph": graph_status(),
            "deepseek_configured": bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
            "artifacts": public_artifacts(STORE, Selection(**snapshot["selection"]))}


def current_stage(job: dict) -> str:
    root = RUNTIME / "jobs"
    if not job.get("is_clean") and job.get("kind") != "train":
        return job["stage"]
    if job.get("run_id"):
        path = root / job["run_id"] / "status.json"
        try:
            return read_json(path).get("stage") or job["stage"]
        except (OSError, ValueError):
            return job["stage"]
    candidates = []
    for path in root.glob("*/status.json"):
        try:
            if path.stat().st_mtime >= job["started_at"] - 1 and read_json(path).get("kind") == "clean":
                candidates.append(path)
        except (OSError, ValueError):
            continue
    if not candidates:
        return job["stage"]
    try:
        return read_json(max(candidates, key=lambda path: path.stat().st_mtime)).get("stage") or job["stage"]
    except (OSError, ValueError):
        return job["stage"]


def do_agent(job_id: str, session_id: str, prompt: str, messages: list[dict], selection: Selection,
             *, thinking: bool = True, mode: str = "standard") -> None:
    def step_for(round_no: int) -> dict:
        steps = JOBS[job_id].setdefault("thinking_steps", [])
        for step in steps:
            if step["round"] == round_no:
                return step
        step = {"round": round_no, "reasoning": "", "note": "", "calls": []}
        steps.append(step)
        return step

    def on_tool(name: str) -> None:
        with LOCK:
            JOBS[job_id].update(stage=f"正在执行 {name}", is_clean=name == "hadoop_streaming")
            job_notify(job_id)

    def on_event(event: dict) -> None:
        with LOCK:
            job = JOBS.get(job_id)
            if not job:
                return
            etype = event["type"]
            round_no = int(event.get("round", 1))
            if etype == "round_start":
                step_for(round_no)
                job["stage"] = f"第 {round_no} 轮思考中"
                job["live_content"] = ""
            elif etype == "reasoning_delta":
                step = step_for(round_no)
                step["reasoning"] += event.get("text", "")
                job["stage"] = f"第 {round_no} 轮深度思考中"
            elif etype == "content_delta":
                step = step_for(round_no)
                text = event.get("text", "")
                if step["calls"] or step.get("_tools_planned"):
                    step["note"] += text
                else:
                    job["live_content"] = job.get("live_content", "") + text
                    job["stage"] = "正在撰写分析结论"
            elif etype == "tool_planned":
                step = step_for(round_no)
                step["_tools_planned"] = True
                if job.get("live_content"):
                    step["note"] += job["live_content"]
                    job["live_content"] = ""
                job["stage"] = f"准备调用 {event.get('name', '')}"
            elif etype == "tool_start":
                step = step_for(round_no)
                step["_tools_planned"] = True
                if job.get("live_content"):
                    step["note"] += job["live_content"]
                    job["live_content"] = ""
                step["calls"].append({
                    "id": event.get("id", ""),
                    "name": event.get("name", ""),
                    "arguments": event.get("arguments") or {},
                    "status": "running",
                })
                job["stage"] = f"正在执行 {event.get('name', '')}"
            elif etype == "tool_done":
                step = step_for(round_no)
                rec = event.get("record") or {}
                cid = rec.get("id")
                for idx, call in enumerate(step["calls"]):
                    if call.get("id") == cid:
                        step["calls"][idx] = rec
                        break
            job_notify(job_id)

    try:
        answer = MovieLensAgent().run(prompt, messages, on_tool, selection=selection,
                                    thinking=thinking, on_event=on_event, mode=mode)
        with LOCK:
            session = get_session(session_id)
            if session is None:
                raise FileNotFoundError("会话文件不存在。")
            session["messages"].append({
                "role": "assistant",
                "answer": answer,
                "selection": selection.to_dict(),
                "created_at": datetime.now(UTC).isoformat(),
            })
            session["llm_messages"] = messages
            save_session(session)
            JOBS[job_id].update(state="completed", answer=answer, live_content="")
            if answer.get("thinking_steps"):
                JOBS[job_id]["thinking_steps"] = answer["thinking_steps"]
            job_notify(job_id)
    except Exception as exc:  # noqa: BLE001 - Report background worker failures to job polling.
        with LOCK:
            JOBS[job_id].update(state="failed", error=str(exc))
            job_notify(job_id)


def do_graph(job_id: str, clean_task_id: str, experiment_id: str,
             high_rating: int = 4, min_support: int = 5, top_k: int = 20) -> None:
    try:
        report = build_graph(clean_task_id, experiment_id,
                             high_rating=high_rating, min_support=min_support, top_k=top_k)
        with LOCK:
            JOBS[job_id].update(state="completed", stage="知识图谱构建完成", graph_id=report["graph_id"])
            job_notify(job_id)
    except Exception as exc:  # noqa: BLE001 - Report background worker failures to job polling.
        with LOCK:
            JOBS[job_id].update(state="failed", error=str(exc))
            job_notify(job_id)


def do_train(job_id: str, clean_task_id: str, run_id: str) -> None:
    try:
        process = subprocess.run([sys.executable, str(APP_DIR / "ml_experiment.py"), "train",
                                  "--clean-task", clean_task_id, "--experiment-id", run_id],
                                 text=True, capture_output=True, check=False)
        log = RUNTIME / "jobs" / run_id / "logs" / "train.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
        with LOCK:
            JOBS[job_id].update(state="completed" if process.returncode == 0 else "failed",
                                error="训练未完成，请下载日志查看原因。" if process.returncode else None,
                                log_url=f"/api/jobs/{run_id}/log")
            job_notify(job_id)
    except Exception as exc:  # noqa: BLE001 - Report subprocess worker failures to job polling.
        with LOCK:
            JOBS[job_id].update(state="failed", error=str(exc))
            job_notify(job_id)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        print("web:", format % args, flush=True)

    def respond(self, status: int, body: bytes, mime: str, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, status: int, payload: dict | list) -> None:
        self.respond(status, json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
                     "application/json; charset=utf-8")

    def file(self, path: Path, download: bool = False) -> None:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as source:
            shutil.copyfileobj(source, self.wfile, length=1024 * 1024)

    def stream_job(self, job_id: str) -> None:
        with LOCK:
            if job_id not in JOBS:
                self.json(404, {"error": "任务不存在。"})
                return
            cond = job_condition(job_id)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        last_seq = -1
        try:
            while True:
                payload = None
                state = "running"
                keepalive = False
                with LOCK:
                    snap = job_snapshot(job_id)
                    if snap is None:
                        break
                    seq, state, body = snap
                    if seq == last_seq and state == "running":
                        cond.wait(timeout=15.0)
                        snap = job_snapshot(job_id)
                        if snap is None:
                            break
                        seq, state, body = snap
                    if seq != last_seq or state != "running":
                        last_seq = seq
                        payload = json.dumps(body, ensure_ascii=False, default=str)
                    else:
                        keepalive = True
                if payload is not None:
                    self.wfile.write(f"event: state\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if state != "running":
                        break
                    time.sleep(0.035)
                elif keepalive:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/health", "/_stcore/health"):
            self.respond(200, b"ok", "text/plain; charset=utf-8")
        elif path == "/api/bootstrap":
            self.json(200, bootstrap())
        elif path == "/api/graph":
            self.json(200, graph_status())
        elif path == "/api/graph/neighbors":
            query = parse_qs(urlsplit(self.path).query)
            node = (query.get("node") or ["user:1"])[0]
            graph_id = (query.get("graph_id") or [None])[0]
            try:
                limit = max(10, min(120, int((query.get("limit") or ["60"])[0])))
            except ValueError:
                limit = 60
            try:
                self.json(200, graph_neighbors(node, limit, graph_id=graph_id))
            except (ToolError, ValueError) as exc:
                self.json(400, {"error": str(exc)})
        elif path.startswith("/api/sessions/"):
            session = get_session(path.rsplit("/", 1)[-1])
            self.json(200, {key: value for key, value in session.items() if key != "llm_messages"}) if session else self.json(404, {"error": "会话不存在。"})
        elif path.startswith("/api/jobs/"):
            stream_match = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]{1,80})/stream", path)
            if stream_match:
                self.stream_job(stream_match[1])
                return
            log_match = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]{1,80})/log", path)
            if log_match:
                log = RUNTIME / "jobs" / log_match[1] / "logs" / "train.log"
                self.file(log, True) if log.is_file() and log.resolve().is_relative_to(RUNTIME.resolve()) else self.json(404, {"error": "任务日志不存在。"})
                return
            with LOCK:
                snap = job_snapshot(path.rsplit("/", 1)[-1])
            self.json(200, snap[2]) if snap else self.json(404, {"error": "任务不存在。"})
        elif path == "/api/artifacts":
            self.json(200, public_artifacts(STORE, STORE.selection()))
        elif path.startswith("/api/artifacts/"):
            match = re.fullmatch(r"/api/artifacts/(clean|experiment|graph)/([A-Za-z0-9_-]{1,80})/([A-Za-z0-9_.-]+)", path)
            selected = None
            if match:
                kind, identifier, key = match.groups()
                if kind == "clean":
                    selection = Selection(clean_task_id=identifier)
                elif kind == "experiment":
                    selection = Selection(experiment_id=identifier)
                else:
                    selection = Selection(graph_id=identifier)
                selected = next((row for row in artifacts(STORE, selection) if row["id"] == key), None)
            self.file(selected["path"], True) if selected else self.json(404, {"error": "文件不存在或所属版本不可用。"})
        else:
            relative = path.lstrip("/") or "index.html"
            candidate = (WEB / relative).resolve()
            root = WEB.resolve()
            if candidate.is_file() and candidate.is_relative_to(root):
                self.file(candidate)
            elif (WEB / "index.html").is_file():
                self.file(WEB / "index.html")
            else:
                self.json(404, {"error": "页面不存在。"})

    def do_DELETE(self) -> None:
        match = re.fullmatch(r"/api/sessions/([0-9a-f]{32})", urlsplit(self.path).path)
        if not match:
            self.json(404, {"error": "会话不存在。"})
            return
        session_id = match.group(1)
        with LOCK:
            if any(job["state"] == "running" and job.get("session_id") == session_id
                   for job in JOBS.values()):
                self.json(409, {"error": "此会话仍有分析任务在运行，请完成后再删除。"})
                return
            try:
                (SESSIONS / f"{session_id}.json").unlink()
            except FileNotFoundError:
                self.json(404, {"error": "会话不存在。"})
                return
            except OSError:
                self.json(500, {"error": "无法删除会话，请检查文件权限后重试。"})
                return
            for job_id in [key for key, job in JOBS.items() if job.get("session_id") == session_id]:
                del JOBS[job_id]
                JOB_CONDS.pop(job_id, None)
        self.json(200, {"deleted": session_id})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 16384:
                self.json(413, {"error": "请求内容过长。"})
                return
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                self.json(400, {"error": "请求内容必须是对象。"})
                return
        except (ValueError, json.JSONDecodeError):
            self.json(400, {"error": "请求内容不是有效 JSON。"})
            return
        if path == "/api/graph/build":
            try:
                allowed = {"clean_task_id", "experiment_id", "high_rating", "min_support", "top_k"}
                if not set(payload).issubset(allowed):
                    raise GraphError("包含不支持的图谱构建参数。")
                current_sel = STORE.selection()
                clean_task_id = payload.get("clean_task_id", current_sel.clean_task_id)
                experiment_id = payload.get("experiment_id", current_sel.experiment_id)
                clean = STORE.clean(clean_task_id)
                exp, _ = STORE.experiment(experiment_id)
                if exp["source_task_id"] != clean["task_id"]:
                    raise GraphError("实验的训练来源与所选清洗数据不一致，不能构建图谱。")
                if exp["boundaries"] != clean["boundaries"]:
                    raise GraphError("实验与清洗数据的时间边界不一致。")
                high_rating = payload.get("high_rating", 4)
                min_support = payload.get("min_support", 5)
                top_k = payload.get("top_k", 20)
                for val, label, lo, hi in (
                    (high_rating, "high_rating", 1, 5),
                    (min_support, "min_support", 1, 100),
                    (top_k, "top_k", 1, 100),
                ):
                    if isinstance(val, bool) or not isinstance(val, int) or not lo <= val <= hi:
                        raise GraphError(f"{label} 必须是 {lo} 至 {hi} 之间的整数。")
            except (VersionError, GraphError, TypeError) as exc:
                self.json(400, {"error": str(exc)})
                return
            with LOCK:
                if any(job["state"] == "running" and job.get("kind") == "graph" for job in JOBS.values()):
                    self.json(409, {"error": "知识图谱正在构建。"})
                    return
                job_id = uuid.uuid4().hex
                JOBS[job_id] = {"id": job_id, "state": "running", "kind": "graph",
                                "stage": "正在构建知识图谱", "started_at": time.time()}
                POOL.submit(do_graph, job_id, clean["task_id"], exp["experiment_id"],
                            high_rating, min_support, top_k)
            self.json(202, {"job_id": job_id})
        elif path == "/api/selection":
            try:
                if set(payload) != {"kind", "id"}:
                    raise VersionError("请选择要切换的版本。")
                selection = STORE.choose(payload["kind"], payload["id"])
                self.json(200, selection.to_dict())
            except (VersionError, TypeError) as exc:
                self.json(400, {"error": str(exc)})
        elif path == "/api/sessions":
            session = {"id": uuid.uuid4().hex, "created_at": datetime.now(UTC).isoformat(),
                       "title": "新对话", "messages": []}
            with LOCK:
                save_session(session)
            self.json(201, session)
        elif path.startswith("/api/sessions/") and path.endswith("/messages"):
            session_id = path.split("/")[3]
            prompt = payload.get("content")
            if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 4000:
                self.json(400, {"error": "请输入 1 至 4000 字的分析问题。"})
                return
            truncate_index = payload.get("truncate_index")
            thinking = bool(payload.get("thinking", True))
            mode = payload.get("mode", "standard")
            if mode not in ("standard", "ptc"):
                self.json(400, {"error": "执行模式仅支持 standard 或 ptc。"})
                return
            with LOCK:
                session = get_session(session_id)
                if session is None:
                    self.json(404, {"error": "会话不存在。"})
                    return
                if any(job["state"] == "running" and job.get("session_id") == session_id
                       for job in JOBS.values()):
                    self.json(409, {"error": "此会话仍有分析任务在运行。"})
                    return
                if truncate_index is not None:
                    if (not isinstance(truncate_index, int) or isinstance(truncate_index, bool)
                            or not 0 <= truncate_index < len(session["messages"])
                            or session["messages"][truncate_index].get("role") != "user"):
                        self.json(400, {"error": "无效的重问消息位置。"})
                        return
                    session["messages"] = session["messages"][:truncate_index]
                    session.pop("llm_messages", None)
                selection = STORE.selection()
                messages = conversation_history(session)
                session["messages"].append({
                    "role": "user",
                    "content": prompt.strip(),
                    "selection": selection.to_dict(),
                    "created_at": datetime.now(UTC).isoformat(),
                })
                if len(session["messages"]) == 1:
                    session["title"] = prompt.strip()[:28]
                save_session(session)
                job_id = uuid.uuid4().hex
                JOBS[job_id] = {"id": job_id, "state": "running", "kind": "agent",
                                "session_id": session_id, "stage": "正在调用 Agent 与分析工具",
                                "started_at": time.time(), "is_clean": False,
                                "thinking_steps": [], "live_content": "", "seq": 0}
                job_condition(job_id)
                POOL.submit(do_agent, job_id, session_id, prompt.strip(), messages, selection,
                            thinking=thinking, mode=mode)
            self.json(202, {"job_id": job_id})
        elif path == "/api/train":
            try:
                if set(payload) != {"clean_task_id"} or not isinstance(payload["clean_task_id"], str):
                    raise VersionError("请选择训练使用的清洗数据。")
                source = STORE.clean(payload["clean_task_id"])
            except VersionError as exc:
                self.json(400, {"error": str(exc)})
                return
            with LOCK:
                if any(job["state"] == "running" and job["kind"] == "train" for job in JOBS.values()):
                    self.json(409, {"error": "模型训练已在运行。"})
                    return
                job_id = uuid.uuid4().hex
                run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
                JOBS[job_id] = {"id": job_id, "state": "running", "kind": "train", "run_id": run_id,
                                "clean_task_id": source["task_id"],
                                "stage": "正在训练六种分析模型", "started_at": time.time()}
                POOL.submit(do_train, job_id, source["task_id"], run_id)
            self.json(202, {"job_id": job_id})
        else:
            self.json(404, {"error": "接口不存在。"})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8501), Handler).serve_forever()
