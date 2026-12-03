"""Jarvis's built-in skills. Each function becomes a tool via the registry."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

from jarvis.timeparse import parse_when
from jarvis.tools import calculator
from jarvis.tools.registry import Risk, ToolContext, ToolError, ToolRegistry

USER_AGENT = "jarvis-assistant/0.1"
HTTP_TIMEOUT = 8


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except OSError as exc:
        raise ToolError(f"Network request failed: {exc}") from exc


def register_builtin_tools(reg: ToolRegistry) -> ToolRegistry:
    @reg.tool()
    def get_datetime() -> str:
        """Get the current local date, time and weekday."""
        now = datetime.now()
        return now.strftime("%A, %d %B %Y, %H:%M:%S")

    @reg.tool()
    def calculate(expression: str) -> str:
        """Evaluate an arithmetic expression exactly. Use this instead of doing math in your head.

        Args:
            expression: e.g. "2*(3+4)^2", "sqrt(2)", "log10(1000)", "15% of 80" is not
                supported - write it as "0.15*80".
        """
        try:
            return calculator.format_number(calculator.evaluate(expression))
        except calculator.CalcError as exc:
            raise ToolError(str(exc)) from exc

    @reg.tool()
    def convert_units(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a value between common units of length, mass, temperature or data size.

        Args:
            value: The number to convert.
            from_unit: Source unit, e.g. km, mi, kg, lb, c, f, gb, mb.
            to_unit: Target unit.
        """
        return _convert(value, from_unit.lower(), to_unit.lower())

    @reg.tool()
    def remember(ctx: ToolContext, fact: str, tags: str = "") -> str:
        """Save a fact about the user or their work to long-term memory.

        Args:
            fact: A self-contained statement, e.g. "Usama's IELTS exam is on 12 March".
            tags: Optional comma-separated keywords to help recall.
        """
        mid = ctx.memory.remember(fact, tags)
        return f"Saved as memory #{mid}."

    @reg.tool()
    def recall(ctx: ToolContext, query: str, limit: int = 5) -> str:
        """Search long-term memory for facts relevant to a query (BM25 ranking).

        Args:
            query: What to look for.
            limit: Maximum number of memories to return.
        """
        hits = ctx.memory.recall(query, limit)
        if not hits:
            return "No matching memories."
        return "\n".join(f"#{m.id} ({m.created_at[:10]}): {m.text}" for m in hits)

    @reg.tool()
    def list_memories(ctx: ToolContext) -> str:
        """List everything in long-term memory."""
        items = ctx.memory.all_memories()
        return "\n".join(f"#{m.id}: {m.text}" for m in items) or "Memory is empty."

    @reg.tool()
    def forget(ctx: ToolContext, memory_id: int) -> str:
        """Delete one memory by its id.

        Args:
            memory_id: The number shown as #id by recall or list_memories.
        """
        ok = ctx.memory.forget(memory_id)
        return f"Forgot memory #{memory_id}." if ok else f"No memory #{memory_id}."

    @reg.tool()
    def set_reminder(ctx: ToolContext, message: str, when: str) -> str:
        """Schedule a reminder that Jarvis will announce at the given time.

        Args:
            message: What to remind the user about.
            when: "in 10 minutes", "at 5:30pm", "tomorrow at 9am" or an ISO datetime.
        """
        due = parse_when(when)
        if due is None:
            raise ToolError(f"Could not understand the time {when!r}.")
        rid = ctx.memory.add_reminder(message, due)
        return f"Reminder #{rid} set for {due:%a %d %b %H:%M}: {message}"

    @reg.tool()
    def list_reminders(ctx: ToolContext) -> str:
        """List reminders that have not fired yet."""
        items = ctx.memory.pending_reminders()
        return "\n".join(f"#{r.id} {r.due_at:%a %d %b %H:%M} - {r.message}" for r in items) or (
            "No pending reminders."
        )

    @reg.tool()
    def get_weather(city: str) -> str:
        """Get current weather and today's forecast for a city (Open-Meteo, no API key).

        Args:
            city: City name, e.g. "Lahore" or "Toronto".
        """
        geo = _get_json(
            "https://geocoding-api.open-meteo.com/v1/search?count=1&name="
            + urllib.parse.quote(city)
        )
        if not geo.get("results"):
            raise ToolError(f"Unknown city {city!r}.")
        place = geo["results"][0]
        data = _get_json(
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "wind_speed_10m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                }
            )
        )
        cur, day = data["current"], data["daily"]
        sky = _WMO.get(cur["weather_code"], "unknown")
        return (
            f"{place['name']}, {place.get('country', '')}: {sky}, "
            f"{cur['temperature_2m']}°C (feels {cur['apparent_temperature']}°C), "
            f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']} km/h. "
            f"Today {day['temperature_2m_min'][0]}-{day['temperature_2m_max'][0]}°C, "
            f"rain chance {day['precipitation_probability_max'][0]}%."
        )

    @reg.tool()
    def wikipedia_summary(topic: str) -> str:
        """Get the introductory summary of a Wikipedia article.

        Args:
            topic: Article title or search phrase, e.g. "Alan Turing".
        """
        found = _get_json(
            "https://en.wikipedia.org/w/api.php?action=opensearch&limit=1&format=json&search="
            + urllib.parse.quote(topic)
        )
        if not found or not found[1]:
            raise ToolError(f"No Wikipedia article found for {topic!r}.")
        title = found[1][0]
        page = _get_json(
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + urllib.parse.quote(title.replace(" ", "_"))
        )
        return f"{page.get('title', title)}: {page.get('extract', 'No summary available.')}"

    @reg.tool()
    def system_status() -> str:
        """Report CPU, memory, disk usage and uptime of this computer."""
        parts = [f"{platform.system()} {platform.release()}, Python {sys.version.split()[0]}"]
        parts.append(f"CPUs: {os.cpu_count()}")
        if hasattr(os, "getloadavg"):
            parts.append("load avg: " + ", ".join(f"{x:.2f}" for x in os.getloadavg()))
        mem = _meminfo()
        if mem:
            parts.append(f"RAM used: {mem}")
        du = shutil.disk_usage(Path.home())
        parts.append(f"disk: {du.used / 1e9:.1f}/{du.total / 1e9:.1f} GB used")
        uptime = Path("/proc/uptime")
        if uptime.exists():
            hours = float(uptime.read_text().split()[0]) / 3600
            parts.append(f"uptime: {hours:.1f} h")
        return "; ".join(parts)

    @reg.tool()
    def search_files(name_contains: str, limit: int = 10) -> str:
        """Find files in the user's home folder whose name contains some text.

        Args:
            name_contains: Case-insensitive part of the file name.
            limit: Maximum results.
        """
        needle = name_contains.lower()
        hits: list[str] = []
        for root, dirs, files in os.walk(Path.home()):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS]
            hits += [os.path.join(root, f) for f in files if needle in f.lower()]
            if len(hits) >= limit:
                break
        return "\n".join(hits[:limit]) or "No files found."

    @reg.tool(risk=Risk.CONFIRM)
    def open_website(url: str) -> str:
        """Open a website in the default browser.

        Args:
            url: Full URL or a bare domain such as "youtube.com".
        """
        if not urllib.parse.urlparse(url).scheme:
            url = "https://" + url
        if urllib.parse.urlparse(url).scheme not in {"http", "https"}:
            raise ToolError("Only http(s) URLs can be opened.")
        webbrowser.open(url)
        return f"Opened {url}."

    @reg.tool(risk=Risk.CONFIRM)
    def open_application(name: str) -> str:
        """Launch a desktop application by its command name.

        Args:
            name: Executable name, e.g. "firefox", "code", "gnome-calculator".
        """
        exe = shutil.which(name)
        if exe is None:
            raise ToolError(f"No application called {name!r} found on PATH.")
        subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)  # fmt: skip
        return f"Launched {name}."

    @reg.tool(risk=Risk.CONFIRM)
    def write_note_file(ctx: ToolContext, title: str, content: str) -> str:
        """Save a text note as a Markdown file in ~/.jarvis/notes.

        Args:
            title: Short title, used as the file name.
            content: The note body.
        """
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip() or "note"
        folder = Path(ctx.config.data_dir) / "notes"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{safe}.md"
        path.write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
        return f"Saved note to {path}."

    return reg


_SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv", "snap", "go"}

_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
    48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain",
    63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    80: "rain showers", 81: "heavy showers", 82: "violent showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}  # fmt: skip

_LINEAR = {
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0),
    "km": ("length", 1000.0), "in": ("length", 0.0254), "ft": ("length", 0.3048),
    "yd": ("length", 0.9144), "mi": ("length", 1609.344),
    "g": ("mass", 0.001), "kg": ("mass", 1.0), "lb": ("mass", 0.45359237),
    "oz": ("mass", 0.028349523125),
    "b": ("data", 1.0), "kb": ("data", 1e3), "mb": ("data", 1e6), "gb": ("data", 1e9),
    "tb": ("data", 1e12),
}  # fmt: skip


def _convert(value: float, src: str, dst: str) -> str:
    temps = {"c", "f", "k"}
    if src in temps and dst in temps:
        celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[src]
        out = {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[dst]
    elif src in _LINEAR and dst in _LINEAR and _LINEAR[src][0] == _LINEAR[dst][0]:
        out = value * _LINEAR[src][1] / _LINEAR[dst][1]
    else:
        raise ToolError(f"Cannot convert {src} to {dst}.")
    return f"{value:g} {src} = {out:.6g} {dst}"


def _meminfo() -> str | None:
    path = Path("/proc/meminfo")
    if not path.exists():
        return None
    info = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(":")
        info[key] = int(rest.split()[0])
    total, avail = info.get("MemTotal"), info.get("MemAvailable")
    if not total or avail is None:
        return None
    return (
        f"{(total - avail) / 1e6:.1f}/{total / 1e6:.1f} GB ({100 * (total - avail) / total:.0f}%)"
    )
