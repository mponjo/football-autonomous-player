"""Starts the real bridge the way Claude Code does and calls its tools.

It reads the phone but never touches it: without permission every touch tool
must refuse, and that refusal is part of the test.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
from connection_manager import claude_launcher, session  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


async def main():
    if session.is_granted():
        sys.exit("A gameplay session is authorized right now. Press STOP PLAYING before running this test.")
    claude_launcher.write_bridge_config()
    entry = json.loads(claude_launcher.BRIDGE_CONFIG.read_text(encoding="utf-8"))["mcpServers"]["efootball"]
    async with stdio_client(StdioServerParameters(**entry)) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        tools = [tool.name for tool in (await client.list_tools()).tools]
        check("bridge lists its tools", len(tools) >= 15, str(len(tools)))

        async def call(tool, **arguments):
            began = time.time()
            result = await client.call_tool(tool, arguments)
            words = " ".join(c.text for c in result.content if c.type == "text")
            images = [c for c in result.content if c.type == "image"]
            return getattr(result, "is_error", getattr(result, "isError", False)), words, images, time.time() - began

        error, words, _, _ = await call("get_status")
        check("get_status reads the phone", not error, words[:230])
        error, words, _, _ = await call("load_knowledge")
        check("load_knowledge returns saved files", not error and "tactical_philosophy" in words, f"{len(words)} characters")
        error, words, images, took = await call("observe")
        if error and "not the app in front" in words:
            check("observe keeps other apps private", not images, "(open eFootball to test the pictures)")
        else:
            check("observe returns a live picture", not error and len(images) == 1, f"first {took:.1f}s {words[:80]}")
            error, _, images, took = await call("observe", grid=True)
            check("observe again on the open link", not error and len(images) == 1, f"{took:.2f}s")
            error, _, images, _ = await call("preview_vision")
            check("preview_vision runs", not error and len(images) == 1)

        for tool, arguments in (("play_action", {"action": "pass"}),
                                ("tap_menu", {"x": .5, "y": .5, "button_text": "Next"}),
                                ("start_autopilot", {"attack_direction": "right"})):
            error, words, _, _ = await call(tool, **arguments)
            check(f"{tool} refuses without offline confirmation", error and "confirm_offline_match" in words)
        await call("confirm_offline_match", evidence="bridge test, no match open", is_offline_against_ai=True)
        error, words, _, _ = await call("tap_menu", x=.5, y=.5, button_text="Buy Coins")
        check("shop buttons are refused", error and "off limits" in words)
        error, words, _, _ = await call("tap_menu", x=.5, y=.5, button_text="Next")
        check("touch refuses without the owner's YES", error and "not authorized" in words)
        error, words, _, _ = await call("start_autopilot", attack_direction="right")
        check("autopilot refuses before calibration", error and "Not ready" in words)


asyncio.run(main())
sys.exit(1 if failures else 0)
