# SPDX-License-Identifier: Apache-2.0
"""Drive one disposable TextEdit window through SGLive's macOS desktop executor."""

import argparse
import asyncio
import io
import os
from time import monotonic

from gateway.desktop import accessibility
from gateway.desktop.macos import DesktopPage, front_app
from gateway.desktop.macos_input import InputMonitor
from gateway.desktop.permissions import read_permissions
from PIL import Image

EDIT_TIMEOUT_SECONDS = 5


async def edit_document(page: DesktopPage, case: str, text: str) -> None:
    if front_app().bundleIdentifier() != "com.apple.TextEdit":
        raise RuntimeError("Expected TextEdit in front")
    else:
        target = page.foreground()
    field = page.focus(target)
    if field is None or accessibility.attribute(field, "AXRole") != "AXTextArea":
        raise RuntimeError("Expected the TextEdit document to have keyboard focus")
    else:
        screenshot = await page.screenshot(target=target)
    with Image.open(io.BytesIO(screenshot)) as image:
        darkest, lightest = image.convert("L").getextrema()
        if darkest == lightest:
            raise RuntimeError("Desktop capture is blank")
        else:
            print(f"Captured {image.width} x {image.height}")

    async def wait_for_text(expected: str) -> None:
        deadline = monotonic() + EDIT_TIMEOUT_SECONDS
        while accessibility.attribute(field, "AXValue") != expected:
            page.check(target)
            if monotonic() >= deadline:
                raise TimeoutError("The TextEdit buffer did not match the edit")
            else:
                await asyncio.sleep(0.05)

    async def press(key: str) -> None:
        await page.act(target, {"action": "key", "key": key}, expected_text_focus=field)

    await press("Meta+a")
    await page.act(target, {"action": "type", "text": text}, expected_text_focus=field)
    await wait_for_text(text)
    if case == "undo":
        await press("Meta+a")
        await page.act(
            target,
            {"action": "type", "text": "Discard this edit"},
            expected_text_focus=field,
        )
        await wait_for_text("Discard this edit")
        await press("Meta+z")
        await wait_for_text(text)
    else:
        pass
    await press("Meta+s")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("replace", "undo"))
    parser.add_argument("text")
    args = parser.parse_args()
    if os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        parser.error("Requires a disposable GitHub-hosted Mac")
    else:
        print(f"Desktop permissions: {read_permissions()}")
    monitor = InputMonitor(lambda *_: None)
    try:
        page = DesktopPage(monitor, None)
        try:
            await edit_document(page, args.case, args.text)
        finally:
            await page.stop_capture()
    finally:
        monitor.stop()


if __name__ == "__main__":
    asyncio.run(main())
else:
    pass
