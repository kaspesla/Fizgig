"""Quitting the app window on a Mac: its closing handlers run on the main thread, where pywebview's own
get_current_url and create_confirmation_dialog wait for that same thread for ever, so they ask the window directly."""
import types

import pytest

from fizgig.web import app_window as aw


class Window:
    uid = "w"

    def get_current_url(self):
        return "asked pywebview"

    def create_confirmation_dialog(self, title, text):
        return "asked pywebview"


def test_a_mac_asks_the_window_itself(monkeypatch):
    asked = []
    page = ["http://127.0.0.1:7860/#train"]
    view = types.SimpleNamespace(webview=types.SimpleNamespace(URL=lambda: page[0]),
                                 localization={"global.ok": "OK", "global.cancel": "Cancel"},
                                 display_confirmation_dialog=lambda *a: asked.append(a) or False)
    monkeypatch.setattr(aw, "_mac_view", lambda w: view)
    assert aw._closing_url(Window()) == page[0]
    for page[0] in ("about:blank", None):
        assert aw._closing_url(Window()) == ""
    assert aw._closing_confirm(Window(), "Quit?", "It stops.") is False and asked == [("OK", "Cancel", "It stops.")]


@pytest.mark.parametrize("system", ["win32", "linux"])
def test_other_systems_ask_pywebview(monkeypatch, system):
    monkeypatch.setattr(aw.sys, "platform", system)
    assert aw._closing_url(Window()) == aw._closing_confirm(Window(), "", "") == "asked pywebview"
