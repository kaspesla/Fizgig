"""Gizmo on macOS. Its buttons, where Tk's own ignore their background: drawn from a Label, they keep their colours and
click and disable as tk.Button does. Its wheel, which Tk 8 counts in lines there."""
import os
import sys

import pytest

tk = pytest.importorskip("tkinter")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "gizmo"))
import gizmo as G  # noqa: E402


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    yield r
    r.destroy()


def click(b, leave=False):
    b.event_generate("<Enter>")
    b.event_generate("<ButtonPress-1>")
    if leave:
        b.event_generate("<Leave>")
    b.event_generate("<ButtonRelease-1>")


def test_only_macos_swaps_the_button():
    assert G.Button is (G.LabelButton if sys.platform == "darwin" else tk.Button)


def test_it_clicks_as_a_button_does(root):
    hits, held = [], []
    b = G.LabelButton(root, text="Go", command=lambda: hits.append(1), bg="#252D3A", fg="#F0F4F8")
    b.pack()
    b.bind("<ButtonPress-1>", lambda _e: held.append(1))        # the recorder's hold: adds to the click
    root.update()
    click(b)
    assert (hits, held) == ([1], [1])
    click(b, leave=True)                                        # let go outside
    assert hits == [1]
    b.configure(state=tk.DISABLED)
    click(b)
    b.invoke()
    assert hits == [1] and str(b["state"]) == tk.DISABLED
    b.configure(state=tk.NORMAL)
    click(b)
    assert hits == [1, 1]


def test_a_click_may_close_its_own_window(root):
    win = tk.Toplevel(root)
    b = G.LabelButton(win, text="Close", command=win.destroy)
    b.pack()
    root.update()
    click(b)
    assert not win.winfo_exists()


@pytest.mark.skipif(not G.WHEEL_IN_LINES, reason="Tk 8 on macOS counts the wheel in lines")
def test_a_gentle_scroll_moves_the_window(root):
    root.geometry("1060x500")
    app = G.Gizmo(root)
    root.update()
    canvas = app._scroll_canvas
    canvas.event_generate("<MouseWheel>", delta=-1)
    root.update()
    assert canvas.canvasy(0) == 15
    canvas.event_generate("<MouseWheel>", delta=-4)
    root.update()
    assert canvas.canvasy(0) == 75
    canvas.event_generate("<MouseWheel>", delta=20)             # stops at the top
    root.update()
    assert canvas.canvasy(0) == 0


def test_windows_wheel_notches_are_unchanged(monkeypatch):
    monkeypatch.setattr(G, "WHEEL_IN_LINES", False)
    assert [G.wheel_units(d) for d in (120, -120, -240)] == [-1, 1, 2]


def test_tk_9_trackpad_scrolls_by_pixels(root):
    canvas = tk.Canvas(root, width=200, height=100, highlightthickness=0, bd=0)
    canvas.pack()
    canvas.create_rectangle(0, 0, 100, 1000, width=0)
    canvas.configure(scrollregion=(0, 0, 100, 1000))
    root.update()
    seen = []
    for delta in (65531, 196601, -5, 7, 100):       # tk::PreciseScrollDeltas: down 5, 7, 5, then up 7, then past the top
        G.touchpad_scroll(canvas, delta)
        seen.append(canvas.canvasy(0))
    assert seen == [5, 12, 17, 10, 0]
