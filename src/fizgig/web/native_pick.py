"""The computer's own Open / Choose folder window, for a page open on the machine running Fizgig.

tkinter's dialog runs in a fresh `python -c` (its own main thread, nothing left over in the server), with a hidden,
topmost root so the window comes up in front. No tkinter or no screen: unavailable, and the page uses its own picker.
On macOS the window is the system's own panel, through osascript: Tk hangs its dialog on the hidden root, off the
screen's corner where it can't be moved, and puts a second Python in the Dock.
"""
import json
import os
import subprocess
import sys

_SCRIPT = r"""
import json, sys
a = json.loads(sys.argv[1])
import tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw()
try: root.attributes("-topmost", True)
except Exception: pass
root.update()
kw = {"parent": root, "initialdir": a["start"] or None, "title": a["title"]}
if a.get("save"):
    ext = a.get("ext") or ""
    p = filedialog.asksaveasfilename(initialfile=a["save"], defaultextension=ext,
                                     filetypes=([(ext[1:].upper() + " file", "*" + ext)] if ext else []) +
                                     [("All files", "*.*")], **kw)
else:
    p = filedialog.askdirectory(mustexist=True, **kw) if a["dir"] else filedialog.askopenfilename(
        filetypes=[("All files", "*.*")], **kw)
root.destroy()
print(json.dumps({"path": p or ""}))
"""

# the same arguments and answer as _SCRIPT; an accessory app has no Dock icon
_MAC_SCRIPT = r"""
ObjC.import("AppKit");
function run(argv) {
  const a = JSON.parse(argv[0]);
  const app = $.NSApplication.sharedApplication;
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  const p = a.save ? $.NSSavePanel.savePanel : $.NSOpenPanel.openPanel;
  p.message = a.title;
  p.canCreateDirectories = true;
  if (a.start) p.directoryURL = $.NSURL.fileURLWithPath(a.start);
  if (a.save) {
    if (a.ext) { p.allowedFileTypes = [a.ext.slice(1)]; p.allowsOtherFileTypes = true; }
    p.nameFieldStringValue = a.save;
  } else {
    p.canChooseDirectories = a.dir;
    p.canChooseFiles = !a.dir;
  }
  app.activateIgnoringOtherApps(true);
  const ok = p.runModal == $.NSModalResponseOK;
  return JSON.stringify({path: ok ? ObjC.unwrap(p.URL.path) : ""});
}
"""

_avail = None


def _command(args):
    if sys.platform == "darwin":
        return ["/usr/bin/osascript", "-l", "JavaScript", "-e", _MAC_SCRIPT, args]
    return [sys.executable, "-c", _SCRIPT, args]


def available():
    """tkinter is here and there is a screen to show it on (checked once, cheaply). macOS doesn't need tkinter."""
    global _avail
    if _avail is None:
        try:
            import importlib.util
            ok = sys.platform == "darwin" or importlib.util.find_spec("tkinter") is not None
        except Exception:
            ok = False
        if ok and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            ok = False
        _avail = ok
    return _avail


def start_dir(start):
    """The folder the window opens in: start itself, else its folder, else none (the OS picks)."""
    start = (start or "").strip()
    if start and os.path.isdir(start):
        return start
    if start and os.path.isdir(os.path.dirname(start)):
        return os.path.dirname(start)
    return ""


def save_as(start, name, title="Save as"):
    """The computer's own Save window, opening in `start` with `name` filled in: {"path"} / {"cancelled"} /
    {"unavailable"}."""
    return pick(start, False, title, save=name)


def pick(start="", dir_only=True, title="", save=""):
    """{"path": chosen} / {"cancelled": True} / {"unavailable": True} (the page falls back to its own picker).
    save: a file name to save as (a Save window instead of Open)."""
    if not available():
        return {"unavailable": True}
    args = json.dumps({"start": start_dir(start), "dir": bool(dir_only), "save": save or "",
                       "ext": os.path.splitext(save or "")[1].lower(),
                       "title": title or ("Choose a folder" if dir_only else "Choose a file")})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(_command(args), capture_output=True, text=True,
                           timeout=3600, creationflags=flags)
        out = json.loads((r.stdout or "").strip().splitlines()[-1])
    except Exception:
        return {"unavailable": True}
    p = out.get("path") or ""
    return {"path": os.path.normpath(p)} if p else {"cancelled": True}
