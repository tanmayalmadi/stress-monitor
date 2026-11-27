(() => {
  const empty = () => ({
    SnMouseAct: 0, SnLeftClicked: 0, SnRightClicked: 0, SnDoubleClicked: 0,
    SnWheel: 0, SnDragged: 0, SnMouseDistance: 0,
    SnChars: 0, SnSpecialKeys: 0, SnDirectionKeys: 0, SnErrorKeys: 0,
    SnShortcutKeys: 0, SnSpaces: 0,
  });

  let delta = empty();
  let dirty = false;
  let lastX = null, lastY = null, lastMoveT = 0, lastWheelT = 0;
  let pressed = false, startX = 0, startY = 0, moved = false;

  const bump = (k, n = 1) => { delta[k] += n; dirty = true; };

  addEventListener("mousemove", (e) => {
    const now = performance.now();
    if (now - lastMoveT < 100) return;
    lastMoveT = now;
    if (lastX !== null) bump("SnMouseDistance", Math.hypot(e.clientX - lastX, e.clientY - lastY));
    lastX = e.clientX; lastY = e.clientY;
    bump("SnMouseAct");
    if (pressed && Math.hypot(e.clientX - startX, e.clientY - startY) > 5) moved = true;
  }, { capture: true, passive: true });

  addEventListener("mousedown", (e) => {
    if (e.button === 0) {
      bump("SnLeftClicked");
      pressed = true; moved = false; startX = e.clientX; startY = e.clientY;
    }
  }, { capture: true, passive: true });

  addEventListener("mouseup", () => {
    if (pressed && moved) bump("SnDragged");
    pressed = false; moved = false;
  }, { capture: true, passive: true });

  addEventListener("contextmenu", () => bump("SnRightClicked"), { capture: true, passive: true });
  addEventListener("dblclick", () => bump("SnDoubleClicked"), { capture: true, passive: true });

  addEventListener("wheel", () => {
    const now = performance.now();
    if (now - lastWheelT < 250) return;
    lastWheelT = now;
    bump("SnWheel");
  }, { capture: true, passive: true });

  addEventListener("keydown", (e) => {
    if (e.repeat) return;
    const printable = e.key.length === 1;
    const combo = e.ctrlKey || e.metaKey;
    if (printable && combo) { bump("SnShortcutKeys"); bump("SnSpecialKeys"); return; }
    if (e.key === "Backspace" || e.key === "Delete") { bump("SnErrorKeys"); bump("SnSpecialKeys"); return; }
    if (e.key.startsWith("Arrow")) { bump("SnDirectionKeys"); bump("SnSpecialKeys"); return; }
    if (e.key === " ") { bump("SnSpaces"); bump("SnChars"); return; }
    if (printable) { bump("SnChars"); return; }
    bump("SnSpecialKeys");
  }, { capture: true, passive: true });

  const flush = () => {
    if (!dirty) return;
    const payload = delta;
    delta = empty();
    dirty = false;
    try {
      chrome.runtime.sendMessage({ type: "delta", delta: payload });
    } catch (_) {}
  };

  setInterval(flush, 3000);
  addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") flush(); });
  addEventListener("pagehide", flush);
})();
