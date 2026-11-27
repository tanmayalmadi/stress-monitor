const $ = (id) => document.getElementById(id);
const MIN_OBS = 10;

const draw = (history) => {
  const c = $("spark");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (history.length < 2) return;
  const vals = history.map((h) => h.v);
  const lo = Math.min(...vals, 0), hi = Math.max(...vals, 0);
  const span = hi - lo || 1;
  const y = (v) => c.height - 6 - ((v - lo) / span) * (c.height - 12);
  ctx.strokeStyle = "#cdd7df";
  ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(c.width, y(0)); ctx.stroke();
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = (i / (vals.length - 1)) * (c.width - 4) + 2;
    i ? ctx.lineTo(x, y(v)) : ctx.moveTo(x, y(v));
  });
  ctx.stroke();
};

const render = async () => {
  const { settings = {}, buffer = [], last, history = [], status, cameraStatus } =
    await chrome.storage.local.get(["settings", "buffer", "last", "history", "status", "cameraStatus"]);
  const camOn = cameraStatus && cameraStatus.on && Date.now() - cameraStatus.at < 30000;
  $("camStatus").textContent = camOn
    ? "Camera on, " + cameraStatus.n + " face samples in the last minute"
    : cameraStatus && cameraStatus.error ? "Camera error: " + cameraStatus.error : "Camera page not running";
  const enabled = settings.enabled !== false;
  $("toggle").textContent = enabled ? "On" : "Off";
  $("url").value = settings.backendUrl || "http://localhost:8000";
  $("buffer").textContent = Math.min(buffer.length, MIN_OBS) + "/" + MIN_OBS + " minutes collected, " + buffer.length + " buffered";
  if (last) {
    const v = last.predicted_relative_stress;
    $("value").textContent = (v >= 0 ? "+" : "") + v.toFixed(2);
    $("label").textContent = v > 0.5 * last.scale ? "Above your usual" : v < -0.5 * last.scale ? "Below your usual" : "Near your usual";
  }
  draw(history);
  if (status) {
    $("status").textContent = status.ok ? "Backend connected" : "Backend error: " + status.error;
    $("status").className = "muted " + (status.ok ? "ok" : "bad");
  }
};

$("toggle").onclick = async () => {
  const { settings = {} } = await chrome.storage.local.get("settings");
  const next = { ...settings, enabled: settings.enabled === false };
  await chrome.storage.local.set({ settings: next });
  chrome.runtime.sendMessage({ type: "settings", settings: next });
  render();
};

$("save").onclick = async () => {
  const { settings = {} } = await chrome.storage.local.get("settings");
  const next = { ...settings, backendUrl: $("url").value.trim() };
  await chrome.storage.local.set({ settings: next });
  chrome.runtime.sendMessage({ type: "settings", settings: next });
};

$("cam").onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL("camera.html") });

chrome.storage.onChanged.addListener(render);
render();
