const MIN_OBS = 10;
const MAX_OBS = 30;
const MAX_HISTORY = 120;
const DEFAULT_BACKEND = "http://localhost:8000";

const emptyBucket = () => ({
  start: Date.now(),
  SnMouseAct: 0, SnLeftClicked: 0, SnRightClicked: 0, SnDoubleClicked: 0,
  SnWheel: 0, SnDragged: 0, SnMouseDistance: 0,
  SnChars: 0, SnSpecialKeys: 0, SnDirectionKeys: 0, SnErrorKeys: 0,
  SnShortcutKeys: 0, SnSpaces: 0, SnAppChange: 0, SnTabfocusChange: 0,
});

let bucket = null;
let face = null;
let settings = { enabled: true, backendUrl: DEFAULT_BACKEND };

const ready = (async () => {
  const s = await chrome.storage.session.get("bucket");
  bucket = s.bucket || emptyBucket();
  const f = await chrome.storage.session.get("face");
  face = f.face || null;
  const l = await chrome.storage.local.get("settings");
  settings = { ...settings, ...(l.settings || {}) };
})();

const persistBucket = () => chrome.storage.session.set({ bucket });

chrome.alarms.get("minute", (a) => {
  if (!a) chrome.alarms.create("minute", { periodInMinutes: 1 });
});

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "delta") {
    (async () => {
      await ready;
      if (!settings.enabled) return;
      for (const [k, v] of Object.entries(msg.delta)) {
        if (k in bucket) bucket[k] += v;
      }
      persistBucket();
    })();
  }
  if (msg.type === "face") {
    (async () => {
      await ready;
      face = { t: Date.now(), f: msg.features };
      chrome.storage.session.set({ face });
    })();
  }
  if (msg.type === "settings") {
    (async () => {
      await ready;
      settings = { ...settings, ...msg.settings };
      await chrome.storage.local.set({ settings });
    })();
  }
});

chrome.tabs.onActivated.addListener(async () => {
  await ready;
  if (!settings.enabled) return;
  bucket.SnTabfocusChange += 1;
  persistBucket();
});

chrome.windows.onFocusChanged.addListener(async () => {
  await ready;
  if (!settings.enabled) return;
  bucket.SnAppChange += 1;
  persistBucket();
});

const toFeatures = (b) => {
  const keys = b.SnChars + b.SnSpecialKeys;
  return {
    SnMouseAct: b.SnMouseAct,
    SnLeftClicked: b.SnLeftClicked,
    SnRightClicked: b.SnRightClicked,
    SnDoubleClicked: b.SnDoubleClicked,
    SnWheel: b.SnWheel,
    SnDragged: b.SnDragged,
    SnMouseDistance: b.SnMouseDistance,
    SnKeyStrokes: keys,
    SnChars: b.SnChars,
    SnSpecialKeys: b.SnSpecialKeys,
    SnDirectionKeys: b.SnDirectionKeys,
    SnErrorKeys: b.SnErrorKeys,
    SnShortcutKeys: b.SnShortcutKeys,
    SnSpaces: b.SnSpaces,
    SnAppChange: b.SnAppChange,
    SnTabfocusChange: b.SnTabfocusChange,
    CharactersRatio: keys > 0 ? b.SnChars / keys : 0,
    ErrorKeyRatio: b.SnChars > 0 ? b.SnErrorKeys / b.SnChars : 0,
  };
};

const setBadge = (value, scale) => {
  const text = (value >= 0 ? "+" : "") + value.toFixed(1);
  const color = value > 0.5 * scale ? "#d1453b" : value < -0.5 * scale ? "#2f9e6e" : "#d9a21b";
  chrome.action.setBadgeText({ text });
  chrome.action.setBadgeBackgroundColor({ color });
};

const predict = async (buffer) => {
  try {
    const res = await fetch(settings.backendUrl.replace(/\/$/, "") + "/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ observations: buffer }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const out = await res.json();
    const { history = [] } = await chrome.storage.local.get("history");
    history.push({ t: out.timestamp, v: out.predicted_relative_stress });
    await chrome.storage.local.set({
      last: out,
      history: history.slice(-MAX_HISTORY),
      status: { ok: true, at: Date.now() },
    });
    setBadge(out.predicted_relative_stress, out.scale);
  } catch (err) {
    await chrome.storage.local.set({ status: { ok: false, error: String(err), at: Date.now() } });
    chrome.action.setBadgeText({ text: "!" });
    chrome.action.setBadgeBackgroundColor({ color: "#888" });
  }
};

chrome.alarms.onAlarm.addListener(async (alarm) => {
  if (alarm.name !== "minute") return;
  await ready;
  if (!settings.enabled) {
    bucket = emptyBucket();
    persistBucket();
    return;
  }
  const closed = bucket;
  bucket = emptyBucket();
  persistBucket();
  const { buffer = [] } = await chrome.storage.local.get("buffer");
  const faceFeatures = face && Date.now() - face.t < 30000 ? face.f : {};
  buffer.push({ timestamp: new Date(closed.start).toISOString(), features: { ...toFeatures(closed), ...faceFeatures } });
  const trimmed = buffer.slice(-MAX_OBS);
  await chrome.storage.local.set({ buffer: trimmed });
  if (trimmed.length >= MIN_OBS) await predict(trimmed);
});
