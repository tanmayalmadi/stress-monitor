import { FilesetResolver, FaceLandmarker } from "./mediapipe/vision_bundle.mjs";
import { sampleFromResult, averageSamples } from "./face_features.js";

const $ = (id) => document.getElementById(id);
const video = $("video");
const WINDOW_MS = 60000;
const samples = [];
let lastSeen = 0;
let ticks = 0;

const setStatus = (text, bad) => {
  $("status").textContent = text;
  $("status").className = bad ? "bad" : "";
};

const publish = async () => {
  const now = Date.now();
  while (samples.length && now - samples[0].t > WINDOW_MS) samples.shift();
  const avg = averageSamples(samples.map((s) => s.v));
  if (avg && samples.length >= 5) {
    chrome.runtime.sendMessage({ type: "face", features: avg, n: samples.length });
  }
  await chrome.storage.local.set({ cameraStatus: { on: true, at: now, n: samples.length, seen: lastSeen } });
  $("detail").textContent = samples.length + " face samples in the last minute" + (lastSeen ? "" : ", no face seen yet");
};

const start = async () => {
  try {
    setStatus("Loading face model");
    const fileset = await FilesetResolver.forVisionTasks(chrome.runtime.getURL("mediapipe/wasm"));
    const landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: chrome.runtime.getURL("face_landmarker.task"), delegate: "CPU" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
    setStatus("Waiting for camera permission");
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    await video.play();
    stream.getVideoTracks()[0].addEventListener("ended", () => setStatus("Camera stopped", true));
    setStatus("Camera running");
    const ticker = new Worker("ticker.js");
    ticker.onmessage = () => {
      if (video.readyState < 2) return;
      const res = landmarker.detectForVideo(video, performance.now());
      const v = sampleFromResult(res);
      if (v) {
        samples.push({ t: Date.now(), v });
        lastSeen = Date.now();
      }
      ticks += 1;
      if (ticks % 10 === 0) publish();
    };
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    if (/face_landmarker|Failed to fetch|404|model/i.test(msg)) {
      setStatus("Model file missing: download face_landmarker.task into the extension folder", true);
    } else {
      setStatus("Error: " + msg, true);
    }
    chrome.storage.local.set({ cameraStatus: { on: false, at: Date.now(), error: msg } });
  }
};

window.addEventListener("beforeunload", () => {
  chrome.storage.local.set({ cameraStatus: { on: false, at: Date.now() } });
});

start();
