export const FACE_KEYS = [
  "SyHeadOrientation", "SxHeadOrientation", "SzHeadOrientation",
  "SmouthOpen", "SleftEyeClosed", "SrightEyeClosed",
  "SleftEyebrowLowered", "SleftEyebrowRaised", "SrightEyebrowLowered", "SrightEyebrowRaised",
  "SgazeDirectionForward", "SgazeDirectionLeft", "SgazeDirectionRight",
  "SAu01_InnerBrowRaiser", "SAu02_OuterBrowRaiser", "SAu04_BrowLowerer", "SAu05_UpperLidRaiser",
  "SAu06_CheekRaiser", "SAu07_LidTightener", "SAu09_NoseWrinkler", "SAu10_UpperLipRaiser",
  "SAu12_LipCornerPuller", "SAu14_Dimpler", "SAu15_LipCornerDepressor", "SAu17_ChinRaiser",
  "SAu20_LipStretcher", "SAu23_LipTightener", "SAu24_LipPressor", "SAu25_LipsPart",
  "SAu26_JawDrop", "SAu27_MouthStretch", "SAu43_EyesClosed",
];

const DEG = 180 / Math.PI;
const bin = (x, t) => (x > t ? 1 : 0);
const inten = (x) => (Math.max(0, x - 0.1) / 0.9) * 5;

export function headAngles(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  return {
    pitch: Math.atan2(r21, r22) * DEG,
    yaw: Math.asin(Math.max(-1, Math.min(1, -r20))) * DEG,
    roll: Math.atan2(r10, r00) * DEG,
  };
}

export function sampleFromResult(res) {
  const cats = res && res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
  const mat = res && res.facialTransformationMatrixes && res.facialTransformationMatrixes[0];
  if (!cats || !mat) return null;
  const b = {};
  for (const c of cats) b[c.categoryName] = c.score;
  const g = (n) => b[n] || 0;
  const mx = (a, c) => Math.max(g(a), g(c));
  const { pitch, yaw, roll } = headAngles(mat.data);
  const h = (g("eyeLookOutLeft") + g("eyeLookInRight") - g("eyeLookInLeft") - g("eyeLookOutRight")) / 2;
  const left = h > 0.2 ? 1 : 0;
  const right = h < -0.2 ? 1 : 0;
  return {
    SyHeadOrientation: yaw,
    SxHeadOrientation: pitch,
    SzHeadOrientation: roll,
    SmouthOpen: bin(g("jawOpen"), 0.15),
    SleftEyeClosed: bin(g("eyeBlinkLeft"), 0.5),
    SrightEyeClosed: bin(g("eyeBlinkRight"), 0.5),
    SleftEyebrowLowered: bin(g("browDownLeft"), 0.35),
    SleftEyebrowRaised: bin(g("browOuterUpLeft"), 0.35),
    SrightEyebrowLowered: bin(g("browDownRight"), 0.35),
    SrightEyebrowRaised: bin(g("browOuterUpRight"), 0.35),
    SgazeDirectionForward: left || right ? 0 : 1,
    SgazeDirectionLeft: left,
    SgazeDirectionRight: right,
    SAu01_InnerBrowRaiser: inten(g("browInnerUp")),
    SAu02_OuterBrowRaiser: inten(mx("browOuterUpLeft", "browOuterUpRight")),
    SAu04_BrowLowerer: inten(mx("browDownLeft", "browDownRight")),
    SAu05_UpperLidRaiser: inten(mx("eyeWideLeft", "eyeWideRight")),
    SAu06_CheekRaiser: inten(mx("cheekSquintLeft", "cheekSquintRight")),
    SAu07_LidTightener: inten(mx("eyeSquintLeft", "eyeSquintRight")),
    SAu09_NoseWrinkler: inten(mx("noseSneerLeft", "noseSneerRight")),
    SAu10_UpperLipRaiser: inten(mx("mouthUpperUpLeft", "mouthUpperUpRight")),
    SAu12_LipCornerPuller: inten(mx("mouthSmileLeft", "mouthSmileRight")),
    SAu14_Dimpler: inten(mx("mouthDimpleLeft", "mouthDimpleRight")),
    SAu15_LipCornerDepressor: inten(mx("mouthFrownLeft", "mouthFrownRight")),
    SAu17_ChinRaiser: inten(g("mouthShrugLower")),
    SAu20_LipStretcher: inten(mx("mouthStretchLeft", "mouthStretchRight")),
    SAu23_LipTightener: inten(mx("mouthRollLower", "mouthRollUpper")),
    SAu24_LipPressor: inten(mx("mouthPressLeft", "mouthPressRight")),
    SAu25_LipsPart: inten(g("jawOpen")),
    SAu26_JawDrop: inten(Math.max(0, g("jawOpen") - 0.2)),
    SAu27_MouthStretch: inten(Math.max(0, g("jawOpen") - 0.5)),
    SAu43_EyesClosed: inten(Math.min(g("eyeBlinkLeft"), g("eyeBlinkRight"))),
  };
}

export function averageSamples(list) {
  if (!list.length) return null;
  const out = {};
  for (const k of FACE_KEYS) out[k] = list.reduce((s, x) => s + x[k], 0) / list.length;
  return out;
}
