// Builds presentation/sar_cvnn_project.pptx:  NODE_PATH=presentation/node_modules node presentation/build_deck.js
// Structure required by the course: (i) introductory theory and its link to Signals & Systems texts (Oppenheim),
// (ii) main work, innovations and results, (iii) applications to real-world problems.
// Visual style follows the group's draft (ppt/initial_draft.pptx): off-white canvas, Source Serif 4 titles with a teal
// kicker, IBM Plex Sans body, JetBrains Mono formulas, thin-bordered cards, navy takeaway bars, course-slide images.
// Numbers: WRITEUP.md (repository runs) and notebook/kaggle_run1 (autofocus with blur on the full chip).
const path = require("path");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/kp/.claude/skills/synced/140cbdfe-3c0e-4d0b-af3a-f61fd41c2bb0_d8a048bc-b373-4889-b89e-3b36bdbe69dd/pptx/scripts/apply_theme.js");

const OUT = path.join(__dirname, "sar_cvnn_project.pptx");
const IMG = (f) => path.join(__dirname, "img", f);

const THEME = {   // the draft's theme
  name: "SAR Editorial", headFontFace: "Source Serif 4", bodyFontFace: "IBM Plex Sans",
  colors: { dk1: "475266", lt1: "F6F4EE", dk2: "737B88", lt2: "E5E4E0",
    accent1: "136F6B", accent2: "B84A33", accent3: "A86B0C", accent4: "4FD1C5", accent5: "172A45", accent6: "4F6FA8",
    hlink: "0563C1", folHlink: "954F72" },
};
const MONO = "JetBrains Mono";
const HEX = { head: "0F1B2D", body: "475266", mute: "737B88", canvas: "F6F4EE", card: "FCFBF8", line: "D6D2C4", connect: "E1EEEB",
  navy: "0F1B2D", navyCard: "1B3050", navyLine: "2E4566", teal: "136F6B", tealLight: "4FD1C5", terra: "B84A33",
  ochre: "A86B0C", slate: "4F6FA8", gray: "8A94A3", grid: "E5E4E0", ice: "C9D3E0", redPale: "F6E3DE" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in, as the draft
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Exact symmetry for complex-valued neural networks on coherent SAR";
const W = 13.333, M = 0.55;

async function icon(name, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: String(size) }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({ title: "DARK", background: { color: HEX.navy }, objects: [] });
const FOOT = { "": "Complex-valued networks for coherent SAR", i: "Complex-valued networks for coherent SAR · Part (i)",
  ii: "Complex-valued networks for coherent SAR · Part (ii)", iii: "Complex-valued networks for coherent SAR · Part (iii)" };
for (const [k, foot] of Object.entries(FOOT)) {
  pres.defineSlideMaster({
    title: "CONTENT" + (k ? "_" + k.toUpperCase() : ""), background: { color: HEX.canvas }, margin: [0.5, 0.55, 0.6, 0.55],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.72, w: W - 2 * M, h: 0.6, fontFace: THEME.headFontFace,
        fontSize: 26, bold: false, color: HEX.head, valign: "top", align: "left", margin: 0 }, text: "" } },
      { text: { text: foot, options: { x: M, y: 6.95, w: 8, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.mute, margin: 0 } } },
    ],
    slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.mute, align: "right" },
  });
}

// ---------------------------------------------------------------- helpers
const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: HEX.body,
  fontSize: 14, margin: 0, valign: "top" }, o));
const kick = (slide, text, color = HEX.teal, x = M, y = 0.42, w = W - 2 * M) =>
  T(slide, text.toUpperCase(), { x, y, w, h: 0.3, fontSize: 11, bold: true, color, charSpacing: 2 });
function label(slide, text, x, y, w, color = HEX.teal) { T(slide, text.toUpperCase(), { x, y, w, h: 0.3, fontSize: 10.5, bold: true, color, charSpacing: 1.5 }); }
function card(slide, x, y, w, h, fill = HEX.card, line = HEX.line) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, fill: { color: fill }, line: { color: line, width: 0.75 }, objectName: "card" });
}
function connect(slide, x, y, w, h, head, text) {     // the draft's "course connection" callout
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: HEX.connect }, line: { color: HEX.connect }, objectName: "course connection" });
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.06, h, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: "course connection rule" });
  label(slide, head, x + 0.3, y + 0.18, w - 0.5);
  T(slide, text, { x: x + 0.3, y: y + 0.52, w: w - 0.55, h: h - 0.65, fontSize: 13 });
}
function bar(slide, lead, text, y, x = M, w = W - 2 * M, h = 0.55) {   // navy "why it matters" bar
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.04, fill: { color: HEX.navy }, line: { color: HEX.navy }, objectName: "takeaway" });
  T(slide, [{ text: lead + " ", options: { bold: true, color: "FFFFFF" } }, { text, options: { color: "E5E9F0" } }],
    { x: x + 0.25, y, w: w - 0.5, h, fontSize: 13, valign: "middle" });
}
function formula(slide, text, x, y, w, h = 0.5) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.04, fill: { color: HEX.navy }, line: { color: HEX.navy }, objectName: "formula" });
  T(slide, text, { x: x + 0.2, y, w: w - 0.4, h, fontFace: MONO, fontSize: 13, color: "FFFFFF", valign: "middle" });
}
function figure(slide, file, x, y, w, h, alt, caption) {  // image in a thin-bordered white frame, as in the draft
  card(slide, x, y, w, h, "FFFFFF");
  slide.addImage({ path: IMG(file), x: x + 0.1, y: y + 0.1, w: w - 0.2, h: h - 0.2, altText: alt, sizing: { type: "contain", w: w - 0.2, h: h - 0.2 } });
  if (caption) T(slide, caption, { x, y: y + h + 0.08, w, h: 0.5, fontSize: 11, color: HEX.mute });
}
function boxNum(slide, x, y, n, fill = HEX.teal, d = 0.42) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: d, h: d, rectRadius: 0.05, fill: { color: fill }, line: { color: fill }, objectName: `step ${n}` });
  T(slide, String(n), { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: 14, color: "FFFFFF" });
}
function iconDisc(slide, x, y, d, data, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: "icon disc" });
  slide.addImage({ data, x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, altText: "icon" });
}
function statCard(slide, x, y, w, h, big, small, color) {
  card(slide, x, y, w, h);
  T(slide, big, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.65, fontFace: THEME.headFontFace, fontSize: 30, color, valign: "bottom" });
  T(slide, small, { x: x + 0.25, y: y + 0.88, w: w - 0.5, h: h - 1.0, fontSize: 12.5 });
}
function flowBox(slide, x, y, w, h, text, key = false, bad = false) {
  const fill = key ? HEX.teal : bad ? HEX.redPale : "FFFFFF", line = key ? HEX.teal : bad ? HEX.terra : HEX.body;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.04, fill: { color: fill }, line: { color: line, width: 0.75 }, objectName: "flow box" });
  T(slide, text, { x: x + 0.08, y, w: w - 0.16, h, fontSize: 12, align: "center", valign: "middle", color: key ? "FFFFFF" : HEX.head });
}
const arrowTxt = (slide, x, y) => T(slide, "→", { x, y, w: 0.35, h: 0.4, fontSize: 18, color: HEX.body, align: "center", valign: "middle" });
const CHART = {
  catAxisLabelColor: HEX.body, valAxisLabelColor: HEX.mute, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false, legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.body,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10.5, dataLabelColor: HEX.head, titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: HEX.head,
};
const chart = (o) => Object.assign({}, CHART, o);
function chartCard(slide, x, y, w, h, type, data, o) { card(slide, x, y, w, h, "FFFFFF"); slide.addChart(type, data, chart(Object.assign({ x: x + 0.1, y: y + 0.1, w: w - 0.2, h: h - 0.2 }, o))); }
function partSlide(num, name, kicker, items, note, section) {
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: section });
  kick(s, kicker, HEX.tealLight, M, 1.2);
  T(s, num, { x: M, y: 1.55, w: 4, h: 1.6, fontFace: THEME.headFontFace, fontSize: 80, color: HEX.tealLight, valign: "bottom" });
  T(s, name, { x: M, y: 3.3, w: 11.8, h: 0.9, fontFace: THEME.headFontFace, fontSize: 34, color: "FFFFFF", valign: "top" });
  items.forEach((t, i) => {
    const x = M + (i % 3) * 4.12, y = 4.45 + Math.floor(i / 3) * 0.95;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.95, h: 0.78, rectRadius: 0.05, fill: { color: HEX.navyCard }, line: { color: HEX.navyLine, width: 0.75 }, objectName: "part item" });
    T(s, t, { x: x + 0.2, y, w: 3.55, h: 0.78, fontSize: 13, color: "E5E9F0", valign: "middle" });
  });
  s.addNotes(note);
}
function iconCards(s, items) {   // 2 x 2 icon cards
  items.forEach(([i, h, t, c], k) => {
    const x = M + (k % 2) * 6.2, y = 1.5 + Math.floor(k / 2) * 2.25;
    card(s, x, y, 6.03, 2.05);
    iconDisc(s, x + 0.3, y + 0.35, 0.75, ICONS[i], c);
    T(s, h, { x: x + 1.3, y: y + 0.3, w: 4.5, h: 0.45, fontSize: 16, bold: true, color: HEX.head, valign: "middle" });
    T(s, t, { x: x + 1.3, y: y + 0.85, w: 4.5, h: 1.1, fontSize: 12.5 });
  });
}
const ICONS = {};

(async () => {
  for (const n of ["FaPlane", "FaCity", "FaWater", "FaTree", "FaWifi", "FaHeartbeat", "FaWaveSquare", "FaSatelliteDish", "FaShieldAlt",
    "FaLayerGroup", "FaCrosshairs", "FaSearchLocation", "FaBalanceScale", "FaSlidersH", "FaCheckCircle"]) ICONS[n] = await icon(n, "FFFFFF");
  let s;

  // ================================================================== title
  pres.addSection({ title: "Opening" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  kick(s, "Signals & Systems meets deep learning", HEX.tealLight, M, 0.7);
  T(s, "Exact Symmetry, Canonicalization, and Empirical Limits of Complex-Valued Neural Networks for Coherent SAR",
    { x: M, y: 1.15, w: 11.2, h: 2.2, fontFace: THEME.headFontFace, fontSize: 36, color: "FFFFFF" });
  T(s, "From classical Signals & Systems to equivariant deep learning on real radar data", { x: M, y: 3.45, w: 11, h: 0.5, fontSize: 17, color: HEX.ice });
  [["Key question 1", "Can complex-valued CNNs be made exactly invariant to the physical nuisances of coherent radar?"],
   ["Key question 2", "On real SAR data, when does phase actually beat amplitude alone?"]].forEach(([h, t], i) => {
    const x = M + i * 4.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.6, w: 4.4, h: 1.35, rectRadius: 0.05, fill: { color: HEX.navyCard }, line: { color: HEX.navyLine, width: 0.75 }, objectName: "key question" });
    label(s, h, x + 0.25, 4.78, 3.9, HEX.tealLight);
    T(s, t, { x: x + 0.25, y: 5.12, w: 3.95, h: 0.75, fontSize: 13, color: "E5E9F0" });
  });
  T(s, "Kingshuk Patra and team  ·  December 2026", { x: M, y: 6.6, w: 8, h: 0.35, fontSize: 12, color: HEX.ice });
  s.addNotes("One sentence: we make complex-valued networks exactly invariant to the nuisances of coherent radar images, and test on real SAR data when the phase actually helps.");

  // ================================================================== answers + roadmap
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  kick(s, "Overview");
  s.addText("The Answers, and the Three Parts of This Talk", { placeholder: "title" });
  [["~10⁻¹⁵", "exact invariance to global phase, circular shifts and Doppler ramps, verified numerically", HEX.teal],
   ["+2.9 pts", "overall accuracy from the polarimetric phase on quad-pol data (PolSF), positive on every seed", HEX.ochre],
   ["86–88 %", "amplitude network with classical autofocus (PGA) under every motion blur; undefended: down to 41 %", HEX.terra]]
    .forEach(([b, t, c], i) => statCard(s, M + i * 4.12, 1.5, 3.95, 2.05, b, t, c));
  [["Part (i)", "Theory, through Signals & Systems", "complex baseband, LTI and multirate, Fourier pairs, the no-go result, correlation"],
   ["Part (ii)", "Main work, innovations, results", "exact symmetric networks, invariant-first, canonicalisers; four real datasets"],
   ["Part (iii)", "Real-world applications", "drone SAR, polarimetric mapping, robust deployment, other coherent sensors"]].forEach(([k, h, t], i) => {
    const x = M + i * 4.12;
    card(s, x, 3.8, 3.95, 2.0);
    label(s, k, x + 0.25, 3.97, 3.4);
    T(s, h, { x: x + 0.25, y: 4.3, w: 3.45, h: 0.45, fontSize: 15, bold: true, color: HEX.head });
    T(s, t, { x: x + 0.25, y: 4.77, w: 3.45, h: 0.9, fontSize: 12.5 });
  });
  bar(s, "Also:", "phase did not help for target recognition (MSTAR) or dual-pol land cover (Sentinel-1 HH + HV) — as scattering physics predicts.", 6.05);
  s.addNotes("Lead with the conclusions, then the roadmap.");

  // ================================================================== PART I
  pres.addSection({ title: "Part (i): Theory" });
  partSlide("(i)", "Introductory Theory and Signals & Systems", "Part (i)",
    ["SAR pixels as complex baseband signals", "LTI systems, downsampling, polyphase", "Fourier pairs behind the four nuisances",
     "Why shifts and Doppler cannot both be handled", "Correlation: the estimator behind every fix", "What the theory asks of a network"],
    "Part (i) connects the problem to Oppenheim & Willsky (Signals and Systems) and Oppenheim & Schafer (Discrete-Time Signal Processing), and to the course slides.", "Part (i): Theory");

  // I.1 complex baseband
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("Complex Signals in SAR: Amplitude, Phase, Speckle", { placeholder: "title" });
  T(s, "Every coherent SAR pixel is a complex baseband signal:", { x: M, y: 1.5, w: 6.2, h: 0.35, bold: true, color: HEX.head });
  formula(s, "z[n,m] = |z[n,m]| · e^(jθ[n,m])", M, 1.9, 6.2);
  T(s, [
    { text: "Phase ", options: { bold: true, color: HEX.head } },
    { text: "is twice the sensor-to-target range, modulo the wavelength (a few cm). The global phase e^(jφ) is physically arbitrary; only relative phase carries scene information.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Speckle: ", options: { bold: true, color: HEX.head } },
    { text: "many sub-cell scatterers interfere with random phases, so the single-pixel phase looks like noise (right).", options: {} },
  ], { x: M, y: 2.6, w: 6.2, h: 2.2, fontSize: 13.5 });
  figure(s, "amp_phase.png", 7.0, 1.5, 5.78, 2.95, "MSTAR chip amplitude and phase", "MSTAR T72 chip: amplitude shows the vehicle and its shadow; the phase looks random (speckle).");
  connect(s, M, 5.15, W - 2 * M, 1.3, "Course connection · Signals & Systems slides (next slide)",
    "The course's complex exponential C·e^(jω₀t), with C = |C|·e^(jθ), is the SAR pixel: a carrier phase offset φ₀ only turns the phasor, leaving the envelope |C| and the modulation structure unchanged.");
  s.addNotes("The phase image looks random; that is speckle, and it is why naive complex networks struggle.");

  // I.1b course link: complex exponentials
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Course slides");
  s.addText("Course Link: Complex Exponentials and Phase", { placeholder: "title" });
  figure(s, "course/image-3-1.png", M, 1.5, 4.2, 3.55, "Course slide: periodic complex exponential", "Periodic complex exponential: a rotating phasor");
  figure(s, "course/image-3-2.png", M + 4.4, 1.5, 4.2, 3.55, "Course slide: general complex exponential", "General complex exponential: C = |C|e^(jθ)");
  card(s, 9.35, 1.5, 3.43, 3.55);
  label(s, "Read across to SAR", 9.6, 1.68, 3.0);
  T(s, [
    { text: "C = |C|·e^(jθ) is the SAR pixel z.", options: { bold: true, color: HEX.head, breakLine: true } },
    { text: "A carrier phase offset changes θ only; the envelope is untouched.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "A Doppler ramp is the same rotating phasor, now along the spatial axes.", options: {} },
  ], { x: 9.6, y: 2.05, w: 2.95, h: 2.85, fontSize: 13 });
  bar(s, "Why it matters:", "the global phase is a rotation of the phasor, so any feature that depends on it is a shortcut, not scene information.", 5.75);
  s.addNotes("Source: Signals & Systems course slides (basics of signal processing).");

  // I.2 LTI, downsampling, polyphase
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("Shift Invariance, Downsampling, Polyphase", { placeholder: "title" });
  T(s, [
    { text: "LTI ⇒ shift-equivariant. ", options: { bold: true, color: HEX.head } }, { text: "Convolution commutes with shifts: T_s(h * x) = h * (T_s x).", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Downsampling breaks it. ", options: { bold: true, color: HEX.head } }, { text: "y[n] = x[2n] is periodically shift-varying: a 1-sample shift selects a different sub-grid.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Polyphase. ", options: { bold: true, color: HEX.head } }, { text: "Split x into four sub-grids Poly_k(x), k ∈ {0, 1, 2, 3} (even / odd rows and columns).", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Learnable polyphase sampling ", options: { bold: true, color: HEX.head } }, { text: "(LPS; Gabot et al., 2026) scores each Poly_k with a shift-invariant selector and keeps the best one.", options: {} },
  ], { x: M, y: 1.5, w: 6.3, h: 3.5, fontSize: 13.5 });
  card(s, 7.15, 1.5, 5.63, 3.55, "FFFFFF");
  T(s, "4 × 4 GRID → POLYPHASE", { x: 7.15, y: 1.65, w: 5.63, h: 0.3, fontSize: 10.5, bold: true, color: HEX.teal, align: "center", charSpacing: 1.5 });
  const pc = [HEX.teal, HEX.ochre, HEX.slate, HEX.terra];
  const g0x = 9.12, g0y = 2.05, cs = 0.42;
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    const k = (r % 2) * 2 + (c % 2);
    s.addShape(pres.shapes.RECTANGLE, { x: g0x + c * cs, y: g0y + r * cs, w: cs - 0.04, h: cs - 0.04, fill: { color: pc[k] }, line: { color: "FFFFFF", width: 1 }, objectName: "pixel" });
    T(s, String(k), { x: g0x + c * cs, y: g0y + r * cs, w: cs - 0.04, h: cs - 0.04, fontSize: 11, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
  }
  ["Poly₀", "Poly₁", "Poly₂", "Poly₃"].forEach((t, k) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 7.6 + k * 1.2, y: 3.88, w: 1.05, h: 0.36, fill: { color: pc[k] }, line: { color: pc[k] }, objectName: "poly" });
    T(s, t, { x: 7.6 + k * 1.2, y: 3.88, w: 1.05, h: 0.36, fontSize: 11, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
  });
  flowBox(s, 7.6, 4.42, 4.65, 0.42, "Selector picks k* = argmax f(Poly_k x)", true);
  connect(s, M, 5.3, W - 2 * M, 1.3, "Course connection · Signals & Systems slides (next slide)",
    "DT LTI systems are convolutions, so they commute with shifts. The radix-2 FFT split into even / odd samples is the 1D polyphase decomposition (Oppenheim & Schafer, Ch. 4). Circular padding keeps the boundary periodic, as exact shift equivariance requires.");
  s.addNotes("LPS is from Gabot et al.; our extension adds the global-phase symmetry (Part ii).");

  // I.2b course link: LTI and FFT
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Course slides");
  s.addText("Course Link: LTI Systems, Convolution and the FFT Split", { placeholder: "title" });
  figure(s, "course/image-5-1.png", M, 1.5, 4.5, 3.5, "Course slide: DT LTI system as convolution", "Linearity + time invariance ⇒ convolution");
  figure(s, "course/image-5-2.png", M + 4.7, 1.5, 3.4, 3.5, "Course slide: FFT even/odd split", "FFT: even and odd samples");
  card(s, 9.45, 1.5, 3.33, 3.5);
  label(s, "Read across to CNNs", 9.7, 1.68, 2.9);
  T(s, [
    { text: "h[n − k] carries the shift: convolution commutes with shifts.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "x[2n] and x[2n+1] are the 1D polyphase components; in 2D there are 4.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Stride 2 keeps one component, so it is not shift-invariant.", options: { bold: true, color: HEX.head } },
  ], { x: 9.7, y: 2.05, w: 2.85, h: 2.85, fontSize: 13 });
  bar(s, "Why it matters:", "convolution layers are exactly equivariant; the break comes from downsampling, which is what LPS repairs.", 5.75);
  s.addNotes("Source: Signals & Systems course slides (basics of signal processing; Fourier transforms).");

  // I.3 Fourier pairs table
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("The Four-Level Hierarchy of SAR Nuisances", { placeholder: "title" });
  const th = (t) => ({ text: t, options: { bold: true, color: HEX.head, fill: { color: HEX.connect }, fontSize: 12.5 } });
  s.addTable([
    [th("Nuisance"), th("Spatial operator"), th("Fourier-domain effect"), th("|z| preserved?")],
    ["1. Global phase U(1)", "z[n] · e^(jφ); commutes with shifts", "constant phase on every bin", "yes"],
    ["2. Spatial shift ℤ²", "z[n − n₀]", "linear phase e^(−jωn₀)", "moves"],
    ["3. Residual Doppler", "z[n] · e^(jω₀n); does not commute with shifts", "spectrum shifted by ω₀", "yes"],
    ["4. Platform-motion error", "all-pass filtering along azimuth", "Z(k) · e^(jφ(k)), non-linear φ", "no — defocus"],
  ], { x: M, y: 1.5, w: W - 2 * M, colW: [2.7, 4.0, 3.6, 1.93], fontFace: THEME.bodyFontFace, fontSize: 12.5, color: HEX.body, rowH: 0.5,
    valign: "middle", border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: "FFFFFF" }, margin: [0, 0.12, 0, 0.12] });
  connect(s, M, 4.3, W - 2 * M, 1.3, "Course connection · Fourier properties (next slide)",
    "Time shifting ↔ linear phase; multiplication by a complex exponential (modulation) ↔ shift of the spectrum (Doppler). A non-linear phase φ(k), unlike a linear one, is not a pure delay: it is a dispersive all-pass response, i.e. smearing — defocus.");
  bar(s, "Key point:", "the first three only change phases, so |z| is untouched; the fourth changes the amplitude image itself.", 5.85);
  s.addNotes("This table is the spine of the talk: each row gets a dedicated tool in Part (ii).");

  // I.3b course link: shift and modulation properties
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Course slides");
  s.addText("Course Link: Shift and Modulation Properties", { placeholder: "title" });
  figure(s, "course/image-7-1.png", M, 1.5, 6.3, 3.65, "Course slide: properties of Fourier series", "Properties of Fourier series");
  card(s, 7.1, 1.5, 5.68, 3.65);
  label(s, "What to notice", 7.35, 1.68, 5.2);
  T(s, [
    { text: "Time shifting: ", options: { bold: true, color: HEX.head } }, { text: "x(t − t₀) ↔ e^(−jkω₀t₀)·a_k. A shift is a linear phase (level 2).", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Multiplication: ", options: { bold: true, color: HEX.head } }, { text: "x(t)·y(t) ↔ Σ a_l b_(k−l). With y = e^(jMω₀t), this gives a_(k−M): modulation shifts the spectrum (level 3, Doppler).", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Parseval: ", options: { bold: true, color: HEX.head } }, { text: "energy is the same in both domains, so a phase-only change redistributes energy rather than removing it (level 4).", options: {} },
  ], { x: 7.35, y: 2.05, w: 5.2, h: 3.0, fontSize: 13 });
  bar(s, "Why it matters:", "shifts and modulations are dual operations that do not commute, which sets up the Heisenberg no-go result.", 5.75);
  s.addNotes("Source: Signals & Systems course slides (Fourier transforms). The modulation case is derived from the multiplication property.");

  // I.4 course link: eigenfunctions
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Course slides");
  s.addText("Course Link: Eigenfunctions and Frequency Response", { placeholder: "title" });
  figure(s, "course/image-8-1.png", M, 1.5, 6.0, 2.95, "Course slide: signals as linear combination of basis signals", "Complex exponentials are eigenfunctions of LTI systems");
  figure(s, "course/image-8-2.png", M + 6.2, 1.5, 6.03, 2.95, "Course slide: response through an LTI system", "Through an LTI system: a_k → a_k · H(jkω₀)");
  bar(s, "Why it matters:", "an LTI layer only scales each frequency by H. Modulation moves energy between frequencies, so only a constant H can commute with it.", 5.1, M, W - 2 * M, 0.75);
  s.addNotes("Source: Signals & Systems course slides (Fourier transforms). This is the bridge to the next slide.");

  // I.5 Heisenberg no-go
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("Shifts and Modulations Cannot Both Be Linearly Equivariant", { placeholder: "title" });
  formula(s, "Weyl–Heisenberg relation on a circular axis of length N:   T_s M_k = e^(2πjks/N) M_k T_s", M, 1.5, W - 2 * M);
  [["Shift-equivariant", "⇒ circular convolution", "⇒ diagonal in the DFT basis: H[k]"],
   ["Doppler-equivariant", "modulation shifts the DFT bins", "⇒ H[k] = H[k − k₀] for every k₀"],
   ["Both", "⇒ H[k] is constant", "⇒ the filter is c · δ[n]: no spatial processing"]].forEach(([h, a, b], i) => {
    const x = M + i * 4.12;
    card(s, x, 2.25, 3.95, 2.2, i === 2 ? HEX.connect : HEX.card);
    boxNum(s, x + 0.25, 2.45, i + 1);
    T(s, h, { x: x + 0.8, y: 2.45, w: 2.9, h: 0.42, fontSize: 15, bold: true, color: HEX.head, valign: "middle" });
    T(s, a, { x: x + 0.25, y: 3.1, w: 3.45, h: 0.5, fontSize: 13 });
    T(s, b, { x: x + 0.25, y: 3.6, w: 3.45, h: 0.75, fontSize: 13, bold: true, color: i === 2 ? HEX.teal : HEX.head });
  });
  card(s, M, 4.7, 7.4, 1.1);
  label(s, "Proposition 3 · Heisenberg no-go", M + 0.25, 4.82, 6.9);
  T(s, "Any linear spatial layer commuting with all shifts and all modulations is a scalar multiple of the identity (1 × 1 channel mixing for C channels). Verified: dimension 1.", { x: M + 0.25, y: 5.12, w: 6.9, h: 0.65, fontSize: 12.5 });
  connect(s, 8.15, 4.7, 4.63, 1.1, "Course connection", "DFT diagonalises circular convolution; modulation ↔ circular frequency shift.");
  bar(s, "Takeaway:", "no spatial CNN can be modulation-equivariant; residual Doppler must be removed at the input (canonicalisation, Part ii).", 6.05);
  s.addNotes("Proposition 3 in the writeup.");

  // I.6 correlation
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("Correlation: the Estimator Behind Every Fix", { placeholder: "title" });
  [["Zero lag · Hermitian products", "z_i · conj(z_j)", "unchanged by any global phase; a complete set of phase invariants. For polarimetric data they form the covariance matrix.", "cross-power, cross-spectrum", HEX.teal],
   ["Lag 1 in space", "Σ z[n+1]·conj(z[n])", "gains exactly e^(jω₀) under a Doppler ramp, so its angle estimates the ramp; demodulating removes it.", "autocorrelation, frequency estimation", HEX.ochre],
   ["Lag 1 in frequency", "Σ Z(k+1)·conj(Z(k))", "measures the slope of a spectral phase error; integrating it recovers the error — the basis of autofocus.", "group delay of an all-pass system", HEX.terra]]
    .forEach(([h, f, t, l, c], i) => {
      const x = M + i * 4.12;
      card(s, x, 1.5, 3.95, 4.3);
      label(s, h, x + 0.25, 1.67, 3.5, c);
      formula(s, f, x + 0.25, 2.1, 3.45, 0.48);
      T(s, t, { x: x + 0.25, y: 2.8, w: 3.45, h: 1.9, fontSize: 13 });
      T(s, "Course concept: " + l, { x: x + 0.25, y: 4.9, w: 3.45, h: 0.75, fontSize: 12, italic: true, color: c });
    });
  bar(s, "Why it matters:", "all three tools are correlations, so they are computed exactly from the data — no learning, no approximation.", 6.05);
  s.addNotes("Each column is a textbook concept turned into a network component in Part (ii).");

  // I.7 design rules
  s = pres.addSlide({ masterName: "CONTENT_I", sectionTitle: "Part (i): Theory" });
  kick(s, "Part (i) · Theory & Signals and Systems");
  s.addText("What the Theory Asks of a Network", { placeholder: "title" });
  iconCards(s, [["FaBalanceScale", "No bias, no complex batch norm", "a fixed offset or a 2 × 2 whitening of [Re, Im] breaks the global-phase symmetry", HEX.teal],
    ["FaSlidersH", "Magnitude norm, circular padding", "a real gain keeps phase equivariance; circular padding keeps shift equivariance", HEX.ochre],
    ["FaLayerGroup", "Phase-invariant readout", "end on magnitudes or Hermitian / coherency features", HEX.slate],
    ["FaCrosshairs", "Canonicalise the rest", "Doppler and motion errors are removed at the input with correlation estimators", HEX.terra]]);
  bar(s, "Next:", "Part (ii) implements these four rules and tests them on real SAR data.", 6.05);
  s.addNotes("These four rules are what Part (ii) implements and tests.");

  // ================================================================== PART II
  pres.addSection({ title: "Part (ii): Work and results" });
  partSlide("(ii)", "Main Work, Innovations and Results", "Part (ii)",
    ["Exact ℤ² × U(1)-equivariant complex LPS", "Invariant-first architecture", "Exact Doppler and autofocus canonicalisers",
     "Physically ordered testing", "Four real SAR datasets, 178 training runs", "Results per dataset"],
    "Part (ii): our contribution. Innovations first, then results per dataset.", "Part (ii): Work and results");

  // II.1 symmetry audit
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Innovation 1");
  s.addText("Exact ℤ² × U(1)-Equivariant Complex LPS", { placeholder: "title" });
  card(s, M, 1.5, 4.6, 2.15);
  label(s, "Proposition 1", M + 0.25, 1.67, 4.1);
  T(s, "If the LPS selector score f(Poly_k z) is both shift- and phase-invariant, downsampling is exactly equivariant to shifts × global phase — even sample by sample under Gumbel noise.", { x: M + 0.25, y: 2.0, w: 4.1, h: 1.55, fontSize: 13 });
  card(s, M, 3.85, 4.6, 2.0);
  label(s, "The G-equivariant fix", M + 0.25, 4.02, 4.1);
  T(s, "Bias-free complex convolutions + magnitude norm (z / RMS|z| · g) + modReLU + circular padding + invariant readout ⇒ 0 % flips, error 2–3 × 10⁻¹⁶.", { x: M + 0.25, y: 4.35, w: 4.1, h: 1.4, fontSize: 13 });
  chartCard(s, 5.35, 1.5, 7.43, 4.35, pres.charts.BAR, [{ name: "flips", labels: ["G-equivariant blocks (ours)", "convolution bias", "complex batch norm", "MLP selector", "PolyDec selector", "MSoftmax selector"],
    values: [0, 11, 45, 60, 65, 79] }], { barDir: "bar", chartColors: [HEX.terra], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0",
    valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: false, showTitle: true, title: "Symmetry audit: % of LPS choices that flip under a random global phase (288 rotations)", barGapWidthPct: 55 });
  bar(s, "Also:", "with standard blocks, a model trained at one phase loses a phase-sensitive class at another (25–31 % recall); ours keeps 86.5 %.", 6.05);
  s.addNotes("Synthetic polarimetric data; the shortcut experiment is in WRITEUP section 4.");

  // II.2 invariant-first
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Innovation 2");
  s.addText("Deep Complex LPS Fails on Speckle; Invariant-First Works", { placeholder: "title" });
  label(s, "LPSClassifier · deep complex", M, 1.5, 6);
  flowBox(s, M, 1.85, 2.3, 0.62, "complex LPS blocks");
  arrowTxt(s, M + 2.33, 1.95);
  flowBox(s, M + 2.7, 1.85, 2.3, 0.62, "sums random speckle phasors");
  arrowTxt(s, M + 5.03, 1.95);
  flowBox(s, M + 5.4, 1.85, 2.3, 0.62, "fails: 29.9–68.6 %", false, true);
  label(s, "InvClassifier · invariant-first", M, 2.75, 6);
  flowBox(s, M, 3.1, 2.3, 0.62, "1. learned 5×5 complex filter bank");
  arrowTxt(s, M + 2.33, 3.2);
  flowBox(s, M + 2.7, 3.1, 2.3, 0.62, "2. exact phase invariants", true);
  arrowTxt(s, M + 5.03, 3.2);
  flowBox(s, M + 5.4, 3.1, 2.3, 0.62, "3. real LPS CNN");
  card(s, M, 4.05, 7.7, 1.8);
  label(s, "Numerical fragility", M + 0.25, 4.22, 7.2);
  T(s, "G-Norm/H0 is exact in float64, but its ill-conditioning amplifies float32 rounding (10⁻⁷) about 10⁷×. Invariant-first stays at 100 % phase consistency in float32 (logit change 2–3 × 10⁻⁶).", { x: M + 0.25, y: 4.55, w: 7.2, h: 1.2, fontSize: 13 });
  chartCard(s, 8.5, 1.5, 4.28, 4.35, pres.charts.BAR, [{ name: "accuracy", labels: ["G-Norm/H0", "P-Norm", "Inv-Coh", "Inv-Herm", "Real-Amp"], values: [29.9, 68.6, 84.8, 85.0, 92.1] }],
    { barDir: "bar", chartColors: [HEX.teal], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 100,
      showLegend: false, showTitle: true, title: "MSTAR clean accuracy (%)", barGapWidthPct: 55 });
  bar(s, "Result:", "normal learning restored (84.8–85.0 %), with exact phase invariance by construction.", 6.05);
  s.addNotes("This is the design used for every phase-aware model in the experiments.");

  // II.3 canonicalisers
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Innovation 3");
  s.addText("Exact Doppler and Autofocus Canonicalizers", { placeholder: "title" });
  [["DopplerCanon (+dcanon, Prop. 4)", [["z[n]", 0], ["spatial lag-1 R_a", 1], ["demodulate", 0]],
    "R_a = Σ z[n]·conj(z[n+e_a]); multiply by e^(−j(ω̂₀n₀+ω̂₁n₁))",
    "Exact for any continuous linear ramp (10⁻¹⁵). Accuracy under a ramp equals clean accuracy; costs 3 % circular-roll consistency."],
   ["AutofocusCanon (+afcanon)", [["azimuth FFT Z(k)", 0], ["spectral lag-1 r(k)", 1], ["integrate, multiply", 0]],
    "r(k) = Σ Z(k+1)·conj(Z(k)); φ̂(k) = Σ_(m<k) arg r(m)",
    "Exact for any circular spectral phase error (10⁻¹⁷). Over-quotients: every blurred version maps to one canonical form, not a focused image."]]
    .forEach(([h, chainItems, f, t], k) => {
      const x = M + k * 6.2;
      card(s, x, 1.5, 6.03, 4.3);
      T(s, h, { x: x + 0.25, y: 1.67, w: 5.5, h: 0.4, fontFace: THEME.headFontFace, fontSize: 16, color: HEX.head });
      chainItems.forEach(([c, key], i) => { flowBox(s, x + 0.25 + i * 1.95, 2.25, 1.6, 0.62, c, key === 1); if (i < 2) arrowTxt(s, x + 1.87 + i * 1.95, 2.35); });
      formula(s, f, x + 0.25, 3.1, 5.53, 0.62);
      T(s, t, { x: x + 0.25, y: 3.95, w: 5.53, h: 1.7, fontSize: 13 });
    });
  bar(s, "Limit found by testing:", "the autofocus canonicaliser is exact only for a circular blur on its own window; on real scenes it is approximate.", 6.05);
  s.addNotes("Both canonicalisers are the correlation estimators of Part (i), turned into network front-ends.");

  // II.4 physical ordering
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Methodological finding");
  s.addText("Physical Order of Operations Matters", { placeholder: "title" });
  T(s, [{ text: "The pitfall: ", options: { bold: true, color: HEX.head } }, { text: "amplitude compression z ↦ log(1 + |z|/s)·e^(j∠z) is non-linear and does not commute with the azimuth Fourier transform; a blur is a filter. We corrected the blur test twice.", options: {} }],
    { x: M, y: 1.45, w: W - 2 * M, h: 0.65, fontSize: 13.5 });
  [["Version 1 · incorrect", [["complex z", 0], ["compress log(1+|z|/s)", 0], ["blur", 2], ["network", 0]], "phase models looked +22 to +33 points more robust", HEX.terra],
   ["Version 2 · circular", [["linear z/s", 0], ["crop to 96 × 96", 0], ["blur on the crop", 2], ["network", 0]], "exactly the operator the canonicaliser inverts: flat by construction", HEX.terra],
   ["Version 3 · physical", [["linear z/s", 0], ["blur the full 128 × 128", 1], ["crop, then autofocus", 0], ["compress inside network", 0]], "realistic: PGA best, canonicaliser close but not exact", HEX.teal]]
    .forEach(([h, chainItems, note, c], k) => {
      const y = 2.25 + k * 1.2;
      label(s, h, M, y, 3.0, c);
      chainItems.forEach(([cc, flag], i) => { flowBox(s, M + i * 2.25, y + 0.32, 1.9, 0.6, cc, flag === 1, flag === 2); if (i < 3) arrowTxt(s, M + 1.92 + i * 2.25, y + 0.42); });
      T(s, note, { x: M + 9.15, y: y + 0.32, w: 3.48, h: 0.65, fontSize: 12.5, valign: "middle", color: c });
    });
  bar(s, "Lesson:", "simulate corruptions where they physically occur; a test built on the method's own assumptions cannot test the method.", 6.05);
  s.addNotes("Version 1 was caught in our own review; version 2 by an independent review of the code. Earlier results are kept and marked superseded.");

  // II.5 verification + datasets
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Evidence");
  s.addText("Checked to Machine Precision, Tested on Four Datasets", { placeholder: "title" });
  [["10⁻¹⁵", "polarisation identity, invariant theory, Stokes identities", HEX.teal], ["10⁻¹⁶", "network logits under a global phase or circular shift", HEX.teal],
   ["1", "dimension of filters commuting with shifts and modulations", HEX.ochre], ["10⁻¹⁷", "autofocus canonicaliser, circular phase error", HEX.terra]]
    .forEach(([b, t, c], i) => statCard(s, M + i * 3.09, 1.5, 2.92, 1.95, b, t, c));
  [["MSTAR", "X-band SLC · 10 vehicles · 17° / 15°, all serials", "72 runs"], ["MSTAR + motion blur", "quadratic, vibration, random walk · both axes", "36 runs"],
   ["S1SLC_CVDL", "Sentinel-1 HH + HV · 3 cities · 7 classes", "30 runs"], ["PolSF AIRSAR", "L-band quad-pol · San Francisco · 5 classes", "40 runs"]]
    .forEach(([h, t, n], i) => {
      const x = M + i * 3.09;
      card(s, x, 3.7, 2.92, 2.1);
      label(s, `${i + 1} · ${h}`, x + 0.22, 3.87, 2.55);
      T(s, t, { x: x + 0.22, y: 4.25, w: 2.5, h: 0.95, fontSize: 12.5 });
      T(s, n, { x: x + 0.22, y: 5.25, w: 2.5, h: 0.4, fontSize: 15, bold: true, color: HEX.head });
    });
  bar(s, "Reproduced:", "S1SLC and PolSF were rerun from scratch in one Kaggle notebook (70 more runs) with the same conclusions.", 6.05);
  s.addNotes("Eleven check scripts in checks/. MSTAR uses all serial numbers, not the standard SOC subset.");

  // II.6 MSTAR
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 1 · MSTAR");
  s.addText("Single-Channel SAR ATR and Residual Doppler", { placeholder: "title" });
  const mm = ["Real-Amp", "Real-ReIm", "Inv-Coh", "Inv-Coh+dopaug", "Inv-Coh+dcanon"];
  chartCard(s, M, 1.5, 7.6, 4.3, pres.charts.BAR, [{ name: "clean", labels: mm, values: [92.1, 84.5, 84.8, 87.9, 86.1] },
    { name: "under a 4-bin Doppler ramp (axis 0)", labels: mm, values: [92.1, 47.4, 58.0, 86.3, 86.1] }],
  { barDir: "col", barGrouping: "clustered", chartColors: [HEX.teal, HEX.terra], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: true, legendPos: "b", showTitle: true, title: "accuracy (%), 100 % of the training chips, mean of 3 seeds", barGapWidthPct: 50 });
  statCard(s, 8.35, 1.5, 4.43, 1.35, "92.1 %", "amplitude alone: best on clean chips", HEX.teal);
  statCard(s, 8.35, 2.97, 4.43, 1.35, "100 %", "phase consistency, invariant models ([Re, Im]: 96.3 %)", HEX.slate);
  statCard(s, 8.35, 4.44, 4.43, 1.36, "27–37 pts", "Doppler drop removed by +dcanon: accuracy = clean", HEX.terra);
  bar(s, "Takeaway:", "invariant-first + Doppler handling beats [Re, Im] with exact guarantees; amplitude wins when the data are clean.", 6.05);
  s.addNotes("MSTAR here uses all serial numbers, so the numbers are not directly comparable with the SOC literature.");

  // II.7 motion blur
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 2 · MSTAR with motion blur");
  s.addText("Recognition Under Motion Defocus", { placeholder: "title" });
  figure(s, "blur_anatomy.png", M, 1.5, W - 2 * M, 2.35, "Clean T72 chip, defocused, after PGA, canonical forms");
  [["Real-Amp", "41–46 %", "no defence: 92.1 % clean, falls to 46.1 % (quad 8π) and 41.5 % (random walk)", HEX.terra],
   ["+defaug", "73–83 %", "trained on blur; loses 5 points of clean accuracy", HEX.ochre],
   ["+afcanon", "84–86 %", "flat, though no longer exact; 0–3.5 points below PGA", HEX.slate],
   ["+PGA (best)", "86–88 %", "classical autofocus; within 2 points of its clean score", HEX.teal]]
    .forEach(([h, b, t, c], i) => {
      const x = M + i * 3.09;
      card(s, x, 4.05, 2.92, 1.8);
      label(s, h, x + 0.22, 4.17, 2.5, c);
      T(s, b, { x: x + 0.22, y: 4.45, w: 2.5, h: 0.55, fontFace: THEME.headFontFace, fontSize: 24, color: c, valign: "middle" });
      T(s, t, { x: x + 0.22, y: 5.03, w: 2.5, h: 0.8, fontSize: 11.5 });
    });
  bar(s, "Setup:", "blur on the full 128 × 128 chip, then the 96 × 96 crop; axis 0, 100 % data, 3 seeds (Kaggle notebook run).", 6.05);
  s.addNotes("Error families: quadratic π–8π, vibration, random walk. Axis 0 is most likely azimuth.");

  // II.8 motion blur chart
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 2 · MSTAR with motion blur");
  s.addText("Classical Autofocus Wins; the Canonicalizer Is Close", { placeholder: "title" });
  const errs = ["clean", "quad π", "quad 4π", "quad 8π", "sine π", "rw π/2", "rw π"];
  chartCard(s, M, 1.5, 8.1, 4.35, pres.charts.LINE, [
    { name: "no defence (Real-Amp)", labels: errs, values: [92.1, 87.9, 61.2, 46.1, 48.0, 59.9, 41.5] },
    { name: "phase-aware, no autofocus", labels: errs, values: [84.8, 85.2, 65.9, 50.0, 52.8, 64.4, 47.0] },
    { name: "trained on blur", labels: errs, values: [87.1, 83.3, 82.7, 79.7, 75.5, 80.2, 73.3] },
    { name: "autofocus canonicaliser", labels: errs, values: [84.4, 84.4, 84.9, 85.6, 85.7, 85.2, 86.1] },
    { name: "classical autofocus (PGA)", labels: errs, values: [88.0, 87.9, 88.3, 88.2, 88.1, 88.5, 86.2] },
  ], { chartColors: [HEX.terra, HEX.ochre, HEX.gray, HEX.slate, HEX.teal], lineSize: 2.25, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    valAxisMinVal: 30, valAxisMaxVal: 100, showLegend: true, legendPos: "b", legendFontSize: 10, showTitle: true, title: "MSTAR accuracy (%) under motion errors, axis 0, 100 % data" });
  statCard(s, 8.85, 1.5, 3.93, 1.37, "86–88 %", "PGA under every error and both axes", HEX.teal);
  statCard(s, 8.85, 2.99, 3.93, 1.37, "4.7–7.3 pts", "canonicaliser behind PGA with 20 % of the data", HEX.slate);
  statCard(s, 8.85, 4.48, 3.93, 1.37, "35–46 %", "canonicaliser + phase classifier under a Doppler ramp", HEX.terra);
  bar(s, "Takeaway:", "without autofocus, phase-aware models gain only a few points; classical autofocus on the linear signal is the practical answer.", 6.05);
  s.addNotes("A Doppler ramp shifts the azimuth spectrum instead of changing its phase, so the canonicaliser does not remove it.");

  // II.9 S1SLC
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 3 · S1SLC_CVDL");
  s.addText("Dual-Pol Land Cover (Sentinel-1 HH + HV)", { placeholder: "title" });
  T(s, [{ text: "Setup: ", options: { bold: true, color: HEX.head } }, { text: "StripMap dual-pol, 40,647 patches over Chicago, Houston and São Paulo; 7 classes; 30 runs (random split + leave one city out).", options: {} }],
    { x: M, y: 1.42, w: W - 2 * M, h: 0.4, fontSize: 13 });
  const s1m = ["Real-Amp", "Real-ReIm", "Inv-Herm", "Fuse", "Fuse+dcanon"];
  chartCard(s, M, 1.95, 7.6, 3.85, pres.charts.BAR, [{ name: "random split (3 seeds)", labels: s1m, values: [83.2, 82.5, 82.8, 82.8, 82.9] },
    { name: "held-out city (mean of 3)", labels: s1m, values: [77.4, 76.3, 76.4, 77.1, 77.3] }],
  { barDir: "col", barGrouping: "clustered", chartColors: [HEX.teal, HEX.gray], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 60, valAxisMaxVal: 90, showLegend: true, legendPos: "b", showTitle: true, title: "accuracy (%)", barGapWidthPct: 50 });
  card(s, 8.35, 1.95, 4.43, 3.85);
  label(s, "Physical explanation · reflection symmetry", 8.6, 2.12, 4.0);
  T(s, "For natural, unrotated scenes the co-/cross-pol correlation vanishes (Lee & Pottier, 2009):", { x: 8.6, y: 2.55, w: 3.95, h: 0.8, fontSize: 13 });
  formula(s, "⟨S_HH · conj(S_HV)⟩ ≈ 0", 8.6, 3.4, 3.95);
  T(s, "HH + HV has almost no useful cross-channel phase. The discriminating phase is HH–VV, which needs quad-pol data. (Fuse = amplitude + Hermitian features.)", { x: 8.6, y: 4.05, w: 3.95, h: 1.6, fontSize: 13 });
  bar(s, "Takeaway:", "amplitude alone is best here; invariant models match within 1 point and still give 100 % phase consistency (vs 95.0 %).", 6.05);
  s.addNotes("Reproduced in the notebook within 0.3 points (random split) and 1.6 points (held-out city).");

  // II.10 PolSF scene
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 4 · PolSF");
  s.addText("Quad-Pol Land Cover (AIRSAR San Francisco)", { placeholder: "title" });
  card(s, M, 1.5, 3.9, 2.2);
  label(s, "Why quad-pol is different", M + 0.25, 1.67, 3.4);
  T(s, "Full HH, HV, VV includes ⟨S_HH · conj(S_VV)⟩: its phase separates single-bounce water and soil (≈ 0) from double-bounce buildings (≈ π).", { x: M + 0.25, y: 2.0, w: 3.4, h: 1.6, fontSize: 12.5 });
  card(s, M, 3.9, 3.9, 1.95);
  label(s, "Setup", M + 0.25, 4.07, 3.4);
  T(s, "4-look L-band AIRSAR (900 × 1024); spatially disjoint 32 × 32 block split, 16 × 16 patches; 5 classes; 5 seeds (40 runs).", { x: M + 0.25, y: 4.4, w: 3.4, h: 1.4, fontSize: 12.5 });
  figure(s, "polsf_scene.png", 4.65, 1.5, 8.13, 3.6, "Pauli image, labels, per-class HV share and HH-VV phase",
    "Classes differ in polarimetric phase: water has HH, VV in phase and almost no HV; urban has HH–VV phase near π; vegetation has the most HV.");
  s.addNotes("AIRSAR 1988 image, decoded from the compressed Stokes matrix. The PolSF README's class names for AIRSAR are in the wrong order; these statistics fix them.");

  // II.11 PolSF results
  s = pres.addSlide({ masterName: "CONTENT_II", sectionTitle: "Part (ii): Work and results" });
  kick(s, "Part (ii) · Results 4 · PolSF");
  s.addText("Polarimetric Phase Gives a Consistent Gain", { placeholder: "title" });
  const pf = ["powers only", "+ |coherence|", "+ HH–VV phase", "+ all phases"];
  chartCard(s, M, 1.5, 7.6, 4.3, pres.charts.BAR, [{ name: "100 training patches per class", labels: pf, values: [91.1, 91.8, 93.7, 94.0] },
    { name: "1,000 per class", labels: pf, values: [94.2, 94.4, 96.0, 96.3] }],
  { barDir: "col", barGrouping: "clustered", chartColors: [HEX.ochre, HEX.teal], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 85, valAxisMaxVal: 100, showLegend: true, legendPos: "b", showTitle: true, title: "overall accuracy (%), mean of 5 seeds", barGapWidthPct: 50 });
  statCard(s, 8.35, 1.5, 2.13, 2.05, "+2.9", "OA points, 100 / class (+5.1 AA)", HEX.teal);
  statCard(s, 10.65, 1.5, 2.13, 2.05, "5 / 5", "seeds positive, in two independent runs", HEX.teal);
  statCard(s, 8.35, 3.75, 2.13, 2.05, "83 → 97", "mountain recall (%), 100 / class", HEX.ochre);
  statCard(s, 10.65, 3.75, 2.13, 2.05, "79 → 91", "vegetation recall (%), 100 / class", HEX.ochre);
  bar(s, "Key evidence:", "coherence magnitudes alone add ≈ 0.5 points, so the gain comes from the polarimetric phase. One scene: evidence, not proof.", 6.05);
  s.addNotes("Spatially disjoint split: train and test patches never overlap.");

  // ================================================================== PART III
  pres.addSection({ title: "Part (iii): Applications" });
  partSlide("(iii)", "Applying It to Real-World Problems", "Part (iii)",
    ["Drone and airborne SAR under motion errors", "Polarimetric mapping: cities, floods, forests", "Robust deployment across sensors",
     "Beyond radar: other coherent signals", "A decision guide for practitioners"],
    "Part (iii): how the findings translate into practice; each scenario states what our results support and what remains to be shown.", "Part (iii): Applications");

  // III.1 drone SAR
  s = pres.addSlide({ masterName: "CONTENT_III", sectionTitle: "Part (iii): Applications" });
  kick(s, "Part (iii) · Application 1 · Airborne and drone SAR");
  s.addText("Recognise Targets Despite Platform Motion", { placeholder: "title" });
  card(s, M, 1.5, 6.03, 1.8);
  iconDisc(s, M + 0.3, 1.8, 0.75, ICONS.FaPlane, HEX.terra);
  label(s, "The problem", M + 1.3, 1.67, 4.5, HEX.terra);
  T(s, "Small drones lack precise navigation; uncompensated motion defocuses the image and an undefended recogniser drops from 92 % to 41 %.", { x: M + 1.3, y: 2.0, w: 4.5, h: 1.2, fontSize: 13 });
  label(s, "Recommended pipeline", M, 3.55, 6);
  [["raw complex image", 0], ["PGA autofocus on the linear signal", 1], ["amplitude or invariant classifier", 0]].forEach(([t, k], i) => {
    flowBox(s, M + i * 2.1, 3.9, 1.75, 0.95, t, k === 1); if (i < 2) arrowTxt(s, M + 1.77 + i * 2.1, 4.18); });
  T(s, "Order matters: autofocus before any amplitude compression (Part ii, physical ordering).", { x: M, y: 5.05, w: 6.03, h: 0.6, fontSize: 12.5, italic: true });
  statCard(s, 6.95, 1.5, 5.83, 1.95, "86–88 %", "accuracy kept under every tested motion error with PGA in front (41–64 % undefended)", HEX.teal);
  statCard(s, 6.95, 3.6, 5.83, 1.95, "84–86 %", "with the canonicaliser instead: one fixed, non-iterative transform; 0–3.5 points behind PGA", HEX.slate);
  bar(s, "Scope:", "evidence from MSTAR with simulated motion errors; real drone SAR data is the next test.", 6.05);
  s.addNotes("Use cases: surveillance, search and rescue, infrastructure monitoring with low-cost UAV SAR.");

  // III.2 polarimetric mapping
  s = pres.addSlide({ masterName: "CONTENT_III", sectionTitle: "Part (iii): Applications" });
  kick(s, "Part (iii) · Application 2 · Polarimetric mapping");
  s.addText("Mapping Cities, Floods and Forests", { placeholder: "title" });
  figure(s, "polsf_maps.png", M, 1.5, 6.3, 3.1, "AIRSAR San Francisco Pauli image and class map");
  T(s, "Feed the phase-invariant covariance features, not just channel powers: +2–3 points overall accuracy, +3–5 points per-class recall (AIRSAR San Francisco).", { x: M, y: 4.8, w: 6.3, h: 0.9, fontSize: 13 });
  [["FaCity", "Urban growth", "double bounce (HH–VV phase ≈ π) separates buildings from bare ground", HEX.terra],
   ["FaWater", "Flood extent", "open water is pure surface scattering: HH and VV in phase, almost no HV", HEX.slate],
   ["FaTree", "Forest and vegetation", "volume scattering: high cross-pol power, low HH–VV coherence", HEX.teal]].forEach(([i, h, t, c], k) => {
    const y = 1.5 + k * 1.45;
    card(s, 7.1, y, 5.68, 1.3);
    iconDisc(s, 7.35, y + 0.27, 0.75, ICONS[i], c);
    T(s, h, { x: 8.3, y: y + 0.18, w: 4.3, h: 0.4, fontSize: 15, bold: true, color: HEX.head });
    T(s, t, { x: 8.3, y: y + 0.58, w: 4.3, h: 0.65, fontSize: 12.5 });
  });
  bar(s, "Needs:", "quad-pol or HH + VV data (e.g. ALOS-2, RADARSAT-2, Gaofen-3 quad-pol modes); dual-pol HH + HV is not enough.", 6.05);
  s.addNotes("Evidence: one quad-pol scene. A deployment needs more scenes and sensors.");

  // III.3 robust deployment
  s = pres.addSlide({ masterName: "CONTENT_III", sectionTitle: "Part (iii): Applications" });
  kick(s, "Part (iii) · Application 3 · Deployment");
  s.addText("Robust Deployment Across Sensors and Acquisitions", { placeholder: "title" });
  iconCards(s, [["FaShieldAlt", "Calibration-free phase", "an arbitrary phase offset between acquisitions or processors cannot change a prediction (100 % vs 95–96 % for [Re, Im])", HEX.teal],
    ["FaCrosshairs", "Residual Doppler", "with the Doppler canonicaliser, accuracy under a residual ramp equals clean accuracy — no retraining for a new Doppler centroid", HEX.ochre],
    ["FaSearchLocation", "New regions", "trained on two cities, 77 % on the third (Sentinel-1); invariance did not hurt cross-city transfer", HEX.slate],
    ["FaCheckCircle", "Auditable guarantees", "the invariances are properties of the code, checked to 10⁻¹⁵ — not hoped for from augmentation", HEX.terra]]);
  bar(s, "Note:", "these are guarantees about nuisances, not about accuracy; they matter most for models that need the phase.", 6.05);
  s.addNotes("Amplitude models also have these invariances for free; the gain is for phase-using models.");

  // III.4 beyond radar
  s = pres.addSlide({ masterName: "CONTENT_III", sectionTitle: "Part (iii): Applications" });
  kick(s, "Part (iii) · Application 4 · Other coherent signals");
  s.addText("Beyond Radar: the Same Symmetries Elsewhere", { placeholder: "title" });
  iconCards(s, [["FaWifi", "Wireless receivers", "carrier phase offset = global phase; carrier frequency offset = Doppler ramp. Phase-equivariant neural receivers exist (Gansekoele et al., 2025)", HEX.teal],
    ["FaHeartbeat", "MRI", "complex images with an arbitrary background phase; phase-invariant features for classification and segmentation", HEX.terra],
    ["FaWaveSquare", "Sonar and ultrasound", "coherent speckle and platform motion, the same defocus as SAR; autofocus before learning", HEX.ochre],
    ["FaSatelliteDish", "Interferometry (InSAR)", "only the relative phase between acquisitions matters: Hermitian products are the natural features", HEX.slate]]);
  bar(s, "Scope:", "transfer opportunities, not results of this project — the symmetries and tools are the same, the data are not.", 6.05);
  s.addNotes("Each item maps a Part (i) concept (phase rotation, modulation, all-pass, correlation) onto another sensor.");

  // III.5 decision guide
  s = pres.addSlide({ masterName: "CONTENT_III", sectionTitle: "Part (iii): Applications" });
  kick(s, "Part (iii) · Practical guidelines");
  s.addText("A Decision Guide for SAR Deep Learning", { placeholder: "title" });
  const dh = (t) => ({ text: t, options: { bold: true, color: HEX.head, fill: { color: HEX.connect }, fontSize: 12.5 } });
  s.addTable([
    [dh("If your data are…"), dh("then use…"), dh("evidence")],
    ["single-channel SLC, clean", "amplitude CNN (phase adds nothing)", "MSTAR: 92.1 % vs ≤ 87.9 %"],
    ["a phase-sensitive model is needed", "invariant-first network, not [Re, Im]", "100 % vs 96 % phase consistency"],
    ["residual Doppler likely", "Doppler canonicaliser in front", "accuracy under ramp = clean"],
    ["blurred by platform motion", "PGA autofocus on the linear signal, then classify", "86–88 % under every error"],
    ["dual-pol HH + HV", "channel amplitudes are enough", "Sentinel-1: all within 1 point"],
    ["quad-pol or HH + VV", "phase-invariant covariance features", "AIRSAR: +2.9 pts, 5 / 5 seeds"],
  ], { x: M, y: 1.5, w: W - 2 * M, colW: [3.6, 4.9, 3.73], fontFace: THEME.bodyFontFace, fontSize: 13, color: HEX.body, rowH: 0.55,
    valign: "middle", border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: "FFFFFF" }, margin: [0, 0.12, 0, 0.12] });
  bar(s, "Rule of thumb:", "handle each nuisance with the Signals & Systems tool that matches it, before learning anything.", 5.6);
  s.addNotes("The practical summary of Part (ii).");

  // ================================================================== conclusions
  pres.addSection({ title: "Closing" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
  kick(s, "Conclusions", HEX.tealLight, M, 0.6);
  T(s, "What Holds, and What Does Not", { x: M, y: 0.95, w: 11, h: 0.7, fontFace: THEME.headFontFace, fontSize: 30, color: "FFFFFF" });
  [["1 · Exact symmetry is achievable", "Every SAR nuisance is a Signals & Systems operation; three are handled exactly (10⁻¹⁵–10⁻¹⁷)."],
   ["2 · Invariant-first on speckled SLC", "Deep complex stacks fail; exact invariants in layer 1 fix learning and float32 fragility."],
   ["3 · Know when phase helps", "Not for MSTAR or dual-pol HH + HV; yes for quad-pol (+2–3 OA, +3–5 AA)."],
   ["4 · Classical DSP first", "For motion blur, PGA on the linear signal; the canonicaliser is close but not exact."],
   ["5 · Limits", "MSTAR uses all serials; no validation set; PolSF is one scene; motion errors simulated."],
   ["6 · Next steps", "Quad-pol SLC scenes, real drone SAR data, azimuth-only canonicaliser."]]
    .forEach(([h, t], k) => {
      const x = M + (k % 2) * 6.2, y = 1.95 + Math.floor(k / 2) * 1.5;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 6.03, h: 1.3, rectRadius: 0.05, fill: { color: HEX.navyCard }, line: { color: HEX.navyLine, width: 0.75 }, objectName: "conclusion" });
      label(s, h, x + 0.25, y + 0.17, 5.5, k >= 4 ? "E0B25C" : HEX.tealLight);
      T(s, t, { x: x + 0.25, y: y + 0.52, w: 5.55, h: 0.7, fontSize: 13, color: "E5E9F0" });
    });
  T(s, "Everything reruns in one notebook: notebook/sar_cvnn_project_executed_with_plots.ipynb  ·  full report: WRITEUP.md", { x: M, y: 6.55, w: 12, h: 0.35, fontSize: 12, color: HEX.ice });
  s.addNotes("Close on the honest scope of each claim. The notebook (262 jobs on Kaggle T4 x2, about 10 h) reproduces MSTAR and PolSF within 0.3 points.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
