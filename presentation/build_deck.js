// Builds presentation/sar_cvnn_project.pptx:  NODE_PATH=presentation/node_modules node presentation/build_deck.js
// Structure required by the course: (i) introductory theory and its link to Signals & Systems texts (Oppenheim),
// (ii) main work, innovations and results, (iii) applications to real-world problems.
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

const THEME = {
  name: "Radar Night", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2A3A", lt1: "FFFFFF", dk2: "0B1D33", lt2: "EEF2F7",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "F2A600", accent5: "EE7FAC", accent6: "6A4CE2",
    hlink: "257DE0", folHlink: "6A4CE2" },
};
const HEX = { ink: "1B2A3A", ink2: "5B6B7C", navy: "0B1D33", navy2: "15304F", pale: "EEF2F7", amber: "F2A600", amberPale: "FFF4D6",
  grid: "E3E8EE", s1: "257DE0", s2: "F47230", s3: "00B894", s4: "F2A600", s5: "EE7FAC", s7: "6A4CE2", ice: "CADCFC" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Exact symmetry for complex-valued neural networks on coherent SAR";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

async function icon(name, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: String(size) }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.navy },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: 11.8, h: 2.0, fontFace: THEME.headFontFace,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.4, w: 11.0, h: 1.4, fontFace: THEME.bodyFontFace,
      fontSize: 18, color: HEX.ice, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "PART", background: { color: HEX.navy },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 4.0, y: 1.6, w: 8.7, h: 1.6, fontFace: THEME.headFontFace,
      fontSize: 36, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 4.0, y: 3.5, w: 8.5, h: 3.0, fontFace: THEME.bodyFontFace,
      fontSize: 17, color: HEX.ice, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" }, margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.3, w: W - 2 * M - 2.2, h: 0.95, fontFace: THEME.headFontFace,
      fontSize: 28, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Exact symmetry for complex-valued networks on coherent SAR", options: { x: M, y: 7.0, w: 8, h: 0.3,
      fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.ink2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.ink2, align: "right" },
});

// ---------------------------------------------------------------- helpers
const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1,
  fontSize: 15, margin: 0, valign: "top" }, o));
function partTag(slide, part) {          // top-right tag naming the part: the deck's navigation motif
  const label = { 1: "PART I · THEORY", 2: "PART II · WORK & RESULTS", 3: "PART III · APPLICATIONS" }[part];
  const col = { 1: HEX.s1, 2: HEX.s3, 3: HEX.s2 }[part];
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: W - M - 2.05, y: 0.55, w: 2.05, h: 0.42, rectRadius: 0.21, fill: { color: col }, line: { color: col }, objectName: "part tag" });
  T(slide, label, { x: W - M - 2.05, y: 0.55, w: 2.05, h: 0.42, fontSize: 10.5, bold: true, color: "FFFFFF", align: "center", valign: "middle", charSpacing: 1 });
}
function badge(slide, x, y, label, d = 0.5, fill = HEX.amber, color = HEX.navy) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `badge ${label}` });
  if (label !== "") T(slide, String(label), { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: d > 0.45 ? 16 : 12, color });
}
function card(slide, x, y, w, h, fill = HEX.pale, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function iconDisc(slide, x, y, d, data, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: "icon disc" });
  slide.addImage({ data, x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, altText: "icon" });
}
function stat(slide, x, y, w, big, small, color = HEX.s1, bigSize = 44) {
  T(slide, big, { x, y, w, h: 0.95, fontFace: THEME.headFontFace, fontSize: bigSize, bold: true, color, valign: "bottom" });
  T(slide, small, { x, y: y + 1.05, w, h: 1.1, fontSize: 14, color: C.text1 });
}
function oppLink(slide, x, y, w, h, text) {   // the "Signals & Systems link" box used throughout Part I
  card(slide, x, y, w, h, HEX.amberPale, "S&S link");
  T(slide, "SIGNALS & SYSTEMS LINK", { x: x + 0.3, y: y + 0.22, w: w - 0.6, h: 0.3, fontSize: 11, bold: true, color: "9A6A00", charSpacing: 1 });
  T(slide, text, { x: x + 0.3, y: y + 0.6, w: w - 0.6, h: h - 0.8, fontSize: 14 });
}
function arrow(slide, x, y, color = HEX.amber) {
  slide.addShape(pres.shapes.RIGHT_ARROW, { x, y, w: 0.42, h: 0.34, fill: { color }, line: { color }, objectName: "arrow" });
}
const CHART_BASE = {
  catAxisLabelColor: HEX.ink2, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.ink2,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.ink, titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink,
};
const chartOpts = (o) => Object.assign({}, CHART_BASE, o);
function partSlide(num, title, body, items, notes, section) {
  const s = pres.addSlide({ masterName: "PART", sectionTitle: section });
  T(s, num, { x: M, y: 1.3, w: 3.0, h: 3.0, fontFace: THEME.headFontFace, fontSize: 150, bold: true, color: HEX.amber, valign: "bottom" });
  s.addText(title, { placeholder: "title" });
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })), { placeholder: "body", paraSpaceAfter: 8 });
  T(s, body, { x: M, y: 6.1, w: 12, h: 0.5, fontSize: 14, italic: true, color: HEX.ice });
  s.addNotes(notes);
  return s;
}

(async () => {
  const ic = {};
  for (const [n, c] of [["FaSatelliteDish", "FFFFFF"], ["FaPlane", "FFFFFF"], ["FaCity", "FFFFFF"], ["FaWater", "FFFFFF"], ["FaTree", "FFFFFF"],
    ["FaWifi", "FFFFFF"], ["FaHeartbeat", "FFFFFF"], ["FaWaveSquare", "FFFFFF"], ["FaShieldAlt", "FFFFFF"], ["FaLayerGroup", "FFFFFF"],
    ["FaBullseye", "FFFFFF"], ["FaSlidersH", "FFFFFF"], ["FaCrosshairs", "FFFFFF"], ["FaSearchLocation", "FFFFFF"], ["FaBalanceScale", "FFFFFF"],
    ["FaRoute", "FFFFFF"], ["FaFlask", "FFFFFF"], ["FaMicrochip", "FFFFFF"], ["FaSatellite", "FFFFFF"], ["FaCheckCircle", "FFFFFF"]]) ic[n] = await icon(n, c);

  // ================================================================== title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  s.addText("Exact symmetry for complex-valued neural networks on coherent SAR", { placeholder: "title" });
  s.addText("From Signals & Systems to equivariant deep learning on real radar data", { placeholder: "body" });
  [HEX.amber, HEX.s1, HEX.s3].forEach((c, i) => badge(s, M + i * 0.5, 1.35, "", 0.35, c));
  T(s, "Kingshuk Patra and team  ·  December 2026", { x: M, y: 6.4, w: 8, h: 0.4, fontSize: 14, color: HEX.ice });
  s.addNotes("One sentence: we make complex-valued networks exactly invariant to the nuisances of coherent radar images, and test on real SAR data when the phase actually helps.");

  // ================================================================== roadmap
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("Two questions, three parts", { placeholder: "title" });
  T(s, [
    { text: "1  Can a complex-valued network ignore the physical nuisances of radar images exactly?", options: { breakLine: true } },
    { text: "2  On real SAR data, when does the phase beat the amplitude alone?" },
  ], { x: M, y: 1.45, w: 12, h: 0.9, fontSize: 17, bold: true, paraSpaceAfter: 6 });
  const parts = [
    ["I", "Theory, through Signals & Systems", "complex baseband signals, LTI systems, multirate polyphase, Fourier pairs, correlation", HEX.s1, "FaWaveSquare"],
    ["II", "Main work, innovations, results", "exact symmetric networks, invariant-first design, canonicalisers; four real datasets", HEX.s3, "FaFlask"],
    ["III", "Real-world applications", "drone SAR with motion errors, polarimetric mapping, robust deployment, other coherent sensors", HEX.s2, "FaSatellite"],
  ];
  parts.forEach(([n, h, t, c, i], k) => {
    const x = M + k * 4.1;
    card(s, x, 2.75, 3.85, 3.7);
    iconDisc(s, x + 0.3, 3.05, 0.85, ic[i], c);
    T(s, n, { x: x + 2.6, y: 2.95, w: 1.0, h: 1.0, fontFace: THEME.headFontFace, fontSize: 40, bold: true, color: c, align: "right" });
    T(s, h, { x: x + 0.3, y: 4.15, w: 3.3, h: 0.8, fontSize: 19, bold: true });
    T(s, t, { x: x + 0.3, y: 4.95, w: 3.3, h: 1.3, fontSize: 14, color: HEX.ink2 });
  });
  s.addNotes("Roadmap. Part I explains why each nuisance is a standard Signals & Systems operation; Part II is our contribution and results; Part III maps the results onto real problems.");

  // ================================================================== answers up front
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("The answers, before the details", { placeholder: "title" });
  [["~10⁻¹⁵", "exact invariance to global phase, circular shifts and Doppler ramps, verified numerically", HEX.s1],
   ["+2.9 pts", "overall accuracy from the polarimetric phase on quad-pol data (PolSF), positive on every seed", HEX.s3],
   ["86–88 %", "amplitude network with classical autofocus (PGA) under every motion blur; undefended: down to 41 %", HEX.s2]]
    .forEach(([b, t, c], i) => { const x = M + i * 4.1; card(s, x, 1.65, 3.85, 3.0); stat(s, x + 0.3, 1.9, 3.25, b, t, c); });
  T(s, "Phase did not help for target recognition (MSTAR) or dual-pol land cover (Sentinel-1 HH + HV) — as scattering physics predicts.",
    { x: M, y: 5.05, w: W - 2 * M, h: 0.8, fontSize: 16, italic: true, color: HEX.ink2 });
  s.addNotes("Lead with the conclusions; the rest of the talk justifies them.");

  // ================================================================== PART I
  pres.addSection({ title: "Part I: Theory" });
  partSlide("I", "Introductory theory, through Signals & Systems",
    "Every nuisance in a SAR image is a textbook operation: a phase rotation, a shift, a modulation or an all-pass filter.",
    ["SAR pixels as complex baseband signals", "LTI systems, downsampling and polyphase decomposition", "Fourier pairs behind the four nuisances",
     "Why no filter can handle shifts and Doppler together", "Correlation: the estimator behind every fix"],
    "Part I connects our problem to Oppenheim & Willsky (Signals and Systems) and Oppenheim & Schafer (Discrete-Time Signal Processing).", "Part I: Theory");

  // I.1 complex baseband
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("A SAR pixel is a complex baseband sample", { placeholder: "title" }); partTag(s, 1);
  s.addImage({ path: IMG("amp_phase.png"), x: M, y: 1.5, w: 6.2, h: 3.1, altText: "MSTAR chip amplitude and phase" });
  T(s, [
    { text: "z[n, m] = |z| · e^(jθ)", options: { bold: true, fontFace: THEME.headFontFace, fontSize: 20, breakLine: true } },
    { text: "θ = 2 · range / wavelength (mod 2π). With a wavelength of a few cm, the absolute phase is arbitrary; only relative phases carry information.", options: { color: HEX.ink2, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Speckle: many sub-pixel scatterers add with random phases, so the single-pixel phase looks like noise.", options: { color: HEX.ink2 } },
  ], { x: M, y: 4.8, w: 6.2, h: 1.9, fontSize: 14 });
  oppLink(s, 7.3, 1.5, 5.4, 5.1,
    "Complex exponentials and demodulation (Oppenheim & Willsky, Ch. 3 & 8). The radar echo is a modulated carrier; after demodulation each pixel is the complex envelope.\n\nA carrier phase offset φ₀ multiplies every sample by e^(jφ₀): the envelope |z| and all relative phases are unchanged. That is the global-phase symmetry U(1) a network should ignore.");
  s.addNotes("The phase image on the left looks random; that is speckle, and it is why naive complex networks struggle.");

  // I.2 LTI, downsampling, polyphase
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("Convolution is shift-equivariant; downsampling is not", { placeholder: "title" }); partTag(s, 1);
  const pc = [HEX.s1, HEX.s2, HEX.s3, HEX.s4];
  const g0x = M + 0.1, g0y = 1.75, cs = 0.55;
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    const k = (r % 2) * 2 + (c % 2);
    s.addShape(pres.shapes.RECTANGLE, { x: g0x + c * cs, y: g0y + r * cs, w: cs - 0.05, h: cs - 0.05, fill: { color: pc[k] }, line: { color: "FFFFFF", width: 1 }, objectName: `pixel ${r},${c}` });
  }
  T(s, "4 × 4 image", { x: g0x, y: g0y + 4 * cs + 0.1, w: 2.2, h: 0.35, fontSize: 12, color: HEX.ink2, align: "center" });
  arrow(s, g0x + 2.35, g0y + 0.95);
  for (let k = 0; k < 4; k++) {
    const bx = g0x + 2.95 + (k % 2) * 1.3, by = g0y + Math.floor(k / 2) * 1.3;
    for (let r = 0; r < 2; r++) for (let c = 0; c < 2; c++)
      s.addShape(pres.shapes.RECTANGLE, { x: bx + c * 0.5, y: by + r * 0.5, w: 0.45, h: 0.45, fill: { color: pc[k] }, line: { color: "FFFFFF", width: 1 }, objectName: `poly ${k}` });
  }
  T(s, "4 polyphase components", { x: g0x + 2.95, y: g0y + 2.6, w: 2.6, h: 0.35, fontSize: 12, color: HEX.ink2, align: "center" });
  T(s, [
    { text: "Stride-2 downsampling keeps one component, so a 1-pixel shift of the input changes which samples survive.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Learnable polyphase sampling (LPS) scores all four with a shift-invariant selector and keeps the best one: exact circular-shift equivariance.", options: { bold: true } },
  ], { x: M, y: 4.75, w: 6.1, h: 2.0, fontSize: 14 });
  oppLink(s, 7.0, 1.5, 5.7, 5.1,
    "LTI systems and convolution (Oppenheim & Willsky, Ch. 2): a convolution commutes with shifts.\n\nMultirate signal processing (Oppenheim & Schafer, Ch. 4): downsampling is periodically shift-varying; the polyphase decomposition and the noble identities describe exactly which samples survive.\n\nCircular convolution (DFT, Ch. 8) needs circular padding; zero padding breaks exact shift equivariance.");
  s.addNotes("LPS is from Gabot et al. 2026; our extension adds the phase symmetry (Part II).");

  // I.3 Fourier pairs table
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("The four nuisances are four Fourier pairs", { placeholder: "title" }); partTag(s, 1);
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy }, fontSize: 14 } });
  const rows = [
    [hdr("Nuisance"), hdr("In the image"), hdr("In the frequency domain"), hdr("Amplitude |z|")],
    ["Global phase", "z[n] · e^(jφ)", "every coefficient × e^(jφ)", "unchanged"],
    ["Shift", "z[n − n₀]", "linear phase e^(−jωn₀)", "moves"],
    ["Residual Doppler", "z[n] · e^(jω₀n)", "spectrum shifted by ω₀", "unchanged"],
    ["Motion error", "all-pass filtering", "Z(k) · e^(jφ(k)), nonlinear φ", "blurred (defocus)"],
  ];
  s.addTable(rows, { x: M, y: 1.55, w: W - 2 * M, colW: [2.6, 2.9, 3.9, 2.73], fontFace: THEME.bodyFontFace, fontSize: 15, color: HEX.ink,
    rowH: 0.62, valign: "middle", border: { type: "solid", color: "FFFFFF", pt: 2 }, fill: { color: HEX.pale }, margin: [0, 0.15, 0, 0.15] });
  oppLink(s, M, 4.85, W - 2 * M, 1.85,
    "Properties of the Fourier transform (Oppenheim & Willsky, Ch. 4–5): time shift ↔ linear phase; modulation ↔ frequency shift. A pure phase response is an all-pass system: it keeps the magnitude spectrum and smears the signal (group-delay dispersion) — which is exactly SAR defocus.");
  s.addNotes("The first three only change phases, so the amplitude image is unaffected; the fourth changes the amplitude image itself, which is why it is the hardest.");

  // I.4 Heisenberg no-go
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("No filter can respect both shifts and Doppler", { placeholder: "title" }); partTag(s, 1);
  const steps = [["Shift-equivariant", "⇒ circular convolution", "⇒ diagonal in the DFT basis: H[k]"],
    ["Doppler-equivariant", "modulation shifts the DFT bins", "⇒ H[k] = H[k − k₀] for every k₀"],
    ["Both", "⇒ H[k] is constant", "⇒ the filter is c · δ[n]: no spatial processing"]];
  steps.forEach(([h, a, b], i) => {
    const x = M + i * 4.1;
    card(s, x, 1.55, 3.85, 2.55, i === 2 ? HEX.amberPale : HEX.pale);
    badge(s, x + 0.3, 1.8, i + 1, 0.45);
    T(s, h, { x: x + 0.95, y: 1.8, w: 2.7, h: 0.45, fontSize: 18, bold: true, valign: "middle" });
    T(s, a, { x: x + 0.3, y: 2.55, w: 3.3, h: 0.6, fontSize: 15 });
    T(s, b, { x: x + 0.3, y: 3.15, w: 3.3, h: 0.8, fontSize: 15, bold: true, color: i === 2 ? "9A6A00" : HEX.ink });
  });
  T(s, "Shift T and modulation M obey T·M = e^(2πj/N) · M·T: they generate the discrete Heisenberg group. A network therefore cannot be Doppler-equivariant layer by layer; the ramp has to be removed from the input (a canonicaliser, Part II).",
    { x: M, y: 4.4, w: 6.6, h: 2.2, fontSize: 15 });
  oppLink(s, 7.45, 4.3, 5.28, 2.4,
    "DFT diagonalises circular convolution (Oppenheim & Schafer, Ch. 8); modulation ↔ circular frequency shift. Together they leave only scalar filters.");
  s.addNotes("Proposition 3 in the writeup, verified numerically: the space of commuting matrices has dimension 1.");

  // I.5 correlation
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("Correlation is the estimator behind every fix", { placeholder: "title" }); partTag(s, 1);
  const corr = [
    ["Zero lag: Hermitian products", "z_i · conj(z_j) is unchanged by any global phase; together these products are a complete set of phase invariants. For polarimetric data they form the covariance matrix.", "cross-power / cross-spectrum", HEX.s1],
    ["Lag 1 in space: pulse-pair", "R(1) = Σ z[n+1] · conj(z[n]) gains exactly e^(jω₀) under a Doppler ramp, so its angle estimates the ramp; demodulating removes it.", "autocorrelation, frequency estimation", HEX.s3],
    ["Lag 1 in frequency: phase gradient", "r(k) = Σ Z(k+1) · conj(Z(k)) measures the slope of a spectral phase error; integrating it recovers the error — the basis of autofocus.", "group delay of an all-pass system", HEX.s2],
  ];
  corr.forEach(([h, t, l, c], i) => {
    const y = 1.5 + i * 1.75;
    card(s, M, y, W - 2 * M, 1.55);
    s.addShape(pres.shapes.OVAL, { x: M + 0.3, y: y + 0.45, w: 0.6, h: 0.6, fill: { color: c }, line: { color: c }, objectName: `dot ${i}` });
    T(s, h, { x: M + 1.15, y: y + 0.2, w: 4.0, h: 1.1, fontSize: 17, bold: true, valign: "middle" });
    T(s, t, { x: M + 5.2, y: y + 0.2, w: 4.6, h: 1.15, fontSize: 13.5, color: HEX.ink2, valign: "middle" });
    T(s, l, { x: M + 9.95, y: y + 0.2, w: 2.0, h: 1.15, fontSize: 12.5, italic: true, color: "9A6A00", valign: "middle" });
  });
  s.addNotes("Right column: the Signals & Systems concept each tool comes from (correlation and spectra, frequency estimation, group delay).");

  // I.6 design rules
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part I: Theory" });
  s.addText("What the theory asks of a network", { placeholder: "title" }); partTag(s, 1);
  const rules = [["FaBalanceScale", "No bias, no complex batch norm", "a fixed offset or a 2 × 2 whitening of [Re, Im] breaks the global-phase symmetry"],
    ["FaSlidersH", "Magnitude normalisation, circular padding", "a real gain keeps phase equivariance; circular padding keeps shift equivariance"],
    ["FaLayerGroup", "Phase-invariant readout", "end on magnitudes or Hermitian / coherency features"],
    ["FaCrosshairs", "Canonicalise what cannot be equivariant", "Doppler and motion errors are removed at the input with correlation estimators"]];
  rules.forEach(([i, h, t], k) => {
    const x = M + (k % 2) * 6.15, y = 1.6 + Math.floor(k / 2) * 2.55;
    card(s, x, y, 5.95, 2.3);
    iconDisc(s, x + 0.35, y + 0.4, 0.8, ic[i], [HEX.s1, HEX.s3, HEX.s7, HEX.s2][k]);
    T(s, h, { x: x + 1.4, y: y + 0.4, w: 4.3, h: 0.8, fontSize: 18, bold: true, valign: "middle" });
    T(s, t, { x: x + 1.4, y: y + 1.2, w: 4.3, h: 0.9, fontSize: 14, color: HEX.ink2 });
  });
  s.addNotes("These four rules are what Part II implements and tests.");

  // ================================================================== PART II
  pres.addSection({ title: "Part II: Work and results" });
  partSlide("II", "Main work, innovations and results",
    "178 training runs on real SAR data; every claim checked against the result files.",
    ["Exact shifts × global-phase equivariant complex LPS", "Invariant-first architecture for speckled data", "Exact Doppler and autofocus canonicalisers",
     "Four real datasets: MSTAR, MSTAR with motion blur, Sentinel-1, AIRSAR"],
    "Part II: our contribution. Innovations first, then results per dataset.", "Part II: Work and results");

  // II.1 innovations
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Four innovations", { placeholder: "title" }); partTag(s, 2);
  const inn = [["FaShieldAlt", "Exact G-equivariant LPS", "phase-invariant selector + bias-free layers: exact under shifts × global phase", HEX.s1],
    ["FaLayerGroup", "Invariant-first design", "complex filter bank → exact Hermitian invariants → real LPS CNN", HEX.s3],
    ["FaCrosshairs", "Exact canonicalisers", "lag-1 Doppler removal; phase-gradient autofocus canonicaliser", HEX.s2],
    ["FaSearchLocation", "Physically ordered testing", "corruptions simulated on the linear signal of the whole scene", HEX.s7]];
  inn.forEach(([i, h, t, c], k) => {
    const x = M + k * 3.08;
    card(s, x, 1.6, 2.88, 4.6);
    iconDisc(s, x + 0.3, 1.9, 0.9, ic[i], c);
    T(s, h, { x: x + 0.3, y: 3.05, w: 2.35, h: 0.9, fontSize: 18, bold: true });
    T(s, t, { x: x + 0.3, y: 4.0, w: 2.35, h: 1.9, fontSize: 14, color: HEX.ink2 });
  });
  s.addNotes("Each is described on the next slides with its evidence.");

  // II.2 symmetry audit chart
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Standard complex layers break the phase symmetry", { placeholder: "title" }); partTag(s, 2);
  s.addChart(pres.charts.BAR, [{ name: "selection flips", labels: ["MSoftmax selector", "PolyDec selector", "MLP selector", "complex batch norm", "conv bias", "ours: bias-free + MagNorm"],
    values: [79, 65, 60, 45, 11, 0] }], chartOpts({ x: M, y: 1.5, w: 7.4, h: 5.1, barDir: "bar", chartColors: [HEX.s2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: false, showTitle: true,
    title: "LPS choices that change under a random global phase (%, 288 rotations)", catAxisLabelFontSize: 12, barGapWidthPct: 55 }));
  stat(s, 8.5, 1.6, 4.2, "0 %", "selection flips with bias-free convolutions, magnitude normalisation and circular padding; error 2–3 × 10⁻¹⁶", HEX.s3);
  stat(s, 8.5, 3.9, 4.2, "86.5 %", "recall on a phase-sensitive class when the test phase differs from training (standard backbones: 25–31 %)", HEX.s1);
  s.addNotes("Synthetic polarimetric data. Without the symmetry, models learn the arbitrary global phase as a shortcut and fail when it changes.");

  // II.3 invariant-first
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Invariant-first works where complex networks fail", { placeholder: "title" }); partTag(s, 2);
  const flow = [["Complex filter bank", "learned 5×5"], ["Exact phase invariants", "Hermitian / coherency"], ["Real LPS CNN", "shift-invariant"]];
  flow.forEach(([h, t], i) => {
    const x = M + i * 2.2;
    card(s, x, 1.65, 1.85, 1.5, i === 1 ? HEX.amberPale : HEX.pale);
    T(s, h, { x: x + 0.15, y: 1.8, w: 1.55, h: 0.75, fontSize: 14, bold: true });
    T(s, t, { x: x + 0.15, y: 2.6, w: 1.55, h: 0.45, fontSize: 12, color: HEX.ink2 });
    if (i < 2) arrow(s, x + 1.85, 2.2);
  });
  T(s, "Stacked complex convolutions keep summing random speckle phasors, so they learn slowly. Taking exact invariants in the first layer gives normal learning and 100 % phase consistency by construction.",
    { x: M, y: 3.5, w: 6.2, h: 1.6, fontSize: 14 });
  T(s, "One fully complex model is exact in theory but amplifies float32 rounding about 10⁷×: exact in float64, not in float32.",
    { x: M, y: 5.25, w: 6.2, h: 1.0, fontSize: 13, italic: true, color: HEX.ink2 });
  s.addChart(pres.charts.BAR, [{ name: "clean accuracy", labels: ["G-Norm/H0 (fully complex)", "P-Norm (fully complex)", "Inv-Coh (invariant-first)", "Inv-Herm (invariant-first)", "Real-Amp (amplitude)"],
    values: [29.9, 68.6, 84.8, 85.0, 92.1] }], chartOpts({ x: 7.2, y: 1.5, w: 5.5, h: 5.0, barDir: "bar", chartColors: [HEX.s1], showValue: true,
    dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 100, showTitle: true, title: "MSTAR clean accuracy (%)", showLegend: false,
    catAxisLabelFontSize: 11, dataLabelFormatCode: "0.0", barGapWidthPct: 60 }));
  s.addNotes("This design is used for every phase-aware model in the experiments.");

  // II.4 canonicalisers
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Canonicalisers remove nuisances at the input", { placeholder: "title" }); partTag(s, 2);
  const can = [["Doppler canonicaliser", ["image", "lag-1 autocorrelation per axis", "demodulate by its angle", "network"], "exact for any ramp, including fractional ones (10⁻¹⁵); accuracy under a ramp = clean accuracy", HEX.s3],
    ["Autofocus canonicaliser", ["image", "azimuth FFT, spectral lag-1 correlation", "integrate and remove the phase", "network"], "exact for any circular phase error; with realistic blur no longer exact, but accuracy stays flat", HEX.s2]];
  can.forEach(([h, chain, note, c], k) => {
    const y = 1.55 + k * 2.65;
    T(s, h, { x: M, y, w: 6, h: 0.45, fontSize: 18, bold: true, color: c });
    chain.forEach((t, i) => {
      const x = M + i * 3.1;
      card(s, x, y + 0.6, 2.65, 1.0, i === 0 || i === 3 ? HEX.pale : HEX.amberPale);
      T(s, t, { x: x + 0.15, y: y + 0.6, w: 2.35, h: 1.0, fontSize: 14, align: "center", valign: "middle", bold: i === 3 });
      if (i < 3) arrow(s, x + 2.67, y + 0.93);
    });
    T(s, note, { x: M, y: y + 1.75, w: W - 2 * M, h: 0.5, fontSize: 14, color: HEX.ink2 });
  });
  s.addNotes("Both canonicalisers are the correlation estimators from Part I, turned into network front-ends.");

  // II.5 verification
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Every theoretical claim is checked numerically", { placeholder: "title" }); partTag(s, 2);
  [["10⁻¹⁵", "polarisation identity, invariant theory, Stokes identities", HEX.s1], ["10⁻¹⁶", "network logits under any global phase or circular shift", HEX.s3],
   ["1", "dimension of the filters that commute with shifts and modulations", HEX.s7], ["10⁻¹⁷", "autofocus canonicaliser under a circular phase error", HEX.s2]]
    .forEach(([b, t, c], i) => { const x = M + i * 3.08; card(s, x, 1.65, 2.88, 2.75); stat(s, x + 0.3, 1.85, 2.35, b, t, c, 38); });
  T(s, "Eleven check scripts (float64). They also caught a limit: on real chips, a blur over the full scene changes the canonical image by 11–77 %, so the canonicaliser's exactness needs a circular blur on its own window.",
    { x: M, y: 4.8, w: W - 2 * M, h: 1.3, fontSize: 15 });
  s.addNotes("checks/check_01 to check_11 in the repository.");

  // II.6 datasets
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Four real-data experiments, 178 training runs", { placeholder: "title" }); partTag(s, 2);
  [["MSTAR", "X-band, single channel", "10 vehicles · 17° train / 15° test · all serials", "72 runs", HEX.s1],
   ["MSTAR + motion blur", "phase errors on the linear signal", "quadratic, vibration, random walk · both axes", "36 runs", HEX.s2],
   ["S1SLC_CVDL", "Sentinel-1 C-band, HH + HV", "7 land-cover classes · 3 cities · leave one city out", "30 runs", HEX.s3],
   ["PolSF AIRSAR", "L-band quad-pol, 4-look", "San Francisco · 5 classes · spatially disjoint blocks", "40 runs", HEX.s4]]
    .forEach(([h, a, b, n, c], i) => {
      const x = M + i * 3.08;
      card(s, x, 1.6, 2.88, 4.45);
      s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.9, w: 0.55, h: 0.55, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
      T(s, h, { x: x + 0.3, y: 2.65, w: 2.4, h: 0.8, fontSize: 18, bold: true });
      T(s, a, { x: x + 0.3, y: 3.45, w: 2.4, h: 0.7, fontSize: 13, bold: true, color: HEX.ink2 });
      T(s, b, { x: x + 0.3, y: 4.15, w: 2.4, h: 1.0, fontSize: 13, color: HEX.ink2 });
      T(s, n, { x: x + 0.3, y: 5.35, w: 2.4, h: 0.45, fontSize: 16, bold: true });
    });
  T(s, "S1SLC and PolSF were repeated in one Kaggle notebook (70 more runs) with the same conclusions.", { x: M, y: 6.3, w: W - 2 * M, h: 0.4, fontSize: 13, italic: true, color: HEX.ink2 });
  s.addNotes("MSTAR uses all serial numbers, not the standard SOC subset: not directly comparable with literature numbers.");

  // II.7 MSTAR
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("MSTAR: amplitude wins, Doppler handling is exact", { placeholder: "title" }); partTag(s, 2);
  const mm = ["Real-Amp", "Real-ReIm", "Inv-Coh", "Inv-Coh+dopaug", "Inv-Coh+dcanon"];
  s.addChart(pres.charts.BAR, [{ name: "clean", labels: mm, values: [92.1, 84.5, 84.8, 87.9, 86.1] },
    { name: "under a 4-bin Doppler ramp (axis 0)", labels: mm, values: [92.1, 47.4, 58.0, 86.3, 86.1] }],
  chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s1, HEX.s2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: true, legendPos: "b",
    showTitle: true, title: "accuracy (%), 100 % of the training chips", barGapWidthPct: 50 }));
  card(s, 8.85, 1.65, 3.88, 4.8);
  T(s, [
    { text: "Amplitude alone is best on clean chips", options: { bold: true, breakLine: true } },
    { text: "92.1 % vs 84.5–87.9 % for every phase-using model.", options: { color: HEX.ink2, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Invariance at no cost vs [Re, Im]", options: { bold: true, breakLine: true } },
    { text: "100 % phase consistency by construction; [Re, Im] reaches 96.3 %.", options: { color: HEX.ink2, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Doppler canonicaliser", options: { bold: true, breakLine: true } },
    { text: "removes the 27–37-point drop: accuracy under any ramp equals the clean accuracy.", options: { color: HEX.ink2 } },
  ], { x: 9.1, y: 1.9, w: 3.4, h: 4.4, fontSize: 14 });
  s.addNotes("Doppler canonicaliser accuracy equals its clean accuracy on every seed; it costs 3 % circular-roll consistency.");

  // II.8 blur anatomy
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Motion blur, and the two autofocus front-ends", { placeholder: "title" }); partTag(s, 2);
  s.addImage({ path: IMG("blur_anatomy.png"), x: M, y: 1.65, w: W - 2 * M, h: 2.5, altText: "Clean T72 chip, defocused, after PGA, canonical forms" });
  [["PGA (classical autofocus)", "estimates the phase error from bright scatterers and refocuses the image"],
   ["Autofocus canonicaliser", "maps every blurred version to one canonical form — not a focused image, but the same for all versions of a circular blur"]]
    .forEach(([h, t], i) => {
      const x = M + i * 6.15;
      badge(s, x, 4.7, i + 1, 0.45);
      T(s, h, { x: x + 0.65, y: 4.7, w: 5.3, h: 0.45, fontSize: 17, bold: true, valign: "middle" });
      T(s, t, { x: x + 0.65, y: 5.25, w: 5.3, h: 1.0, fontSize: 14, color: HEX.ink2 });
    });
  s.addNotes("Blur applied to the full 128-pixel chip, then the 96-pixel window is cut out, as for a real defocused scene.");

  // II.9 autofocus results
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Classical autofocus wins; the canonicaliser is close", { placeholder: "title" }); partTag(s, 2);
  const errs = ["clean", "quad π", "quad 4π", "quad 8π", "sine π", "rw π/2", "rw π"];
  s.addChart(pres.charts.LINE, [
    { name: "no defence (Real-Amp)", labels: errs, values: [92.1, 87.9, 61.2, 46.1, 48.0, 59.9, 41.5] },
    { name: "phase-aware, no autofocus (Inv-Coh)", labels: errs, values: [84.8, 85.2, 65.9, 50.0, 52.8, 64.4, 47.0] },
    { name: "trained on blur", labels: errs, values: [87.1, 83.3, 82.7, 79.7, 75.5, 80.2, 73.3] },
    { name: "autofocus canonicaliser", labels: errs, values: [84.4, 84.4, 84.9, 85.6, 85.7, 85.2, 86.1] },
    { name: "classical autofocus (PGA)", labels: errs, values: [88.0, 87.9, 88.3, 88.2, 88.1, 88.5, 86.2] },
  ], chartOpts({ x: M, y: 1.5, w: 8.2, h: 5.2, chartColors: [HEX.s1, HEX.s2, HEX.s3, HEX.s4, HEX.s5], lineSize: 2.5, lineDataSymbol: "circle",
    lineDataSymbolSize: 7, valAxisMinVal: 30, valAxisMaxVal: 100, showLegend: true, legendPos: "b", legendFontSize: 11,
    showTitle: true, title: "MSTAR accuracy (%) under motion errors, axis 0, 100 % data" }));
  stat(s, 9.2, 1.5, 3.5, "86–88 %", "PGA under every error, within 2 points of its clean accuracy", HEX.s5);
  stat(s, 9.2, 3.65, 3.5, "0–3.5 pts", "canonicaliser behind PGA (4.7–7.3 with 20 % data); collapses under Doppler with a phase classifier", HEX.s4);
  T(s, "Without autofocus, phase-aware models gain only a few points.", { x: 9.2, y: 5.95, w: 3.5, h: 0.7, fontSize: 13, italic: true, color: HEX.ink2 });
  s.addNotes("Kaggle notebook run with blur on the full chip. The canonicaliser is not exact here, yet its accuracy stays flat.");

  // II.10 corrections
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("We corrected the blur test twice, and say so", { placeholder: "title" }); partTag(s, 2);
  [["Version 1", "blur after the log amplitude compression", "not physical: phase models looked +22 to +33 points more robust", HEX.s2],
   ["Version 2", "blur on the linear signal, but circular on the 96-pixel crop", "exactly the operator the canonicaliser inverts: flat by construction", HEX.s4],
   ["Version 3", "blur on the full 128-pixel chip, crop afterwards", "realistic: PGA best, canonicaliser close but not exact", HEX.s3]]
    .forEach(([h, a, b, c], i) => {
      const x = M + i * 4.1;
      card(s, x, 1.6, 3.85, 3.9);
      s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.9, w: 0.45, h: 0.45, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
      T(s, h, { x: x + 0.95, y: 1.9, w: 2.7, h: 0.45, fontSize: 18, bold: true, valign: "middle" });
      T(s, a, { x: x + 0.3, y: 2.65, w: 3.3, h: 1.1, fontSize: 14 });
      T(s, b, { x: x + 0.3, y: 3.9, w: 3.3, h: 1.3, fontSize: 14, color: HEX.ink2 });
    });
  T(s, "Lesson (Part I, Fourier pairs): blur is a filter and the compression is a non-linearity — they do not commute. A test built on the method's own assumptions cannot test the method.",
    { x: M, y: 5.8, w: W - 2 * M, h: 0.8, fontSize: 15, italic: true });
  s.addNotes("Version 1 was caught in our own review; version 2 by an independent review of the code. Earlier results are kept and marked superseded.");

  // II.11 S1SLC
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Dual-pol Sentinel-1: phase adds nothing", { placeholder: "title" }); partTag(s, 2);
  const s1m = ["Real-Amp", "Real-ReIm", "Inv-Herm", "Fuse-AmpHerm", "Fuse-AmpHerm +dcanon"];
  s.addChart(pres.charts.BAR, [{ name: "random split (3 seeds)", labels: s1m, values: [83.2, 82.5, 82.8, 82.8, 82.9] },
    { name: "held-out city (mean of 3)", labels: s1m, values: [77.4, 76.3, 76.4, 77.1, 77.3] }],
  chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s1, HEX.s3], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 60, valAxisMaxVal: 90, showLegend: true, legendPos: "b",
    showTitle: true, title: "accuracy (%), 7 land-cover classes", barGapWidthPct: 50 }));
  card(s, 8.85, 1.65, 3.88, 4.8);
  T(s, [
    { text: "All five models within about one point", options: { bold: true, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "HH + HV is co-pol plus cross-pol. For reflection-symmetric scenes ⟨HH · conj(HV)⟩ ≈ 0, so the only cross-channel phase carries almost no signal.", options: { color: HEX.ink2, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "The discriminating phase is HH–VV, which needs quad-pol data.", options: { bold: true } },
  ], { x: 9.1, y: 1.9, w: 3.4, h: 4.4, fontSize: 14 });
  s.addNotes("Reproduced in the notebook within 0.3 points (random split) and 1.6 points (held-out city).");

  // II.12 PolSF
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part II: Work and results" });
  s.addText("Quad-pol: the polarimetric phase helps on every seed", { placeholder: "title" }); partTag(s, 2);
  const pf = ["powers only", "+ |coherence|", "+ HH–VV phase", "+ all phases"];
  s.addChart(pres.charts.BAR, [{ name: "100 training patches per class", labels: pf, values: [91.1, 91.8, 93.7, 94.0] },
    { name: "1,000 per class", labels: pf, values: [94.2, 94.4, 96.0, 96.3] }],
  chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s3, HEX.s1], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 85, valAxisMaxVal: 100, showLegend: true, legendPos: "b",
    showTitle: true, title: "overall accuracy (%), AIRSAR San Francisco, mean of 5 seeds", barGapWidthPct: 50 }));
  stat(s, 9.2, 1.5, 3.5, "+2.9 pts", "overall accuracy, 100 per class (+5.1 average per-class recall)", HEX.s3);
  stat(s, 9.2, 3.65, 3.5, "5 / 5", "seeds positive, in both the repository run and the Kaggle rerun", HEX.s1);
  T(s, "Coherence magnitudes alone add ≈ 0.5 points: the gain is the phase. One scene, so evidence, not proof.",
    { x: 9.2, y: 5.95, w: 3.5, h: 0.8, fontSize: 13, italic: true, color: HEX.ink2 });
  s.addNotes("Spatially disjoint split: train and test patches never overlap. Mountain and vegetation gain most.");

  // ================================================================== PART III
  pres.addSection({ title: "Part III: Applications" });
  partSlide("III", "Applying it to real-world problems",
    "Each scenario states what our results support, and what remains to be shown.",
    ["Drone and airborne SAR under motion errors", "Polarimetric mapping: cities, floods, forests", "Robust deployment across sensors and acquisitions",
     "Beyond radar: other coherent signals", "A decision guide for practitioners"],
    "Part III: how the findings translate into practice.", "Part III: Applications");

  // III.1 drone SAR
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part III: Applications" });
  s.addText("Drone SAR: recognise targets despite platform motion", { placeholder: "title" }); partTag(s, 3);
  iconDisc(s, M, 1.55, 0.95, ic.FaPlane, HEX.s2);
  T(s, [
    { text: "The problem", options: { bold: true, breakLine: true } },
    { text: "Small drones lack precise navigation; uncompensated motion defocuses the image and an undefended recogniser drops from 92 % to 41 %.", options: { color: HEX.ink2 } },
  ], { x: M + 1.2, y: 1.55, w: 4.8, h: 1.6, fontSize: 15 });
  T(s, "Recommended pipeline", { x: M, y: 3.4, w: 6, h: 0.4, fontSize: 16, bold: true });
  ["raw complex image", "autofocus (PGA) on the linear signal", "amplitude or invariant classifier"].forEach((t, i) => {
    const x = M + i * 2.05;
    card(s, x, 3.9, 1.75, 1.25, i === 1 ? HEX.amberPale : HEX.pale);
    T(s, t, { x: x + 0.1, y: 3.9, w: 1.55, h: 1.25, fontSize: 13, align: "center", valign: "middle", bold: i === 1 });
    if (i < 2) arrow(s, x + 1.73, 4.35);
  });
  T(s, "Order matters: autofocus before any amplitude compression (Part II, version 1).", { x: M, y: 5.4, w: 6, h: 0.8, fontSize: 13, italic: true, color: HEX.ink2 });
  stat(s, 7.3, 1.5, 5.4, "86–88 %", "accuracy kept under every tested motion error with PGA in front (vs 41–64 % undefended)", HEX.s2);
  stat(s, 7.3, 3.7, 5.4, "84–86 %", "with the canonicaliser instead: no iterative autofocus, a single fixed transform; 0–3.5 points behind PGA", HEX.s4);
  s.addNotes("Use case: surveillance, search and rescue, border monitoring with low-cost UAV SAR. Our evidence: MSTAR with simulated motion errors, not real drone data.");

  // III.2 polarimetric mapping
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part III: Applications" });
  s.addText("Polarimetric mapping: cities, floods, forests", { placeholder: "title" }); partTag(s, 3);
  s.addImage({ path: IMG("polsf_maps.png"), x: M, y: 1.5, w: 6.4, h: 2.94, altText: "AIRSAR San Francisco Pauli image and class map" });
  T(s, "Feed the phase-invariant covariance features, not just channel powers: +2–3 points overall accuracy and +3–5 points per-class recall on AIRSAR San Francisco.",
    { x: M, y: 4.65, w: 6.4, h: 1.2, fontSize: 14 });
  [["FaCity", "Urban growth", "double bounce (HH–VV phase ≈ π) separates buildings from bare ground", HEX.s2],
   ["FaWater", "Flood extent", "open water is pure surface scattering: HH and VV in phase, almost no HV", HEX.s1],
   ["FaTree", "Forest and vegetation", "volume scattering: high cross-pol power, low HH–VV coherence", HEX.s3]].forEach(([i, h, t, c], k) => {
    const y = 1.55 + k * 1.7;
    iconDisc(s, 7.4, y, 0.75, ic[i], c);
    T(s, h, { x: 8.35, y, w: 4.35, h: 0.4, fontSize: 17, bold: true });
    T(s, t, { x: 8.35, y: y + 0.45, w: 4.35, h: 0.95, fontSize: 13.5, color: HEX.ink2 });
  });
  T(s, "Needs quad-pol or HH + VV data (e.g. ALOS-2, RADARSAT-2, Gaofen-3 quad-pol modes); dual-pol HH + HV is not enough.",
    { x: M, y: 6.1, w: W - 2 * M, h: 0.6, fontSize: 13, italic: true, color: HEX.ink2 });
  s.addNotes("Evidence: one quad-pol scene. A real deployment needs more scenes and sensors.");

  // III.3 robust deployment
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part III: Applications" });
  s.addText("Robust deployment across sensors and acquisitions", { placeholder: "title" }); partTag(s, 3);
  [["FaShieldAlt", "Calibration-free phase", "exact global-phase invariance: an arbitrary phase offset between acquisitions or processors cannot change a prediction (100 % vs 95–96 % for [Re, Im])", HEX.s1],
   ["FaCrosshairs", "Residual Doppler", "the Doppler canonicaliser makes accuracy under a residual ramp equal the clean accuracy — no retraining for a new Doppler centroid", HEX.s3],
   ["FaSearchLocation", "New regions", "a model trained on two cities reaches 77 % on the third (Sentinel-1); invariance did not hurt cross-city transfer", HEX.s2],
   ["FaCheckCircle", "Auditable guarantees", "the invariances are properties of the code, checked to 10⁻¹⁵ — not hoped for from augmentation", HEX.s7]]
    .forEach(([i, h, t, c], k) => {
      const x = M + (k % 2) * 6.15, y = 1.55 + Math.floor(k / 2) * 2.6;
      card(s, x, y, 5.95, 2.35);
      iconDisc(s, x + 0.35, y + 0.35, 0.8, ic[i], c);
      T(s, h, { x: x + 1.4, y: y + 0.35, w: 4.3, h: 0.8, fontSize: 18, bold: true, valign: "middle" });
      T(s, t, { x: x + 1.4, y: y + 1.1, w: 4.3, h: 1.1, fontSize: 13.5, color: HEX.ink2 });
    });
  s.addNotes("These are guarantees about nuisances, not about accuracy: amplitude models also have them for free; the gain is for models that need the phase.");

  // III.4 beyond radar
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part III: Applications" });
  s.addText("Beyond radar: other coherent signals", { placeholder: "title" }); partTag(s, 3);
  [["FaWifi", "Wireless receivers", "carrier phase offset = global phase; carrier frequency offset = Doppler ramp. Phase-equivariant neural receivers already exist (Gansekoele et al., 2025)", HEX.s1],
   ["FaHeartbeat", "MRI", "complex images with an arbitrary background phase; phase-invariant features for classification and segmentation", HEX.s5],
   ["FaWaveSquare", "Sonar and ultrasound", "coherent speckle and platform motion, the same defocus as SAR; autofocus before learning", HEX.s3],
   ["FaSatelliteDish", "Interferometry (InSAR)", "only relative phase between acquisitions matters: Hermitian products are the natural features", HEX.s2]]
    .forEach(([i, h, t, c], k) => {
      const x = M + (k % 2) * 6.15, y = 1.55 + Math.floor(k / 2) * 2.6;
      card(s, x, y, 5.95, 2.35);
      iconDisc(s, x + 0.35, y + 0.35, 0.8, ic[i], c);
      T(s, h, { x: x + 1.4, y: y + 0.35, w: 4.3, h: 0.8, fontSize: 18, bold: true, valign: "middle" });
      T(s, t, { x: x + 1.4, y: y + 1.1, w: 4.3, h: 1.1, fontSize: 13.5, color: HEX.ink2 });
    });
  s.addNotes("These are transfer opportunities, not results of this project: the symmetry and the tools are the same, the data are not.");

  // III.5 decision guide
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part III: Applications" });
  s.addText("A decision guide for practitioners", { placeholder: "title" }); partTag(s, 3);
  const h2 = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy }, fontSize: 14 } });
  s.addTable([
    [h2("If your data are…"), h2("then use…"), h2("evidence")],
    ["single-channel SLC, clean", "amplitude CNN (phase adds nothing)", "MSTAR: 92.1 % vs ≤ 87.9 %"],
    ["phase-sensitive model needed", "invariant-first network, not [Re, Im]", "100 % vs 96 % phase consistency"],
    ["residual Doppler likely", "Doppler canonicaliser in front", "accuracy under ramp = clean"],
    ["blurred by platform motion", "PGA autofocus on the linear signal, then classify", "86–88 % under every error"],
    ["dual-pol HH + HV", "channel amplitudes are enough", "Sentinel-1: all within 1 point"],
    ["quad-pol / HH + VV", "phase-invariant covariance features", "AIRSAR: +2.9 pts, 5/5 seeds"],
  ], { x: M, y: 1.55, w: W - 2 * M, colW: [3.6, 4.8, 3.73], fontFace: THEME.bodyFontFace, fontSize: 14.5, color: HEX.ink, rowH: 0.66,
    valign: "middle", border: { type: "solid", color: "FFFFFF", pt: 2 }, fill: { color: HEX.pale }, margin: [0, 0.15, 0, 0.15] });
  s.addNotes("The practical summary of Part II.");

  // ================================================================== closing
  pres.addSection({ title: "Closing" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
  T(s, "What holds, and what does not", { x: M, y: 0.6, w: 11, h: 0.9, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: "FFFFFF" });
  const holds = ["Every SAR nuisance is a Signals & Systems operation; three are handled exactly", "Invariant-first is how to use phase on speckled SLC data",
    "Phase helps on quad-pol, not on MSTAR or dual-pol HH + HV", "For motion blur: classical autofocus on the linear signal first"];
  const limits = ["MSTAR uses all serials, not standard SOC; no validation set", "PolSF is one 4-look scene; motion errors are simulated",
    "Canonicaliser exact only for circular blur; loses Doppler robustness", "Next: quad-pol SLC scenes, real drone SAR, azimuth-only canonicaliser"];
  [["Supported", holds, HEX.s3], ["Limits and next steps", limits, HEX.amber]].forEach(([h, items, c], j) => {
    const x = M + j * 6.15;
    s.addShape(pres.shapes.OVAL, { x, y: 1.85, w: 0.4, h: 0.4, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
    T(s, h, { x: x + 0.6, y: 1.85, w: 5, h: 0.4, fontSize: 20, bold: true, color: "FFFFFF", valign: "middle" });
    T(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
      { x, y: 2.6, w: 5.7, h: 3.8, fontSize: 16, color: "DCE6F5", paraSpaceAfter: 12 });
  });
  s.addNotes("Close on the honest scope of each claim.");

  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Closing" });
  s.addText("Everything reruns in one notebook", { placeholder: "title" });
  stat(s, M + 0.3, 1.6, 3.6, "262", "jobs on Kaggle GPU T4 × 2, one notebook, about 10 hours", HEX.s1);
  stat(s, M + 4.4, 1.6, 3.6, "≤ 0.3 pts", "difference from the repository on MSTAR and PolSF", HEX.s3);
  stat(s, M + 8.5, 1.6, 3.6, "96", "saved weights reused; only new models retrained", HEX.s2);
  card(s, M, 4.2, W - 2 * M, 2.3);
  T(s, [
    { text: "notebook/sar_cvnn_project_executed_with_plots.ipynb", options: { bold: true, breakLine: true } },
    { text: "theory checks, model code, all four datasets, results tables and figures, in one file", options: { color: HEX.ink2, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "WRITEUP.md", options: { bold: true, breakLine: true } },
    { text: "full report with proofs, every table, the corrections and the limitations", options: { color: HEX.ink2 } },
  ], { x: M + 0.4, y: 4.45, w: W - 2 * M - 0.8, h: 1.9, fontSize: 15 });
  s.addNotes("The notebook is the thing to look at after the talk.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
