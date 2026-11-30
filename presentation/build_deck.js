// Builds presentation/sar_cvnn_project.pptx  (node presentation/build_deck.js)
// Numbers: WRITEUP.md (repository runs) and notebook/kaggle_run1 (autofocus, blur on the full chip).
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/kp/.claude/skills/synced/140cbdfe-3c0e-4d0b-af3a-f61fd41c2bb0_d8a048bc-b373-4889-b89e-3b36bdbe69dd/pptx/scripts/apply_theme.js");

const OUT = path.join(__dirname, "sar_cvnn_project.pptx");
const IMG = (f) => path.join(__dirname, "img", f);

const THEME = {
  name: "Radar Night",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A3A", lt1: "FFFFFF", dk2: "0B1D33", lt2: "EEF2F7",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "F2A600", accent5: "EE7FAC", accent6: "6A4CE2",
    hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = { ink: "1B2A3A", ink2: "5B6B7C", navy: "0B1D33", pale: "EEF2F7", amber: "F2A600", grid: "E3E8EE",
  s1: "257DE0", s2: "F47230", s3: "00B894", s4: "F2A600", s5: "EE7FAC" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Exact symmetry for complex-valued neural networks on coherent SAR";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.navy },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.3, w: 11.5, h: 1.9, fontFace: THEME.headFontFace,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.4, w: 11.0, h: 1.4, fontFace: THEME.bodyFontFace,
      fontSize: 18, color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontFace: THEME.headFontFace,
      fontSize: 30, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Exact symmetry for complex-valued networks on coherent SAR", options: { x: M, y: 7.0, w: 8, h: 0.3,
      fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.ink2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.ink2, align: "right" },
});

// ---------------------------------------------------------------- helpers
const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1,
  fontSize: 15, margin: 0, valign: "top" }, o));

function badge(slide, x, y, label, d = 0.5, fill = HEX.amber, color = HEX.navy) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `badge ${label}` });
  T(slide, String(label), { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: d > 0.45 ? 16 : 12, color });
}

function card(slide, x, y, w, h, fill = HEX.pale, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
}

function stat(slide, x, y, w, big, small, color = HEX.s1) {
  T(slide, big, { x, y, w, h: 1.0, fontFace: THEME.headFontFace, fontSize: 48, bold: true, color, valign: "bottom" });
  T(slide, small, { x, y: y + 1.1, w, h: 1.1, fontSize: 14, color: C.text1 });
}

const CHART_BASE = {
  catAxisLabelColor: HEX.ink2, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.ink2,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.ink,
};
const chartOpts = (o) => Object.assign({}, CHART_BASE, o);

// ================================================================== 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
s.addText("Exact symmetry for complex-valued neural networks on coherent SAR", { placeholder: "title" });
s.addText("When does the phase of a radar image help, and which nuisances can a network ignore exactly?", { placeholder: "body" });
badge(s, M, 1.4, "", 0.35); badge(s, M + 0.5, 1.4, "", 0.35, "257DE0"); badge(s, M + 1.0, 1.4, "", 0.35, "00B894");
T(s, "Kingshuk Patra and team  ·  December 2026", { x: M, y: 6.4, w: 8, h: 0.4, fontSize: 14, color: "CADCFC" });
s.addNotes("The project in one sentence: we build complex-valued networks that are exactly invariant to the nuisances of coherent radar images, and test on four real SAR datasets when using the phase actually pays off.");

// ================================================================== 2. answers up front
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
s.addText("Three answers, before the details", { placeholder: "title" });
const cols = [
  ["~10⁻¹⁵", "Exact invariance to global phase, circular shifts and Doppler ramps, verified numerically", HEX.s1],
  ["+2.9 pts", "Overall accuracy from the polarimetric phase on quad-pol data (PolSF), positive on every seed", HEX.s3],
  ["88 %", "Amplitude network with classical autofocus (PGA) under every motion blur; the exact canonicaliser keeps 84–86 %", HEX.s2],
];
cols.forEach(([b, t, c], i) => { const x = M + i * 4.1; card(s, x, 1.8, 3.8, 2.9); stat(s, x + 0.3, 2.05, 3.2, b, t, c); });
T(s, "Phase did not help for target recognition (MSTAR) or dual-pol land cover (Sentinel-1) — consistent with scattering physics.",
  { x: M, y: 5.2, w: W - 2 * M, h: 0.7, fontSize: 16, italic: true, color: HEX.ink2 });
s.addNotes("Lead with the conclusions. Exactness is cheap and verifiable. Phase helps where physics puts information in it (quad-pol). For motion blur, classical autofocus is the practical answer.");

// ================================================================== 3. background
pres.addSection({ title: "Background and theory" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background and theory" });
s.addText("Complex SAR pixels, and four nuisances", { placeholder: "title" });
s.addImage({ path: IMG("mstar_gallery.png"), x: M, y: 1.6, w: 6.7, h: 2.96, altText: "One MSTAR chip per vehicle class, amplitude" });
T(s, "MSTAR: ten vehicles, X-band single-look complex chips. The phase of each pixel looks random (speckle); only relative phases carry information.",
  { x: M, y: 4.75, w: 6.7, h: 1.0, fontSize: 13, color: HEX.ink2 });
const nuis = [["Global phase", "range modulo the wavelength: the whole image × e^(jφ)"],
  ["Shifts", "the target is not centred; strided layers break shift equivariance"],
  ["Doppler", "a residual linear phase ramp e^(j(an + bm))"],
  ["Motion blur", "platform motion: every azimuth frequency gets an unknown phase"]];
nuis.forEach(([h, t], i) => {
  const y = 1.65 + i * 1.2;
  badge(s, 7.8, y, i + 1);
  T(s, h, { x: 8.5, y: y - 0.02, w: 4.2, h: 0.4, fontSize: 17, bold: true });
  T(s, t, { x: 8.5, y: y + 0.4, w: 4.2, h: 0.7, fontSize: 13, color: HEX.ink2 });
});
s.addNotes("Four nuisances, in increasing difficulty. The first three only change phases; the fourth changes the amplitude image itself.");

// ================================================================== 4. theory
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background and theory" });
s.addText("What can be made exactly invariant, and what cannot", { placeholder: "title" });
const th = [
  ["Phase-equivariant LPS", "If the polyphase selector is shift- and phase-invariant, downsampling is exactly equivariant to shifts × global phase. Needs bias-free convs, magnitude norm, circular padding.", "exact", HEX.s3],
  ["Complete phase invariants", "Hermitian products z_i·conj(z_j) generate every phase invariant; for polarimetric data they are the covariance matrix.", "exact", HEX.s3],
  ["Heisenberg no-go", "No convolutional layer commutes with both shifts and Doppler ramps, so Doppler is removed from the input: lag-1 canonicaliser.", "canonicalise", HEX.s1],
  ["Autofocus canonicaliser", "Cancels any azimuth phase error — but only if the error is circular on exactly the window the network sees.", "exact only for circular blur", HEX.s2],
];
th.forEach(([h, t, tag, c], i) => {
  const x = M + (i % 2) * 6.15, y = 1.6 + Math.floor(i / 2) * 2.6;
  card(s, x, y, 5.95, 2.4);
  badge(s, x + 0.3, y + 0.3, i + 1, 0.45);
  T(s, h, { x: x + 0.95, y: y + 0.3, w: 4.8, h: 0.45, fontSize: 18, bold: true, valign: "middle" });
  T(s, t, { x: x + 0.3, y: y + 0.95, w: 5.4, h: 1.0, fontSize: 13, color: HEX.ink2 });
  T(s, tag, { x: x + 0.3, y: y + 1.95, w: 5.4, h: 0.35, fontSize: 12, bold: true, color: c });
});
s.addNotes("All four were checked numerically: errors of 1e-14 to 1e-17 in float64. The fourth result's condition turned out to matter in practice (slides 10-11).");

// ================================================================== 5. invariant-first
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background and theory" });
s.addText("Fully complex networks fail on speckle; invariant-first works", { placeholder: "title" });
const flow = [["Complex filter bank", "learned 5×5 complex convolutions"], ["Exact phase invariants", "Hermitian / coherency features"], ["Real LPS CNN", "shift-invariant classifier"]];
flow.forEach(([h, t], i) => {
  const x = M + i * 2.15;
  card(s, x, 1.75, 1.85, 1.7, i === 1 ? "FFF4D6" : HEX.pale);
  T(s, h, { x: x + 0.15, y: 1.9, w: 1.55, h: 0.75, fontSize: 14, bold: true });
  T(s, t, { x: x + 0.15, y: 2.65, w: 1.55, h: 0.75, fontSize: 12, color: HEX.ink2 });
  if (i < 2) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 1.9, y: 2.45, w: 0.2, h: 0.3, rotate: 90, fill: { color: HEX.amber }, line: { color: HEX.amber } });
});
T(s, "Stacked complex convolutions sum random speckle phasors before any intensity-like feature forms, so they learn slowly. Computing exact invariants first gives normal learning and 100 % phase consistency by construction.",
  { x: M, y: 3.8, w: 6.2, h: 1.6, fontSize: 14 });
T(s, "One ill-conditioned fully complex model amplifies float32 rounding about 10⁷×: exact in theory, not in float32.",
  { x: M, y: 5.5, w: 6.2, h: 0.9, fontSize: 13, italic: true, color: HEX.ink2 });
s.addChart(pres.charts.BAR, [{ name: "clean accuracy", labels: ["G-Norm/H0 (fully complex)", "P-Norm (fully complex)", "Inv-Coh (invariant-first)", "Inv-Herm (invariant-first)", "Real-Amp (amplitude)"],
  values: [29.9, 68.6, 84.8, 85.0, 92.1] }], chartOpts({
  x: 7.2, y: 1.55, w: 5.5, h: 4.9, barDir: "bar", chartColors: [HEX.s1], showValue: true, dataLabelPosition: "outEnd",
  valAxisMinVal: 0, valAxisMaxVal: 100, showTitle: true, title: "MSTAR clean accuracy (%)", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink,
  showLegend: false, catAxisLabelFontSize: 11, dataLabelFormatCode: "0.0", barGapWidthPct: 60 }));
s.addNotes("This is the design used for all the phase-aware models in the rest of the talk.");

// ================================================================== 6. datasets
pres.addSection({ title: "Experiments" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Four real-data experiments, 178 training runs", { placeholder: "title" });
const ds = [
  ["MSTAR", "X-band, single channel", "10 vehicles · 17° train / 15° test · all serials", "72 runs", HEX.s1],
  ["MSTAR + motion blur", "phase errors on the linear signal", "quadratic, vibration, random walk · both axes", "36 runs", HEX.s2],
  ["S1SLC_CVDL", "Sentinel-1 C-band, HH + HV", "7 land-cover classes · 3 cities · leave one city out", "30 runs", HEX.s3],
  ["PolSF AIRSAR", "L-band quad-pol, 4-look", "San Francisco · 5 classes · spatially disjoint blocks", "40 runs", HEX.s4],
];
ds.forEach(([h, a, b, n, c], i) => {
  const x = M + i * 3.08;
  card(s, x, 1.65, 2.88, 4.4);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.95, w: 0.55, h: 0.55, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
  T(s, h, { x: x + 0.3, y: 2.7, w: 2.4, h: 0.8, fontSize: 18, bold: true });
  T(s, a, { x: x + 0.3, y: 3.5, w: 2.4, h: 0.7, fontSize: 13, bold: true, color: HEX.ink2 });
  T(s, b, { x: x + 0.3, y: 4.2, w: 2.4, h: 1.0, fontSize: 13, color: HEX.ink2 });
  T(s, n, { x: x + 0.3, y: 5.35, w: 2.4, h: 0.45, fontSize: 16, bold: true, color: C.text1 });
});
T(s, "S1SLC and PolSF were repeated in one Kaggle notebook (70 more runs): same conclusions.", { x: M, y: 6.3, w: W - 2 * M, h: 0.4, fontSize: 13, italic: true, color: HEX.ink2 });
s.addNotes("Run counts: current results only. 48 earlier autofocus runs were superseded by the corrections on slide 10.");

// ================================================================== 7. MSTAR
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("MSTAR: amplitude wins, Doppler handling is exact", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "clean", labels: ["Real-Amp", "Real-ReIm", "Inv-Coh", "Inv-Coh+dopaug", "Inv-Coh+dcanon"], values: [92.1, 84.5, 84.8, 87.9, 86.1] },
  { name: "under a 4-bin Doppler ramp (axis 0)", labels: ["Real-Amp", "Real-ReIm", "Inv-Coh", "Inv-Coh+dopaug", "Inv-Coh+dcanon"], values: [92.1, 47.4, 58.0, 86.3, 86.1] },
], chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s1, HEX.s2], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: true, legendPos: "b",
  showTitle: true, title: "accuracy (%), 100 % of the training chips", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink, barGapWidthPct: 50 }));
card(s, 8.85, 1.65, 3.9, 4.8);
T(s, [
  { text: "Amplitude alone is best on clean chips", options: { bold: true, breakLine: true } },
  { text: "92.1 % vs 84.5–87.9 % for every phase-using model.", options: { color: HEX.ink2, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Invariance at no cost vs [Re, Im]", options: { bold: true, breakLine: true } },
  { text: "100 % phase consistency by construction; [Re, Im] reaches 96.3 %, 96.8 % with augmentation.", options: { color: HEX.ink2, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Doppler canonicaliser", options: { bold: true, breakLine: true } },
  { text: "removes the 27–37-point drop: accuracy under any ramp equals the clean accuracy, exactly.", options: { color: HEX.ink2 } },
], { x: 9.1, y: 1.9, w: 3.45, h: 4.4, fontSize: 14 });
s.addNotes("MSTAR here uses all serial numbers, not the standard SOC subset, so numbers are not directly comparable with the literature.");

// ================================================================== 8. blur anatomy
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Motion blur, and what the two autofocus front-ends do with it", { placeholder: "title" });
s.addImage({ path: IMG("blur_anatomy.png"), x: M, y: 1.75, w: W - 2 * M, h: 2.5, altText: "Clean T72 chip, defocused, after PGA, canonical forms" });
const cap = [["PGA (classical autofocus)", "estimates the phase error from bright scatterers and refocuses the image"],
  ["Autofocus canonicaliser", "maps every blurred version to one canonical form — not a focused image, but the same for all versions if the blur is circular"]];
cap.forEach(([h, t], i) => {
  const x = M + i * 6.15;
  badge(s, x, 4.75, i + 1, 0.45);
  T(s, h, { x: x + 0.65, y: 4.75, w: 5.3, h: 0.45, fontSize: 17, bold: true, valign: "middle" });
  T(s, t, { x: x + 0.65, y: 5.3, w: 5.3, h: 1.0, fontSize: 14, color: HEX.ink2 });
});
s.addNotes("Blur applied to the full 128-pixel chip, then the network's 96-pixel window is cut out, as for a real defocused scene.");

// ================================================================== 9. autofocus results
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Classical autofocus wins; the canonicaliser is close", { placeholder: "title" });
const errs = ["clean", "quad π", "quad 4π", "quad 8π", "sine π", "rw π/2", "rw π"];
s.addChart(pres.charts.LINE, [
  { name: "no defence (Real-Amp)", labels: errs, values: [92.1, 87.9, 61.2, 46.1, 48.0, 59.9, 41.5] },
  { name: "phase-aware, no autofocus (Inv-Coh)", labels: errs, values: [84.8, 85.2, 65.9, 50.0, 52.8, 64.4, 47.0] },
  { name: "trained on blur", labels: errs, values: [87.1, 83.3, 82.7, 79.7, 75.5, 80.2, 73.3] },
  { name: "autofocus canonicaliser", labels: errs, values: [84.4, 84.4, 84.9, 85.6, 85.7, 85.2, 86.1] },
  { name: "classical autofocus (PGA)", labels: errs, values: [88.0, 87.9, 88.3, 88.2, 88.1, 88.5, 86.2] },
], chartOpts({ x: M, y: 1.5, w: 8.2, h: 5.2, chartColors: [HEX.s1, HEX.s2, HEX.s3, HEX.s4, HEX.s5], lineSize: 2.5, lineDataSymbol: "circle",
  lineDataSymbolSize: 7, valAxisMinVal: 30, valAxisMaxVal: 100, showLegend: true, legendPos: "b", legendFontSize: 11,
  showTitle: true, title: "MSTAR accuracy (%) under motion errors, axis 0, 100 % data", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink }));
stat(s, 9.2, 1.5, 3.5, "86–88 %", "PGA under every error, within 2 points of its clean accuracy", HEX.s5);
stat(s, 9.2, 3.65, 3.5, "0–3.5 pts", "canonicaliser behind PGA (4.7–7.3 with 20 % data); it collapses under Doppler with a phase classifier", HEX.s4);
T(s, "Without autofocus, phase-aware models gain only a few points.", { x: 9.2, y: 5.95, w: 3.5, h: 0.7, fontSize: 13, italic: true, color: HEX.ink2 });
s.addNotes("Kaggle notebook run, blur on the full chip. The canonicaliser is no longer exact here, yet its accuracy stays flat. With a phase-using classifier behind it, a Doppler ramp drops it to 35-46 %.");

// ================================================================== 10. corrections
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("We corrected the blur test twice, and say so", { placeholder: "title" });
const vers = [
  ["Version 1", "blur after the log amplitude compression", "Not physical: phase models looked +22 to +33 points more robust", HEX.s2],
  ["Version 2", "blur on the linear signal, but circular on the 96-pixel crop", "Exactly the operator the canonicaliser inverts: flat by construction", HEX.s4],
  ["Version 3", "blur on the full 128-pixel chip, crop afterwards", "Realistic: PGA best, canonicaliser close but not exact", HEX.s3],
];
vers.forEach(([h, a, b, c], i) => {
  const x = M + i * 4.1;
  card(s, x, 1.65, 3.85, 3.9);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.95, w: 0.45, h: 0.45, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
  T(s, h, { x: x + 0.95, y: 1.95, w: 2.7, h: 0.45, fontSize: 18, bold: true, valign: "middle" });
  T(s, a, { x: x + 0.3, y: 2.7, w: 3.3, h: 1.1, fontSize: 14 });
  T(s, b, { x: x + 0.3, y: 3.95, w: 3.3, h: 1.3, fontSize: 14, color: HEX.ink2 });
});
T(s, "Lesson: a test that generates the corruption with the method's own assumptions cannot test the method. Every earlier result is kept in the repository and marked superseded.",
  { x: M, y: 5.85, w: W - 2 * M, h: 0.8, fontSize: 15, italic: true });
s.addNotes("Version 1 was caught in our own review; version 2 by an independent read-only review of the code.");

// ================================================================== 11. S1SLC
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Dual-pol Sentinel-1: phase adds nothing, as physics predicts", { placeholder: "title" });
const s1m = ["Real-Amp", "Real-ReIm", "Inv-Herm", "Fuse-AmpHerm", "Fuse-AmpHerm +dcanon"];
s.addChart(pres.charts.BAR, [
  { name: "random split (3 seeds)", labels: s1m, values: [83.2, 82.5, 82.8, 82.8, 82.9] },
  { name: "held-out city (mean of 3)", labels: s1m, values: [77.4, 76.3, 76.4, 77.1, 77.3] },
], chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s1, HEX.s3], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 60, valAxisMaxVal: 90, showLegend: true, legendPos: "b",
  showTitle: true, title: "accuracy (%), 7 land-cover classes", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink, barGapWidthPct: 50 }));
card(s, 8.85, 1.65, 3.9, 4.8);
T(s, [
  { text: "All five models within about one point", options: { bold: true, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "HH + HV is co-pol plus cross-pol. For reflection-symmetric scenes the correlation ⟨HH·HV*⟩ ≈ 0, so the only cross-channel phase carries almost no signal.", options: { color: HEX.ink2, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "The discriminating phase is HH–VV, which needs quad-pol data.", options: { bold: true } },
], { x: 9.1, y: 1.9, w: 3.45, h: 4.4, fontSize: 14 });
s.addNotes("Reproduced in the notebook within 0.3 points (random split) and 1.6 points (held-out city).");

// ================================================================== 12. PolSF scene
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Quad-pol San Francisco: the classes differ in polarimetric phase", { placeholder: "title" });
s.addImage({ path: IMG("polsf_scene.png"), x: M, y: 1.55, w: W - 2 * M, h: 3.85, altText: "Pauli image, labels, per-class HV share and HH-VV phase" });
T(s, "Water: surface scattering, HH and VV in phase, almost no HV.   Urban: double bounce, HH–VV phase near π.   Vegetation: the most HV (volume scattering).",
  { x: M, y: 5.7, w: W - 2 * M, h: 0.8, fontSize: 14, color: HEX.ink2 });
s.addNotes("AIRSAR 1988 image, decoded from the compressed Stokes matrix. The PolSF README's class names for AIRSAR are in the wrong order; these statistics fix them.");

// ================================================================== 13. PolSF result
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Quad-pol: the polarimetric phase helps on every seed", { placeholder: "title" });
const pf = ["powers only", "+ |coherence|", "+ HH–VV phase", "+ all phases"];
s.addChart(pres.charts.BAR, [
  { name: "100 training patches per class", labels: pf, values: [91.1, 91.8, 93.7, 94.0] },
  { name: "1,000 per class", labels: pf, values: [94.2, 94.4, 96.0, 96.3] },
], chartOpts({ x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [HEX.s3, HEX.s1], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 85, valAxisMaxVal: 100, showLegend: true, legendPos: "b",
  showTitle: true, title: "overall accuracy (%), mean of 5 seeds", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.ink, barGapWidthPct: 50 }));
stat(s, 9.2, 1.5, 3.5, "+2.9 pts", "overall accuracy, 100 per class (+5.1 average per-class recall)", HEX.s3);
stat(s, 9.2, 3.65, 3.5, "5 / 5", "seeds positive, in both the repository run and the Kaggle rerun", HEX.s1);
T(s, "Coherence magnitudes alone add ≈ 0.5 points: the gain is the phase. One scene, so evidence, not proof.",
  { x: 9.2, y: 5.95, w: 3.5, h: 0.8, fontSize: 13, italic: true, color: HEX.ink2 });
s.addNotes("Spatially disjoint split: 32x32 blocks, train and test patches never overlap. Mountain and vegetation gain most.");

// ================================================================== 14. conclusions
pres.addSection({ title: "Closing" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
T(s, "What holds, and what does not", { x: M, y: 0.6, w: 11, h: 0.9, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: "FFFFFF" });
const holds = ["Exact phase, shift and Doppler invariance is cheap and verifiable", "Invariant-first is how to use phase on speckled SLC data",
  "Phase helps on quad-pol (PolSF), not on MSTAR or dual-pol HH+HV", "For motion blur: classical autofocus first"];
const limits = ["MSTAR uses all serials, not standard SOC; no validation set", "PolSF is one 4-look scene",
  "Canonicaliser exact only for circular blur; loses Doppler robustness", "Next: quad-pol SLC scenes, azimuth-only canonicaliser"];
[["Supported", holds, HEX.s3], ["Limits and next steps", limits, HEX.amber]].forEach(([h, items, c], j) => {
  const x = M + j * 6.15;
  s.addShape(pres.shapes.OVAL, { x, y: 1.85, w: 0.4, h: 0.4, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
  T(s, h, { x: x + 0.6, y: 1.85, w: 5, h: 0.4, fontSize: 20, bold: true, color: "FFFFFF", valign: "middle" });
  T(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y: 2.6, w: 5.7, h: 3.6, fontSize: 16, color: "DCE6F5", paraSpaceAfter: 12 });
});
s.addNotes("Close on the honest scope of each claim.");

// ================================================================== 15. reproducibility
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Closing" });
s.addText("Everything reruns in one notebook", { placeholder: "title" });
stat(s, M + 0.3, 1.7, 3.6, "262", "jobs on Kaggle GPU T4 × 2, one notebook, about 10 hours", HEX.s1);
stat(s, M + 4.4, 1.7, 3.6, "≤ 0.3 pts", "difference from the repository on MSTAR and PolSF", HEX.s3);
stat(s, M + 8.5, 1.7, 3.6, "96", "saved weights reused; only new models retrained", HEX.s2);
card(s, M, 4.3, W - 2 * M, 2.2);
T(s, [
  { text: "notebook/sar_cvnn_project_executed_with_plots.ipynb", options: { bold: true, breakLine: true } },
  { text: "theory checks, model code, all four datasets, results tables and figures, in one file", options: { color: HEX.ink2, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "WRITEUP.md", options: { bold: true, breakLine: true } },
  { text: "full report with proofs, every table, the corrections and the limitations", options: { color: HEX.ink2 } },
], { x: M + 0.4, y: 4.55, w: W - 2 * M - 0.8, h: 1.8, fontSize: 15 });
s.addNotes("The notebook is the thing to look at after the talk.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
