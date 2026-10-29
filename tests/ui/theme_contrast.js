// Theme contrast checks.
//
// "Dark mode looks fine" is an opinion; a contrast ratio is arithmetic. This
// file parses the REAL token blocks out of workbench.html, resolves every
// var() chain, and computes WCAG 2.1 relative-luminance contrast for the
// foreground/background pairs the page actually paints — in BOTH themes. A
// pair that drops below its floor fails here instead of in someone's eyes.
//
// It also re-checks the two categorical chart sets for adjacent-pair
// separation in OKLab (Ottosson's transform), which is what stops two series
// on the same plot from reading as one colour. The colourblind-simulation leg
// of that check is not reimplemented here — those sets were cleared with the
// dataviz palette validator; what this file guarantees is the part it can
// compute exactly.
//
// Run directly (`node theme_contrast.js`) or via tests/test_ui_checks.py.
const fs = require("fs");
const path = require("path");
const html = fs.readFileSync(
  path.join(__dirname, "..", "..", "app", "web", "workbench.html"), "utf8");

let pass = 0, fail = 0;
function ok(cond, name) {
  if (cond) { pass++; console.log("  ok -", name); }
  else { fail++; console.log("  FAIL -", name); }
}

// ── parse the two token blocks ───────────────────────────────────────────
function tokensIn(selector) {
  const i = html.indexOf(selector + "{");
  if (i < 0) return null;
  const body = html.slice(i + selector.length + 1, html.indexOf("\n  }", i));
  const out = {};
  for (const m of body.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/g)) out[m[1]] = m[2].trim();
  return out;
}
const LIGHT = tokensIn(":root");
const DARK_OVERRIDES = tokensIn(':root[data-theme="dark"]');
ok(LIGHT && Object.keys(LIGHT).length > 20, "light token block parsed");
ok(DARK_OVERRIDES && Object.keys(DARK_OVERRIDES).length > 20, "dark token block parsed");
const DARK = Object.assign({}, LIGHT, DARK_OVERRIDES);

// Every colour token the light theme defines must be re-pointed in dark, or a
// dark surface inherits a light-theme colour and the pair goes unchecked.
const COLOR_TOKEN = /^#|^rgba?\(/;
const missing = Object.keys(LIGHT)
  .filter(k => COLOR_TOKEN.test(LIGHT[k]) && !(k in DARK_OVERRIDES));
ok(missing.length === 0,
   "every colour token is re-pointed in dark" + (missing.length ? ` — missing ${missing}` : ""));

// ── colour maths ─────────────────────────────────────────────────────────
function srgb(hex) {
  let h = String(hex).trim().replace("#", "");
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  const n = parseInt(h, 16);
  if (h.length !== 6 || isNaN(n)) throw new Error("not a hex colour: " + hex);
  return [n >> 16 & 255, n >> 8 & 255, n & 255];
}
const lin = c => { c /= 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
const lum = hex => { const [r, g, b] = srgb(hex); return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b); };
function contrast(fg, bg) {
  const a = lum(fg), b = lum(bg);
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}
// sRGB -> OKLab (Ottosson). Used for perceptual distance between two hues.
function oklab(hex) {
  const [R, G, B] = srgb(hex).map(lin);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
          1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
          0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
}
const deltaE = (a, b) => {
  const x = oklab(a), y = oklab(b);
  return 100 * Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
};

// ── the pairs the page actually paints ───────────────────────────────────
// [foreground, background, floor, what it is]
// 4.5 is the WCAG AA floor for body text, 3.0 the floor for a graphical mark.
const PAIRS = [
  ["--ink", "--card", 7, "body text on a card"],
  ["--ink", "--paper", 7, "body text on a panel"],
  ["--ink", "--bg", 7, "body text on the page"],
  ["--ink", "--tint", 7, "text on the neutral wash"],
  ["--ink-2", "--card", 7, "secondary text on a card"],
  ["--ink-2", "--paper", 7, "secondary text on a panel"],
  ["--ink-2", "--tint-mute", 4.5, "the skipped tag"],
  ["--muted", "--card", 4.5, "muted text on a card"],
  ["--muted", "--paper", 4.5, "muted text on a panel"],
  ["--on-solid", "--solid", 7, "table heads / active tabs / primary button"],
  ["--on-accent", "--accent", 4.5, "text on the accent fill"],
  ["--on-accent2", "--accent2", 4.5, "text on the second accent fill"],
  ["--ok", "--card", 4.5, "the good verdict"],
  ["--warn", "--card", 4.5, "the warning verdict"],
  ["--crit", "--card", 4.5, "the critical verdict"],
  ["--accent", "--card", 4.5, "accent text"],
  ["--accent2", "--card", 4.5, "second-accent text"],
  ["--pending", "--tint-info", 4.5, "the pending tag"],
  ["--ok", "--tint-good", 4.5, "the approved tag"],
  ["--ok", "--tint-ok", 4.5, "the success box"],
  ["--warn", "--tint-warn", 4.5, "the overridden tag"],
  ["--chart-data", "--paper", 3, "the data mark on a chart"],
  ["--chart-ref", "--paper", 3, "the reference mark on a chart"],
  ["--chart-actual", "--paper", 3, "the actual-series mark on a chart"],
];
for (let i = 1; i <= 6; i++)
  PAIRS.push([`--chart-c${i}`, "--paper", 3, `categorical series slot ${i}`]);

for (const [theme, T] of [["light", LIGHT], ["dark", DARK]]) {
  console.log(`${theme}:`);
  for (const [fg, bg, floor, what] of PAIRS) {
    const r = contrast(T[fg], T[bg]);
    ok(r >= floor,
       `${what} — ${fg} on ${bg} = ${r.toFixed(2)}:1 (needs ${floor})`);
  }
  // adjacent categorical slots must be tellable apart
  const series = [1, 2, 3, 4, 5, 6].map(i => T[`--chart-c${i}`]);
  let worst = Infinity, worstPair = "";
  for (let i = 1; i < series.length; i++) {
    const d = deltaE(series[i - 1], series[i]);
    if (d < worst) { worst = d; worstPair = `${series[i - 1]}<->${series[i]}`; }
  }
  ok(worst >= 15,
     `adjacent series slots stay apart — worst ${worstPair} deltaE ${worst.toFixed(1)} (needs 15)`);
}

// ── structural: the mistakes that made dark mode unreadable ──────────────
console.log("structural:");
ok(!/background:var\(--ink\);color:#fff/.test(html),
   "no surface pairs var(--ink) with white text (that is white-on-white in dark)");
ok(!/color:#fff;background:var\(--accent/.test(html),
   "no white text hardcoded onto an accent fill");
const rogue = [...html.matchAll(/background:#(?:fff|fafafa|f0ede4|e7f5d9|dbeafe|dcfce7|fef3c7|e7e5e4)\b/g)];
ok(rogue.length === 0,
   `no hardcoded light surfaces left${rogue.length ? ` — ${rogue.length} remain` : ""}`);
ok(!/background:rgba\(0,0,0,\.0[0-9]\)/.test(html),
   "no black-alpha washes left (they disappear on a dark surface)");
ok(/--wash:rgba\(0,0,0,/.test(html) && /--wash:rgba\(255,255,255,/.test(html),
   "the wash token itself is defined per theme");
ok(/--solid:/.test(html) && /--on-solid:/.test(html), "the inverted-surface tokens exist");
ok(/--wash:/.test(html) && /--tint-info:/.test(html), "wash and status-tint tokens exist");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
