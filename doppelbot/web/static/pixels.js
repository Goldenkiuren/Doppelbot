// Pixel art drawn in code: a 5x7 title font and characters generated from a name.
// The same name always gives the same character, so every chat category gets its
// own sprite without any image files.

// --- 5x7 font for titles ----------------------------------------------------
const GLYPHS = {
  A: ".###./#...#/#...#/#####/#...#/#...#/#...#",
  B: "####./#...#/#...#/####./#...#/#...#/####.",
  C: ".###./#...#/#..../#..../#..../#...#/.###.",
  D: "####./#...#/#...#/#...#/#...#/#...#/####.",
  E: "#####/#..../#..../####./#..../#..../#####",
  F: "#####/#..../#..../####./#..../#..../#....",
  G: ".###./#...#/#..../#.###/#...#/#...#/.####",
  H: "#...#/#...#/#...#/#####/#...#/#...#/#...#",
  I: ".###./..#../..#../..#../..#../..#../.###.",
  J: "..###/...#./...#./...#./...#./#..#./.##..",
  K: "#...#/#..#./#.#../##.../#.#../#..#./#...#",
  L: "#..../#..../#..../#..../#..../#..../#####",
  M: "#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#",
  N: "#...#/#...#/##..#/#.#.#/#..##/#...#/#...#",
  O: ".###./#...#/#...#/#...#/#...#/#...#/.###.",
  P: "####./#...#/#...#/####./#..../#..../#....",
  Q: ".###./#...#/#...#/#...#/#.#.#/#..#./.##.#",
  R: "####./#...#/#...#/####./#.#../#..#./#...#",
  S: ".####/#..../#..../.###./....#/....#/####.",
  T: "#####/..#../..#../..#../..#../..#../..#..",
  U: "#...#/#...#/#...#/#...#/#...#/#...#/.###.",
  V: "#...#/#...#/#...#/#...#/#...#/.#.#./..#..",
  W: "#...#/#...#/#...#/#.#.#/#.#.#/#.#.#/.#.#.",
  X: "#...#/#...#/.#.#./..#../.#.#./#...#/#...#",
  Y: "#...#/#...#/.#.#./..#../..#../..#../..#..",
  Z: "#####/....#/...#./..#../.#.../#..../#####",
  0: ".###./#...#/#..##/#.#.#/##..#/#...#/.###.",
  1: "..#../.##../..#../..#../..#../..#../.###.",
  2: ".###./#...#/....#/...#./..#../.#.../#####",
  3: "####./....#/....#/.###./....#/....#/####.",
  4: "...#./..##./.#.#./#..#./#####/...#./...#.",
  5: "#####/#..../####./....#/....#/#...#/.###.",
  6: ".###./#..../#..../####./#...#/#...#/.###.",
  7: "#####/....#/...#./..#../.#.../.#.../.#...",
  8: ".###./#...#/#...#/.###./#...#/#...#/.###.",
  9: ".###./#...#/#...#/.####/....#/....#/.###.",
  "!": "..#../..#../..#../..#../..#../...../..#..",
  "?": ".###./#...#/....#/...#./..#../...../..#..",
  ".": "...../...../...../...../...../...../..#..",
  ":": "...../..#../...../...../...../..#../.....",
  "-": "...../...../...../.###./...../...../.....",
  " ": "../../../../../../..",
};

function glyph(char) {
  const plain = char.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toUpperCase();
  return (GLYPHS[plain] || GLYPHS["?"]).split("/");
}

// Draw `text` on a canvas in the pixel font, with a hard drop shadow.
export function drawPixelText(canvas, text, { scale = 4, color = "#fff7e0", shadow = "#1b1630" } = {}) {
  const glyphs = [...text].map(glyph);
  // Letters are separated by one empty column; the shadow adds one more column at the end.
  const width = glyphs.reduce((sum, rows) => sum + rows[0].length + 1, 0);
  canvas.width = width * scale;
  canvas.height = 8 * scale;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const [fill, offset] of [[shadow, 1], [color, 0]]) {
    ctx.fillStyle = fill;
    let x = 0;
    for (const rows of glyphs) {
      rows.forEach((row, y) => {
        [...row].forEach((cell, dx) => {
          if (cell === "#") ctx.fillRect((x + dx + offset) * scale, (y + offset) * scale, scale, scale);
        });
      });
      x += rows[0].length + 1;
    }
  }
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", text);
}

// --- Characters -------------------------------------------------------------
const SKIN = ["#ffdbac", "#f1c27d", "#e0ac69", "#c68642", "#8d5524", "#6b4226"];
const HAIR = ["#1f1a17", "#4a2c17", "#7a4a24", "#c98b3a", "#e3c16f", "#a33b2b",
              "#d9d4c7", "#5b3f8c", "#2f6e9e", "#d45d9b"];
const SHIRT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#8e5cd9", "#e04848", "#2fb0c9"];
const ACCENT = ["#191919", "#f2f2f2", "#e04848", "#f2a600", "#257de0", "#00b894"];
const OUTLINE = "#1b1630";
const EYE = "#1b1630";
const BOT_EYE = "#3ef0ff";
const MOUTH = "#9c3d3d";
const BLUSH = "#f08a8a";

// 12 x 15 base body. S skin, E eye, M mouth, C shirt.
const BASE = [
  "............",
  "............",
  "...SSSSSS...",
  "..SSSSSSSS..",
  "..SSSSSSSS..",
  "..SSSSSSSS..",
  "..SSESSESS..",
  "..SSSSSSSS..",
  "..SSSMMSSS..",
  "...SSSSSS...",
  ".....SS.....",
  "...CCCCCC...",
  "..CCCCCCCC..",
  "..CCCCCCCC..",
  "..CCCCCCCC..",
];
// Overlays: {row: "12 chars"}, where "." keeps what is underneath.
const HAIRSTYLES = [
  { 1: "...HHHHHH...", 2: "..HHHHHHHH..", 3: "..HHHHHHHH..", 4: "..H......H.." },                     // short
  { 1: "...HHHHHH...", 2: "..HHHHHHHH..", 3: ".HHHHHHHHHH.", 4: ".HH......HH.", 5: ".H........H.",
    6: ".H........H.", 7: ".H........H.", 8: ".H........H.", 9: ".HH......HH.", 10: ".HH......HH." },  // long
  { 0: "..H.H.HH.H..", 1: "..HHHHHHHH..", 2: "..HHHHHHHH..", 3: "..HH.HH.HH..", 4: "..H......H.." },   // spiky
  { 0: "...HH..HH...", 1: "..HHHHHHHH..", 2: ".HHHHHHHHHH.", 3: ".HHHHHHHHHH.", 4: ".HH......HH.",
    5: ".H........H." },                                                                              // curly
  { 0: ".....HH.....", 1: "....HHHH....", 2: "..HHHHHHHH..", 3: "..HHHHHHHH..", 4: "..H......H.." },   // bun
  { 2: "...HHHHHH...", 3: "..H......H..", 4: "..H......H.." },                                         // buzz
];
const ACCESSORIES = [
  {},                                                                                                 // none
  { 6: "...AEAAEA..." },                                                                              // glasses
  { 0: "...AAAAAA...", 1: "..AAAAAAAA..", 2: "..AAAAAAAAAA" },                                        // cap
  { 0: "..AAAAAAAA..", 1: ".A........A.", 2: ".A........A.", 3: ".A........A.", 4: ".A........A.",
    5: "AA........AA", 6: "AA........AA", 7: "AA........AA" },                                        // headphones
  { 0: "........A.A.", 1: ".........A..", 2: "........A.A." },                                        // bow
];
const SHIRTS = [{}, { 12: "..DDDDDDDD.." }, { 11: ".....SS....." }, { 12: ".....DD....." }];
const BOT_HAIRSTYLES = [0, 1]; // short or long: they leave the top row free and touch the antenna

function hash(text) {
  let h = 0x811c9dc5; // FNV-1a
  for (const char of text.normalize("NFC").toLowerCase()) {
    h ^= char.codePointAt(0);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function random(seed) { // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shade(hex, amount) {
  const n = parseInt(hex.slice(1), 16);
  const channel = (shift) => Math.max(0, Math.min(255, Math.round(((n >> shift) & 255) * (1 + amount))));
  return `#${[16, 8, 0].map((s) => channel(s).toString(16).padStart(2, "0")).join("")}`;
}

function overlay(grid, layer) {
  for (const [row, cells] of Object.entries(layer)) {
    [...cells].forEach((cell, col) => { if (cell !== ".") grid[row][col] = cell; });
  }
}

// Returns a 2D array of colors (null = transparent), outlined, 14 x 17 pixels.
// `bot: true` adds an antenna, glowing eyes and a wider mouth.
export function makeCharacter(name, { bot = false } = {}) {
  const rand = random(hash(name) ^ (bot ? 0x9e3779b9 : 0));
  const pick = (list) => list[Math.floor(rand() * list.length)];
  const colors = {
    S: pick(SKIN), H: pick(HAIR), C: pick(SHIRT), A: pick(ACCENT),
    E: bot ? BOT_EYE : EYE, M: MOUTH, B: BLUSH,
  };
  colors.D = shade(colors.C, -0.25);

  const grid = BASE.map((row) => [...row]);
  overlay(grid, HAIRSTYLES[bot ? pick(BOT_HAIRSTYLES) : Math.floor(rand() * HAIRSTYLES.length)]);
  if (!bot) overlay(grid, pick(ACCESSORIES));
  else if (rand() < 0.5) overlay(grid, ACCESSORIES[1]); // glasses; other accessories hide the antenna
  overlay(grid, pick(SHIRTS));
  if (rand() < 0.4) overlay(grid, { 7: "...B....B..." });
  if (bot) overlay(grid, { 0: "......A.....", 8: "....MMMM...." });

  // Pad by one pixel and outline every empty pixel that touches the character.
  const rows = grid.length + 2;
  const cols = grid[0].length + 2;
  const art = Array.from({ length: rows }, (_, y) => Array.from({ length: cols }, (_, x) => {
    const cell = grid[y - 1]?.[x - 1];
    return cell && cell !== "." ? colors[cell] : null;
  }));
  const filled = art.map((row) => row.map((cell) => cell !== null));
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      if (!filled[y][x] && [[0, 1], [0, -1], [1, 0], [-1, 0]].some(([dy, dx]) => filled[y + dy]?.[x + dx])) {
        art[y][x] = OUTLINE;
      }
    }
  }
  art.eyes = [];
  grid.forEach((row, y) => row.forEach((cell, x) => { if (cell === "E") art.eyes.push([y + 1, x + 1]); }));
  art.skin = colors.S;
  return art;
}

// Draw a character at `scale` pixels per cell. `blink` paints the eyes with the skin color.
export function drawSprite(canvas, art, scale = 4, { blink = false } = {}) {
  canvas.width = art[0].length * scale;
  canvas.height = art.length * scale;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  art.forEach((row, y) => row.forEach((color, x) => {
    if (!color) return;
    ctx.fillStyle = color;
    ctx.fillRect(x * scale, y * scale, scale, scale);
  }));
  if (blink) {
    ctx.fillStyle = art.skin;
    for (const [y, x] of art.eyes) ctx.fillRect(x * scale, y * scale, scale, scale);
  }
}

// --- Icons and wallpaper ------------------------------------------------------
const ICONS = {
  send:  "#....../##...../###..../####.../#####../######./#####../####.../###..../##...../#......",
  back:  "...#.../..##.../.######/#######/.######/..##.../...#...",
  lock:  "..###../.#...#./.#...#./#######/###.###/###.###/#######",
  trash: "..###../#######/.#####./.#.#.#./.#.#.#./.#.#.#./.#####.",
  heart: ".##.##./#######/#######/.#####./..###../...#...",
  star:  "...#.../...#.../#######/.#####./..###../.##.##./.#...#.",
  note:  "...####/...#..#/...#..#/...#..#/.###.##/####.##/.##....",
  chat:  "#######/#.....#/#.#.#.#/#.....#/#######/.##..../.#.....",
  smile: ".#####./#.....#/#.#.#.#/#.....#/#.#.#.#/#..#..#/.#####.",
};

// Draw a one-color icon from ICONS onto a canvas.
export function drawIcon(canvas, name, { scale = 3, color = "#13221f" } = {}) {
  const rows = ICONS[name].split("/");
  canvas.width = rows[0].length * scale;
  canvas.height = rows.length * scale;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = color;
  rows.forEach((row, y) => [...row].forEach((cell, x) => {
    if (cell === "#") ctx.fillRect(x * scale, y * scale, scale, scale);
  }));
  canvas.setAttribute("aria-hidden", "true");
  return canvas;
}

// A tile of faint pixel doodles for the chat background, like WhatsApp's wallpaper.
export function makeWallpaper({ background = "#e8dfcd", ink = "#ddd1b9", scale = 2 } = {}) {
  const size = 72;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size * scale;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = ink;
  const doodles = [["heart", 6, 6], ["note", 40, 4], ["star", 22, 26], ["chat", 54, 30], ["smile", 6, 46], ["heart", 38, 52]];
  for (const [name, ox, oy] of doodles) {
    ICONS[name].split("/").forEach((row, y) => [...row].forEach((cell, x) => {
      if (cell === "#") ctx.fillRect((ox + x) * scale, (oy + y) * scale, scale, scale);
    }));
  }
  return canvas.toDataURL();
}

// The tail on the first bubble of a run: a stepped triangle that continues the bubble's
// top border. Drawn for a bubble on the left; `flip` mirrors it for the right.
export function makeTail({ fill, outline = "#13221f", flip = false, scale = 3 } = {}) {
  const rows = ["OOOOOO", ".OFFFF", "..OFFF", "...OFF", "....OF"];
  const canvas = document.createElement("canvas");
  canvas.width = rows[0].length * scale;
  canvas.height = rows.length * scale;
  const ctx = canvas.getContext("2d");
  rows.forEach((row, y) => [...row].forEach((cell, x) => {
    if (cell === ".") return;
    ctx.fillStyle = cell === "O" ? outline : fill;
    ctx.fillRect((flip ? row.length - 1 - x : x) * scale, y * scale, scale, scale);
  }));
  return canvas.toDataURL();
}
