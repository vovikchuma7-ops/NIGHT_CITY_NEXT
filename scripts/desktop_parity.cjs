// Run from the Git root with the installed application and a fresh web build.
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const { execFileSync } = require("node:child_process");
const asar = require("../electron/node_modules/@electron/asar");

const [app, web] = process.argv.slice(2);
if (!app || !web) throw Error("Usage: node scripts/desktop_parity.cjs <app> <fresh web build>");
const archive = path.join(app, "resources", "app.asar");
const runtime = path.join(app, "resources", "runtime");
const read = p => fs.readFileSync(p);
const hash = buf => createHash("sha256").update(buf).digest("hex");
const git = (...args) => execFileSync("git", args);
const files = dir => fs.readdirSync(dir, { recursive: true })
  .filter(p => fs.statSync(path.join(dir, p)).isFile()).map(p => p.replaceAll("\\", "/"));
const rows = [];
function compare(section, name, source, installed, text = false) {
  const a = hash(source), b = installed ? hash(installed) : null;
  const norm = bytes => bytes.toString("utf8").replaceAll("\r\n", "\n");
  const status = !installed ? "missing" : a === b ? "same"
    : text && norm(source) === norm(installed) ? "eol" : "changed";
  rows.push({ section, name, status, a, b });
}
function check(section, name, source, target, text) {
  compare(section, name, source, fs.existsSync(target) ? read(target) : null, text);
}
const py = git("ls-files", "-z", "jarvis/*.py", "video_studio.py").toString().split("\0").filter(Boolean);
for (const p of py) check("python", p, read(p), path.join(runtime, p), true);
check("defaults", "defaults.yaml", git("show", "HEAD:config.yaml"), path.join(runtime,"defaults.yaml"), true);
for (const p of ["main.cjs", "preload.cjs"])
  compare("shell", p, read(path.join("electron", p)), asar.extractFile(archive,p), true);
const ui = files(web);
if (!ui.includes("index.html")) throw Error("Missing index.html");
const dist = path.join(runtime, "web", "dist");
for (const p of ui) check("web", p, read(path.join(web,p)), path.join(dist,p));
const extraWeb = files(dist).filter(p => !ui.includes(p));
const extraPython = files(path.join(runtime, "jarvis")).filter(p => p.endsWith(".py") && !py.includes("jarvis/"+p));
const counts = {};
for(const {section,status} of rows) {
  const group = counts[section] ??= {};
  group[status] = (group[status] ?? 0) + 1;
}
const version = JSON.parse(asar.extractFile(archive,"package.json").toString()).version;
const sourceVersion = JSON.parse(read("electron/package.json")).version;
const matches = version === sourceVersion && !extraPython.length && !extraWeb.length &&
  rows.every(r => ["same", "eol"].includes(r.status));
console.log(JSON.stringify({ head:git("rev-parse","HEAD").toString().trim(), version,
  sourceVersion, matches, counts, extraWeb, extraPython, rows }, null, 2));
if (!matches) process.exitCode = 1;
