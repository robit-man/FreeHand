"use strict";

const { spawnSync } = require("node:child_process");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const bundle = path.join(__dirname, "runtime");
const marker = ".freehand-runtime";
const python = directory => path.join(directory, "bin", "python3.12");

function identity(directory) {
    try {
        const name = fs.readFileSync(path.join(directory, marker), "utf8").trim();
        fs.accessSync(python(directory), fs.constants.X_OK);
        return /^[0-9a-f]{32}$/.test(name) ? name : "";
    } catch (error) {
        if (error.code !== "ENOENT" && error.code !== "EACCES") throw error;
        return "";
    }
}

function run(executable, args, env, capture = false) {
    const child = spawnSync(executable, args, {
        cwd: __dirname, env, encoding: "utf8", stdio: capture ? ["ignore", "pipe", "inherit"] : "inherit",
    });
    if (child.error) throw child.error;
    if (child.status !== 0) throw new Error(path.basename(executable) + " " + args.slice(0, 2).join(" ") + " failed");
    return capture ? child.stdout.trim() : "";
}

function publish(directory, destination, name) {
    try {
        fs.renameSync(directory, destination);
    } catch (error) {
        // Another invocation may have finished building the same immutable runtime.
        if (!["EEXIST", "ENOTEMPTY"].includes(error.code) || identity(destination) !== name) throw error;
    }
}

async function install() {
    if (identity(bundle)) return;
    const release = require("./package.json").version;
    const files = fs.readdirSync(__dirname);
    const wheels = [/^freehand_ai-.*\.whl$/, /^neural_commits_bridge-.*\.whl$/].map(pattern => {
        const names = files.filter(file => pattern.test(file));
        if (names.length !== 1) throw new Error("the package must contain one wheel for each bundled project");
        return path.join(__dirname, names[0]);
    });
    const uv = await require("./provision-uv.js").provision();
    const staging = fs.mkdtempSync(path.join(__dirname, ".runtime-"));
    try {
        const venv = path.join(staging, "venv");
        const managed = path.join(staging, "python");
        const env = { ...process.env, UV_PYTHON_INSTALL_DIR: managed };
        const makeVenv = ["venv", "--no-config", "--no-project", "--relocatable", "--python", "3.12"];
        let source;
        try {
            run(uv, [...makeVenv, "--python-preference", "only-managed", venv], env);
            source = path.dirname(path.dirname(fs.realpathSync(python(venv))));
            if (path.dirname(source) !== managed) throw new Error("managed Python escaped its install directory");
        } catch (error) {
            console.error("Freehand Local could not provision standalone Python; trying system Python 3.12.");
            fs.rmSync(venv, { recursive: true, force: true });
            run(uv, [...makeVenv, "--python-preference", "only-system", venv], env);
            source = venv;
        }
        const installArgs = ["pip", "install", "--no-config", "--link-mode", "copy", "--python", python(source),
            "--break-system-packages"];
        run(uv, [...installArgs, "--require-hashes", "-r", path.join(__dirname, "requirements.txt")], env);
        run(uv, [...installArgs, "--offline", "--no-deps", ...wheels], env);
        run(uv, ["pip", "check", "--no-config", "--python", python(source)], env);
        const version = run(python(source), ["-I", "--version"], env, true);
        const interpreter = source === venv ? fs.realpathSync(python(venv)) : path.basename(source);
        const inputs = [...wheels, path.join(__dirname, "requirements.txt")];
        const inputDigests = inputs.map(file => createHash("sha256").update(fs.readFileSync(file)).digest("hex"));
        const name = createHash("sha256").update(
            [release, process.platform, process.arch, interpreter, version, ...inputDigests].join("\n")
        ).digest("hex").slice(0, 32);
        fs.writeFileSync(path.join(source, marker), name + "\n");
        if (fs.existsSync(bundle) && !identity(bundle)) fs.rmSync(bundle, { recursive: true, force: true });
        publish(source, bundle, name);
    } finally {
        fs.rmSync(staging, { recursive: true, force: true });
    }
}

function launch() {
    const name = identity(bundle);
    if (!name) throw new Error("runtime missing. Reinstall freehand-local with npm lifecycle scripts enabled.");
    const parent = path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"),
        "freehand", "npm-runtime");
    const target = path.join(parent, name);
    // Keep the running interpreter and its imports valid when npm replaces the package during a live session.
    if (identity(target) !== name) {
        fs.mkdirSync(parent, { recursive: true, mode: 0o700 });
        const staging = fs.mkdtempSync(path.join(parent, ".launch-"));
        try {
            fs.cpSync(bundle, staging, {
                recursive: true, verbatimSymlinks: true, mode: fs.constants.COPYFILE_FICLONE,
            });
            if (identity(staging) !== name) throw new Error("runtime changed while launching; retry freehand.");
            publish(staging, target, name);
        } finally {
            fs.rmSync(staging, { recursive: true, force: true });
        }
    }
    console.log(python(target));
}

async function main() {
    if (process.argv[2] === "install") await install();
    else if (process.argv[2] === "launch") launch();
    else throw new Error("expected install or launch");
}

main().catch(error => {
    console.error("Freehand Local: " + error.message);
    process.exitCode = 1;
});
