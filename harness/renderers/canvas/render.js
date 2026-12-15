'use strict';
/**
 * Sandboxed Canvas2D replay renderer.
 *
 * Protocol: one JSON request on stdin, one JSON response on stdout.
 *
 * Request:
 *   {
 *     "width": 512, "height": 512, "background": "#ffffff",
 *     "seed": 12345,                // seed for the sandbox's Math.random
 *     "timeout_ms": 10000,          // per code segment
 *     "max_log_chars": 4000,        // console output returned per new segment
 *     "history": ["<js>", ...],     // previously accepted segments (replayed silently)
 *     "segments": ["<js>", ...]     // new segments for this turn, executed in order
 *   }
 *
 * Response:
 *   {
 *     "ok": true,                   // false only on an internal/fatal error
 *     "png_base64": "...",          // canvas after history + accepted new segments
 *     "results": [{"index": 0, "status": "ok"|"error"|"skipped",
 *                  "error": "...", "logs": "...", "elapsed_ms": 12.3}],
 *     "history_errors": [...],      // non-empty => replay was not deterministic
 *     "fatal_error": null
 *   }
 *
 * Persistent canvas via replay: every call builds a brand-new canvas and vm
 * context, replays all history segments in order, then runs the new ones.
 * Math.random and Date are replaced with deterministic versions so that
 * replaying the same history always yields identical pixels. Each segment (new or
 * replayed) runs in its own function scope (see wrapBlock), so declarations never collide
 * across segments; the persistent `state` object lives in the context, so helpers stored
 * on it by an earlier segment are recreated by the replay and visible to later segments.
 *
 * A failed new segment is rolled back (the canvas is rebuilt without it) and
 * any later segments in the same turn are skipped.
 *
 * Security layers (see README "Sandbox"):
 *   1. vm context with a null-prototype global, only whitelisted names, and
 *      string/wasm code generation disabled.
 *   2. A proxy wrapper around every host object handed to the sandbox
 *      (ctx, canvas, Path2D, ...): `constructor`/`__proto__` are hidden,
 *      prototypes read as null, and host errors are re-created as sandbox-realm
 *      errors, so sandbox code cannot reach the host realm's Function.
 *   3. Process flags set by the Python launcher: --disallow-code-generation-
 *      from-strings (host-realm eval/Function are dead even if reached),
 *      --experimental-permission (no fs writes, no child processes, no workers,
 *      fs reads only where needed), and a scrubbed environment (no API keys).
 *   4. Network globals are deleted from the host realm before user code runs.
 *   5. No image loading of any kind: Image / loadImage / GlobalFonts are never
 *      exposed; canvas.width/height cannot be changed.
 */

const vm = require('node:vm');
const { createCanvas, Path2D, DOMMatrix, DOMPoint, ImageData } = require('@napi-rs/canvas');

// Keep private references to what we need for I/O, then strip host globals
// that could reach the network.
const stdoutWrite = process.stdout.write.bind(process.stdout);
for (const name of ['fetch', 'WebSocket', 'EventSource', 'XMLHttpRequest', 'Request', 'Response', 'Headers', 'navigator']) {
  try { delete globalThis[name]; } catch (_) { /* ignore */ }
}

const FIXED_TIME_MS = 1767225600000; // 2026-01-01T00:00:00Z, deterministic Date

// ---------------------------------------------------------------------------
// Proxy wrapper between the host realm and the sandbox realm
// ---------------------------------------------------------------------------
function createWrapper(context, opts = {}) {
  const readOnlyProps = opts.readOnlyProps || new Map(); // hostObj -> Set(keys)
  const SB = vm.runInContext('({Error, TypeError, RangeError, SyntaxError, ReferenceError, ObjectProto: Object.prototype, FunctionProto: Function.prototype})', context);
  const BLOCKED = new Set(['constructor', '__proto__', '__defineGetter__', '__defineSetter__',
    '__lookupGetter__', '__lookupSetter__', 'caller', 'callee', 'arguments']);
  const hostToProxy = new WeakMap();
  const proxyToHost = new WeakMap();
  const sbFnToHost = new WeakMap();

  function isSandboxValue(v) {
    // Walk the (real) prototype chain; sandbox-realm objects end in the
    // sandbox's Object.prototype.
    let p = v;
    for (let i = 0; i < 64 && p !== null; i++) {
      if (p === SB.ObjectProto || p === SB.FunctionProto) return true;
      p = Reflect.getPrototypeOf(p);
    }
    return false;
  }

  function toSandboxError(e) {
    if (e && typeof e === 'object' && isSandboxValue(e)) return e; // already sandbox-realm
    const name = (e && e.name) ? String(e.name) : 'Error';
    const msg = (e && e.message !== undefined) ? String(e.message) : String(e);
    const Ctor = SB[name] || SB.Error;
    const err = new Ctor(msg);
    if (!SB[name]) { try { err.name = name; } catch (_) { /* ignore */ } }
    return err;
  }

  function wrap(v) {
    if (v === null || (typeof v !== 'object' && typeof v !== 'function')) return v;
    if (proxyToHost.has(v)) return v;
    if (isSandboxValue(v)) return v;
    const cached = hostToProxy.get(v);
    if (cached) return cached;
    const ro = readOnlyProps.get(v);
    const handler = {
      get(t, key) {
        if (BLOCKED.has(key)) return undefined;
        try { return wrap(Reflect.get(t, key, t)); } catch (e) { throw toSandboxError(e); }
      },
      set(t, key, value) {
        if (BLOCKED.has(key)) return false;
        if (ro && ro.has(key)) throw new SB.TypeError(`'${String(key)}' is read-only in this harness`);
        try { return Reflect.set(t, key, unwrap(value), t); } catch (e) { throw toSandboxError(e); }
      },
      has(t, key) { return BLOCKED.has(key) ? false : Reflect.has(t, key); },
      ownKeys(t) { return Reflect.ownKeys(t); },
      getOwnPropertyDescriptor(t, key) {
        const d = Reflect.getOwnPropertyDescriptor(t, key);
        if (!d) return undefined;
        if (!d.configurable) {
          // Proxy invariants require the exact descriptor; only safe for primitives.
          if ('value' in d && (d.value === null || (typeof d.value !== 'object' && typeof d.value !== 'function'))) return d;
          throw new SB.TypeError('property descriptor not available in sandbox');
        }
        if ('value' in d) return { configurable: true, enumerable: d.enumerable, writable: d.writable, value: wrap(d.value) };
        return { configurable: true, enumerable: d.enumerable, get: wrap(d.get), set: wrap(d.set) };
      },
      defineProperty() { throw new SB.TypeError('defineProperty is not allowed on host objects'); },
      deleteProperty() { return false; },
      getPrototypeOf() { return null; },
      setPrototypeOf() { return false; },
      apply(t, thisArg, args) {
        try { return wrap(Reflect.apply(t, unwrap(thisArg), args.map(unwrap))); } catch (e) { throw toSandboxError(e); }
      },
      construct(t, args) {
        try { return wrap(Reflect.construct(t, args.map(unwrap))); } catch (e) { throw toSandboxError(e); }
      },
    };
    const p = new Proxy(v, handler);
    hostToProxy.set(v, p);
    proxyToHost.set(p, v);
    return p;
  }

  function unwrap(v) {
    if (v === null || (typeof v !== 'object' && typeof v !== 'function')) return v;
    if (proxyToHost.has(v)) return proxyToHost.get(v);
    if (typeof v === 'function' && isSandboxValue(v)) {
      // Sandbox callback handed to host code: wrap host-side arguments.
      let h = sbFnToHost.get(v);
      if (!h) {
        h = function (...args) { return unwrap(Reflect.apply(v, wrap(this), args.map(wrap))); };
        sbFnToHost.set(v, h);
      }
      return h;
    }
    return v; // sandbox data objects (arrays, plain objects) are passed as-is
  }

  return { wrap, unwrap, toSandboxError };
}

// ---------------------------------------------------------------------------
// Build one fresh drawing session (canvas + context + vm sandbox)
// ---------------------------------------------------------------------------
// `hooks` (optional) lets other harnesses extend a session without changing this one:
//   transparentBase: true  -> do not paint the background (it is composited later)
//   expose(env)            -> extra sandbox globals {name: value}; env = {wrapper, canvas, ctx,
//                             context, readOnly}; called before the sandbox setup script
//   afterSetup(session)    -> e.g. install a library in the sandbox
// Without hooks (the canvas2d baseline) the behaviour is exactly the original one.
function buildSession(req, hooks = {}) {
  const canvas = createCanvas(req.width, req.height);
  const ctx = canvas.getContext('2d');
  if (!hooks.transparentBase) {
    // White (configurable) background; part of the harness, not of the model's code.
    ctx.save();
    ctx.fillStyle = req.background || '#ffffff';
    ctx.fillRect(0, 0, req.width, req.height);
    ctx.restore();
  }

  const sandbox = Object.create(null);
  const context = vm.createContext(sandbox, {
    name: 'canvas2d-sandbox',
    codeGeneration: { strings: false, wasm: false },
    microtaskMode: 'afterEvaluate', // promise jobs run inside the timeout window
  });

  const readOnly = new Map([[canvas, new Set(['width', 'height'])]]);
  const wrapper = createWrapper(context, { readOnlyProps: readOnly });

  let logBuffer = [];
  let logChars = 0;
  let capture = false;
  const maxLog = req.max_log_chars || 4000;
  function hostLog(...args) {
    if (!capture) return;
    const s = args.map((a) => {
      if (typeof a === 'string') return a;
      try { const j = JSON.stringify(a); return j === undefined ? String(a) : j; } catch (_) { return String(a); }
    }).join(' ');
    if (logChars < maxLog) {
      const room = maxLog - logChars;
      logBuffer.push(s.length > room ? s.slice(0, room) + '…[truncated]' : s);
      logChars += s.length;
    }
  }

  // Expose whitelisted host objects through the wrapper.
  const exposed = {
    canvas: wrapper.wrap(canvas),
    ctx: wrapper.wrap(ctx),
    Path2D: wrapper.wrap(Path2D),
    DOMMatrix: wrapper.wrap(DOMMatrix),
    DOMPoint: wrapper.wrap(DOMPoint),
    ImageData: wrapper.wrap(ImageData),
    __hostLog: wrapper.wrap(hostLog),
    WIDTH: req.width,
    HEIGHT: req.height,
  };
  if (hooks.expose) Object.assign(exposed, hooks.expose({ wrapper, canvas, ctx, context, readOnly }));
  for (const [k, v] of Object.entries(exposed)) sandbox[k] = v;

  // Sandbox-realm setup: deterministic RNG, fixed clock, console, state.
  const seed = (req.seed >>> 0) || 1;
  vm.runInContext(`
    (function () {
      'use strict';
      let s = ${seed} >>> 0;
      Math.random = function random() {           // mulberry32
        s = (s + 0x6D2B79F5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      const RealDate = Date;
      const FIXED = ${FIXED_TIME_MS};
      function FixedDate(...a) {
        if (!new.target) return new RealDate(FIXED).toString();
        return a.length ? new RealDate(...a) : new RealDate(FIXED);
      }
      FixedDate.now = () => FIXED;
      FixedDate.parse = RealDate.parse;
      FixedDate.UTC = RealDate.UTC;
      FixedDate.prototype = RealDate.prototype;
      globalThis.Date = FixedDate;
      const log = globalThis.__hostLog;
      delete globalThis.__hostLog;
      globalThis.console = Object.freeze({ log, info: log, warn: log, error: log, debug: log });
      globalThis.state = {};
    })();
  `, context);

  const session = {
    canvas, ctx, context, wrapper, sandbox,
    startCapture() { capture = true; logBuffer = []; logChars = 0; },
    stopCapture() { capture = false; return logBuffer.join('\n'); },
  };
  if (hooks.afterSetup) hooks.afterSetup(session);
  return session;
}

function formatError(e, filename) {
  if (e && e.code === 'ERR_SCRIPT_EXECUTION_TIMEOUT') {
    return `TimeoutError: code execution exceeded the time limit and was terminated (${e.message})`;
  }
  const name = (e && e.name) || 'Error';
  const msg = (e && e.message !== undefined) ? e.message : String(e);
  let out = `${name}: ${msg}`;
  const stack = (e && typeof e.stack === 'string') ? e.stack : '';
  // Keep only frames/positions that point into the model's own code.
  const lines = stack.split('\n').filter((l) => l.includes(filename));
  if (lines.length) out += '\n' + lines.slice(0, 5).map((l) => '    ' + l.trim()).join('\n');
  return out;
}

// Every code block (new or replayed) runs inside its own function scope, so const/let/
// var/function declarations of one block never collide with or leak into another block;
// anything that must persist goes on `state`. The wrapper's first line is mapped to line 0
// (lineOffset -1), so reported line numbers match the model's code exactly.
const WRAP_HEAD = '(function __block() {\n';
const WRAP_TAIL = '\n})();';

function wrapBlock(code) {
  return WRAP_HEAD + String(code) + WRAP_TAIL;
}

function cleanFrames(err, filename, code) {
  const callLine = String(code).split('\n').length + 1; // line of the wrapper's `})();`
  return err.split('\n')
    .filter((l) => !(l.includes(filename) && l.includes(`${filename}:${callLine}:`) && !l.includes('__block')))
    .map((l) => l.replace(/at __block \((.*)\)/, 'at $1'))
    .join('\n');
}

function runSegment(session, code, filename, timeoutMs) {
  const t0 = process.hrtime.bigint();
  try {
    const script = new vm.Script(wrapBlock(code), { filename, lineOffset: -1 });
    script.runInContext(session.context, { timeout: timeoutMs, breakOnSigint: false, displayErrors: false });
    return { ok: true, elapsed_ms: Number(process.hrtime.bigint() - t0) / 1e6 };
  } catch (e) {
    // SyntaxErrors thrown at compile time carry the position in the stack header.
    let err = cleanFrames(formatError(e, filename), filename, code);
    if (e instanceof SyntaxError && typeof e.stack === 'string') {
      // Re-compile the unwrapped code (compile only, never run) so the reported position
      // points into the model's code rather than at the wrapper.
      let se = e;
      try { new vm.Script(String(code), { filename }); } catch (raw) { if (raw instanceof SyntaxError) se = raw; }
      const head = se.stack.split('\n').slice(0, 3).join('\n');
      if (head.includes(filename)) err = head + '\n' + `${se.name}: ${se.message}`;
    }
    return { ok: false, error: err, elapsed_ms: Number(process.hrtime.bigint() - t0) / 1e6 };
  }
}

function replay(req, segments, historyErrors, hooks = {}) {
  const session = buildSession(req, hooks);
  segments.forEach((code, i) => {
    const r = runSegment(session, code, `history_${i + 1}.js`, req.timeout_ms);
    if (!r.ok && historyErrors) historyErrors.push({ index: i, error: r.error });
  });
  return session;
}

// hooks (optional, see buildSession) may also define:
//   beginSegment(session) / endSegment(session) -> per-block statistics, stored as results[i].stats
//   describeFailure(session, error)             -> extra text appended to a block's error
//   finalize(session)                           -> extra top-level output fields
function main(req, hooks = {}) {
  const history = Array.isArray(req.history) ? req.history : [];
  const segments = Array.isArray(req.segments) ? req.segments : [];
  const historyErrors = [];
  let session = replay(req, history, historyErrors, hooks);

  const results = [];
  const accepted = [];
  let failed = false;
  segments.forEach((code, i) => {
    if (failed) { results.push({ index: i, status: 'skipped', error: null, logs: '', elapsed_ms: 0 }); return; }
    session.startCapture();
    if (hooks.beginSegment) hooks.beginSegment(session);
    const r = runSegment(session, code, req.filename_prefix ? `${req.filename_prefix}_block${i + 1}.js` : `block${i + 1}.js`, req.timeout_ms);
    const stats = hooks.endSegment ? hooks.endSegment(session) : undefined;
    const logs = session.stopCapture();
    let res;
    if (r.ok) {
      accepted.push(code);
      res = { index: i, status: 'ok', error: null, logs, elapsed_ms: r.elapsed_ms };
    } else {
      failed = true;
      const extra = hooks.describeFailure ? hooks.describeFailure(session, r.error) : '';
      res = { index: i, status: 'error', error: r.error + (extra ? '\n' + extra : ''), logs, elapsed_ms: r.elapsed_ms };
    }
    if (stats !== undefined) res.stats = stats;
    results.push(res);
  });

  // Roll back a failed segment's partial drawing: rebuild from accepted code only.
  if (failed) session = replay(req, history.concat(accepted), null, hooks);

  const png = session.canvas.encodeSync('png');
  const out = { ok: true, png_base64: Buffer.from(png).toString('base64'), results, history_errors: historyErrors, fatal_error: null };
  if (hooks.finalize) Object.assign(out, hooks.finalize(session));
  return out;
}

function runCli(hooks = {}) {
  let input = '';
  process.stdin.setEncoding('utf8');
  process.stdin.on('data', (c) => { input += c; });
  process.stdin.on('end', () => {
    let out;
    try {
      out = main(JSON.parse(input), hooks);
    } catch (e) {
      out = { ok: false, png_base64: null, results: [], history_errors: [], fatal_error: String((e && e.stack) || e) };
    }
    stdoutWrite(JSON.stringify(out));
  });
}

module.exports = { main, runCli, buildSession, createWrapper, runSegment, formatError,
  canvasModule: require('@napi-rs/canvas'), FIXED_TIME_MS };

if (require.main === module) runCli();

