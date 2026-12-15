'use strict';
/**
 * Paint-over renderer = the Canvas2D baseline renderer (../canvas/render.js, same sandbox and replay)
 * drawn on top of the latest Blender render.
 *
 * Extra request field:
 *   scene3d: null (no 3D render yet: the session is exactly the canvas2d baseline) or
 *     { rgba_base64: W*H*4 bytes, index_base64: W*H uint16 LE, depth_base64: W*H float32 LE,
 *       objects: [{index, name, x0, y0, x1, y1, cx, cy, coverage, depth}] }
 *
 * Sandbox globals added when scene3d is present (all read-only; no file, network or image loading):
 *   objects3d                 plain array of the objects above (sandbox-realm copy)
 *   standIns                  [{name, x0, y0, x1, y1, outline: [[x, y], ...], depth}] of stand_in() objects
 *                             (hidden from the camera, so they are not in objects3d / the index pass)
 *   objectAt(x, y)            name of the 3D object at the pixel, or null (background)
 *   depthAt(x, y)             Z distance in metres at the pixel (1e5 for the background)
 *   depthMap()                Float32Array(W*H) copy of the depth
 *   objectMask(name)          Uint8Array(W*H), 255 where the object (or name prefix) is visible
 *   paintInside(name, fn)     fn(ctx2) draws on a transparent layer; only the pixels of the object stay
 *   paintOutside(name, fn)    the same, keeping only the pixels NOT covered by the object
 * `name` matches an object name exactly or as a prefix followed by '.', '_' or '-' ("dog" matches "dog_head").
 */
const vm = require('node:vm');
const base = require('../canvas/render.js');

const { createCanvas } = base.canvasModule;

function makeHooks(req) {
  const sc = req.scene3d || null;
  const W = req.width, H = req.height;
  if (!sc) {
    // No 3D render yet: same session as the baseline, plus stubs that explain what is missing.
    // subject_stage (harness option subject_first): the subject is painted on a transparent canvas.
    return {
      transparentBase: !!req.subject_stage,
      expose({ wrapper }) {
        const none = () => { throw new Error('there is no 3D render yet: run a ```python Blender block first'); };
        return { objects3d: [], standIns: [], objectAt: wrapper.wrap(none), depthAt: wrapper.wrap(none), depthMap: wrapper.wrap(none),
          objectMask: wrapper.wrap(none), paintInside: wrapper.wrap(none), paintOutside: wrapper.wrap(none) };
      },
    };
  }
  const rgba = Buffer.from(sc.rgba_base64, 'base64');
  const ib = Buffer.from(sc.index_base64, 'base64');
  const db = Buffer.from(sc.depth_base64, 'base64');
  if (rgba.length !== W * H * 4 || ib.length !== W * H * 2 || db.length !== W * H * 4) throw new Error('bad scene3d buffers');
  const index = new Uint16Array(ib.buffer, ib.byteOffset, W * H);
  const depth = new Float32Array(db.buffer, db.byteOffset, W * H);
  const objects = Array.isArray(sc.objects) ? sc.objects : [];
  const nameOf = new Map(objects.map((o) => [o.index, String(o.name)]));
  const maskCache = new Map();

  function idsFor(q) {
    if (typeof q !== 'string' || !q) throw new TypeError('object name must be a non-empty string');
    const ids = new Set();
    for (const o of objects) {
      const n = String(o.name);
      if (n === q || (n.startsWith(q) && '._-'.includes(n.charAt(q.length)))) ids.add(o.index);
    }
    if (!ids.size) {
      const names = objects.map((o) => o.name).slice(0, 40).join(', ');
      throw new Error(`no 3D object named "${q}" is visible; visible objects: ${names}`);
    }
    return ids;
  }

  function maskCanvas(q, invert) {
    const key = (invert ? '!' : '') + q;
    if (maskCache.has(key)) return maskCache.get(key);
    const ids = idsFor(q);
    const a = new Uint8ClampedArray(W * H);
    for (let i = 0; i < W * H; i++) a[i] = (ids.has(index[i]) !== !!invert) ? 255 : 0;
    // feather by one pixel so painted edges are not aliased
    const m = createCanvas(W, H);
    const mctx = m.getContext('2d');
    const img = mctx.createImageData(W, H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let s = 0, n = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            s += a[yy * W + xx]; n++;
          }
        }
        img.data[4 * (y * W + x) + 3] = Math.round(s / n);
      }
    }
    mctx.putImageData(img, 0, 0);
    maskCache.set(key, m);
    return m;
  }

  let mainCtx = null;
  let readOnly = null;

  function paintWith(q, fn, invert) {
    if (typeof fn !== 'function') throw new TypeError('paintInside/paintOutside(name, fn): fn must be a function');
    const mask = maskCanvas(q, invert);
    const layer = createCanvas(W, H);
    readOnly.set(layer, new Set(['width', 'height']));
    const lctx = layer.getContext('2d');
    fn(lctx);                                  // sandbox callback; the wrapper hands it a proxied context
    lctx.save();
    lctx.setTransform(1, 0, 0, 1, 0, 0);
    lctx.globalAlpha = 1;
    lctx.filter = 'none';
    lctx.globalCompositeOperation = 'destination-in';
    lctx.drawImage(mask, 0, 0);
    lctx.restore();
    mainCtx.save();
    mainCtx.setTransform(1, 0, 0, 1, 0, 0);
    mainCtx.globalAlpha = 1;
    mainCtx.filter = 'none';
    mainCtx.globalCompositeOperation = 'source-over';
    mainCtx.drawImage(layer, 0, 0);
    mainCtx.restore();
  }

  const px = (x, y) => {
    const xi = Math.floor(Number(x)), yi = Math.floor(Number(y));
    if (!(xi >= 0 && xi < W && yi >= 0 && yi < H)) return -1;
    return yi * W + xi;
  };

  return {
    expose({ wrapper, ctx, context, readOnly: ro }) {
      mainCtx = ctx;
      readOnly = ro;
      const SB = vm.runInContext('({JSON, Float32Array, Uint8Array})', context);
      return {
        objects3d: SB.JSON.parse(JSON.stringify(objects.map((o) => ({
          name: o.name, x0: o.x0, y0: o.y0, x1: o.x1, y1: o.y1, cx: o.cx, cy: o.cy, coverage: o.coverage, depth: o.depth,
        })))),
        standIns: SB.JSON.parse(JSON.stringify((Array.isArray(sc.stand_ins) ? sc.stand_ins : []).map((o) => ({
          name: o.name, x0: o.x0, y0: o.y0, x1: o.x1, y1: o.y1, outline: o.outline, depth: o.depth,
        })))),
        objectAt: wrapper.wrap((x, y) => { const i = px(x, y); return i < 0 ? null : (nameOf.get(index[i]) || null); }),
        depthAt: wrapper.wrap((x, y) => { const i = px(x, y); return i < 0 ? 1e5 : depth[i]; }),
        depthMap: wrapper.wrap(() => { const a = new SB.Float32Array(W * H); a.set(depth); return a; }),
        objectMask: wrapper.wrap((q) => {
          const ids = idsFor(q);
          const a = new SB.Uint8Array(W * H);
          for (let i = 0; i < W * H; i++) if (ids.has(index[i])) a[i] = 255;
          return a;
        }),
        paintInside: wrapper.wrap((q, fn) => paintWith(q, fn, false)),
        paintOutside: wrapper.wrap((q, fn) => paintWith(q, fn, true)),
      };
    },
    afterSetup(session) {
      // The 3D render is the base of the canvas (drawn over the white background, before any paint).
      const img = session.ctx.createImageData(W, H);
      img.data.set(rgba);
      session.ctx.putImageData(img, 0, 0);
    },
  };
}

function runCli() {
  let input = '';
  process.stdin.setEncoding('utf8');
  process.stdin.on('data', (c) => { input += c; });
  process.stdin.on('end', () => {
    let out;
    try {
      const req = JSON.parse(input);
      out = base.main(req, makeHooks(req));
    } catch (e) {
      out = { ok: false, png_base64: null, results: [], history_errors: [], fatal_error: String((e && e.stack) || e) };
    }
    process.stdout.write(JSON.stringify(out));
  });
}

module.exports = { makeHooks };
if (require.main === module) runCli();
