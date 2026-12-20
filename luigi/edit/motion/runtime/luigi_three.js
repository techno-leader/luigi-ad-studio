/* Luigi 3D product scene for HyperFrames compositions (our own code; three.js is MIT, bundled by
 * `python -m luigi.edit.motion.hyperframes setup` as luigi_three_bundle.js, which sets window.THREE).
 *
 * Reads the resolved motion spec (window.LUIGI_SPEC). Layers of kind "model" are GLB products, kind "sprite" are
 * cut-out images living in a model's space (ingredients); both draw on one WebGL canvas placed at the first 3D
 * layer's z order. Every frame is drawn from the same clock luigi_motion.js evaluates (LuigiMotionHooks), and on
 * HyperFrames' hf-seek the seek waits until every model has loaded, so frame 0 is never empty.
 *
 * Model layer: {"id", "kind": "model", "src": "model_m1.glb", "box": [x, y, w, h] where the product rests (its height
 * is box h), "front_yaw" (degrees that turn the label to the camera, from the model registry), "camera": {"fov"},
 * "shadow": 0.25, "env": 1.0, "exposure": 1.0, "key": {...}, "tracks": {x, y, scale, spin, tilt, opacity, sweep,
 * reveal, light}}. x and y move the product in shares of the frame; scale is uniform (never one axis: product-safe);
 * spin turns it about its own vertical axis (degrees; 0 shows the label front); tilt leans it toward the camera;
 * sweep (0..1) runs a narrow light across it; reveal (0..1) clips it from the bottom up (0 hidden, 1 whole); light
 * (0..1) scales every light (a reveal from dark).
 *
 * Ingredients live in a product's frame (they move with its x, y and scale, not with its spin); positions are in
 * product heights from the product's base centre, y up, z toward the camera:
 * Sprite layer: {"id", "kind": "sprite", "src": "img_i1.png", "parent": model id, "size": product heights,
 *   "tracks": {px, py, pz, rotate (degrees in view), scale, opacity}}: a cut-out that always faces the camera.
 * Piece layer: {"id", "kind": "model", "parent": model id, "src": a GLB (one load, cloned per piece), "size",
 *   "tracks": {px, py, pz, rx, ry, rz (degrees), scale, opacity}}: a 3D ingredient (a seed, say).
 * Both are depth tested against the product, so an orbiting ingredient passes behind it.
 * "materials": {name: {color, opacity, roughness, metalness, transmission, ior}} overrides a pack material.
 */
(function (root) {
  "use strict";
  var spec = root.LUIGI_SPEC, THREE = root.THREE, LM = root.LuigiMotion;
  if (!spec || !LM || typeof document === "undefined") return;
  var L3 = spec.layers.filter(function (L) { return L.kind === "model" || L.kind === "sprite"; });
  if (!L3.length) return;
  if (!THREE) throw new Error("luigi_three: window.THREE is missing (luigi_three_bundle.js not loaded)");

  var W = spec.width, H = spec.height;
  var DEF = { x: 0, y: 0, scale: 1, spin: 0, tilt: 0, opacity: 1, sweep: -1, reveal: 1, light: 1,
              px: 0, py: 0, pz: 0, rotate: 0, rx: 0, ry: 0, rz: 0 };

  function st(L, t) {
    var s = {};
    for (var k in DEF) s[k] = DEF[k];
    for (var p in L.tracks) s[p] = LM.value(L.tracks[p], t);
    var vis = (L["in"] == null || t >= L["in"] - 1e-9) && (L.out == null || t < L.out - 1e-9);
    s.visible = vis;
    return s;
  }

  /* --------------------------------------------------------------------------- renderer and canvas */
  var first = spec.layers.indexOf(L3[0]);
  var canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  canvas.id = "luigi-3d";
  canvas.style.cssText = "position:absolute;left:0;top:0;width:" + W + "px;height:" + H + "px;z-index:" + (first + 1);
  document.getElementById("luigi-stage").appendChild(canvas);

  var renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true, preserveDrawingBuffer: true,
                                           premultipliedAlpha: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;  /* Khronos PBR Neutral: keeps pack colours true */
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;  /* soft contact shadows (radius, blurSamples) */
  renderer.localClippingEnabled = true;

  var scene = new THREE.Scene();
  var pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new THREE.RoomEnvironment(), 0.04).texture;

  var models = L3.filter(function (L) { return L.kind === "model"; });
  var M0 = models.filter(function (L) { return !L.parent; })[0] || {};
  var cam0 = M0.camera || {};
  var fov = cam0.fov || 20;
  var camera = new THREE.PerspectiveCamera(fov, W / H, 0.01, 200);
  /* A unit-tall product at the origin spans box h of the frame at distance d: 2 d tan(fov / 2) = 1 / h. */
  var boxH = (M0.box || [0, 0, 1, 0.5])[3];
  var dist = 1 / (2 * boxH * Math.tan(fov * Math.PI / 360));
  var visH = 1 / boxH, visW = visH * W / H;  /* world units the frame spans at the product's depth */
  camera.position.set(0, 0.5 + (cam0.height || 0) * visH, dist);
  camera.lookAt(0, 0.5 + (cam0.height || 0) * visH, 0);
  /* Shift the lens (view offset), never tilt the camera, to put the product where its box is: verticals stay
     vertical and the label is shot square on (product-safe). */
  var bx = M0.box || [0.25, 0.25, 0.5, 0.5];
  var cx = bx[0] + bx[2] / 2, cy = bx[1] + bx[3] / 2;
  camera.setViewOffset(W, H, (0.5 - cx) * W, (0.5 - cy) * H, W, H);
  camera.updateProjectionMatrix();

  var lights = [];
  function addLight(l, base) { l.userData.base = base; scene.add(l); lights.push(l); return l; }
  var key = M0.key || {};
  var kl = addLight(new THREE.DirectionalLight(0xffffff, key.intensity == null ? 1.6 : key.intensity), key.intensity == null ? 1.6 : key.intensity);
  kl.position.set(key.x == null ? -1.3 : key.x, key.y == null ? 4.2 : key.y, key.z == null ? 2.6 : key.z);
  kl.castShadow = true;
  kl.shadow.mapSize.set(2048, 2048);
  kl.shadow.camera.left = -2; kl.shadow.camera.right = 2; kl.shadow.camera.top = 3; kl.shadow.camera.bottom = -1;
  kl.shadow.radius = 14; kl.shadow.blurSamples = 24; kl.shadow.bias = -0.0005;
  var rim = addLight(new THREE.DirectionalLight(0xfff1de, 1.1), 1.1);
  rim.position.set(2.6, 1.8, -2.4);
  var envBase = M0.env == null ? 1.0 : M0.env;
  renderer.toneMappingExposure = M0.exposure || 1.0;

  /* The light sweep: a narrow spot travelling across the front, left to right, its brightest pass in the middle. */
  var sweepL = new THREE.SpotLight(0xffffff, 0, 0, 0.11, 0.85, 1.2);
  sweepL.position.set(0, 0.6, 3.2);
  scene.add(sweepL); scene.add(sweepL.target);

  /* --------------------------------------------------------------------------- the set (optional)
     A lit set round the product instead of a flat background: a wall (a photographed surface, e.g. a tiled wall
     cropped from a plate) and a ledge, a box whose top is the counter. With the ledge in front of the product
     (back > 0) its edge hides the pack's base, so a pack can rise from behind it; with the ledge under the product
     (back < 0) the pack stands on it. Both take the key light, the rim and the shadow, and dim with the light track
     (a reveal from dark lights the whole set). Units are product heights, the product's base centre at the origin. */
  var setMats = [], setInfo = M0.set || null, setLoads = [];
  if (setInfo) {
    var spanH = visH * (dist + Math.abs(setInfo.wall_z == null ? 1.4 : setInfo.wall_z)) / dist * 1.6;
    var spanW = spanH * W / H;
    if (setInfo.wall) {
      setLoads.push(new Promise(function (resolve, reject) {
        new THREE.TextureLoader().load(setInfo.wall, function (tex) {
          tex.colorSpace = THREE.SRGBColorSpace;
          var asp = tex.image.width / tex.image.height;
          var ww = Math.max(spanW, spanH * asp), wh = ww / asp;
          var mat = new THREE.MeshStandardMaterial({ map: tex, roughness: setInfo.wall_roughness == null ? 0.85 : setInfo.wall_roughness,
                                                     color: new THREE.Color(setInfo.wall_tint || "#ffffff") });
          var wall = new THREE.Mesh(new THREE.PlaneGeometry(ww, wh), mat);
          wall.position.set(0, 0.5 + (cam0.height || 0) * visH + (setInfo.wall_y || 0) * wh, setInfo.wall_z == null ? -1.4 : setInfo.wall_z);
          wall.receiveShadow = true;
          scene.add(wall);
          mat.userData.env = 1.0; setMats.push(mat);
          resolve();
        }, undefined, reject);
      }));
    }
    var lg = setInfo.ledge;
    if (lg) {
      var depth = (lg.front == null ? 1.0 : lg.front) - (lg.back == null ? -1.4 : lg.back);
      var hgt = lg.height == null ? 1.4 : lg.height;
      var lmat = new THREE.MeshStandardMaterial({ color: new THREE.Color(lg.color || "#e6dfd4"), roughness: lg.roughness == null ? 0.5 : lg.roughness,
                                                  metalness: 0.0 });
      var ledge = new THREE.Mesh(new THREE.BoxGeometry(spanW * 1.5, hgt, depth), lmat);
      ledge.position.set(0, (lg.top || 0) - hgt / 2, (lg.back == null ? -1.4 : lg.back) + depth / 2);
      ledge.receiveShadow = true; ledge.castShadow = true;
      scene.add(ledge);
      lmat.userData.env = 1.0; setMats.push(lmat);
    }
    kl.shadow.camera.left = -4; kl.shadow.camera.right = 4; kl.shadow.camera.top = 4; kl.shadow.camera.bottom = -3;
    kl.shadow.camera.far = 30; kl.shadow.camera.updateProjectionMatrix();
  }

  /* --------------------------------------------------------------------------- models */
  var nodes = {};   /* product id -> {L, root, spin, tilt, mats, clip, sprites, pieces} */
  var loader = new THREE.GLTFLoader();
  var gltfs = {};   /* src -> promise of the loaded scene (each GLB loads once; instances clone it) */
  function gltf(src) {
    if (!gltfs[src]) gltfs[src] = new Promise(function (resolve, reject) { loader.load(src, function (g) { resolve(g.scene); }, undefined, reject); });
    return gltfs[src];
  }
  function unitHeight(obj) {
    /* a group whose content is the object scaled to unit height, its base centred on the origin */
    var box = new THREE.Box3().setFromObject(obj);
    var size = new THREE.Vector3(); box.getSize(size);
    var c = new THREE.Vector3(); box.getCenter(c);
    var norm = new THREE.Group();
    obj.position.set(-c.x, -box.min.y, -c.z);
    norm.add(obj);
    norm.scale.setScalar(1 / Math.max(size.y, 1e-9));
    return norm;
  }
  function overrides(m, o) {
    /* registry material overrides (a pack material lost in export, e.g. a clear overcap) */
    if (!o) return;
    if (o.color) m.color = new THREE.Color(o.color);
    ["roughness", "metalness", "transmission", "ior", "thickness", "envMapIntensity"].forEach(function (k) { if (o[k] != null) m[k] = o[k]; });
    if (o.opacity != null) { m.opacity = o.opacity; m.transparent = o.opacity < 1; m.depthWrite = o.opacity >= 1; }
    m.needsUpdate = true;
  }
  var products = models.filter(function (L) { return !L.parent; });
  var pieces = models.filter(function (L) { return !!L.parent; });
  var loads = products.map(function (L) {
    return gltf(L.src).then(function (scene0) {
      var obj = scene0;
      var norm = unitHeight(obj);
      var yaw = new THREE.Group(); yaw.rotation.y = (L.front_yaw || 0) * Math.PI / 180; yaw.add(norm);
      var tilt = new THREE.Group(); tilt.add(yaw);
      var spin = new THREE.Group(); spin.add(tilt);
      var rootG = new THREE.Group(); rootG.add(spin);
      scene.add(rootG);
      var clip = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e6);
      var mats = [];
      obj.traverse(function (o) {
        if (o.isMesh) {
          o.castShadow = true;
          var ms = Array.isArray(o.material) ? o.material : [o.material];
          ms.forEach(function (m) {
            overrides(m, (L.materials || {})[m.name]);
            m.clippingPlanes = [clip];
            m.userData.op = m.opacity; m.userData.tr = m.transparent;
            if (m.envMapIntensity != null) m.userData.env = m.envMapIntensity;
            mats.push(m);
          });
        }
      });
      var pl = null;
      if (L.shadow && !setInfo) {  /* a set takes the shadow itself */
        /* the floor stays at the product's resting place: a product rising in casts its shadow onto it */
        pl = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.ShadowMaterial({ opacity: L.shadow }));
        pl.rotation.x = -Math.PI / 2; pl.receiveShadow = true;
        scene.add(pl);
      }
      nodes[L.id] = { L: L, root: rootG, spin: spin, tilt: tilt, mats: mats, clip: clip, sprites: [], pieces: [], floor: pl };
    });
  });

  /* --------------------------------------------------------------------------- ingredients: sprites and 3D pieces */
  var texLoader = new THREE.TextureLoader();
  var spriteLoads = L3.filter(function (L) { return L.kind === "sprite"; }).map(function (L) {
    return new Promise(function (resolve, reject) {
      texLoader.load(L.src, function (tex) {
        tex.colorSpace = THREE.SRGBColorSpace;
        var mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
        var sp = new THREE.Sprite(mat);
        sp.userData.aspect = tex.image.width / tex.image.height;
        sp.userData.L = L;
        resolve(sp);
      }, undefined, function (e) { reject(e); });
    });
  });
  var pieceLoads = pieces.map(function (L) {
    return gltf(L.src).then(function (scene0) {
      var obj = scene0.clone(true);
      var mats = [];
      obj.traverse(function (o) {
        if (o.isMesh) {
          o.castShadow = true;
          o.material = (Array.isArray(o.material) ? o.material : [o.material]).map(function (m) { var c = m.clone(); mats.push(c); return c; });
          if (o.material.length === 1) o.material = o.material[0];
        }
      });
      var g = new THREE.Group(); g.add(unitHeight(obj));
      g.userData = { L: L, mats: mats };
      return g;
    });
  });

  var ready = Promise.all(loads.concat(setLoads)).then(function () { return Promise.all([Promise.all(spriteLoads), Promise.all(pieceLoads)]); }).then(function (r) {
    r[0].forEach(function (sp) {
      var host = nodes[sp.userData.L.parent] || nodes[products[0].id];
      host.root.add(sp);  /* in the product's frame (moves with x, y, scale), not with its spin */
      host.sprites.push(sp);
    });
    r[1].forEach(function (g) {
      var host = nodes[g.userData.L.parent] || nodes[products[0].id];
      host.root.add(g);
      host.pieces.push(g);
    });
    root.__luigiThreeReady = true;
  });

  /* --------------------------------------------------------------------------- per frame */
  function pose(t) {
    /* every product, ingredient, light and clip plane set to their state at t (no drawing) */
    var anyLight = 1;
    Object.keys(nodes).forEach(function (id) {
      var n = nodes[id], s = st(n.L, t);
      n.root.visible = s.visible && s.opacity > 0.001;
      n.root.position.set(s.x * visW, -s.y * visH, 0);
      n.root.scale.setScalar(Math.max(s.scale, 1e-4));
      if (n.floor) { n.floor.position.set(n.root.position.x, 0, 0); n.floor.visible = n.root.visible; }
      n.spin.rotation.y = s.spin * Math.PI / 180;
      n.tilt.rotation.x = s.tilt * Math.PI / 180;
      n.reveal = Math.max(s.reveal, 0);
      var op = Math.min(Math.max(s.opacity, 0), 1);
      n.mats.forEach(function (m) {
        m.opacity = m.userData.op * op;
        m.transparent = m.userData.tr || op < 0.999;
        if (m.userData.env != null) m.envMapIntensity = m.userData.env * envBase * s.light;
      });
      anyLight = s.light;
      if (n === nodes[products[0].id]) {
        /* the sweep: from left of the product to its right as sweep goes 0 to 1; off outside 0..1 */
        var on = s.sweep >= 0 && s.sweep <= 1;
        var u = Math.min(Math.max(s.sweep, 0), 1);
        sweepL.intensity = on && n.L.sweep_spot !== false ? 60 * Math.sin(Math.PI * u) : 0;
        sweepL.position.set(n.root.position.x + (u - 0.5) * 2.4, n.root.position.y + 0.55, 3.0);
        sweepL.target.position.set(n.root.position.x + (u - 0.5) * 0.9, n.root.position.y + 0.5, 0);
      }
      n.sprites.forEach(function (sp) {
        var q = st(sp.userData.L, t);
        sp.visible = q.visible && q.opacity > 0.001;
        sp.position.set(q.px, q.py, q.pz);
        var size = (sp.userData.L.size || 0.12) * q.scale;
        sp.scale.set(size * sp.userData.aspect, size, 1);
        sp.material.rotation = q.rotate * Math.PI / 180;
        sp.material.opacity = Math.min(Math.max(q.opacity, 0), 1);
      });
      n.pieces.forEach(function (g) {
        var q = st(g.userData.L, t);
        g.visible = q.visible && q.opacity > 0.001;
        g.position.set(q.px, q.py, q.pz);
        g.rotation.set(q.rx * Math.PI / 180, q.ry * Math.PI / 180, q.rz * Math.PI / 180);
        g.scale.setScalar((g.userData.L.size || 0.1) * Math.max(q.scale, 1e-4));
        var o = Math.min(Math.max(q.opacity, 0), 1);
        g.userData.mats.forEach(function (m) { m.opacity = o; m.transparent = o < 0.999; });
      });
    });
    /* the world clipping plane follows each product (one product per canvas is the normal case) */
    Object.keys(nodes).forEach(function (id) {
      var n = nodes[id];
      n.root.updateMatrixWorld(true);
      /* keep world y <= the product's bottom + reveal x its height (three clips where -y + c < 0) */
      n.clip.normal.set(0, -1, 0);
      n.clip.constant = n.reveal >= 0.999 ? 1e6 : n.root.position.y + n.reveal * n.root.scale.y + 1e-4;
    });
    lights.forEach(function (l) { l.intensity = l.userData.base * anyLight; });
    setMats.forEach(function (m) { m.envMapIntensity = m.userData.env * envBase * anyLight; });
  }

  /* ------------------------------------------------------------------------- motion blur (our own accumulation)
     HyperFrames' blur streaks moving DOM elements; a WebGL canvas does not move as an element, so the 3D pass
     blurs itself: sub-frames over the spec's shutter (centred on the frame, as luigi/edit/motion/blur.py) are each
     drawn to the canvas exactly as an unblurred frame is (tone mapped, sRGB), copied off and averaged in a
     half-float target, then the average is written back as the frame. Adaptive: a frame whose fastest point moves
     under 0.75 px takes one sample. */
  var MB = spec.motion_blur || {};
  var shutter = MB.shutter == null ? 180 : MB.shutter, maxSamples = Math.max(1, MB.samples || 8);
  var fps = spec.fps || 30;
  var fbTex = null, rtAcc = null, quadScene = null, quadCam = null, accMat = null, outMat = null, origin = new THREE.Vector2(0, 0);
  function blurSetup() {
    if (rtAcc) return;
    fbTex = new THREE.FramebufferTexture(W, H);
    rtAcc = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false });
    quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    var vs = "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
    accMat = new THREE.ShaderMaterial({ uniforms: { tex: { value: null }, w: { value: 1 } }, vertexShader: vs,
      fragmentShader: "uniform sampler2D tex; uniform float w; varying vec2 vUv; void main(){ gl_FragColor = texture2D(tex, vUv) * w; }",
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneFactor, depthTest: false, depthWrite: false, toneMapped: false });
    outMat = new THREE.ShaderMaterial({ uniforms: { tex: { value: null } }, vertexShader: vs,
      fragmentShader: "uniform sampler2D tex; varying vec2 vUv; void main(){ gl_FragColor = texture2D(tex, vUv); }",
      blending: THREE.NoBlending, depthTest: false, depthWrite: false, toneMapped: false });
    quadScene = new THREE.Scene();
    quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), accMat));
  }
  var probe = new THREE.Vector3();
  function screenPoints() {
    /* a few points per product and ingredient, in frame px: how far things move between two times */
    var pts = [];
    Object.keys(nodes).forEach(function (id) {
      var n = nodes[id];
      if (!n.root.visible) return;
      n.root.updateMatrixWorld(true);
      [[0, 0.5, 0.2], [0.2, 0.5, 0], [-0.2, 0.5, 0], [0, 0.95, 0.15], [0, 0.05, 0.2]].forEach(function (q) {
        probe.set(q[0], q[1], q[2]); n.tilt.localToWorld(probe); probe.project(camera); pts.push([probe.x * W / 2, probe.y * H / 2]);
      });
      n.pieces.concat(n.sprites).forEach(function (g) {
        if (!g.visible) return;
        g.getWorldPosition(probe); probe.project(camera); pts.push([probe.x * W / 2, probe.y * H / 2]);
      });
    });
    return pts;
  }
  function travel(t0, t1) {
    pose(t0); var a = screenPoints();
    pose(t1); var b = screenPoints();
    var m = 0;
    for (var i = 0; i < Math.min(a.length, b.length); i++) m = Math.max(m, Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]));
    return a.length === b.length ? m : 1e9;  /* something appeared: blur it */
  }
  function render(t) {
    if (!root.__luigiThreeReady) return;
    var span = shutter / 360 / fps;
    var n = 1;
    if (shutter > 0 && maxSamples > 1) {
      var px = travel(t - span / 2, t + span / 2);
      n = px < 0.75 ? 1 : Math.min(maxSamples, Math.max(2, Math.ceil(px / 2)));
    }
    if (n === 1) {
      pose(t);
      renderer.setRenderTarget(null);
      renderer.render(scene, camera);
      return;
    }
    blurSetup();
    var auto = renderer.autoClear;
    renderer.setRenderTarget(rtAcc); renderer.setClearColor(0x000000, 0); renderer.clear();
    for (var i = 0; i < n; i++) {
      pose(t + span * ((i + 0.5) / n - 0.5));
      renderer.autoClear = true;
      renderer.setRenderTarget(null); renderer.render(scene, camera);  /* the sub-frame exactly as a frame is drawn */
      renderer.copyFramebufferToTexture(fbTex, origin);
      renderer.autoClear = false;  /* add into rtAcc: no clear between sub-frames */
      accMat.uniforms.tex.value = fbTex; accMat.uniforms.w.value = 1 / n;
      quadScene.children[0].material = accMat;
      renderer.setRenderTarget(rtAcc); renderer.render(quadScene, quadCam);
    }
    outMat.uniforms.tex.value = rtAcc.texture;
    quadScene.children[0].material = outMat;
    renderer.setRenderTarget(null); renderer.render(quadScene, quadCam);
    renderer.autoClear = auto;
    pose(t);
  }

  root.LuigiMotionHooks = root.LuigiMotionHooks || [];
  root.LuigiMotionHooks.push(render);
  root.addEventListener("hf-seek", function (e) {
    var d = e.detail || {};
    if (d.waitUntil) d.waitUntil(ready.then(function () { render(Number(d.time) || 0); }));
  });
  ready.then(function () { render(0); });
  root.LuigiThree = { ready: ready, render: render, state: st };
})(typeof window !== "undefined" ? window : globalThis);
