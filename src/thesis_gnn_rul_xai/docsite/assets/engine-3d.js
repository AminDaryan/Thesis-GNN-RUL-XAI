/* The engine of engine-view.js as a solid model that can be turned. How it is built, and why, is in the folder README. */
(function (host) {
  "use strict";

  // The drawing box and its axis are engine-view.js's. The model turns about MIDDLE, half-way between the front lip of
  // the outer casing at 92 and the tip of the cone at 1,106.
  var WIDTH = 1160, HEIGHT = 688, AXIS = 330, MIDDLE = 599, DEEP = 700;
  // The view the model opens in, in degrees: az turns the intake towards the reader; tilt is how far the top leans
  // towards the reader when the engine is seen from the side, and it counts the look down below in.
  var FIRST = { az: 32, tilt: 8 };
  // The reader always looks down on the engine by this much, so a ring shows as an ellipse and not as a line. Only what
  // a view's tilt has beyond it rolls the engine about its own centre line, which in the first view is nothing.
  var LOOK = 8;
  // What a surface is drawn as: the casing, a part, the two cut faces, a line, the air, the paper, the bypass tint.
  var CASING = 0, PART = 1, FACE = 2, PARTFACE = 3, LINE = 4, AIR = 5, PAPER = 6, TINT = 7;
  var PARTS = ["", "bypass", "cooling", "fan", "lpc", "hpc", "core", "burner", "hpt", "lpt"];
  var TURN = 2 * Math.PI;

  // ------------------------------------------------------------ outlines

  // A point of a curve given by its control points, and the direction the curve is heading in there.
  function along(ctrl, t) {
    var pts = ctrl, dir = null;
    while (pts.length > 1) {
      if (pts.length === 2) { dir = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]]; }
      var next = [];
      for (var i = 0; i + 1 < pts.length; i++) {
        next.push([pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t]);
      }
      pts = next;
    }
    return { at: pts[0], dir: dir };
  }

  // One stroke of the pen as points [x, r, dx, dr]: where it is, and the direction it is heading in, of length one.
  function run(ctrl) {
    var steps = ctrl.length === 2 ? 1 : (ctrl.length === 3 ? 8 : 14), out = [];
    var first = ctrl[0], last = ctrl[ctrl.length - 1];
    for (var i = 0; i <= steps; i++) {
      var p = along(ctrl, i / steps), d = p.dir, length = Math.sqrt(d[0] * d[0] + d[1] * d[1]);
      if (length < 1e-9) { d = [last[0] - first[0], last[1] - first[1]]; length = Math.sqrt(d[0] * d[0] + d[1] * d[1]) || 1; }
      out.push([p.at[0], p.at[1], d[0] / length, d[1] / length]);
    }
    return out;
  }

  // An outline of engine-view.js, "M92,150 C92,163 140,166 230,166 L420,166 ... Z", as paths of runs.
  function outline(d) {
    var paths = [], path = null, at = null, start = null, re = /([MLCQZ])([^MLCQZ]*)/g, m;
    while ((m = re.exec(d))) {
      var n = (m[2].match(/-?[\d.]+/g) || []).map(Number), size = { M: 2, L: 2, Q: 4, C: 6, Z: 0 }[m[1]];
      if (m[1] === "Z") {
        if (at[0] !== start[0] || at[1] !== start[1]) { path.runs.push(run([at, start])); }
        path.closed = true; at = start;
      }
      for (var i = 0; size && i + size <= n.length; i += size) {
        var ctrl = [at];
        for (var k = 0; k < size; k += 2) { ctrl.push([n[i + k], n[i + k + 1]]); }
        if (m[1] === "M") { path = { runs: [], closed: false }; paths.push(path); start = ctrl[1]; }
        else { path.runs.push(run(ctrl)); }
        at = ctrl[ctrl.length - 1];
      }
    }
    return paths;
  }

  // The part of an outline at or above the axis: one written across the axis is cut where it crosses.
  function aboveAxis(runs) {
    var out = [];
    runs.forEach(function (pts) {
      var kept = [];
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i], q = pts[i + 1];
        if (p[1] >= 0) { kept.push(p); }
        if (q && (p[1] >= 0) !== (q[1] >= 0)) {
          var t = p[1] / (p[1] - q[1]), cut = [p[0] + (q[0] - p[0]) * t, 0, p[2], p[3]];
          if (p[1] >= 0) { kept.push(cut); out.push(kept); kept = []; } else { kept = [cut]; }
        }
      }
      if (kept.length > 1) { out.push(kept); }
    });
    return out.filter(function (pts) {
      return pts.some(function (p) { return Math.abs(p[0] - pts[0][0]) > 1e-6 || Math.abs(p[1] - pts[0][1]) > 1e-6; });
    });
  }

  // The corners of a closed outline, each once, in the order they are drawn.
  function corners(runs) {
    var out = [];
    function same(a, b) { return Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6; }
    runs.forEach(function (pts) {
      pts.forEach(function (p) { if (!out.length || !same(out[out.length - 1], p)) { out.push([p[0], p[1]]); } });
    });
    if (out.length > 1 && same(out[0], out[out.length - 1])) { out.pop(); }
    return out;
  }

  // Twice the area a closed outline encloses: above zero when it runs anticlockwise with r drawn upwards.
  function area(poly) {
    var sum = 0;
    for (var i = 0; i < poly.length; i++) { var p = poly[i], q = poly[(i + 1) % poly.length]; sum += p[0] * q[1] - q[0] * p[1]; }
    return sum;
  }

  // A closed outline cut into triangles, by taking off one corner that holds no other corner at a time.
  function triangles(poly) {
    var order = [], out = [], i, n = poly.length, forward = area(poly) > 0;
    for (i = 0; i < n; i++) { order.push(forward ? i : n - 1 - i); }
    function cross(a, b, c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); }
    function holds(a, b, c, p) { return cross(a, b, p) >= -1e-9 && cross(b, c, p) >= -1e-9 && cross(c, a, p) >= -1e-9; }
    var guard = n * n + 8;
    while (order.length > 3 && guard-- > 0) {
      var took = false;
      for (i = 0; i < order.length && !took; i++) {
        var ia = order[(i + order.length - 1) % order.length], ib = order[i], ic = order[(i + 1) % order.length];
        var a = poly[ia], b = poly[ib], c = poly[ic], turn = cross(a, b, c);
        if (Math.abs(turn) <= 1e-9) { order.splice(i, 1); took = true; break; }
        if (turn < 0) { continue; }
        var free = true;
        for (var k = 0; k < order.length && free; k++) {
          var ip = order[k];
          if (ip !== ia && ip !== ib && ip !== ic && holds(a, b, c, poly[ip])) { free = false; }
        }
        if (free) { out.push([ia, ib, ic]); order.splice(i, 1); took = true; }
      }
      if (!took) { break; }
    }
    if (order.length === 3) { out.push([order[0], order[1], order[2]]); }
    return out;
  }

  // ------------------------------------------------------------ the model

  // A model under construction: v holds eight numbers a corner (place, facing, material, part). Its triangles are
  // kept in three lists of corners: solid for the bodies, clear for the tint that lets what is behind it show,
  // and drawn for the flat drawing's line work, which is laid on last and gets no outline of its own.
  function corner(m, x, y, z, nx, ny, nz, material, part) {
    m.v.push(x, y, z, nx, ny, nz, material, part);
    return m.v.length / 8 - 1;
  }

  // An outline turned about the axis from one angle to another. Angle 0 is straight up and a quarter turn is towards the reader.
  function lathe(m, runs, outward, from, to, steps, material, part) {
    runs.forEach(function (pts) {
      var base = m.v.length / 8, n = pts.length, j, i;
      for (j = 0; j <= steps; j++) {
        var a = from + (to - from) * j / steps, c = Math.cos(a), s = Math.sin(a);
        for (i = 0; i < n; i++) {
          var p = pts[i], nx = outward * p[3], nr = -outward * p[2];
          corner(m, p[0], p[1] * c, p[1] * s, nx, nr * c, nr * s, material, part);
        }
      }
      for (j = 0; j < steps; j++) {
        for (i = 0; i + 1 < n; i++) {
          var a0 = base + j * n + i, b0 = a0 + n;
          m.solid.push(a0, a0 + 1, b0 + 1, a0, b0 + 1, b0);
        }
      }
    });
  }

  // A flat face in the plane of the flat drawing, or just in front of it: side is 1 above the axis and -1 below.
  function face(m, poly, side, z, material, part, list) {
    var base = m.v.length / 8;
    poly.forEach(function (p) { corner(m, p[0], side * p[1], z, 0, 0, 1, material, part); });
    triangles(poly).forEach(function (t) { (list || m.solid).push(base + t[0], base + t[1], base + t[2]); });
  }

  // A line of the flat drawing, as a band of the given width with rounded joins and ends.
  function stroke(m, pts, side, width, z, material, part) {
    var h = width / 2, i, k, list = m.drawn;
    for (i = 0; i + 1 < pts.length; i++) {
      var a = pts[i], b = pts[i + 1], dx = b[0] - a[0], dy = side * (b[1] - a[1]), length = Math.sqrt(dx * dx + dy * dy);
      if (length < 1e-6) { continue; }
      var ox = -dy / length * h, oy = dx / length * h;
      var c0 = corner(m, a[0] + ox, side * a[1] + oy, z, 0, 0, 1, material, part);
      corner(m, a[0] - ox, side * a[1] - oy, z, 0, 0, 1, material, part);
      corner(m, b[0] - ox, side * b[1] - oy, z, 0, 0, 1, material, part);
      corner(m, b[0] + ox, side * b[1] + oy, z, 0, 0, 1, material, part);
      list.push(c0, c0 + 1, c0 + 2, c0, c0 + 2, c0 + 3);
    }
    for (i = 0; i < pts.length; i++) {
      var centre = corner(m, pts[i][0], side * pts[i][1], z, 0, 0, 1, material, part);
      for (k = 0; k < 8; k++) {
        corner(m, pts[i][0] + h * Math.cos(k * TURN / 8), side * pts[i][1] + h * Math.sin(k * TURN / 8), z, 0, 0, 1, material, part);
      }
      for (k = 0; k < 8; k++) { list.push(centre, centre + 1 + k, centre + 1 + (k + 1) % 8); }
    }
  }

  // A line cut into dashes: on is the length drawn and off the length left out.
  function dashes(pts, on, off) {
    var out = [], dash = [[pts[0][0], pts[0][1]]], room = on, drawing = true;
    for (var i = 0; i + 1 < pts.length; i++) {
      var a = pts[i], b = pts[i + 1], length = Math.sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1])), done = 0;
      while (length - done > room) {
        done += room;
        var p = [a[0] + (b[0] - a[0]) * done / length, a[1] + (b[1] - a[1]) * done / length];
        if (drawing) { dash.push(p); out.push(dash); dash = null; } else { dash = [p]; }
        drawing = !drawing; room = drawing ? on : off;
      }
      room -= length - done;
      if (drawing) { dash.push([b[0], b[1]]); }
    }
    if (drawing && dash && dash.length > 1) { out.push(dash); }
    return out;
  }

  // One blade: a thin sheet between its leading and its trailing edge, standing at angle a around the centre line.
  // stations are [x of the leading edge, x of the trailing edge, r] from root to tip; lean(s) is how far the
  // blade is turned out of the axis' direction at the fraction s of its height, in radians.
  function blade(m, stations, a, lean, material, part) {
    var across = 4, n = stations.length, base = m.v.length / 8, grid = [], j, i;
    for (j = 0; j < n; j++) {
      var e = stations[j], w = e[1] - e[0], slope = Math.tan(lean(j / (n - 1)));
      for (i = 0; i <= across; i++) {
        var c = i / across - 0.5, angle = a + (c * w * slope + 0.1 * w * (1 - 4 * c * c)) / e[2];
        grid.push([e[0] + (c + 0.5) * w, e[2] * Math.cos(angle), e[2] * Math.sin(angle)]);
      }
    }
    function at(j, i) { return grid[Math.max(0, Math.min(n - 1, j)) * (across + 1) + Math.max(0, Math.min(across, i))]; }
    for (j = 0; j < n; j++) {
      for (i = 0; i <= across; i++) {
        var p = at(j, i), u = at(j + 1, i), d = at(j - 1, i), r = at(j, i + 1), l = at(j, i - 1);
        var ax = u[0] - d[0], ay = u[1] - d[1], az = u[2] - d[2], bx = r[0] - l[0], by = r[1] - l[1], bz = r[2] - l[2];
        var nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, length = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        corner(m, p[0], p[1], p[2], nx / length, ny / length, nz / length, material, part);
      }
    }
    for (j = 0; j + 1 < n; j++) {
      for (i = 0; i < across; i++) {
        var a0 = base + j * (across + 1) + i, b0 = a0 + across + 1;
        m.solid.push(a0, a0 + 1, b0 + 1, a0, b0 + 1, b0);
      }
    }
  }

  // ASSUMPTION A-31: how many blades a row carries, how they lean, and that 13 plates stand for a ring of vanes
  // are choices of this drawing, not counts or angles of the engine.
  var BLADES = {
    fan: { count: 20, lean: function (s) { return (20 + 28 * s) * Math.PI / 180; } },
    lpc: { count: 18, lean: function (s) { return (24 + 12 * s) * Math.PI / 180; } },
    hpc: { count: 20, lean: function (s) { return (24 + 12 * s) * Math.PI / 180; } },
    hpt: { count: 22, lean: function (s) { return -(26 + 10 * s) * Math.PI / 180; } },
    lpt: { count: 20, lean: function (s) { return -(26 + 12 * s) * Math.PI / 180; } }
  };
  var VANES = { count: 13, lean: function () { return 0.35; } };

  // The solid model of the engine: every piece of engine-view.js's table turned about the axis.
  // ASSUMPTION A-31: what turns with a shaft is drawn whole; what stands still keeps the half behind the flat
  // drawing's plane, closed by a flat face that is the flat drawing's own outline.
  function model(machine) {
    var m = { v: [], solid: [], clear: [], drawn: [] };
    machine.forEach(function (group) {
      var name = group.part || "", part = Math.max(0, PARTS.indexOf(name)), turns = !!group.shaft, style = BLADES[name];
      group.pieces.forEach(function (p) {
        var sides = p.side === "both" ? [1, -1] : (p.side === "above" ? [1] : [-1]);
        if (p.role === "solid") {
          outline(p.d).forEach(function (path) {
            var runs = aboveAxis(path.runs), poly = corners(runs), outward = area(poly) > 0 ? 1 : -1;
            var skin = p.cls === "ev-casing" ? CASING : PART;
            if (turns) { lathe(m, runs, outward, 0, TURN, 64, skin, part); return; }
            lathe(m, runs, outward, Math.PI, TURN, 48, skin, part);
            [1, -1].forEach(function (side) {
              face(m, poly, side, 0, skin === CASING ? FACE : PARTFACE, part);
            });
          });
        } else if (p.role === "blade") {
          var edges = outline(p.d)[0].runs, lead = edges[0], trail = edges[2], stations = [];
          lead.forEach(function (q, j) { stations.push([q[0], trail[trail.length - 1 - j][0], q[1]]); });
          for (var k = 0; k < style.count; k++) { blade(m, stations, k * TURN / style.count, style.lean, PART, part); }
        } else if (p.role === "rows") {
          for (var row = 0; row < p.count; row++) {
            var x = p.first + row * p.pitch, root = p.hub(x + p.width / 2), tip = p.casing(x + p.width / 2) - 1.5, span = [];
            for (var s = 0; s <= 4; s++) { span.push([x + 1.5 * s / 4, x + p.width - 1.5 * s / 4, root + (tip - root) * s / 4]); }
            for (var b = 0; b < style.count; b++) { blade(m, span, (b + 0.37 * row) * TURN / style.count, style.lean, PART, part); }
          }
        } else if (p.role === "vanes") {
          p.places.forEach(function (x) {
            var plate = [[x - 1.5, x + 1.5, p.hub(x) + 3], [x - 1.5, x + 1.5, p.casing(x)]];
            for (var v = 0; v < VANES.count; v++) { blade(m, plate, Math.PI + v * Math.PI / (VANES.count - 1), VANES.lean, LINE, 0); }
          });
        } else if (p.role === "tint") {
          outline(p.d).forEach(function (path) {
            sides.forEach(function (side) { face(m, corners(path.runs), side, 0.3, TINT, part, m.clear); });
          });
        } else if (p.role === "flame") {
          outline(p.d).forEach(function (path) {
            sides.forEach(function (side) {
              face(m, corners(path.runs), side, 0.7, PAPER, 0, m.drawn);
              path.runs.forEach(function (pts) { stroke(m, pts, side, 1.2, 0.9, LINE, 0); });
            });
          });
        } else if (p.role === "line") {
          var air = p.cls === "ev-air";
          outline(p.d).forEach(function (path) {
            var pts = corners(path.runs);
            sides.forEach(function (side) {
              (p.cls === "ev-cooling" ? dashes(pts, 7, 4) : [pts]).forEach(function (dash) {
                stroke(m, dash, side, 2, 0.9, air ? AIR : LINE, air ? 0 : part);
              });
            });
          });
        }
      });
    });
    return m;
  }

  // How far from the axis the bodies that turn with a shaft reach at one place along the engine. Blades are left out:
  // the answer is the surface of the hub, drum or shaft there, or 0 where nothing turns.
  function reach(machine, x) {
    var most = 0;
    machine.forEach(function (group) {
      if (!group.shaft) { return; }
      group.pieces.forEach(function (p) {
        if (p.role !== "solid") { return; }
        outline(p.d).forEach(function (path) {
          var poly = corners(aboveAxis(path.runs));
          poly.forEach(function (a, i) {
            var b = poly[(i + 1) % poly.length], low = Math.min(a[0], b[0]), high = Math.max(a[0], b[0]);
            if (x < low || x > high) { return; }
            most = Math.max(most, high === low ? Math.max(a[1], b[1]) : a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]));
          });
        });
      });
    });
    return most;
  }

  // A point [x, y] of the flat drawing as a point of the model.
  // ASSUMPTION A-31: the point lies in the plane the engine is cut along, except where a body that turns with a shaft
  // is in the way: that body is whole in the model and would hide the point, so the point is brought straight towards
  // the reader onto the body's surface.
  function anchor(machine, at) {
    var r = AXIS - at[1], surface = reach(machine, at[0]);
    return [at[0], r, Math.abs(r) < surface ? Math.sqrt(surface * surface - r * r) : 0];
  }

  // ------------------------------------------------------------ the view

  // The turn a view stands for, as the three rows of a rotation: the engine rolled about its own centre line by the
  // tilt less the look down, then turned about the upright, then the reader's fixed look down.
  function turn(view) {
    var a = view.az * Math.PI / 180, t = (view.tilt - LOOK) * Math.PI / 180, l = LOOK * Math.PI / 180;
    var ca = Math.cos(a), sa = Math.sin(a), ct = Math.cos(t), st = Math.sin(t), cl = Math.cos(l), sl = Math.sin(l);
    // The upright turn after the roll: rows of Ry(a) Rx(t).
    var x = [ca, sa * st, sa * ct], y = [0, ct, -st], z = [-sa, ca * st, ca * ct];
    return [x, [y[0] * cl - z[0] * sl, y[1] * cl - z[1] * sl, y[2] * cl - z[2] * sl],
      [y[0] * sl + z[0] * cl, y[1] * sl + z[1] * cl, y[2] * sl + z[2] * cl]];
  }

  // Where a point of the model lands in the flat drawing's box for a view. The point is [x along the engine,
  // height above the axis, distance towards the reader]; the answer is [x, y, nearness] with y measured downwards.
  function place(view, p) {
    var r = turn(view), x = p[0] - MIDDLE, y = p[1], z = p[2];
    return [MIDDLE + r[0][0] * x + r[0][1] * y + r[0][2] * z, AXIS - (r[1][0] * x + r[1][1] * y + r[1][2] * z),
      r[2][0] * x + r[2][1] * y + r[2][2] * z];
  }

  // ------------------------------------------------------------ drawing it

  var VERTEX = [
    "attribute vec3 aPlace; attribute vec3 aFacing; attribute vec2 aKind;",
    "uniform mat4 uView; uniform mat3 uTurn; uniform vec4 uColour[8]; uniform vec4 uChosen[8]; uniform float uPart;",
    "varying vec3 vFacing; varying vec4 vColour; varying float vFar;",
    "void main() {",
    "  int material = int(aKind.x + 0.5);",
    "  vColour = abs(aKind.y - uPart) < 0.5 ? uChosen[material] : uColour[material];",
    "  vFacing = uTurn * aFacing;",
    "  gl_Position = uView * vec4(aPlace, 1.0);",
    "  vFar = gl_Position.z * 0.5 + 0.5;",
    "}"].join("\n");
  var PRECISION = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n";
  // The colour of a surface: its own, darker where it is turned from the light, and fading into the paper with distance.
  var FRAGMENT = PRECISION + [
    "uniform vec3 uLight; uniform vec3 uRim; uniform vec3 uPaper; uniform vec4 uTone; uniform float uAlpha;",
    "varying vec3 vFacing; varying vec4 vColour; varying float vFar;",
    "void main() {",
    "  vec3 c = vColour.rgb;",
    "  if (vColour.a > 0.5) {",
    "    vec3 n = normalize(vFacing);",
    "    if (n.z < 0.0) { n = -n; }",
    "    c *= mix(uTone.x, uTone.y, dot(n, uLight) * 0.5 + 0.5);",
    "    c = mix(c, uRim, uTone.z * smoothstep(0.45, 1.0, 1.0 - n.z));",
    "  }",
    "  c = mix(c, uPaper, uTone.w * clamp(vFar, 0.0, 1.0));",
    "  gl_FragColor = vec4(c * uAlpha, uAlpha);",
    "}"].join("\n");
  // The same surfaces drawn a second time into a hidden picture that holds no colour: for every pixel, which way
  // the surface there faces (red, green) and how far it is from the reader (blue, with its remainder in alpha).
  var SHAPE = PRECISION + [
    "varying vec3 vFacing; varying vec4 vColour; varying float vFar;",
    "void main() {",
    "  vec3 n = normalize(vFacing);",
    "  if (n.z < 0.0) { n = -n; }",
    "  float far = clamp(vFar, 0.0, 1.0) * 255.0;",
    "  gl_FragColor = vec4(n.xy * 0.5 + 0.5, floor(far) / 255.0, fract(far));",
    "}"].join("\n");
  // An outline is drawn wherever that hidden picture changes abruptly from one pixel to the next: where one body
  // ends against another or against the paper (the distance jumps), and at a sharp fold (the facing jumps).
  var SHEET = "attribute vec2 aSpot; varying vec2 vSpot; void main() { vSpot = aSpot * 0.5 + 0.5; gl_Position = vec4(aSpot, 0.0, 1.0); }";
  var OUTLINE = PRECISION + [
    "uniform sampler2D uShape; uniform vec2 uStep; uniform vec4 uLine;",
    "varying vec2 vSpot;",
    "float far(vec4 t) { return t.b + t.a / 255.0; }",
    "float edge(vec2 at) {",
    "  vec4 a = texture2D(uShape, at - uStep), b = texture2D(uShape, at + vec2(uStep.x, -uStep.y));",
    "  vec4 c = texture2D(uShape, at + vec2(-uStep.x, uStep.y)), d = texture2D(uShape, at + uStep);",
    "  float jump = abs(far(a) - far(d)) + abs(far(b) - far(c));",
    "  float fold = length(a.rg - d.rg) + length(b.rg - c.rg);",
    // A surface seen nearly edge-on changes its distance quickly without ending, so it is allowed a larger jump.
    "  vec2 n = (a.rg + b.rg + c.rg + d.rg) * 0.5 - 1.0;",
    "  float steep = 1.0 / max(sqrt(max(1.0 - dot(n, n), 0.0)), 0.1);",
    "  return max(smoothstep(0.0022 * steep, 0.0055 * steep, jump), smoothstep(0.3, 0.7, fold));",
    "}",
    "void main() {",
    // Four looks inside one pixel, averaged, so a slanting outline has no steps.
    "  vec2 q = uStep * 0.42;",
    "  float e = (edge(vSpot + vec2(-q.x, -q.y * 0.4)) + edge(vSpot + vec2(q.x * 0.4, -q.y)) +",
    "    edge(vSpot + vec2(-q.x * 0.4, q.y)) + edge(vSpot + vec2(q.x, q.y * 0.4))) * 0.25;",
    "  float alpha = e * uLine.a;",
    "  gl_FragColor = vec4(uLine.rgb * alpha, alpha);",
    "}"].join("\n");

  var gl = null, canvas = null, failed = false, ready = null, built = null, shown = null, frame = null, glide = null;

  // The one canvas this page draws the model on, made the first time it is asked for; null where the browser has no WebGL.
  function context() {
    if (gl || failed) { return gl; }
    if (!host.document || !host.document.createElement) { failed = true; return null; }
    try {
      canvas = host.document.createElement("canvas");
      canvas.className = "ev-canvas";
      canvas.setAttribute("aria-hidden", "true");
      gl = canvas.getContext("webgl", { antialias: true, alpha: true }) || canvas.getContext("experimental-webgl", { antialias: true, alpha: true });
    } catch (error) { gl = null; }
    if (!gl) { failed = true; return null; }
    // A browser may take the drawing surface away, for instance when the graphics driver restarts, and hand it back later.
    canvas.addEventListener("webglcontextlost", function (event) { event.preventDefault(); ready = null; });
    canvas.addEventListener("webglcontextrestored", function () { ready = null; paint(); });
    return gl;
  }

  // A program for the graphics card from its two halves, with the model's three inputs at fixed places.
  function program(vertex, fragment, inputs) {
    var out = gl.createProgram(), ok = true;
    [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]].forEach(function (half) {
      var shader = gl.createShader(half[0]);
      gl.shaderSource(shader, half[1]);
      gl.compileShader(shader);
      ok = ok && gl.getShaderParameter(shader, gl.COMPILE_STATUS);
      gl.attachShader(out, shader);
    });
    inputs.forEach(function (name, i) { gl.bindAttribLocation(out, i, name); });
    gl.linkProgram(out);
    if (!ok || !gl.getProgramParameter(out, gl.LINK_STATUS)) { return null; }
    var at = {}, count = gl.getProgramParameter(out, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < count; i++) {
      var name = gl.getActiveUniform(out, i).name.replace("[0]", "");
      at[name] = gl.getUniformLocation(out, name);
    }
    return { program: out, at: at };
  }

  // The programs and the model's numbers, handed to the graphics card once.
  function prepare(machine) {
    var inputs = ["aPlace", "aFacing", "aKind"];
    var colour = program(VERTEX, FRAGMENT, inputs), shape = program(VERTEX, SHAPE, inputs), lines = program(SHEET, OUTLINE, ["aSpot"]);
    if (!colour || !shape || !lines) { return null; }
    built = built || model(machine);
    var corners = gl.createBuffer(), order = gl.createBuffer(), sheet = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(built.v), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, order);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(built.solid.concat(built.clear, built.drawn)), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, sheet);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    return { colour: colour, shape: shape, lines: lines, corners: corners, order: order, sheet: sheet,
      hidden: gl.createFramebuffer(), picture: gl.createTexture(), depth: gl.createRenderbuffer(), size: "" };
  }

  // The hidden picture is kept as large as the canvas, or twice as large on a screen whose pixels are big enough to show steps.
  function hiddenSize(w, h, ratio) {
    var scale = ratio < 1.5 ? 2 : 1, limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (w * scale > limit || h * scale > limit) { scale = 1; }
    var size = [w * scale, h * scale];
    if (ready.size !== size.join("x")) {
      ready.size = size.join("x");
      gl.bindTexture(gl.TEXTURE_2D, ready.picture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size[0], size[1], 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindRenderbuffer(gl.RENDERBUFFER, ready.depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, size[0], size[1]);
      gl.bindFramebuffer(gl.FRAMEBUFFER, ready.hidden);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ready.picture, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, ready.depth);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    return size;
  }

  // A colour of the page's stylesheet as three numbers from 0 to 1, read through an element that uses it.
  function token(element, name) {
    var probe = host.document.createElement("i");
    probe.style.color = "var(" + name + ")";
    element.appendChild(probe);
    var text = host.getComputedStyle(probe).color, n = (text.match(/[\d.]+/g) || [0, 0, 0]).map(Number);
    element.removeChild(probe);
    return text.indexOf("color(") === 0 ? [n[0], n[1], n[2]] : [n[0] / 255, n[1] / 255, n[2] / 255];
  }
  function blend(a, b, share) { return [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share]; }

  // The model's colours, taken from the same tokens as the flat drawing so both follow the page's theme.
  function tones(element) {
    var paper = token(element, "--fig-bg"), casing = token(element, "--panel-2"), strong = token(element, "--line-strong");
    var line = token(element, "--fig-axis"), ink = token(element, "--ink"), cool = token(element, "--fig-cool");
    var part = blend(paper, strong, 0.4), chosen = blend(paper, strong, 0.85), air = blend(paper, cool, 0.6);
    var dark = paper[0] + paper[1] + paper[2] < 1.2;
    function list(colours, lit) {
      var out = [];
      colours.forEach(function (c, i) { out.push(c[0], c[1], c[2], lit[i]); });
      return out;
    }
    var lit = [1, 1, 0, 0, 0, 0, 0, 0];
    return {
      paper: paper, line: line,
      plain: list([casing, part, casing, part, line, air, paper, cool], lit),
      chosen: list([casing, chosen, casing, chosen, ink, air, paper, cool], lit),
      // How dark a surface turned from the light gets, how bright one facing it, how strongly an edge-on surface
      // takes the outline's colour, and how far the back of the model fades into the paper.
      tone: dark ? [0.8, 1.55, 0.35, 0.3] : [0.8, 1.05, 0.3, 0.22]
    };
  }

  function paint() {
    frame = null;
    if (!shown || !shown.stage.isConnected || !context() || gl.isContextLost()) { return; }
    var stage = shown.stage, ratio = Math.max(1, Math.min(host.devicePixelRatio || 1, 2)), room = stage.parentNode;
    ready = ready || prepare(shown.machine);
    // A stage that is out of sight, such as one in a tab that is not chosen, has no width and so nothing to draw on.
    // What it measured is kept, and fit() draws the model once the stage measures something else.
    shown.sized = size(stage);
    if (!ready || !stage.clientWidth) { return; }
    // A stage wider than the room it is given is scrolled sideways, and a finger then scrolls it and does not turn it.
    stage.classList.toggle("is-wide", !!room && room.scrollWidth > room.clientWidth + 1);
    var w = Math.max(1, Math.round(stage.clientWidth * ratio)), h = Math.max(1, Math.round(stage.clientWidth * HEIGHT / WIDTH * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    var r = turn(shown.view), colours = shown.colours, hidden = hiddenSize(w, h, ratio);
    // The same arithmetic as place(), written as the matrix the graphics card multiplies every corner by.
    var sx = 2 / WIDTH, sy = 2 / HEIGHT;
    var view = [
      sx * r[0][0], sy * r[1][0], -r[2][0] / DEEP, 0,
      sx * r[0][1], sy * r[1][1], -r[2][1] / DEEP, 0,
      sx * r[0][2], sy * r[1][2], -r[2][2] / DEEP, 0,
      sx * (MIDDLE - r[0][0] * MIDDLE) - 1, 1 - sy * AXIS - sy * r[1][0] * MIDDLE, r[2][0] * MIDDLE / DEEP, 1];
    var turned = [r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2]];
    function solids(pass) {
      gl.useProgram(pass.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, ready.corners);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ready.order);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.uniformMatrix4fv(pass.at.uView, false, view);
      gl.uniformMatrix3fv(pass.at.uTurn, false, turned);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    // 1. The hidden picture of facings and distances. Its distances are only wiped while distances may be written,
    // which the tint of the picture before this one has switched off.
    gl.bindFramebuffer(gl.FRAMEBUFFER, ready.hidden);
    gl.viewport(0, 0, hidden[0], hidden[1]);
    gl.clearColor(0.5, 0.5, 1, 1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    solids(ready.shape);
    gl.drawElements(gl.TRIANGLES, built.solid.length, gl.UNSIGNED_SHORT, 0);
    // 2. The colours, on the canvas the reader sees.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    solids(ready.colour);
    var at = ready.colour.at;
    gl.uniform4fv(at.uColour, colours.plain);
    gl.uniform4fv(at.uChosen, colours.chosen);
    gl.uniform1f(at.uPart, shown.part ? PARTS.indexOf(shown.part) : -1);
    gl.uniform3f(at.uLight, -0.48, 0.68, 0.55);
    gl.uniform3fv(at.uRim, colours.line);
    gl.uniform3fv(at.uPaper, colours.paper);
    gl.uniform4fv(at.uTone, colours.tone);
    gl.uniform1f(at.uAlpha, 1);
    gl.drawElements(gl.TRIANGLES, built.solid.length, gl.UNSIGNED_SHORT, 0);
    // The bypass tint lets what is behind it show, so it is drawn after the solids and leaves no depth of its own.
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.uniform1f(at.uAlpha, shown.part === "bypass" ? 0.3 : 0.1);
    gl.drawElements(gl.TRIANGLES, built.clear.length, gl.UNSIGNED_SHORT, built.solid.length * 2);
    // 3. The outlines, laid over the colours.
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(ready.lines.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, ready.sheet);
    gl.disableVertexAttribArray(1); gl.disableVertexAttribArray(2);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, ready.picture);
    gl.uniform1i(ready.lines.at.uShape, 0);
    // An outline 1.2 pixels of the page wide, as in the flat drawing.
    gl.uniform2f(ready.lines.at.uStep, 0.6 * ratio / w, 0.6 * ratio / h);
    gl.uniform4f(ready.lines.at.uLine, colours.line[0], colours.line[1], colours.line[2], 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    // 4. The flat drawing's line work, over the outlines but behind any body that stands in front of it. It lies in
    // the plane the engine is cut along, so it is left out once that plane is turned away from the reader.
    if (r[2][2] > 0) {
      solids(ready.colour);
      gl.uniform1f(at.uAlpha, 1);
      gl.drawElements(gl.TRIANGLES, built.drawn.length, gl.UNSIGNED_SHORT, (built.solid.length + built.clear.length) * 2);
    }
    // What the page draws over the model, such as a marker's leader, is moved in the same frame as the model.
    if (shown.turned) { shown.turned(); }
  }
  function later() { if (!frame) { frame = host.requestAnimationFrame(paint); } }

  // How wide a stage and the room it stands in are; a stage that is out of sight measures 0.
  function size(stage) { return stage.clientWidth + " in " + (stage.parentNode ? stage.parentNode.clientWidth : 0); }
  // Draws the model again if its stage does not measure what it did when the model was last drawn.
  function fit() { if (shown && shown.sized !== size(shown.stage)) { later(); } }

  // Keeps a view inside its limits: all the way round, and a tilt of at most 40 degrees either way.
  function within(view, az, tilt) {
    view.az = ((az + 180) % 360 + 360) % 360 - 180;
    view.tilt = Math.max(-40, Math.min(40, tilt));
  }

  // Dragging turns the model, and so do the arrow keys while it holds the keyboard; a double click, or Home,
  // returns it to the view it opened in. The same hands as the 3D chart of the values.
  function wire(stage) {
    var drag = null;
    function to(az, tilt) { if (glide) { host.cancelAnimationFrame(glide.frame); glide = null; } within(shown.view, az, tilt); later(); }
    function marker(event) { return event.target && event.target.closest && event.target.closest("[data-ev-sensor]"); }
    stage.addEventListener("pointerdown", function (event) {
      if (event.button || marker(event) || (event.pointerType === "touch" && stage.classList.contains("is-wide"))) { return; }
      drag = { x: event.clientX, y: event.clientY, az: shown.view.az, tilt: shown.view.tilt };
      stage.setPointerCapture(event.pointerId);
      stage.classList.add("is-turning");
    });
    stage.addEventListener("pointermove", function (event) {
      if (drag) { to(drag.az + (event.clientX - drag.x) * 0.4, drag.tilt + (event.clientY - drag.y) * 0.25); }
    });
    ["pointerup", "pointercancel"].forEach(function (name) {
      stage.addEventListener(name, function () { drag = null; stage.classList.remove("is-turning"); });
    });
    stage.addEventListener("dblclick", function (event) { if (!marker(event)) { to(FIRST.az, FIRST.tilt); } });
    stage.addEventListener("keydown", function (event) {
      var step = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, 6], ArrowDown: [0, -6] }[event.key];
      if (event.key === "Home") { event.preventDefault(); to(FIRST.az, FIRST.tilt); }
      else if (step) { event.preventDefault(); to(shown.view.az + step[0], shown.view.tilt + step[1]); }
    });
  }

  var watching = false, sizes = null;
  // The page's theme, the window's size and the stage's own size can change while the model is shown; each draws it
  // again. The stage's size also changes when the tab that holds it is chosen: out of sight it measures 0.
  function watch() {
    if (watching) { return; }
    watching = true;
    host.addEventListener("resize", later);
    if (host.ResizeObserver) { sizes = new host.ResizeObserver(fit); }
    if (host.MutationObserver) {
      new host.MutationObserver(function () {
        if (shown && shown.stage.isConnected) { shown.colours = tones(shown.stage); later(); }
      }).observe(host.document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    }
  }

  // Puts the model into a stage of the page and draws it. options.view is the view to draw and to change when the
  // reader turns the model, options.part the name of the part to mark, options.turned what to call after every picture.
  // Answers null where the browser cannot draw it, and otherwise glide, which turns the model to another view, and
  // fit, which draws it again if its stage has changed size.
  function show(stage, machine, options) {
    if (!context()) { return null; }
    // A glide that was still under way belongs to a stage that is gone: its view goes straight to where it was heading.
    if (glide) { host.cancelAnimationFrame(glide.frame); within(glide.view, glide.to.az, glide.to.tilt); glide = null; }
    shown = { stage: stage, machine: machine, view: options.view, part: options.part || null, turned: options.turned, colours: null };
    stage.insertBefore(canvas, stage.firstChild);
    shown.colours = tones(stage);
    wire(stage);
    watch();
    if (sizes) { sizes.disconnect(); sizes.observe(stage); if (stage.parentNode) { sizes.observe(stage.parentNode); } }
    paint();
    if (!ready) { shown = null; return null; }
    return {
      fit: fit,
      // Turns the model from the view it is in to another one over a little more than half a second.
      glide: function (to) {
        var mine = shown, from = { az: mine.view.az, tilt: mine.view.tilt }, start = null;
        function step(now) {
          // A stage that left the page before the glide ended keeps the view the glide was heading for.
          if (shown !== mine || !mine.stage.isConnected) { within(mine.view, to.az, to.tilt); glide = null; return; }
          start = start === null ? now : start;
          var t = Math.min(1, (now - start) / 650), eased = 1 - Math.pow(1 - t, 3);
          within(mine.view, from.az + (to.az - from.az) * eased, from.tilt + (to.tilt - from.tilt) * eased);
          paint();
          if (t < 1) { glide.frame = host.requestAnimationFrame(step); } else { glide = null; }
        }
        glide = { view: mine.view, to: to, frame: host.requestAnimationFrame(step) };
      }
    };
  }

  host.ThesisEngine3D = { model: model, place: place, turn: turn, reach: reach, anchor: anchor, show: show,
    supported: function () { return !!context(); }, outline: outline, aboveAxis: aboveAxis, triangles: triangles,
    FIRST: FIRST, PARTS: PARTS, BLADES: BLADES, VANES: VANES };
})(typeof window === "undefined" ? module.exports : window);
