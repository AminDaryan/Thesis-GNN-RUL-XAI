/* An engine section and its explanation graph. Sources and choices are in the folder README. */
(function (host) {
  "use strict";

  // ASSUMPTION A-31: anchor variables to documented sections or systems; drawing coordinates are illustrative, not probe locations.
  var locations = {
    T24: { at: [488, 624], anchor: [484, 385], part: "lpc", kind: "station", name: "Temperature leaving the low-pressure compressor", note: "The marker points to the outlet region, where air leaves the first compressor." },
    T30: { at: [700, 46], anchor: [658, 276], part: "hpc", kind: "station", name: "Temperature leaving the high-pressure compressor", note: "This is the compressor outlet, before fuel is burned." },
    P30: { at: [626, 50], anchor: [658, 286], part: "hpc", kind: "station", name: "Total pressure leaving the high-pressure compressor", note: "Total pressure includes the effect of bringing the moving air to rest. It shares an outlet region with T30 and Ps30." },
    Ps30: { at: [556, 118], anchor: [658, 296], part: "hpc", kind: "station", name: "Static pressure leaving the high-pressure compressor", note: "Static pressure is the local pressure of the flowing air. It shares an outlet region with T30 and P30." },
    T50: { at: [1010, 70], anchor: [964, 280], part: "lpt", kind: "station", name: "Temperature leaving the low-pressure turbine", note: "The marker points to the turbine outlet, before the core exhaust nozzle." },
    P15: { at: [398, 50], anchor: [470, 213], part: "bypass", kind: "station", name: "Total pressure in the bypass duct", note: "The outer passage carries air around the compressor, combustor and turbines." },
    Nf: { at: [268, 580], anchor: [310, 340], part: "fan", kind: "shaft", name: "Physical fan speed", note: "A rotational speed of the fan shaft. The callout identifies the shaft, not a documented speed-probe mounting point." },
    NRf: { at: [176, 634], anchor: [286, 338], part: "fan", kind: "derived", name: "Corrected fan speed", note: "Fan speed adjusted for inlet conditions. This is a calculated quantity associated with the same fan shaft as Nf, not another probe." },
    Nc: { at: [650, 600], anchor: [656, 345], part: "core", kind: "shaft", name: "Physical core speed", note: "A rotational speed of the shaft joining the high-pressure compressor and turbine. Its exact measuring point is not supplied." },
    phi: { at: [780, 110], anchor: [726, 216], part: "burner", kind: "derived", name: "Fuel flow divided by Ps30", note: "A ratio involving the fuel supply and compressor-outlet static pressure. Its fuel-system callout is an illustration, not a separate probe." },
    BPR: { at: [318, 104], anchor: [332, 248], part: "bypass", kind: "derived", name: "Bypass ratio", note: "The mass flow around the core divided by the mass flow through it. This describes two air paths; it is not a measurement at one point." },
    htBleed: { at: [777, 632], anchor: [777, 420], part: "cooling", kind: "system", name: "Bleed enthalpy", note: "An energy quantity for air taken from the main flow. The source names the quantity, but does not give a unique probe station or detailed pipe route." },
    W31: { at: [883, 600], anchor: [812, 406], part: "hpt", kind: "system", name: "High-pressure turbine coolant bleed", note: "The cooling-air flow associated with the high-pressure turbine. The drawn cooling branch is schematic; its exact extraction and measuring points are not specified." },
    W32: { at: [900, 110], anchor: [880, 252], part: "lpt", kind: "system", name: "Low-pressure turbine coolant bleed", note: "The cooling-air flow associated with the low-pressure turbine, following the dataset paper's Table 2. Its exact extraction and measuring points are not specified." }
  };
  // NRc is not one of the paper's fourteen: the "common" sensor set of A-44 holds it in P15's place. It is kept apart
  // so that the Data page's guide still shows the paper's fourteen; an explanation of a run with that set draws it
  // beside Nc, on the same core shaft, as NRf stands beside Nf on the fan's.
  var otherLocations = {
    NRc: { at: [566, 634], anchor: [634, 347], part: "core", kind: "derived", name: "Corrected core speed", note: "Core speed adjusted for inlet conditions. This is a calculated quantity associated with the same core shaft as Nc, not another probe." }
  };
  // ASSUMPTION A-31: N-CMAPSS's 18 inputs (A-47) on the same drawing. A sensor both datasets name, with the same
  // description in both tables (T24, T30, T50, Ps30, P15, Nf, Nc), keeps the C-MAPSS marker above; the rest are placed
  // by the station their description in Tables 4 and 5 of Arias Chao et al. (2021) names. Alt, Mach and TRA describe
  // the flight, not a place on the engine, so they stand apart, without a leader.
  var ncmapssOnly = {
    Wf: { at: [780, 110], anchor: [726, 216], part: "burner", kind: "system", name: "Fuel flow", note: "The fuel delivered to the combustor. Its fuel-system callout is an illustration, not a probe location." },
    P2: { at: [176, 160], anchor: [276, 242], part: "fan", kind: "station", name: "Total pressure at the fan inlet", note: "The marker points to the air entering the fan." },
    P21: { at: [318, 104], anchor: [336, 222], part: "bypass", kind: "station", name: "Total pressure at the fan outlet", note: "The marker points to the air just behind the fan blades." },
    P24: { at: [566, 634], anchor: [480, 380], part: "lpc", kind: "station", name: "Total pressure at the low-pressure compressor outlet", note: "It shares an outlet region with T24." },
    P40: { at: [850, 50], anchor: [792, 284], part: "burner", kind: "station", name: "Total pressure at the burner outlet", note: "The marker points to the gas leaving the combustor, before the high-pressure turbine." },
    T48: { at: [900, 110], anchor: [847, 290], part: "hpt", kind: "station", name: "Total temperature at the high-pressure turbine outlet", note: "The marker points between the two turbines, where gas leaves the high-pressure turbine." },
    P50: { at: [1090, 140], anchor: [964, 296], part: "lpt", kind: "station", name: "Total pressure at the low-pressure turbine outlet", note: "It shares an outlet region with T50." },
    T2: { at: [176, 634], anchor: [276, 420], part: "fan", kind: "condition", name: "Total temperature at the fan inlet", note: "A flight condition in N-CMAPSS (Table 4), measured where air enters the fan." },
    alt: { at: [56, 50], anchor: null, part: "", kind: "condition", name: "Altitude", note: "A flight condition (Table 4): it describes the flight, not a place on the engine." },
    Mach: { at: [140, 50], anchor: null, part: "", kind: "condition", name: "Flight Mach number", note: "A flight condition (Table 4): it describes the flight, not a place on the engine." },
    TRA: { at: [224, 50], anchor: null, part: "", kind: "condition", name: "Throttle-resolver angle", note: "A flight condition (Table 4): the throttle setting, not a place on the engine." }
  };
  // The 18 in the order the network takes them (data/sensors/, NCMAPSS_SENSOR_SYMBOLS).
  var ncmapssOrder = ["Wf", "Nf", "Nc", "T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50",
    "alt", "Mach", "TRA", "T2"];
  var ncmapssLocations = {};
  ncmapssOrder.forEach(function (s) { ncmapssLocations[s] = ncmapssOnly[s] || locations[s]; });
  function locationOf(s) { return locations[s] || otherLocations[s] || ncmapssOnly[s]; }
  var kinds = { station: "Measurement region", shaft: "Shaft quantity", derived: "Calculated quantity", system: "System quantity",
    condition: "Flight condition" };
  // NASA's copy of the dataset paper as cited; its Technical Reports Server file is an earlier draft.
  var source = "https://c3.ndc.nasa.gov/dashlink/static/media/publication/2008_IEEEPHM_CMAPPSDamagePropagation.pdf";

  function esc(value) { return String(value).replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); }
  function number(value) { return typeof value === "number" && isFinite(value); }
  function signed(value) { return number(value) ? (value > 0 ? "+" : "") + value.toFixed(3) : "not stored"; }

  function edgesFor(data, sensors, fallback) {
    // A run's graph can name a sensor that has no place on the drawing (NRc, in the "common" sensor set of A-44);
    // only connections between two drawn sensors are kept, as the markers are.
    if (data.summary.method !== "walks") {
      return (fallback || []).filter(function (e) { return sensors.indexOf(e[0]) >= 0 && sensors.indexOf(e[1]) >= 0; });
    }
    var row = data.values[0];
    var pairs = [];
    sensors.forEach(function (a, i) {
      sensors.slice(i + 1).forEach(function (b) {
        if (Object.prototype.hasOwnProperty.call(row, "link_" + a + "_" + b) ||
            Object.prototype.hasOwnProperty.call(row, "link_" + b + "_" + a)) { pairs.push([a, b]); }
      });
    });
    return pairs;
  }

  function walkSteps(walk, sensors) {
    return String(walk || "").split(" -> ").map(function (step) {
      return step.split("/").filter(function (s) { return sensors.indexOf(s) >= 0; });
    });
  }

  function walkPairs(steps, edges) {
    return edges.filter(function (edge) {
      return steps.some(function (step, i) {
        var next = steps[i + 1] || [];
        return (step.indexOf(edge[0]) >= 0 && next.indexOf(edge[1]) >= 0) ||
          (step.indexOf(edge[1]) >= 0 && next.indexOf(edge[0]) >= 0);
      });
    });
  }

  function peaks(data, sensors, edges) {
    var nodes = 0, links = 0, walks = data.summary.method === "walks";
    data.values.forEach(function (r) {
      sensors.forEach(function (s) { var v = r[(walks ? "start_" : "") + s]; if (number(v)) { nodes = Math.max(nodes, Math.abs(v)); } });
      if (walks) { edges.forEach(function (e) { links = Math.max(links, Math.abs(linkValue(r, e))); }); }
    });
    return { nodes: nodes, links: links };
  }

  function linkValue(row, edge) {
    return (Number(row["link_" + edge[0] + "_" + edge[1]]) || 0) + (Number(row["link_" + edge[1] + "_" + edge[0]]) || 0);
  }

  // The engine is drawn around one axis. An outline is written once, as pairs
  // "x,r" with r the distance above that axis, and drawn above it and below it.
  var BOX = "0 0 1160 688", AXIS = 330;
  function half(d, sign) {
    return d.replace(/(-?[\d.]+),(-?[\d.]+)/g, function (_, x, r) { return x + " " + +(AXIS + sign * Number(r)).toFixed(1); });
  }
  function shape(d, cls) { return '<path' + (cls ? ' class="' + cls + '"' : "") + ' d="' + d + '"/>'; }
  function both(d, cls) { return shape(half(d, -1) + " " + half(d, 1), cls); }
  function above(d, cls) { return shape(half(d, -1), cls); }
  function below(d, cls) { return shape(half(d, 1), cls); }
  // The distance from the axis of a wall that runs straight between two points.
  function wall(x0, r0, x1, r1) { return function (x) { return +(r0 + (r1 - r0) * (x - x0) / (x1 - x0)).toFixed(1); }; }
  // Rows of blades standing on a hub and ending just inside a casing.
  function rows(first, pitch, count, width, hub, casing) {
    var d = "";
    for (var i = 0; i < count; i++) {
      var x = first + i * pitch, a = hub(x + width / 2), b = +(casing(x + width / 2) - 1.5).toFixed(1);
      d += "M" + x + "," + a + " L" + (x + 1.5) + "," + b + " L" + (x + width - 1.5) + "," + b + " L" + (x + width) + "," + a + " Z ";
    }
    return d;
  }
  // The fixed vanes between two rows of blades, hanging from the casing.
  function vanes(places, casing, hub) {
    return places.map(function (x) { return "M" + x + "," + casing(x) + " L" + x + "," + (hub(x) + 3); }).join(" ");
  }

  // Under the engine, one bracket for each part the core's air passes: where it starts, where it ends, and its name.
  var RAIL = [[294, 326, ["Fan"]], [338, 476, ["Low-", "pressure", "compressor"]], [492, 648, ["High-", "pressure", "compressor"]],
    [668, 786, ["Combustor"]], [800, 838, ["High-", "pressure", "turbine"]], [856, 954, ["Low-", "pressure", "turbine"]],
    [958, 1016, ["Nozzle"]]];
  function label(x, y, words, more) { return '<text x="' + x + '" y="' + y + '"' + (more || "") + ">" + words + "</text>"; }
  // The words on the flows: where each stands in the flat drawing, and what it says.
  var FLOWS = [[54, AXIS - 96, "Air in"], [420, AXIS + 121, "Bypass air"], [726, AXIS + 133, "Fuel"], [946, AXIS + 134, "Cooling air"],
    [1150, AXIS + 37, "Core exhaust", ' text-anchor="end"']];

  // One piece of the engine: its outline, on which side of the axis it is drawn, its style, and what it is
  // (a solid body, a blade, rows of blades, vanes, a tint or a line), which the 3D model needs and the flat drawing does not.
  function piece(side, d, cls, role) { return { side: side, d: d, cls: cls, role: role }; }
  function bladeRows(first, pitch, count, width, hub, casing) {
    var p = piece("both", rows(first, pitch, count, width, hub, casing), "", "rows");
    p.first = first; p.pitch = pitch; p.count = count; p.width = width; p.hub = hub; p.casing = casing;
    return p;
  }
  function fixedVanes(places, casing, hub) {
    var p = piece("both", vanes(places, casing, hub), "ev-vane", "vanes");
    p.places = places; p.casing = casing; p.hub = hub;
    return p;
  }

  // ASSUMPTION A-31: the arrangement follows the simplified diagram of the simulated engine, with both shafts
  // on the axis and the core's shaft around the fan's; sizes, blade counts and the pipes are illustrative.
  // Every outline is written here once, in drawing order: the flat drawing mirrors it and the 3D model turns it about the axis.
  var machine = (function () {
    var lpcHub = wall(326, 34, 476, 44), lpcCase = wall(338, 79, 476, 66), hpcHub = wall(492, 40, 648, 44), hpcCase = wall(492, 64, 648, 50);
    var hptHub = wall(800, 36, 838, 36), hptCase = wall(796, 56, 856, 58), lptHub = wall(856, 36, 954, 30), lptCase = wall(856, 58, 958, 72);
    var skin = "M332,82 C380,88 440,98 520,104 C580,108 640,109 690,108";
    return [
      { part: "bypass", shaft: "", pieces: [
        piece("both", skin + " L690,124 C600,133 470,138 330,138 Z", "ev-duct", "tint"),
        piece("above", "M540,121 C590,122 640,120 680,116.5 M670,121.5 L680,116.5 L670,111.5", "ev-air", "line"),
        piece("below", "M470,119 C540,122 620,120 680,116.5 M670,121.5 L680,116.5 L670,111.5", "ev-air", "line")] },
      { pieces: [
        piece("both", "M92,150 C92,163 140,166 230,166 L420,166 C530,166 630,146 690,126 L690,124 C600,133 470,138 330,138 L300,138 C210,138 150,136 120,134 C100,133 92,138 92,150 Z", "ev-casing", "solid"),
        piece("both", skin + " C790,106 900,92 1016,66 L1016,63 L958,72 L856,58 L800,56 C788,80 692,80 664,54 L648,50 L492,64 L476,66 L338,79 C334,79.4 332,80 332,82 Z", "ev-casing", "solid"),
        piece("above", "M954,30 C1010,29 1066,12 1106,0 C1066,-12 1010,-29 954,-30 Z", "ev-casing", "solid")] },
      { part: "cooling", shaft: "", pieces: [
        piece("both", "M752,74 L752,82 Q752,90 760,90 L872,90 Q880,90 880,82 L880,66 M812,90 L812,60", "ev-cooling", "line"),
        piece("both", "M875.5,73 L880,66 L884.5,73 M807.5,67 L812,60 L816.5,67", "ev-tip", "line")] },
      { part: "fan", shaft: "lp", pieces: [
        piece("above", "M326,5 L954,5 L954,-5 L326,-5 Z", "", "solid"),
        piece("above", "M236,0 C258,6 276,27 294,34 L326,34 L326,-34 L294,-34 C276,-27 258,-6 236,0 Z", "", "solid"),
        piece("both", "M294,34 C288,62 288,106 295,135 L319,135 C326,106 326,62 322,34 Z", "", "blade")] },
      { part: "lpc", shaft: "lp", pieces: [
        piece("both", "M326,5 L326,34 L476,44 L476,5 Z", "", "solid"), bladeRows(344, 34, 4, 15, lpcHub, lpcCase),
        fixedVanes([368.5, 402.5, 436.5, 470.5], lpcCase, lpcHub)] },
      { part: "hpc", shaft: "hp", pieces: [
        piece("both", "M492,14 L492,40 L648,44 L648,14 Z", "", "solid"), bladeRows(498, 22, 7, 11, hpcHub, hpcCase),
        fixedVanes([514.5, 536.5, 558.5, 580.5, 602.5, 624.5, 645], hpcCase, hpcHub)] },
      { part: "core", shaft: "hp", pieces: [piece("both", "M648,11 L800,11 L800,19 L648,19 Z", "", "solid")] },
      { part: "burner", shaft: "", pieces: [
        piece("both", "M668,44 C668,60 690,66 724,65 C752,64 772,60 786,52 L786,40 C772,32 752,28 724,28 C690,28 668,30 668,44 Z", "", "solid"),
        piece("both", "M686,46 C700,35 728,38 748,46 C728,54 700,57 686,46 Z", "ev-flame", "flame"),
        piece("both", "M726,114 L726,70", "ev-fuel", "line"), piece("both", "M721.5,77 L726,70 L730.5,77", "ev-tip", "line")] },
      { part: "hpt", shaft: "hp", pieces: [
        piece("both", "M800,11 L800,36 L838,36 L838,11 Z", "", "solid"), bladeRows(804, 20, 2, 13, hptHub, hptCase),
        fixedVanes([798], hptCase, hptHub)] },
      { part: "lpt", shaft: "lp", pieces: [
        piece("both", "M856,5 L856,36 L954,30 L954,5 Z", "", "solid"), bladeRows(862, 24, 4, 14, lptHub, lptCase),
        fixedVanes([881, 905, 929], lptCase, lptHub)] },
      { pieces: [
        piece("both", "M24,84 L84,84 M74,89 L84,84 L74,79", "ev-air", "line"),
        piece("above", "M1114,0 L1150,0 M1140,5 L1150,0 L1140,-5", "ev-air", "line")] }
    ];
  })();

  // The flat drawing of the engine: every piece mirrored about the axis, a part's pieces in one group, and the row of brackets under it.
  function cutaway(part) {
    var sides = { both: both, above: above, below: below };
    var brackets = RAIL.map(function (r) {
      return "M" + r[0] + " 504V509H" + r[1] + "V504M" + (r[0] + r[1]) / 2 + " 509V514";
    }).join("");
    return '<g class="ev-machine" aria-hidden="true">' + machine.map(function (g) {
      var markup = g.pieces.map(function (p) { return sides[p.side](p.d, p.cls); }).join("");
      return g.part ? '<g class="ev-part' + (g.shaft ? " ev-" + g.shaft : "") + (part === g.part ? " is-active" : "") + '" data-engine-part="' + g.part + '">' + markup + "</g>" : markup;
    }).join("") + shape(brackets + "M908 450L886 426", "ev-rail") + "</g>";
  }

  // The words on the drawing: each part's name under its bracket, the flows, and on the Data page what the two colours mean.
  function names(key) {
    var out = "";
    RAIL.forEach(function (r) {
      r[2].forEach(function (words, i) { out += label((r[0] + r[1]) / 2, 530 + 18 * i, words); });
    });
    return '<g class="ev-component-label" aria-hidden="true">' + out +
      FLOWS.map(function (f) { return label(f[0], f[1], f[2], f[3]); }).join("") + "</g>" +
      (key ? '<g class="ev-key" aria-hidden="true"><rect class="ev-part ev-lp" x="24" y="28" width="18" height="12" rx="2"/>' +
        label(50, 39, "on the fan’s shaft, speed Nf") +
        '<rect class="ev-part ev-hp" x="24" y="52" width="18" height="12" rx="2"/>' +
        label(50, 63, "on the core’s shaft, speed Nc") + "</g>" : "");
  }

  // Which markers stand out: those on the chosen walk, or the selected one, or all of them while nothing is chosen.
  function standing(data, state, sensors) {
    var chosen = state.walk >= 0 && (data.top_walks || [])[state.walk], on = [];
    (chosen ? walkSteps(chosen.walk, sensors) : []).forEach(function (step) { on = on.concat(step); });
    return function (s) { return chosen ? on.indexOf(s) >= 0 : !state.sensor || state.sensor === s; };
  }

  // The picture of one window's explanation: the markers and the graph's lines, on the flat engine, on the graph's
  // own layout, or, with state.three, over the 3D engine, which is then drawn by engine-3d.js and not here.
  function graphPicture(data, opt, state, sensors, edges, limit) {
    var row = data.values[opt.index], walks = data.summary.method === "walks", selected = state.sensor;
    var chosenWalk = state.walk >= 0 && (data.top_walks || [])[state.walk];
    var steps = chosenWalk ? walkSteps(chosenWalk.walk, sensors) : [];
    var paths = walkPairs(steps, edges), lit = standing(data, state, sensors);
    var solid = state.layout === "engine" && !!state.three;
    var at = function (s) {
      var p = opt.graph.positions[s];
      return state.layout === "graph" && p ? [75 + p[0] / opt.graph.width * 1000, 35 + p[1] / opt.graph.height * 613] : locationOf(s).at;
    };
    var out = '<svg viewBox="' + BOX + '" class="ev-drawing" role="group" aria-label="' +
      (solid ? "Engine in three dimensions with explanation markers" : state.layout === "engine" ? "Engine cutaway with explanation markers" : "Explanation on the sensor graph") + '">';
    if (state.layout === "engine" && !solid) { out += cutaway(selected && locationOf(selected).part); }
    // The model's connections are always drawn: they are what makes this the sensor graph.
    if (edges.length) {
      if (solid) { out += '<g class="ev-fade">'; }
      edges.slice().sort(function (a, b) { return Math.abs(linkValue(row, a)) - Math.abs(linkValue(row, b)); }).forEach(function (e) {
        var active = chosenWalk ? paths.indexOf(e) >= 0 : !selected || e.indexOf(selected) >= 0;
        var a = at(e[0]), b = at(e[1]), v = linkValue(row, e);
        var colour = walks ? (v >= 0 ? "var(--fig-accent)" : "var(--fig-warn)") : "var(--fig-axis)";
        var w = walks ? 1.2 + 5 * Math.abs(v) / (limit.links || 1) : 1.6;
        var title = e.join(" ↔ ") + (walks ? ": net " + signed(v) + " of the score, both ways and all layers; " +
          e[0] + " → " + e[1] + ": " + signed(row["link_" + e[0] + "_" + e[1]]) + "; " +
          e[1] + " → " + e[0] + ": " + signed(row["link_" + e[1] + "_" + e[0]]) : ": connection used by the model");
        out += '<g class="ev-edge" opacity="' + (active ? 0.82 : 0.07) + '"><title>' + esc(title) + '</title><line x1="' + a[0] + '" y1="' + a[1] + '" x2="' + b[0] + '" y2="' + b[1] + '" stroke="' + colour + '" stroke-width="' + w.toFixed(2) + '"/>' +
          '<line x1="' + a[0] + '" y1="' + a[1] + '" x2="' + b[0] + '" y2="' + b[1] + '" stroke="transparent" stroke-width="12"/></g>';
      });
      if (solid) { out += "</g>"; }
    }
    // Over the 3D engine the names, the brackets and the leaders move with every turn, so their group is filled by turning().
    if (state.layout === "engine") { out += solid ? '<g class="ev-turning"></g><g class="ev-fade">' : names(false); }
    sensors.forEach(function (s) {
      var loc = locationOf(s), p = at(s), v = row[(walks ? "start_" : "") + s];
      var active = lit(s);
      // On the engine a marker's number stands on its outer side, clear of the lines that cross to the other row.
      var outer = state.layout === "engine" && p[1] < AXIS;
      // A flight condition (N-CMAPSS, A-47) is no place on the engine, so it has no leader.
      if (state.layout === "engine" && !solid && loc.anchor) {
        out += '<path class="ev-leader" opacity="' + (active ? 0.8 : 0.2) + '" d="M' + p[0] + " " + p[1] + " L" + loc.anchor[0] + " " + loc.anchor[1] + '"/>' +
          '<circle class="ev-anchor" cx="' + loc.anchor[0] + '" cy="' + loc.anchor[1] + '" r="3"/>';
      }
      var title = s + ": " + loc.name + "; " + signed(v) + (walks ? " of the score" : " cycles");
      // A marker that is not selected, or not on the chosen walk, turns quiet: rim, tint and words fade, the base stays solid.
      out += '<g role="button" tabindex="0" data-ev-sensor="' + s + '" data-sensor-tip="' + s + '" data-tip-note="' + esc(signed(v) + (walks ? " of the score" : " cycles")) + '" aria-label="' + esc(title) + '" aria-pressed="' + String(selected === s) + '" class="ev-node' + (loc.kind === "condition" ? " is-condition" : "") + (selected === s ? " is-selected" : "") + (active ? "" : " is-quiet") + '">';
      var shape = loc.kind === "station" ? '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="25"' :
        '<rect x="' + (p[0] - 38) + '" y="' + (p[1] - 21) + '" width="76" height="42" rx="9"';
      out += shape + ' class="ev-node-base"/>' + shape + ' fill="' + (v >= 0 ? "var(--fig-accent)" : "var(--fig-warn)") +
        '" fill-opacity="' + (number(v) ? 0.12 + 0.78 * Math.abs(v) / (limit.nodes || 1) : 0).toFixed(3) + '" class="ev-node-value"/>' +
        '<text x="' + p[0] + '" y="' + (p[1] + 5) + '" class="ev-symbol">' + s + '</text>' +
        '<text x="' + p[0] + '" y="' + (outer ? p[1] - 31 : p[1] + 42) + '" class="ev-value">' + esc(signed(v)) + '</text></g>';
    });
    return out + (solid ? "</g>" : "") + "</svg>";
  }

  // Between which values of the cut plane's facing the markers over the 3D engine fade out and in, and in which views
  // the names under it show: at full strength between the two inner numbers of degrees and gone outside the two outer ones.
  var FADES = { markers: [0.3, 0.55], names: { turn: [-14, -9, 33, 36], lean: [-20, -15, 34, 39] } };
  // A number that rises smoothly from 0 to 1 while x goes from one bound to the other.
  function ramp(from, to, x) {
    var t = Math.max(0, Math.min(1, (x - from) / (to - from)));
    return t * t * (3 - 2 * t);
  }
  // How clearly the names under the 3D engine show in a view, from 0 to 1. Outside these turns and leans a name would
  // run under a marker, onto its neighbour or onto the engine, so the names are gone before that.
  function namesShow(view) {
    function inside(bounds, x) { return ramp(bounds[0], bounds[1], x) * ramp(bounds[3], bounds[2], x); }
    return inside(FADES.names.turn, view.az) * inside(FADES.names.lean, view.tilt);
  }

  // What moves when the 3D engine is turned: the brackets and names under it, the words on its flows, and every
  // marker's leader with its dot. spot answers where a point of the model lies in the picture now; pins holds each
  // sensor's point; named and shares say how clearly the names and the leaders show, from 0 to 1.
  function turning(sensors, lit, pins, spot, named, shares) {
    function flat(x, y) { return spot([x, AXIS - y, 0]); }
    function line(points) { return points.map(function (q, i) { return (i ? "L" : "M") + q[0] + " " + q[1]; }).join(""); }
    var out = "";
    if (named > 0) {
      var rail = line([flat(908, 450), flat(886, 426)]), words = "";
      RAIL.forEach(function (r) {
        var mid = (r[0] + r[1]) / 2, at = flat(mid, 530);
        rail += line([flat(r[0], 504), flat(r[0], 509), flat(r[1], 509), flat(r[1], 504)]) + line([flat(mid, 509), flat(mid, 514)]);
        r[2].forEach(function (text, i) { words += label(at[0], +(at[1] + 18 * i).toFixed(1), text); });
      });
      FLOWS.forEach(function (f) { var at = flat(f[0], f[1]); words += label(at[0], at[1], f[2], f[3]); });
      out += '<g aria-hidden="true" opacity="' + named.toFixed(2) + '">' + shape(rail, "ev-rail") + '<g class="ev-component-label">' + words + "</g></g>";
    }
    if (shares > 0) {
      out += '<g opacity="' + shares.toFixed(2) + '">' + sensors.filter(function (s) { return pins[s]; }).map(function (s) {
        var p = locationOf(s).at, a = spot(pins[s]);
        return '<path class="ev-leader" opacity="' + (lit(s) ? 0.8 : 0.2) + '" d="M' + p[0] + " " + p[1] + " L" + a[0] + " " + a[1] + '"/>' +
          '<circle class="ev-anchor" cx="' + a[0] + '" cy="' + a[1] + '" r="3"/>';
      }).join("") + "</g>";
    }
    return out;
  }

  // The question mark at the right end of the controls: the notes on how to read the drawing, shown while the
  // pointer or the keyboard is on it and once it is chosen. The page's other information cards are built the same way.
  var HELP = '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.3"/>' +
    '<path d="M6.06 6.1a2 2 0 0 1 3.89.67c0 1.33-2 1.75-2 2.6" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>' +
    '<circle cx="7.95" cy="11.6" r=".9" fill="currentColor"/></svg>';
  function help(lines) {
    return '<span class="pg-info ev-help"><button type="button" class="pg-info-button" data-action="info" data-ev-help aria-label="About this drawing"' +
      ' aria-describedby="ev-help-card" aria-expanded="false">' + HELP + '</button><span class="pg-info-body" id="ev-help-card"><span class="pg-info-card">' +
      lines.map(function (text) { return '<span class="pg-info-line">' + text + "</span>"; }).join("") +
      '<span class="pg-info-footer"><span class="pg-info-source"><a tabindex="-1" href="' + source + '" target="_blank" rel="noopener">NASA: engine and variable definitions</a> · ' +
      '<a tabindex="-1" href="https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/enginesimu/" target="_blank" rel="noopener">NASA EngineSim: interactive reference</a> · ' +
      '<a tabindex="-1" href="#/entry/A-31">Placement choices and limits</a></span></span></span></span></span>';
  }

  function selection(data, opt, state, sensors, edges) {
    var row = data.values[opt.index], walks = data.summary.method === "walks", out = "";
    if (state.walk >= 0 && (data.top_walks || [])[state.walk]) {
      var w = data.top_walks[state.walk], steps = walkSteps(w.walk, sensors);
      out += '<div class="ev-walk-steps" aria-label="Selected walk by network layer">' + steps.map(function (step, i) {
        return '<div><small>' + (i ? "After graph layer " + i : "Input to graph layers") + '</small><strong>' + esc(step.join(" / ")) + "</strong></div>";
      }).join('<span aria-hidden="true">→</span>') + '</div><p>This saved walk has an average signed share of <strong>' + signed(w.mean) +
        '</strong> and an average size of <strong>' + signed(w.mean_abs) + '</strong> across all ' +
        (data.summary.scope === "test" ? "test engines" : "stored windows") +
        '. Its share at the selected window was not stored. Slashes group sensor positions with identical outputs after a graph layer; their original readings can differ. All compatible connections are highlighted. Repeated groups can include staying on the same sensor.</p>' +
        '<p>The line widths still show the selected window’s total connection shares, not this walk’s individual share.</p>';
    }
    if (state.sensor) {
      var s = state.sensor, loc = locationOf(s), v = row[(walks ? "start_" : "") + s];
      var neighbours = edges.filter(function (e) { return e.indexOf(s) >= 0; }).map(function (e) { return e[0] === s ? e[1] : e[0]; });
      out += '<p><strong>' + esc(s + " — " + loc.name) + '</strong><br>' + esc(loc.note) + '</p><p>' + kinds[loc.kind] +
        ' · Attributed value: <strong>' + signed(v) + (walks ? " of the score before conversion to cycles" : " cycles") + '</strong>.' +
        (number(row["reading_" + s]) ? ' The input reading at the last cycle, after smoothing and rescaling, is ' + row["reading_" + s].toFixed(3) + "." : "") + '</p>' +
        (walks && number(row["link_" + s + "_" + s]) ? '<p>Along its connection to itself, across the graph layers: ' + signed(row["link_" + s + "_" + s]) + ' of the score.</p>' : "") +
        '<p>Graph neighbours: ' + (neighbours.length ? esc(neighbours.join(", ")) : "none shown") + '.</p>';
    }
    return out;
  }

  // Whether the engine is shown in 3D is kept while the page stays open, so it is chosen once and not again for every explanation.
  var solidChosen = false;

  function mount(container, data, opt, state) {
    var walks = data.summary.method === "walks";
    // A walk explanation names its sensors; one saved before 2026-10-01 named
    // them only through an average-size ranking.
    var named = walks ? (data.summary.sensors || Object.keys(data.summary.mean_abs_start || {})) : Object.keys(data.summary.mean_abs);
    var sensors = named.filter(function (s) { return !!locationOf(s); });
    var edges = edgesFor(data, sensors, opt.edges);
    var limit = peaks(data, sensors, edges);
    var three = host.ThesisEngine3D, pins = null, refresh = null, model = null;
    state.layout = state.layout || "engine";
    if (state.walk === undefined) { state.walk = -1; }
    if (state.three === undefined) { state.three = solidChosen; }
    if (sensors.indexOf(state.sensor) < 0) { state.sensor = null; }

    // The 3D engine under the markers. Chosen with the button, it starts side-on, as the flat drawing shows it,
    // and turns to its first view; what moves with it is drawn again with every picture of the model.
    function stage(entering) {
      var box = container.querySelector(".ev-stage"), first = { az: three.FIRST.az, tilt: three.FIRST.tilt };
      var still = !!host.matchMedia && host.matchMedia("(prefers-reduced-motion: reduce)").matches;
      pins = pins || sensors.reduce(function (all, s) {
        var spot = locationOf(s).anchor;
        all[s] = spot ? three.anchor(machine, spot) : null;
        return all;
      }, {});
      if (entering || !state.view) { state.view = entering && !still ? { az: 0, tilt: 0 } : first; }
      refresh = function () {
        // How squarely the plane the engine is cut along faces the reader: 1 from the side, 0 edge-on, below 0 from behind.
        // The markers belong to that plane, so they fade as it turns away; the names under it are gone sooner.
        var facing = three.turn(state.view)[2][2], shares = ramp(FADES.markers[0], FADES.markers[1], facing);
        var spot = function (point) { var q = three.place(state.view, point); return [+q[0].toFixed(1), +q[1].toFixed(1)]; };
        box.querySelector(".ev-turning").innerHTML = turning(sensors, standing(data, state, sensors), pins, spot, namesShow(state.view), shares);
        Array.prototype.forEach.call(box.querySelectorAll(".ev-fade"), function (group) {
          group.style.opacity = shares.toFixed(2);
          group.style.visibility = shares ? "" : "hidden";
        });
        // A marker that held the keyboard and is now hidden hands it to the stage, so the arrow keys go on turning the model.
        var held = host.document.activeElement;
        if (!shares && held && held !== box && box.contains(held)) { box.focus({ preventScroll: true }); }
      };
      model = three.show(box, machine, { view: state.view, part: state.sensor && locationOf(state.sensor).part, turned: refresh });
      if (!model) { state.three = solidChosen = false; state.flat = true; render(); return; }
      if (entering && !still) { model.glide(first); }
    }

    function render(focus, entering) {
      var engine = state.layout === "engine";
      if (engine && state.three && !(three && three.supported())) { state.three = solidChosen = false; state.flat = true; }
      var solid = engine && state.three, picture = graphPicture(data, opt, state, sensors, edges, limit);
      var notes = ['<strong>Marker strength:</strong> |value|, fixed scale across these ' + (data.summary.scope === "test" ? "engines" : "windows") +
          ' (maximum ' + limit.nodes.toFixed(3) + (walks ? ' score units' : ' cycles') + ')',
        (walks ? '<strong>Line width:</strong> net share along a connection, both ways and all layers together (maximum ' + limit.links.toFixed(3) + '). Opposing shares can cancel. ' : 'Lines show model connections; their widths do not represent importance. ') +
          'Dashed leaders locate variables on the engine. Graph lines are model relationships, not wires, airflow or damage paths.',
        'Select a marker to see what the variable measures and where it belongs. Circles mark measurement regions; rounded boxes identify shaft, calculated or system quantities.',
        'Placement is schematic, not to scale. A strong share explains the prediction; it does not locate a fault.'];
      if (solid) { notes.push('Drag the engine to turn it, or use the arrow keys; a double click returns it to its first view. Where the picture is wider than the screen, a finger scrolls it instead. The markers show while its cut side faces you.'); }
      container.innerHTML = '<figcaption><strong>Explore the engine.</strong> A schematic cutaway of the C-MAPSS engine, with this prediction’s explanation placed by component.</figcaption>' +
        '<div class="ev-controls"><div class="ev-layout" role="group" aria-label="Explanation layout">' +
        ['engine', 'graph'].map(function (mode) { return '<button type="button" class="button" data-ev-layout="' + mode + '" aria-pressed="' + String(state.layout === mode) + '">' + (mode === "engine" ? "Engine cutaway" : "Graph layout") + '</button>'; }).join("") + '</div>' +
        '<div class="ev-tools">' + (engine ? '<button type="button" class="button" data-ev-three aria-pressed="' + String(solid) + '">3D</button>' : "") + help(notes) + '</div></div>' +
        (walks && data.top_walks && data.top_walks.length ? '<label class="ev-walk-picker">Highlight a saved walk <select data-ev-walk><option value="-1">No walk selected</option>' +
          data.top_walks.map(function (w, i) { return '<option value="' + i + '"' + (state.walk === i ? " selected" : "") + '>' + esc(w.walk.split(" -> ").join(" → ")) + '</option>'; }).join("") + '</select></label>' : "") +
        (solid ? '<div class="ev-scroll"><div class="ev-stage" tabindex="0" role="group" aria-label="Three-dimensional engine. The arrow keys turn it; Home returns it to its first view."><div class="ev-over">' + picture + '</div></div></div>' :
          '<div class="ev-scroll" tabindex="0" aria-label="Engine diagram; scroll horizontally on narrow screens">' + picture + '</div>') +
        '<div class="pg-legend"><span><i style="background:var(--fig-accent)"></i>positive share</span><span><i style="background:var(--fig-warn)"></i>negative share</span></div>' +
        (engine && state.flat && !solid ? '<p class="pg-faint" role="status">This browser cannot draw the 3D engine, so the flat drawing is shown.</p>' : '') +
        (!walks && opt.edges === null ? '<p class="pg-faint">The saved network’s graph could not be read. Sensor locations are shown without connections.</p>' : '') +
        '<div class="ev-details" aria-live="polite">' + selection(data, opt, state, sensors, edges) + '</div>';
      if (solid) { stage(entering); }
      if (focus) {
        var next = container.querySelector(focus), box = container.querySelector(".ev-stage");
        if (next) { next.focus({ preventScroll: true }); }
        // A marker that is turned out of sight cannot take the keyboard, so the stage takes it and the arrow keys go on turning the model.
        if (box && host.document.activeElement !== next) { box.focus({ preventScroll: true }); }
      }
    }
    container.onclick = function (event) {
      var sensor = event.target.closest("[data-ev-sensor]"), mode = event.target.closest("[data-ev-layout]"), solid = event.target.closest("[data-ev-three]");
      if (sensor) { state.sensor = state.sensor === sensor.dataset.evSensor ? null : sensor.dataset.evSensor; state.walk = -1; render('[data-ev-sensor="' + sensor.dataset.evSensor + '"]'); }
      else if (mode) { state.layout = mode.dataset.evLayout; render('[data-ev-layout="' + state.layout + '"]'); }
      else if (solid) { state.three = solidChosen = !state.three; state.flat = false; render("[data-ev-three]", state.three); }
    };
    container.onchange = function (event) {
      if (event.target.hasAttribute("data-ev-walk")) { state.walk = Number(event.target.value); state.sensor = null; render("[data-ev-walk]"); }
    };
    container.onkeydown = function (event) {
      var sensor = event.target.closest("[data-ev-sensor]");
      if (sensor && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); sensor.dispatchEvent(new MouseEvent("click", { bubbles: true })); }
      // A selected marker is let go by choosing it again, or with Escape from anywhere in the panel but the notes, which Escape closes.
      else if (event.key === "Escape" && state.sensor && !event.target.closest(".pg-info")) { var held = state.sensor; state.sensor = null; render('[data-ev-sensor="' + held + '"]'); }
    };
    render();
    return { update: function (index) {
      opt.index = index;
      // Over the 3D engine only the markers are drawn again: the model under them stays as it is turned. The page also
      // calls this when the tab that holds the panel is chosen, and a model put there while the tab was out of sight is drawn then.
      var over = state.three && container.querySelector(".ev-over");
      (over || container.querySelector(".ev-scroll")).innerHTML = graphPicture(data, opt, state, sensors, edges, limit);
      if (over && refresh) { refresh(); model.fit(); }
      container.querySelector(".ev-details").innerHTML = selection(data, opt, state, sensors, edges);
    } };
  }

  // dataset: "ncmapss" for N-CMAPSS's 18 inputs (A-47); anything else gives the paper's fourteen, as before.
  function mountGuide(container, dataset) {
    var selected = null, ncmapss = dataset === "ncmapss", table = ncmapss ? ncmapssLocations : locations;
    function render() {
      var out = '<figcaption>Select a variable to see what it measures. ' + (ncmapss ? 'The 14 measured sensors and 4 flight conditions N-CMAPSS gives the network; the drawing is the one used for C-MAPSS.' : 'This is the same schematic used in Explain predictions, without explanation scores.') + '</figcaption><div class="ev-scroll" tabindex="0" aria-label="Engine and sensor locations; scroll horizontally"><svg viewBox="' + BOX + '" class="ev-drawing" role="group" aria-label="Engine sensor guide">' + cutaway(selected && table[selected].part) + (ncmapss ? names(false) : names(true)) +
        (ncmapss ? label(24, 92, "Flight conditions (w),", ' class="ev-group-label"') +
          label(24, 110, "not places on the engine", ' class="ev-group-label"') : "");
      Object.keys(table).forEach(function (sensor) {
        var loc = table[sensor], p = loc.at;
        out += (loc.anchor ? '<path class="ev-leader" d="M' + p[0] + ' ' + p[1] + ' L' + loc.anchor[0] + ' ' + loc.anchor[1] + '"/>' +
          '<circle class="ev-anchor" cx="' + loc.anchor[0] + '" cy="' + loc.anchor[1] + '" r="3"/>' : '') +
          '<g role="button" tabindex="0" data-ev-sensor="' + sensor + '" data-sensor-tip="' + sensor + '" aria-pressed="' + (selected === sensor) + '" aria-label="' + esc(sensor + ': ' + loc.name) + '" class="ev-node' + (loc.kind === 'condition' ? ' is-condition' : '') + (selected === sensor ? ' is-selected' : '') + '">' +
          (loc.kind === 'station' ? '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="25"' : '<rect x="' + (p[0]-38) + '" y="' + (p[1]-21) + '" width="76" height="42" rx="9"') +
          ' class="ev-node-base"/><text x="' + p[0] + '" y="' + (p[1]+5) + '" class="ev-symbol">' + sensor + '</text></g>';
      });
      var item = selected && table[selected];
      container.innerHTML = out + '</svg></div><div class="ev-details" aria-live="polite"><p>' + (item ? '<strong>' + esc(selected + ': ' + item.name) + '</strong><br>' + esc(item.note) + ' ' + kinds[item.kind] + '.' : ncmapss ? 'Circles show measurement regions. Rounded boxes identify shaft or system quantities; dashed boxes are flight conditions. All 18 model inputs are shown; the 14 virtual sensors and the health parameters are not inputs.' : 'Circles show measurement regions. Rounded boxes identify shaft, calculated or system quantities. The fourteen model inputs are shown, not all raw-file columns.') + '</p></div><p class="pg-faint">Schematic locations, not exact probe coordinates or fault locations. ' + (ncmapss ? 'Stations follow the descriptions in Arias Chao et al. (2021, Tables 4 and 5). ' : 'Parts of one colour turn on one shaft, which is this project’s reading of the colours in Saxena et al. (2008, Fig. 1): <a href="#/doc/docs/resources/cmapss.md#the-engine-and-its-flow-path">how that figure is read</a>. ') + '<a href="#/entry/A-31">Placement choices and sources</a></p>';
    }
    container.onclick = function (event) {
      var marker = event.target.closest('[data-ev-sensor]');
      if (!marker) { return; }
      var name = marker.dataset.evSensor;
      selected = selected === name ? null : name;
      render();
      container.querySelector('[data-ev-sensor="' + name + '"]').focus({ preventScroll: true });
    };
    container.onkeydown = function (event) {
      if (event.target.closest('[data-ev-sensor]') && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault(); event.target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
      }
    };
    render();
  }

  // One tooltip for every place a sensor's name is drawn, on any page: the
  // name, what it stands for, and a second line when the element gives one
  // (data-tip-note). It follows the pointer onto an element marked
  // data-sensor-tip and the keyboard onto one that can hold the focus.
  function sensorTips(doc) {
    var tip = null, shown = null;
    function hide() {
      if (tip) { tip.hidden = true; }
      shown = null;
    }
    // Above the name and centred on it; below when there is no room above,
    // and never past either edge of the window. Something much larger than
    // a name, a ribbon across a whole chart, is followed at the pointer.
    function place(target, event) {
      var box = target.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      if (event && event.clientX !== undefined && (box.width > 160 || box.height > 80)) {
        box = { left: event.clientX, width: 0, top: event.clientY - 6, bottom: event.clientY + 14 };
      }
      var left = Math.max(8, Math.min(doc.documentElement.clientWidth - w - 8, box.left + box.width / 2 - w / 2));
      var top = box.top - h - 8;
      if (top < 8) { top = box.bottom + 8; }
      tip.style.left = Math.round(left) + "px";
      tip.style.top = Math.round(top) + "px";
    }
    function show(target, event) {
      var s = target.getAttribute("data-sensor-tip"), loc = locationOf(s), note = target.getAttribute("data-tip-note");
      if (!loc) { hide(); return; }
      if (!tip) {
        tip = doc.createElement("div");
        tip.className = "sensor-tip";
        tip.setAttribute("role", "tooltip");
        doc.body.appendChild(tip);
      }
      tip.innerHTML = "<strong>" + esc(s) + "</strong><span>" + esc(loc.name) + "</span>" + (note ? "<small>" + esc(note) + "</small>" : "");
      tip.hidden = false;
      place(target, event);
      shown = target;
    }
    function marked(event) { return event.target && event.target.closest ? event.target.closest("[data-sensor-tip]") : null; }
    doc.addEventListener("pointerover", function (event) {
      var target = marked(event);
      if (!target) { hide(); } else if (target !== shown || tip.hidden) { show(target, event); }
    });
    doc.addEventListener("pointermove", function (event) {
      if (shown && tip && !tip.hidden && marked(event) === shown) { place(shown, event); }
    });
    doc.addEventListener("pointerdown", function (event) { if (!marked(event)) { hide(); } });
    doc.addEventListener("focusin", function (event) { var target = marked(event); if (target) { show(target); } });
    doc.addEventListener("focusout", hide);
    doc.addEventListener("scroll", hide, true);
    doc.addEventListener("keydown", function (event) { if (event.key === "Escape") { hide(); } });
  }
  if (host.document && host.document.addEventListener) { sensorTips(host.document); }

  host.ThesisEngineView = { mount: mount, mountGuide: mountGuide, locations: locations, ncmapssLocations: ncmapssLocations, edgesFor: edgesFor, walkSteps: walkSteps, walkPairs: walkPairs, peaks: peaks, graphPicture: graphPicture, turning: turning, fades: FADES, namesShow: namesShow, machine: machine };
})(typeof window === "undefined" ? module.exports : window);
