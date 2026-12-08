/* A battery cell's charge curve, the explanation of one prediction under it, and what the simulation really did to
   the cell. Sources and choices are in the folder README. */
(function (host) {
  "use strict";

  // The causes the simulation imposes (A-58), in the order the server lists them.
  var CAUSES = {
    lithium: { name: "Lost lithium", short: "lithium", colour: "var(--fig-lpc)" },
    positive: { name: "Lost positive electrode", short: "positive electrode", colour: "var(--fig-lpt)" },
    negative: { name: "Lost negative electrode", short: "negative electrode", colour: "var(--fig-core)" }
  };
  var W = 1160, LEFT = 64, RIGHT = 1140, TOP = 34, BASE = 232, NODE = 330, FIRST_V = 3.30;

  function esc(value) { return String(value).replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); }
  function number(value) { return typeof value === "number" && isFinite(value); }
  function signed(value, places) { return number(value) ? (value > 0 ? "+" : value < 0 ? "−" : "") + Math.abs(value).toFixed(places) : "—"; }
  function whole(value) { return Math.round(value).toLocaleString("en-US").replace(/,/g, " "); }
  function volts(range) { return range.low.toFixed(2) + "–" + range.high.toFixed(2) + " V"; }

  // The place of every range when the ranges are put in order of size, largest first: {symbol: 1, 2, ...}.
  function places(values) {
    var order = Object.keys(values).sort(function (a, b) { return values[b] - values[a]; }), out = {};
    order.forEach(function (s, i) { out[s] = i + 1; });
    return out;
  }

  // Spearman's rank correlation of two sets of values over the same ranges: 1 the same order, 0 unrelated, -1 reversed.
  function agreement(a, b) {
    var x = places(a), y = places(b), keys = Object.keys(x), n = keys.length;
    var d = keys.reduce(function (sum, s) { return sum + Math.pow(x[s] - y[s], 2); }, 0);
    return 1 - 6 * d / (n * (n * n - 1));
  }

  // The size of the network's value for every range at one stored window.
  function sizes(row, symbols, walks) {
    var out = {};
    symbols.forEach(function (s) { out[s] = Math.abs(Number(row[(walks ? "start_" : "") + s]) || 0); });
    return out;
  }

  // How far one cause moved every range since the cell was fresh, in spreads of the training cells.
  function moved(truth, at, cause) {
    var k = truth.causes.indexOf(cause), out = {};
    truth.ranges.forEach(function (r, i) { out[r.symbol] = Math.abs(truth.rows[at].shifts[i][k]) / truth.spread[r.symbol]; });
    return out;
  }

  // For the test cells whose life one cause clearly ended, at each cell's last stored window: how the network ranks the
  // ranges on average, and how well that order agrees with the order each cause is expected to give (A-58).
  function byCause(data, symbols) {
    var truth = data.cells, walks = data.summary.method === "walks", last = {};
    data.values.forEach(function (row, i) {
      if (last[row.unit] === undefined || data.values[last[row.unit]].end_cycle < row.end_cycle) { last[row.unit] = i; }
    });
    return truth.causes.map(function (cause) {
      var mean = {}, n = 0;
      symbols.forEach(function (s) { mean[s] = 0; });
      Object.keys(last).forEach(function (unit) {
        var cell = truth.cells[unit];
        if (!cell || !cell.clear || cell.cause !== cause) { return; }
        var one = sizes(data.values[last[unit]], symbols, walks);
        symbols.forEach(function (s) { mean[s] += one[s]; });
        n += 1;
      });
      symbols.forEach(function (s) { mean[s] = n ? mean[s] / n : 0; });
      return { cause: cause, cells: n, mean: mean,
        agrees: truth.causes.map(function (other) { return n ? agreement(mean, truth.expected[other]) : null; }) };
    });
  }

  function picture(data, opt, state, symbols, edges, limit) {
    var V = host.ThesisEngineView, truth = data.cells, row = data.values[opt.index], real = truth.rows[opt.index];
    var walks = data.summary.method === "walks", chosen = state.walk >= 0 && (data.top_walks || [])[state.walk];
    var steps = chosen ? V.walkSteps(chosen.walk, symbols) : [], paths = V.walkPairs(steps, edges), on = [];
    steps.forEach(function (step) { on = on.concat(step); });
    var lit = function (s) { return chosen ? on.indexOf(s) >= 0 : !state.sensor || state.sensor === s; };
    var gap = (RIGHT - LEFT) / truth.ranges.length;
    var nodeX = function (i) { return LEFT + gap * (i + 0.5); };
    var lastV = truth.ranges[truth.ranges.length - 1].high;
    var x = function (v) { return LEFT + (Math.max(v, FIRST_V) - FIRST_V) / (lastV - FIRST_V) * (RIGHT - LEFT); };
    var top = Math.max.apply(null, truth.fresh.concat(real ? real.curve : [])) || 1;
    var y = function (q) { return BASE - q / top * (BASE - TOP); };
    var outline = function (curve) {
      var d = "";
      curve.forEach(function (q, i) {
        var v = truth.from + i * truth.step;
        if (v + 1e-9 < FIRST_V) { return; }
        d += (d ? "L" : "M") + x(v).toFixed(1) + " " + y(q).toFixed(1) + "L" + x(v + truth.step).toFixed(1) + " " + y(q).toFixed(1);
      });
      return d;
    };
    var fill = function (v) { return v >= 0 ? "var(--fig-accent)" : "var(--fig-warn)"; };
    var strength = function (v) { return number(v) ? Math.abs(v) / (limit.nodes || 1) : 0; };
    var out = '<svg viewBox="0 0 ' + W + ' 590" class="ev-drawing cv-drawing" role="group" aria-label="Charge curve of the cell with the explanation of its 14 voltage ranges">';

    // The charge curve, its 14 ranges shaded by the network's value, and a leader from each range to its node.
    out += '<text x="' + LEFT + '" y="20" class="cv-title">Charge stored per 10 mV during a slow charge</text>';
    truth.ranges.forEach(function (r, i) {
      var v = row[(walks ? "start_" : "") + r.symbol], a = x(r.low), b = x(r.high), active = lit(r.symbol);
      out += '<rect x="' + a.toFixed(1) + '" y="' + TOP + '" width="' + (b - a).toFixed(1) + '" height="' + (BASE - TOP) + '" fill="' + fill(v) +
        '" fill-opacity="' + (active ? 0.04 + 0.3 * strength(v) : 0.02).toFixed(3) + '"/>' +
        '<line x1="' + b.toFixed(1) + '" y1="' + TOP + '" x2="' + b.toFixed(1) + '" y2="' + BASE + '" class="cv-border"/>' +
        '<path class="ev-leader" opacity="' + (active ? 0.8 : 0.2) + '" d="M' + ((a + b) / 2).toFixed(1) + " " + BASE + " L" + nodeX(i).toFixed(1) + " " + (NODE - 26) + '"/>';
    });
    out += '<path d="' + outline(truth.fresh) + '" class="cv-fresh"/>' + (real ? '<path d="' + outline(real.curve) + '" class="cv-now"/>' : "") +
      '<line x1="' + LEFT + '" y1="' + BASE + '" x2="' + RIGHT + '" y2="' + BASE + '" class="cv-axis"/>';
    [3.4, 3.6, 3.8, 4.0, 4.2].forEach(function (v) { out += '<text x="' + x(v).toFixed(1) + '" y="' + (TOP + 14) + '" class="cv-tick">' + v.toFixed(1) + " V</text>"; });

    // The graph: neighbours are joined by straight lines, any other pair by an arc under the nodes.
    edges.slice().sort(function (a, b) { return Math.abs(link(row, a)) - Math.abs(link(row, b)); }).forEach(function (e) {
      var i = symbols.indexOf(e[0]), j = symbols.indexOf(e[1]), v = link(row, e), a = nodeX(i), b = nodeX(j);
      var active = chosen ? paths.indexOf(e) >= 0 : !state.sensor || e.indexOf(state.sensor) >= 0;
      var d = Math.abs(i - j) === 1 ? "M" + a + " " + NODE + "L" + b + " " + NODE
        : "M" + a + " " + NODE + "Q" + (a + b) / 2 + " " + (NODE + 14 + 11 * Math.abs(i - j)) + " " + b + " " + NODE;
      out += '<g class="ev-edge" opacity="' + (active ? 0.85 : 0.12) + '"><title>' + esc(e.join(" ↔ ") + (walks ? ": " + signed(v, 3) + " of the score" : ": connected in the graph")) +
        '</title><path d="' + d + '" fill="none" stroke="' + (walks ? fill(v) : "var(--fig-axis)") + '" stroke-width="' +
        (walks ? 1.2 + 9 * Math.abs(v) / (limit.links || 1) : 1.8).toFixed(2) + '"/></g>';
    });
    truth.ranges.forEach(function (r, i) {
      var s = r.symbol, v = row[(walks ? "start_" : "") + s], cx = nodeX(i).toFixed(1), words = volts(r) + ": " + signed(v, walks ? 3 : 1) + (walks ? " of the score" : " cycles");
      out += '<g role="button" tabindex="0" data-cv-range="' + s + '" aria-label="' + esc(words) + '" aria-pressed="' + String(state.sensor === s) + '" class="ev-node' +
        (state.sensor === s ? " is-selected" : "") + (lit(s) ? "" : " is-quiet") + '"><title>' + esc(words) + '</title><circle cx="' + cx + '" cy="' + NODE + '" r="26" class="ev-node-base"/><circle cx="' + cx + '" cy="' + NODE +
        '" r="26" fill="' + fill(v) + '" fill-opacity="' + (0.08 + 0.82 * strength(v)).toFixed(3) + '" class="ev-node-value"/><text x="' + cx + '" y="' + (NODE + 5) + '" class="ev-symbol">' +
        r.low.toFixed(2) + '</text><text x="' + cx + '" y="' + (NODE + 46) + '" class="ev-value">' + esc(signed(v, walks ? 2 : 0)) + "</text></g>";
    });

    // What the simulation did: the charge each cause moved into (up) or out of (down) every range since the cell was fresh.
    if (real) {
      var mid = 492, reach = 62, most = 0.5;
      real.shifts.forEach(function (one) {
        var up = 0, down = 0;
        one.forEach(function (v) { if (v > 0) { up += v; } else { down -= v; } });
        most = Math.max(most, up, down);
      });
      out += '<text x="' + LEFT + '" y="412" class="cv-title">What the simulation did: charge each loss moved in (up) or out (down), in % of the fresh capacity</text>';
      real.shifts.forEach(function (one, i) {
        var up = mid, down = mid, total = one.reduce(function (a, b) { return a + b; }, 0);
        one.forEach(function (v, k) {
          var h = Math.abs(v) / most * reach, at = v > 0 ? (up -= h) : down;
          if (v <= 0) { down += h; }
          out += '<rect x="' + (nodeX(i) - 17).toFixed(1) + '" y="' + at.toFixed(1) + '" width="34" height="' + h.toFixed(1) + '" fill="' + CAUSES[truth.causes[k]].colour +
            '" opacity="' + (lit(truth.ranges[i].symbol) ? 0.9 : 0.3) + '"><title>' + esc(CAUSES[truth.causes[k]].name + ": " + signed(v, 2) + " %") + "</title></rect>";
        });
        out += '<text x="' + nodeX(i).toFixed(1) + '" y="578" class="ev-value">' + esc(signed(total, 1)) + "</text>";
      });
      out += '<line x1="' + LEFT + '" y1="' + mid + '" x2="' + RIGHT + '" y2="' + mid + '" class="cv-axis"/>';
    }
    return out + "</svg>";
  }

  function link(row, e) { return (Number(row["link_" + e[0] + "_" + e[1]]) || 0) + (Number(row["link_" + e[1] + "_" + e[0]]) || 0); }

  // What really ended the chosen cell's life, and the network's order of the ranges beside the order physics gives.
  var NO_RECORD = '<p class="pg-faint">The simulation’s own record of this cell was not found, so nothing is set beside the explanation.</p>';
  function ending(truth, row, real, cell) {
    var most = Math.max.apply(null, cell.gains.concat([1]));
    return '<div class="cv-truth"><div><h4>What really ended this cell’s life</h4><p><strong>' + CAUSES[cell.cause].name + (cell.clear ? "." : ", but not by a clear margin.") +
      "</strong> The bars show how many cycles longer the cell would live with one loss switched off in the simulation. It lived " + whole(cell.life) + " cycles.</p><dl class=\"cv-gains\">" +
      truth.causes.map(function (c, k) {
        var gain = cell.gains[k];
        return "<div><dt>" + CAUSES[c].name + '</dt><dd><i style="width:' + Math.max(1, 100 * Math.max(gain, 0) / most).toFixed(0) + "%;background:" + CAUSES[c].colour + '"></i><span>' +
          (gain > 0 ? "+" : "") + whole(gain) + "</span></dd></div>";
      }).join("") + "</dl><p class=\"pg-faint\">At cycle " + whole(row.end_cycle) + ": " + real.losses[0].toFixed(1) + "% of the lithium, " + real.losses[1].toFixed(1) + "% of the positive and " +
      real.losses[2].toFixed(1) + "% of the negative electrode lost; capacity down " + real.losses[3].toFixed(1) + "%.</p></div>";
  }
  function verdict(data, opt, state, symbols) {
    var truth = data.cells, row = data.values[opt.index], real = truth.rows[opt.index], cell = truth.cells[row.unit], walks = data.summary.method === "walks";
    if (!cell || !real) { return NO_RECORD; }
    var out = ending(truth, row, real, cell);
    var used = sizes(row, symbols, walks), physics = moved(truth, opt.index, cell.cause), a = places(used), b = places(physics);
    var order = symbols.slice().sort(function (s, t) { return a[s] - a[t]; }), shared = symbols.filter(function (s) { return a[s] <= 5 && b[s] <= 5; }).length;
    out += '<div><h4>The network’s order beside physics</h4><p>' + shared + " of the network’s top 5 ranges are among the 5 that " + CAUSES[cell.cause].short + " loss moved most in this cell. Rank agreement over all 14: <strong>" +
      signed(agreement(used, physics), 2) + '</strong>.</p><table class="cv-ranks"><thead><tr><th>Voltage range</th><th>Network</th><th>Physics</th></tr></thead><tbody>' +
      order.slice(0, state.all ? 14 : 5).map(function (s) {
        var r = truth.ranges.filter(function (one) { return one.symbol === s; })[0];
        return '<tr class="' + (a[s] <= 5 && b[s] <= 5 ? "is-shared" : "") + '"><th scope="row">' + volts(r) + "</th><td>" + a[s] + "</td><td>" + b[s] + "</td></tr>";
      }).join("") + '</tbody></table><button type="button" class="pg-link" data-cv-all>' + (state.all ? "Show the top 5" : "Show all 14") + "</button></div></div>";
    return out;
  }

  // Over all test cells: one row per true cause, the network's leading ranges, and how its order agrees with each cause's.
  function overview(data, symbols) {
    var truth = data.cells, rows = byCause(data, symbols);
    var name = function (s) { return truth.ranges.filter(function (r) { return r.symbol === s; })[0].low.toFixed(2); };
    var five = function (values) { return symbols.slice().sort(function (s, t) { return values[t] - values[s]; }).slice(0, 5).map(name).join(", "); };
    return '<section class="cv-overview"><h4>All test cells, by what really ended their life</h4><p>Averaged over the cells with a clear cause, at each cell’s last check-ups. ' +
      "Agreement runs from −1 (reversed) to +1 (same order). An explanation that follows the physics is highest in the outlined boxes.</p>" +
      '<div class="pg-data-table-wrap"><table class="pg-data-table cv-matrix"><thead><tr><th rowspan="2">True cause</th><th rowspan="2">Cells</th><th rowspan="2">Network’s top 5 (V)</th><th rowspan="2">Expected top 5 (V)</th><th colspan="3">Agreement with the order expected for</th></tr><tr>' +
      truth.causes.map(function (c) { return "<th>" + CAUSES[c].short + "</th>"; }).join("") + "</tr></thead><tbody>" + rows.map(function (r, i) {
        return '<tr><th scope="row"><i class="cv-key" style="background:' + CAUSES[r.cause].colour + '"></i>' + CAUSES[r.cause].name + "</th><td>" + r.cells + "</td><td>" + five(r.mean) + "</td><td>" +
          five(truth.expected[r.cause]) + "</td>" + r.agrees.map(function (v, k) { return "<td" + (k === i ? ' class="is-own"' : "") + ">" + (v === null ? "—" : signed(v, 2)) + "</td>"; }).join("") + "</tr>";
      }).join("") + "</tbody></table></div></section>";
  }

  function walkNote(data, state, symbols) {
    var chosen = state.walk >= 0 && (data.top_walks || [])[state.walk];
    if (!chosen) { return ""; }
    var steps = host.ThesisEngineView.walkSteps(chosen.walk, symbols);
    return '<div class="ev-walk-steps" aria-label="Selected walk by network layer">' + steps.map(function (step, i) {
      return "<div><small>" + (i ? "After graph layer " + i : "Input to graph layers") + "</small><strong>" + esc(step.map(function (s) { return /^V\d/.test(s) ? s.replace("V", "") + " V" : s; }).join(" / ")) + "</strong></div>";
    }).join('<span aria-hidden="true">→</span>') + "</div><p>Average share of the score: <strong>" + signed(chosen.mean, 3) + "</strong>; average size: <strong>" + Number(chosen.mean_abs).toFixed(3) + "</strong>, over all stored windows.</p>";
  }

  // -- the network on the three losses (A-59): one node each, joined as the plating equations join them (A-60) --------

  var LOSS = { LLI: "lithium", LAMPE: "positive", LAMNE: "negative" };
  var SPOT = { LLI: 190, LAMNE: 580, LAMPE: 970 };

  // The loss that takes the most off the prediction: the one the explanation blames.
  function blamed(row, symbols, walks) {
    return symbols.slice().sort(function (a, b) { return Number(row[(walks ? "start_" : "") + a]) - Number(row[(walks ? "start_" : "") + b]); })[0];
  }

  function lossPicture(data, opt, state, symbols, edges, limit) {
    var V = host.ThesisEngineView, truth = data.cells, row = data.values[opt.index], real = truth.rows[opt.index];
    var walks = data.summary.method === "walks", chosen = state.walk >= 0 && (data.top_walks || [])[state.walk], on = [], at = 150;
    var steps = chosen ? V.walkSteps(chosen.walk, symbols) : [], paths = V.walkPairs(steps, edges);
    steps.forEach(function (step) { on = on.concat(step); });
    var fill = function (v) { return v >= 0 ? "var(--fig-accent)" : "var(--fig-warn)"; };
    // Only a graph that joins LLI to LAMPE needs room above the nodes, for its arc.
    var above = edges.some(function (e) { return Math.abs(SPOT[e[0]] - SPOT[e[1]]) > 400; }) ? 20 : 80;
    var out = '<svg viewBox="0 ' + above + " " + W + " " + (270 - above) + '" class="ev-drawing cv-drawing" role="group" aria-label="The three losses of the cell as graph nodes, with the explanation of one prediction">';
    edges.forEach(function (e) {
      var a = SPOT[e[0]], b = SPOT[e[1]], v = link(row, e), far = Math.abs(a - b) > 400, active = !chosen || paths.indexOf(e) >= 0;
      var known = truth.links.filter(function (l) { return l.pair.indexOf(e[0]) >= 0 && l.pair.indexOf(e[1]) >= 0; })[0];
      out += '<g class="ev-edge" opacity="' + (active ? 0.9 : 0.15) + '"><title>' + esc(e.join(" ↔ ") + (walks ? ": " + signed(v, 3) + " of the score. " : ". ") + (known ? known.words : "")) + '</title><path d="M' + a + " " + at +
        (far ? "Q" + (a + b) / 2 + " " + (at - 190) + " " : "L") + b + " " + at + '" fill="none" stroke="' + (walks ? fill(v) : "var(--fig-axis)") + '" stroke-width="' + (walks ? 2 + 14 * Math.abs(v) / (limit.links || 1) : 2.5).toFixed(2) + '"/>' +
        (far ? "" : '<text x="' + (a + b) / 2 + '" y="' + (at - 22) + '" class="cv-tick">' + (e.indexOf("LLI") >= 0 ? "lithium plating" : "shifts where plating starts") + "</text>" +
        (walks ? '<text x="' + (a + b) / 2 + '" y="' + (at + 34) + '" class="ev-value">' + esc(signed(v, 2)) + "</text>" : "")) + "</g>";
    });
    symbols.forEach(function (s, i) {
      var v = row[(walks ? "start_" : "") + s], x = SPOT[s], quiet = chosen && on.indexOf(s) < 0, words = CAUSES[LOSS[s]].name + ": " + signed(v, walks ? 3 : 1) + (walks ? " of the score" : " cycles");
      out += '<g class="ev-node' + (quiet ? " is-quiet" : "") + '"><title>' + esc(words) + '</title><circle cx="' + x + '" cy="' + at + '" r="54" class="ev-node-base"/><circle cx="' + x + '" cy="' + at + '" r="54" fill="' + fill(v) + '" fill-opacity="' +
        (0.08 + 0.72 * (number(v) ? Math.abs(v) / (limit.nodes || 1) : 0)).toFixed(3) + '" class="ev-node-value"/><text x="' + x + '" y="' + (at - 2) + '" class="ev-symbol">' + s + '</text><text x="' + x + '" y="' + (at + 20) + '" class="ev-value">' +
        esc(signed(v, walks ? 2 : 0)) + '</text><text x="' + x + '" y="' + (at + 84) + '" class="cv-title" text-anchor="middle">' + CAUSES[LOSS[s]].name + "</text>" +
        (real ? '<text x="' + x + '" y="' + (at + 106) + '" class="cv-tick">' + real.losses[i].toFixed(1) + "% lost so far</text>" : "") + "</g>";
    });
    return out + "</svg>";
  }

  function lossVerdict(data, opt, symbols) {
    var truth = data.cells, row = data.values[opt.index], real = truth.rows[opt.index], cell = truth.cells[row.unit], walks = data.summary.method === "walks";
    if (!cell || !real) { return NO_RECORD; }
    var named = blamed(row, symbols, walks), right = LOSS[named] === cell.cause;
    return ending(truth, row, real, cell) + "<div><h4>What the network blames</h4><p><strong>" + CAUSES[LOSS[named]].name + ".</strong> It takes the most off this prediction, or adds the least. That is " + (right ? "" : "not ") +
      'what ended this life.</p><table class="cv-ranks"><thead><tr><th>Loss</th><th>Lost so far</th><th>' + (walks ? "Share of the score" : "Adds to the prediction") + "</th></tr></thead><tbody>" + symbols.map(function (s, i) {
        return '<tr class="' + (s === named && right ? "is-shared" : "") + '"><th scope="row">' + s + "</th><td>" + real.losses[i].toFixed(1) + "%</td><td>" + signed(Number(row[(walks ? "start_" : "") + s]), walks ? 2 : 0) + (walks ? "" : " cycles") + "</td></tr>";
      }).join("") + "</tbody></table></div></div>";
  }

  // For the test cells one cause clearly ended, at each cell's last stored window: what each node adds, and how often the blamed one is the cause.
  function lossesByCause(data, symbols) {
    var truth = data.cells, walks = data.summary.method === "walks", last = {};
    data.values.forEach(function (row) { if (!last[row.unit] || last[row.unit].end_cycle < row.end_cycle) { last[row.unit] = row; } });
    return truth.causes.map(function (cause) {
      var rows = Object.keys(last).filter(function (u) { var c = truth.cells[u]; return c && c.clear && c.cause === cause; }).map(function (u) { return last[u]; });
      return { cause: cause, cells: rows.length, right: rows.filter(function (r) { return LOSS[blamed(r, symbols, walks)] === cause; }).length,
        mean: symbols.map(function (s) { return rows.length ? rows.reduce(function (t, r) { return t + Number(r[(walks ? "start_" : "") + s]); }, 0) / rows.length : null; }) };
    });
  }

  function lossOverview(data, symbols) {
    var walks = data.summary.method === "walks";
    return '<section class="cv-overview"><h4>All test cells, by what really ended their life</h4><p>Averaged over the cells with a clear cause, at each cell’s last check-ups. An explanation that follows the physics is lowest in the outlined boxes. Naming a cause at random is right for 33%. A shrinking negative electrode ends a life mostly through lithium that plates onto it, and LLI counts that lithium.</p>' +
      '<div class="pg-data-table-wrap"><table class="pg-data-table cv-matrix"><thead><tr><th rowspan="2">True cause</th><th rowspan="2">Cells</th><th colspan="3">' + (walks ? "Average share of the score" : "Average effect on the prediction, in cycles") + '</th><th rowspan="2">Right cause blamed</th></tr><tr>' +
      symbols.map(function (s) { return "<th>" + s + "</th>"; }).join("") + "</tr></thead><tbody>" + lossesByCause(data, symbols).map(function (r) {
        return '<tr><th scope="row"><i class="cv-key" style="background:' + CAUSES[r.cause].colour + '"></i>' + CAUSES[r.cause].name + "</th><td>" + r.cells + "</td>" + r.mean.map(function (v, k) {
          return "<td" + (LOSS[symbols[k]] === r.cause ? ' class="is-own"' : "") + ">" + (v === null ? "—" : signed(v, walks ? 2 : 0)) + "</td>";
        }).join("") + "<td>" + (r.cells ? Math.round(100 * r.right / r.cells) + "%" : "—") + "</td></tr>";
      }).join("") + "</tbody></table></div></section>";
  }

  function mountLosses(container, data, opt, state) {
    var V = host.ThesisEngineView, walks = data.summary.method === "walks", symbols = data.cells.nodes;
    var edges = V.edgesFor(data, symbols, opt.edges), limit = V.peaks(data, symbols, edges);
    if (state.walk === undefined) { state.walk = -1; }
    function render(focus) {
      container.innerHTML = "<figcaption><strong>The cell’s three losses as the network’s graph.</strong> Each loss has its own LSTM and is one node, coloured by " +
        (walks ? "the share of the score that starts in it; line width is the share passing along a connection." : "how many cycles it added to or took from the prediction.") + "</figcaption>" +
        (walks && (data.top_walks || []).length ? '<label class="ev-walk-picker">Highlight a walk <select data-cv-walk><option value="-1">No walk selected</option>' + data.top_walks.map(function (w, i) {
          return '<option value="' + i + '"' + (state.walk === i ? " selected" : "") + ">" + esc((i + 1) + ". " + w.walk.split(" -> ").join(" → ")) + "</option>";
        }).join("") + "</select></label>" : "") +
        '<div class="ev-scroll" tabindex="0" aria-label="Graph of the three losses; scroll horizontally on narrow screens">' + lossPicture(data, opt, state, symbols, edges, limit) + "</div>" +
        '<div class="pg-legend"><span><i style="background:var(--fig-accent)"></i>raises the prediction</span><span><i style="background:var(--fig-warn)"></i>lowers it</span></div>' +
        '<div data-cv-walk-note>' + walkNote(data, state, symbols) + "</div><div data-cv-verdict>" + lossVerdict(data, opt, symbols) + "</div>" + (data.summary.scope === "test" ? lossOverview(data, symbols) : "");
      if (focus) { var next = container.querySelector(focus); if (next) { next.focus({ preventScroll: true }); } }
    }
    container.onclick = container.onkeydown = null;
    container.onchange = function (event) { if (event.target.hasAttribute("data-cv-walk")) { state.walk = Number(event.target.value); render("[data-cv-walk]"); } };
    render();
    return { update: function (index) {
      opt.index = index;
      container.querySelector(".ev-scroll").innerHTML = lossPicture(data, opt, state, symbols, edges, limit);
      container.querySelector("[data-cv-verdict]").innerHTML = lossVerdict(data, opt, symbols);
    } };
  }

  function mount(container, data, opt, state) {
    if (data.cells && data.cells.nodes) { return mountLosses(container, data, opt, state); }
    var V = host.ThesisEngineView, walks = data.summary.method === "walks";
    if (!data.cells) {
      container.innerHTML = '<p class="pg-faint">The battery tables in data/processed/battery/ are missing, so the cell cannot be drawn.</p>';
      return { update: function () {} };
    }
    var symbols = data.cells.ranges.map(function (r) { return r.symbol; });
    var edges = V.edgesFor(data, symbols, opt.edges), limit = V.peaks(data, symbols, edges);
    if (state.walk === undefined) { state.walk = -1; }
    if (symbols.indexOf(state.sensor) < 0) { state.sensor = null; }
    function render(focus) {
      container.innerHTML = "<figcaption><strong>The cell, the network and the physics.</strong> Top: the charge curve, fresh and now. Middle: the 14 voltage ranges as the network’s graph nodes, coloured by " +
        (walks ? "the share of the score that starts in them; line width is the share passing along a connection." : "how many cycles each added to or took from the prediction.") + " Bottom: what each loss really did.</figcaption>" +
        (walks && (data.top_walks || []).length ? '<label class="ev-walk-picker">Highlight a walk <select data-cv-walk><option value="-1">No walk selected</option>' + data.top_walks.map(function (w, i) {
          return '<option value="' + i + '"' + (state.walk === i ? " selected" : "") + ">" + esc((i + 1) + ". " + w.walk.replace(/V(?=\d)/g, "").split(" -> ").join(" → ")) + "</option>";
        }).join("") + "</select></label>" : "") +
        '<div class="ev-scroll" tabindex="0" aria-label="Cell diagram; scroll horizontally on narrow screens">' + picture(data, opt, state, symbols, edges, limit) + "</div>" +
        '<div class="pg-legend"><span><i class="cv-line cv-line--fresh"></i>fresh cell</span><span><i class="cv-line"></i>this check-up</span><span><i style="background:var(--fig-accent)"></i>raises the prediction</span><span><i style="background:var(--fig-warn)"></i>lowers it</span>' +
        data.cells.causes.map(function (c) { return '<span><i style="background:' + CAUSES[c].colour + ';border-radius:2px"></i>' + CAUSES[c].name.toLowerCase() + "</span>"; }).join("") + "</div>" +
        '<div data-cv-walk-note>' + walkNote(data, state, symbols) + "</div><div data-cv-verdict>" + verdict(data, opt, state, symbols) + "</div>" +
        (data.summary.scope === "test" ? overview(data, symbols) : "");
      if (focus) { var next = container.querySelector(focus); if (next) { next.focus({ preventScroll: true }); } }
    }
    container.onclick = function (event) {
      var range = event.target.closest("[data-cv-range]");
      if (range) { var s = range.getAttribute("data-cv-range"); state.sensor = state.sensor === s ? null : s; state.walk = -1; render('[data-cv-range="' + s + '"]'); }
      else if (event.target.closest("[data-cv-all]")) { state.all = !state.all; render("[data-cv-all]"); }
    };
    container.onchange = function (event) {
      if (event.target.hasAttribute("data-cv-walk")) { state.walk = Number(event.target.value); state.sensor = null; render("[data-cv-walk]"); }
    };
    container.onkeydown = function (event) {
      var range = event.target.closest("[data-cv-range]");
      if (range && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); range.dispatchEvent(new MouseEvent("click", { bubbles: true })); }
    };
    render();
    return { update: function (index) {
      opt.index = index;
      container.querySelector(".ev-scroll").innerHTML = picture(data, opt, state, symbols, edges, limit);
      container.querySelector("[data-cv-verdict]").innerHTML = verdict(data, opt, state, symbols);
    } };
  }

  // The playground's sentences are written for engines and their sensors. On a battery run the same words are exchanged
  // in the page's text, so that no sentence is kept twice; a remaining life stays in cycles.
  var WORDS = [[/\btest engines\b/g, "test cells"], [/\bengine's\b/g, "cell's"], [/\bengines\b/g, "cells"], [/\bengine\b/g, "cell"], [/\bEngines\b/g, "Cells"], [/\bEngine\b/g, "Cell"],
    [/\bfourteen sensors\b/g, "fourteen voltage ranges"], [/\bsensors\b/g, "voltage ranges"], [/\bsensor\b/g, "voltage range"], [/\bSensors\b/g, "Voltage ranges"], [/\bSensor\b/g, "Voltage range"]];
  var LOSS_WORDS = WORDS.slice(0, 6).concat([[/\bfourteen sensors\b/g, "three losses"], [/\bsensors\b/g, "losses"], [/\bsensor\b/g, "loss"], [/\bSensors\b/g, "Losses"], [/\bSensor\b/g, "Loss"]]);
  function reword(text, losses) { return (losses ? LOSS_WORDS : WORDS).reduce(function (t, pair) { return t.replace(pair[0], pair[1]); }, text); }
  // ``losses``: the run's nodes are the cell's three losses and not voltage ranges.
  function inCellWords(root, losses) {
    if (!root) { return; }
    var walker = host.document.createTreeWalker(root, 4), node;
    while ((node = walker.nextNode())) {
      if (/engine|sensor/i.test(node.nodeValue)) { node.nodeValue = reword(node.nodeValue, losses); }
    }
    Array.prototype.forEach.call(root.querySelectorAll("[aria-label], [title]"), function (element) {
      ["aria-label", "title"].forEach(function (name) {
        var text = element.getAttribute(name);
        if (text && /engine|sensor/i.test(text)) { element.setAttribute(name, reword(text, losses)); }
      });
    });
  }

  host.ThesisCellView = { mount: mount, inCellWords: inCellWords, reword: reword, agreement: agreement, places: places, byCause: byCause, lossesByCause: lossesByCause };
})(typeof window === "undefined" ? module.exports : window);
