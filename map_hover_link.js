// Moves a marker along the route map while the cursor moves along any time-series chart.
//
// Mounted by MapHoverLink (streamlit_app.py) as an st.components.v2 component, which runs in the app
// page itself (no iframe), so it can reach the Plotly charts Streamlit has drawn.
//   * charts are recognised by layout.meta.ride_link: "series" (time/distance/clock x axis) or "map"
//   * data = {mode, x, lat, lon, east_m, north_m}: the route, with x on the charts' x axis
//     (minutes, km, or UTC epoch ms for the clock axis), sorted
//   * tile map: MapLibre's map.project([lon, lat]); tile-free map: the x/y axes' l2p, with
//     layout.meta.xy_unit_m (1 for metres, 1000 for km) to convert east/north metres
//
// It also keeps each chart's zoom: Streamlit mounts a brand-new chart whenever the figure changes (e.g. a
// new CdA), so Plotly's uirevision can't help. Charts with layout.meta.zoom_id have their x range saved on
// every zoom/pan; a redrawn chart with the same zoom_id gets that x range back, with each y axis fitted
// to the data now visible. Double-click (autorange) forgets it. Python changes the id for a new region.
//
// Charts with layout.meta.full_on_dblclick send a "full_ride" trigger to Python on double-click, which
// resets the selected region to the whole ride. Apart from that, nothing is sent back to Python.

export default function (component) {
  const S = (window.__rideMapLink = window.__rideMapLink || { bound: new WeakSet(), timer: null });
  S.zoom = S.zoom || {};                                      // zoom_id → {xaxis: [lo, hi], xaxis2: …}
  S.zoomBound = S.zoomBound || new WeakSet();
  S.data = component.data;
  S.trigger = component.setTriggerValue;                     // latest mount's, used by the handlers below

  const plots = () => Array.from(document.querySelectorAll(".js-plotly-plot"));
  const role = (gd) => gd.layout && gd.layout.meta && gd.layout.meta.ride_link;

  // ---------------------------------------------------------------- route lookup
  function toNumber(x) {
    if (typeof x === "number") return x;
    if (S.data && S.data.mode === "clock") {                 // "2025-12-05 16:04:31.5" (UTC wall time)
      const s = String(x).replace(" ", "T");
      return Date.parse(/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z");
    }
    return Number(x);
  }

  function positionAt(xv) {
    const d = S.data;
    if (!d || !d.x || d.x.length < 2 || !isFinite(xv)) return null;
    const xs = d.x;
    if (xv < xs[0] || xv > xs[xs.length - 1]) return null;
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {                                     // binary search: xs[lo] <= xv <= xs[hi]
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= xv) lo = mid; else hi = mid;
    }
    const f = xs[hi] > xs[lo] ? (xv - xs[lo]) / (xs[hi] - xs[lo]) : 0;
    const lerp = (a) => a[lo] + f * (a[hi] - a[lo]);
    return { lat: lerp(d.lat), lon: lerp(d.lon), east: lerp(d.east_m), north: lerp(d.north_m) };
  }

  // ---------------------------------------------------------------- marker
  function marker(container) {
    let el = S.marker;
    if (!el) {
      el = document.createElement("div");
      el.className = "ride-map-hover-marker";
      Object.assign(el.style, {
        position: "absolute", width: "16px", height: "16px", margin: "-8px 0 0 -8px",
        borderRadius: "50%", background: "#ffffff", border: "4px solid #111111",
        boxShadow: "0 0 0 2px rgba(255,255,255,0.9), 0 1px 4px rgba(0,0,0,0.5)",
        pointerEvents: "none", zIndex: 1000, display: "none", boxSizing: "border-box",
      });
      S.marker = el;
    }
    if (el.parentNode !== container) container.appendChild(el);
    return el;
  }

  function hide() {
    if (S.marker) S.marker.style.display = "none";
  }

  function show(ev) {
    const pt = ev && ev.points && ev.points[0];
    const pos = pt ? positionAt(toNumber(pt.x)) : null;
    const gd = plots().find((g) => role(g) === "map");
    if (!pos || !gd || !gd._fullLayout) return hide();
    const fl = gd._fullLayout;
    let container, px, py, w, h;
    const sub = fl.map && fl.map._subplot;
    if (sub && sub.map && typeof sub.map.project === "function") {   // tile map (MapLibre)
      container = sub.map.getContainer();
      const p = sub.map.project([pos.lon, pos.lat]);
      px = p.x; py = p.y; w = container.clientWidth; h = container.clientHeight;
      if (getComputedStyle(container).position === "static") container.style.position = "relative";
    } else if (fl.xaxis && fl.yaxis && fl.xaxis.l2p) {                // tile-free map (metres / km)
      const k = (gd.layout.meta && gd.layout.meta.xy_unit_m) || 1;
      const xa = fl.xaxis, ya = fl.yaxis;
      container = gd.querySelector(".svg-container") || gd;
      const lx = xa.l2p(pos.east / k), ly = ya.l2p(pos.north / k);
      if (lx < 0 || lx > xa._length || ly < 0 || ly > ya._length) return hide();
      px = xa._offset + lx; py = ya._offset + ly; w = Infinity; h = Infinity;
    } else {
      return hide();
    }
    if (!(px >= 0 && py >= 0 && px <= w && py <= h)) return hide();
    const el = marker(container);
    el.style.left = px + "px";
    el.style.top = py + "px";
    el.style.display = "block";
  }

  // ---------------------------------------------------------------- keep zoom across redraws
  const zoomId = (gd) => gd.layout && gd.layout.meta && gd.layout.meta.zoom_id;
  const axisName = (id) => (id[0] === "x" ? "xaxis" : "yaxis") + id.slice(1);   // "x2" → "xaxis2"

  function onRelayout(gd, ev) {
    const id = zoomId(gd);
    if (!id || !ev || gd.__rideRestoring) return;
    const keys = Object.keys(ev);
    if (keys.some((k) => /^xaxis\d*\.autorange$/.test(k) && ev[k])) { delete S.zoom[id]; return; }
    if (!keys.some((k) => /^xaxis\d*\.range/.test(k))) return;          // y-only zoom, legend clicks, …
    const fl = gd._fullLayout, xs = {};
    for (const name of Object.keys(fl)) {
      if (/^xaxis\d*$/.test(name) && fl[name] && fl[name].range) xs[name] = fl[name].range.slice();
    }
    S.zoom[id] = xs;
  }

  function fitY(gd, xs) {
    // y range of every y axis from the points inside the restored x range (Plotly's autorange would use all)
    const fl = gd._fullLayout, ext = {};
    (gd._fullData || []).forEach((fd, i) => {
      const cd = gd.calcdata && gd.calcdata[i];
      if (fd.visible !== true || !cd || !fd.xaxis || !fd.yaxis) return;
      const xn = axisName(fd.xaxis), yn = axisName(fd.yaxis), xa = fl[xn];
      if (!xs[xn] || !xa) return;
      const lo = xa.r2l(xs[xn][0]), hi = xa.r2l(xs[xn][1]);
      const e = (ext[yn] = ext[yn] || [Infinity, -Infinity]);
      for (const pt of cd) {
        if (pt.x >= Math.min(lo, hi) && pt.x <= Math.max(lo, hi) && isFinite(pt.y)) {
          if (pt.y < e[0]) e[0] = pt.y;
          if (pt.y > e[1]) e[1] = pt.y;
        }
      }
      if (fd.fill === "tozeroy") { e[0] = Math.min(e[0], 0); e[1] = Math.max(e[1], 0); }
    });
    const upd = {};
    for (const [yn, e] of Object.entries(ext)) {
      const ya = fl[yn];
      if (!ya || ya.type !== "linear" || !(e[1] >= e[0])) continue;
      let [a, b] = e;
      if (ya.rangemode === "tozero") { a = Math.min(a, 0); b = Math.max(b, 0); }
      const pad = b > a ? 0.05 * (b - a) : 1;
      upd[yn + ".range"] = [ya.rangemode === "tozero" && a === 0 ? 0 : a - pad, b + pad];
    }
    return upd;
  }

  function restoreZoom(gd) {
    const xs = S.zoom[zoomId(gd)];
    if (!xs || !window.Plotly || !window.Plotly.relayout) return;
    const upd = {};
    for (const [name, r] of Object.entries(xs)) if (gd._fullLayout[name]) upd[name + ".range"] = r.slice();
    Object.assign(upd, fitY(gd, xs));
    gd.__rideRestoring = true;
    Promise.resolve(window.Plotly.relayout(gd, upd)).catch(() => {}).finally(() => { gd.__rideRestoring = false; });
  }

  // ---------------------------------------------------------------- bind charts (they are redrawn on reruns)
  function bind() {
    for (const gd of plots()) {
      if (zoomId(gd) && !S.zoomBound.has(gd) && typeof gd.on === "function" && gd._fullLayout && gd.calcdata) {
        S.zoomBound.add(gd);
        gd.on("plotly_relayout", (ev) => { try { onRelayout(gd, ev); } catch (e) { /* display only */ } });
        try { restoreZoom(gd); } catch (e) { /* display only */ }
      }
      if (gd.layout && gd.layout.meta && gd.layout.meta.full_on_dblclick && !gd.__rideDbl && typeof gd.on === "function") {
        gd.__rideDbl = true;
        // in select mode Plotly reports a double-click as plotly_deselect, in zoom mode as plotly_doubleclick
        const full = () => {
          const now = Date.now();
          if (S.trigger && now - (S.lastFull || 0) > 600) { S.lastFull = now; S.trigger("full_ride", now); }
        };
        gd.on("plotly_doubleclick", full);
        gd.on("plotly_deselect", full);
      }
      if (role(gd) !== "series" || S.bound.has(gd) || typeof gd.on !== "function") continue;
      S.bound.add(gd);
      gd.on("plotly_hover", (ev) => { try { show(ev); } catch (e) { hide(); } });
      gd.on("plotly_unhover", hide);
    }
  }
  bind();
  if (!S.timer) S.timer = setInterval(bind, 200);
}
