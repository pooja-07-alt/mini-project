/* Check Dam Site Recommender — Client-side Dashboard Logic */
(() => {
  "use strict";

  const CLASS_COLORS = {
    both_high: "#009E73",
    ml_only_high: "#0072B2",
    ahp_only_high: "#E69F00",
    both_low: "#7d8590",
  };

  const CLASS_MEANINGS = {
    both_high: "Top 30% by both rule-based AHP and ML-only probability.",
    ml_only_high: "Top 30% by ML-only probability, below top 30% on AHP.",
    ahp_only_high: "Top 30% by AHP score, below top 30% on ML-only probability.",
    both_low: "Below top 30% on both AHP and ML-only scores.",
  };

  let map;
  let agreementLayer;
  let rankedLayer;
  let summaryData = null;
  let agreementFeatures = [];
  let rankedFeatures = [];
  let allVariants = [];
  let currentTop15 = [];
  let selectedSiteId = null;

  const PRESETS = {
    balanced: { storage: 0.40, cost: 0.35, sub: 0.25 },
    water_first: { storage: 0.70, cost: 0.20, sub: 0.10 },
    low_cost: { storage: 0.20, cost: 0.50, sub: 0.30 },
  };

  function initMap() {
    map = L.map("map", { zoomControl: true }).setView([15.375, 75.325], 10);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);
    agreementLayer = L.layerGroup().addTo(map);
    rankedLayer = L.layerGroup().addTo(map);
  }

  function setupTabs() {
    const tabMap = document.getElementById("tab-map");
    const tabRes = document.getElementById("tab-results");
    const viewMap = document.getElementById("view-map");
    const viewRes = document.getElementById("view-results");

    function activate(isMap) {
      tabMap.classList.toggle("active", isMap);
      tabRes.classList.toggle("active", !isMap);
      tabMap.setAttribute("aria-selected", String(isMap));
      tabRes.setAttribute("aria-selected", String(!isMap));
      viewMap.classList.toggle("active", isMap);
      viewRes.classList.toggle("active", !isMap);
      if (isMap && map) {
        setTimeout(() => map.invalidateSize(), 80);
      }
    }

    tabMap.addEventListener("click", () => activate(true));
    tabRes.addEventListener("click", () => activate(false));
  }

  function setupMobileSheet() {
    const btn = document.getElementById("mobile-sheet-toggle");
    const sidebar = document.getElementById("sidebar");
    btn.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
  }

  async function loadConfigBanner() {
    try {
      const res = await fetch("config.json");
      if (!res.ok) return;
      const cfg = await res.json();
      const banner = document.getElementById("synthetic-banner");
      banner.classList.toggle("hidden", !cfg.synthetic_banner);
    } catch (_) {
      // Keep banner visible by default on error
    }
  }

  function getFilters() {
    const classes = new Set(
      Array.from(document.querySelectorAll(".cls-filter:checked")).map((el) => el.value)
    );
    return {
      classes,
      ahpMin: parseFloat(document.getElementById("ahp-min").value || "0"),
      ahpMax: parseFloat(document.getElementById("ahp-max").value || "100"),
      mlMin: parseFloat(document.getElementById("ml-min").value || "0"),
      mlMax: parseFloat(document.getElementById("ml-max").value || "1"),
      paretoOnly: document.getElementById("toggle-pareto-only").checked,
      robustOnly: document.getElementById("toggle-robust-only").checked,
      showFieldVer: document.getElementById("toggle-field-ver").checked,
      showAllCand: document.getElementById("toggle-all-cand").checked,
    };
  }

  function getWeights() {
    const ws = parseFloat(document.getElementById("w-storage").value);
    const wc = parseFloat(document.getElementById("w-cost").value);
    const wu = parseFloat(document.getElementById("w-sub").value);
    const total = ws + wc + wu;
    if (total <= 1e-9) return { ws: 0.4, wc: 0.35, wu: 0.25 };
    return { ws: ws / total, wc: wc / total, wu: wu / total };
  }

  function computeLiveScore(props, weights) {
    return (
      weights.ws * Number(props.obj_storage_good || 0) +
      weights.wc * Number(props.obj_cost_good || 0) +
      weights.wu * Number(props.obj_submerged_good || 0)
    );
  }

  function showSiteDetail(props, lat, lon) {
    selectedSiteId = props.site_id;
    const panel = document.getElementById("site-detail");
    panel.classList.add("visible");
    document.getElementById("detail-heading").textContent = `Site #${props.site_id}`;
    const cls = props.agreement_class || "unknown";
    document.getElementById("detail-meaning").textContent =
      `${cls}: ${CLASS_MEANINGS[cls] || ""}`;

    const mlVal = props.ml_prob !== undefined ? props.ml_prob : props.ml_score;
    const chosenH = props.height_m !== undefined ? props.height_m : props.best_height_m;
    const cells = [
      ["Coordinates", `${Number(lat).toFixed(4)}, ${Number(lon).toFixed(4)}`],
      ["AHP Score", Number(props.ahp_score).toFixed(2)],
      ["ML Prob (OOF)", Number(mlVal).toFixed(4)],
      ["Agreement Class", cls],
      ["Chosen Dam Height", chosenH !== undefined ? `${chosenH} m` : "–"],
      ["Effective Storage", props.effective_storage_m3 !== undefined ? `${Number(props.effective_storage_m3).toFixed(1)} m³` : "–"],
      ["Cost Proxy (unitless)", props.cost_proxy !== undefined ? Number(props.cost_proxy).toFixed(1) : "–"],
      ["Submerged Cropland", props.submerged_ha !== undefined ? `${Number(props.submerged_ha).toFixed(4)} ha` : "–"],
      ["Pareto Front", props.pareto_front !== undefined ? `Front ${props.pareto_front}` : "–"],
      ["Robust Site", props.robust !== undefined ? (props.robust ? "Yes (Front 1, ≥2 presets)" : "No") : "–"],
    ];

    document.getElementById("detail-grid").innerHTML = cells
      .map(([k, v]) => `<div class="detail-cell"><div class="detail-k">${k}</div><div class="detail-v">${v}</div></div>`)
      .join("");

    const barsWrap = document.getElementById("detail-bars");
    if (props.obj_storage_good !== undefined) {
      const bars = [
        ["Storage (normalized)", props.obj_storage_good, "#009E73"],
        ["Low Cost (normalized)", props.obj_cost_good, "#0072B2"],
        ["Low Submergence (normalized)", props.obj_submerged_good, "#E69F00"],
      ];
      barsWrap.innerHTML = bars
        .map(([lbl, val, col]) => {
          const pct = Math.max(0, Math.min(100, Number(val) * 100));
          return `
            <div class="obj-bar-row">
              <div class="obj-bar-lbl"><span>${lbl}</span><span>${Number(val).toFixed(3)}</span></div>
              <div class="obj-bar-track"><div class="obj-bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
            </div>`;
        })
        .join("");
    } else {
      barsWrap.innerHTML = "";
    }
  }

  function render() {
    const f = getFilters();
    const w = getWeights();

    agreementLayer.clearLayers();
    rankedLayer.clearLayers();

    // 1. Filter agreement candidates
    let visibleCand = 0;
    agreementFeatures.forEach((feat) => {
      const p = feat.properties;
      const [lon, lat] = feat.geometry.coordinates;
      const cls = p.agreement_class;
      const isFieldVer = cls === "ml_only_high" || cls === "ahp_only_high";
      if (!f.showAllCand && !(f.showFieldVer && isFieldVer)) return;
      if (!f.showFieldVer && isFieldVer && !f.showAllCand) return;
      if (!f.classes.has(cls)) return;
      if (p.ahp_score < f.ahpMin || p.ahp_score > f.ahpMax) return;
      if (p.ml_score < f.mlMin || p.ml_score > f.mlMax) return;

      visibleCand += 1;
      const marker = L.circleMarker([lat, lon], {
        radius: isFieldVer && f.showFieldVer ? 5 : 4,
        color: isFieldVer && f.showFieldVer ? "#ffffff" : CLASS_COLORS[cls],
        weight: isFieldVer && f.showFieldVer ? 1.2 : 0.8,
        fillColor: CLASS_COLORS[cls],
        fillOpacity: cls === "both_low" ? 0.45 : 0.8,
      });
      marker.on("click", () => showSiteDetail(p, lat, lon));
      marker.addTo(agreementLayer);
    });

    // 2. Variant-level live ranking: pick each site's best variant for current slider weights
    const bestBySite = new Map();
    const sourceRows = allVariants.length > 0
      ? allVariants
      : rankedFeatures.map((feat) => ({
          ...feat.properties,
          height_m: feat.properties.best_height_m,
          lat: feat.geometry.coordinates[1],
          lon: feat.geometry.coordinates[0],
        }));

    sourceRows.forEach((v) => {
      if (!f.classes.has(v.agreement_class)) return;
      if (v.ahp_score < f.ahpMin || v.ahp_score > f.ahpMax) return;
      if (v.ml_prob < f.mlMin || v.ml_prob > f.mlMax) return;
      if (f.robustOnly && !v.robust) return;

      const score = computeLiveScore(v, w);
      const prev = bestBySite.get(v.site_id);
      if (
        !prev ||
        score > prev.liveScore ||
        (Math.abs(score - prev.liveScore) <= 1e-12 && v.effective_storage_m3 > prev.v.effective_storage_m3)
      ) {
        bestBySite.set(v.site_id, { v, liveScore: score });
      }
    });

    const filteredRanked = Array.from(bestBySite.values())
      .filter(({ v }) => !f.paretoOnly || v.pareto_front === 1)
      .sort((a, b) => {
        if (b.liveScore !== a.liveScore) return b.liveScore - a.liveScore;
        if (b.v.effective_storage_m3 !== a.v.effective_storage_m3) {
          return b.v.effective_storage_m3 - a.v.effective_storage_m3;
        }
        return a.v.site_id - b.v.site_id;
      });

    filteredRanked.forEach(({ v, liveScore }) => {
      const isF1 = v.pareto_front === 1;
      const isRob = Boolean(v.robust);

      const marker = L.circleMarker([v.lat, v.lon], {
        radius: isRob ? 9 : isF1 ? 7.5 : 5.5,
        color: isRob ? "#f0b429" : isF1 ? "#ffffff" : "#009E73",
        weight: isRob ? 3 : isF1 ? 2.2 : 1,
        fillColor: "#009E73",
        fillOpacity: 0.9,
      });
      marker.bindTooltip(
        `Site #${v.site_id} (h=${v.height_m}m) | Score ${liveScore.toFixed(3)} | Front ${v.pareto_front}${isRob ? " (Robust)" : ""}`
      );
      marker.on("click", () => showSiteDetail(v, v.lat, v.lon));
      marker.addTo(rankedLayer);
    });

    document.getElementById("visible-count").textContent =
      `Showing ${filteredRanked.length} ranked / ${visibleCand} sites`;

    // 3. Render Top 15 list
    currentTop15 = filteredRanked.slice(0, 15);
    const listEl = document.getElementById("top-list");
    if (currentTop15.length === 0) {
      listEl.innerHTML = `<p style="font-size:12px;color:#8b949e;">No ranked sites match current filters.</p>`;
      return;
    }

    listEl.innerHTML = currentTop15
      .map(({ v, liveScore }, idx) => {
        const activeCls = v.site_id === selectedSiteId ? "active" : "";
        return `
          <div class="site-row ${activeCls}" role="listitem" tabindex="0" data-site-id="${v.site_id}">
            <div class="site-row-top">
              <span>#${idx + 1} · Site ${v.site_id} (h=${v.height_m}m)</span>
              <span>
                ${v.pareto_front === 1 ? '<span class="pill pill-f1">F1</span>' : `F${v.pareto_front}`}
                ${v.robust ? '<span class="pill pill-robust">Robust</span>' : ""}
              </span>
            </div>
            <div class="site-row-sub">
              <span>Score: <strong>${liveScore.toFixed(3)}</strong> · h=${v.height_m}m</span>
              <span>${Number(v.effective_storage_m3).toFixed(0)} m³</span>
            </div>
          </div>`;
      })
      .join("");

    listEl.querySelectorAll(".site-row").forEach((el) => {
      const sid = Number(el.dataset.siteId);
      const item = currentTop15.find((x) => x.v.site_id === sid);
      if (!item) return;
      const activateRow = () => {
        map.flyTo([item.v.lat, item.v.lon], 13, { duration: 0.7 });
        showSiteDetail(item.v, item.v.lat, item.v.lon);
        render();
      };
      el.addEventListener("click", activateRow);
      el.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activateRow();
        }
      });
    });
  }

  function renderHtmlTable(containerId, rows) {
    const el = document.getElementById(containerId);
    if (!rows || rows.length === 0) {
      el.innerHTML = "<p>No rows available.</p>";
      return;
    }
    const cols = Object.keys(rows[0]);
    const head = cols.map((c) => `<th>${c}</th>`).join("");
    const body = rows
      .map((r) => `<tr>${cols.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
      .join("");
    el.innerHTML = `<table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function setupEvents() {
    document.querySelectorAll(".cls-filter, #ahp-min, #ahp-max, #ml-min, #ml-max, #toggle-pareto-only, #toggle-robust-only, #toggle-field-ver, #toggle-all-cand")
      .forEach((el) => el.addEventListener("input", render));

    const sliders = [
      ["w-storage", "lbl-w-storage"],
      ["w-cost", "lbl-w-cost"],
      ["w-sub", "lbl-w-sub"],
    ];
    sliders.forEach(([id, lbl]) => {
      const input = document.getElementById(id);
      input.addEventListener("input", () => {
        document.getElementById(lbl).textContent = Number(input.value).toFixed(2);
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
        render();
      });
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        document.getElementById("w-storage").value = p.storage;
        document.getElementById("w-cost").value = p.cost;
        document.getElementById("w-sub").value = p.sub;
        document.getElementById("lbl-w-storage").textContent = p.storage.toFixed(2);
        document.getElementById("lbl-w-cost").textContent = p.cost.toFixed(2);
        document.getElementById("lbl-w-sub").textContent = p.sub.toFixed(2);
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        render();
      });
    });

    document.getElementById("btn-close-detail").addEventListener("click", () => {
      document.getElementById("site-detail").classList.remove("visible");
      selectedSiteId = null;
    });

    document.getElementById("btn-download-csv").addEventListener("click", () => {
      if (!currentTop15.length) return;
      const headers = [
        "rank", "site_id", "lat", "lon", "agreement_class", "ahp_score", "ml_prob",
        "best_height_m", "effective_storage_m3", "cost_proxy", "submerged_ha",
        "pareto_front", "robust", "live_weighted_score",
      ];
      const csvRows = [headers.join(",")];
      currentTop15.forEach(({ v, liveScore }, idx) => {
        csvRows.push([
          idx + 1, v.site_id, v.lat, v.lon, v.agreement_class, v.ahp_score, v.ml_prob,
          v.height_m, v.effective_storage_m3, v.cost_proxy, v.submerged_ha,
          v.pareto_front, v.robust, liveScore.toFixed(4),
        ].join(","));
      });
      const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "top_ranked_sites.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });
  }

  async function init() {
    initMap();
    setupTabs();
    setupMobileSheet();
    setupEvents();
    await loadConfigBanner();

    const [agreeRes, rankedRes, sumRes, varRes] = await Promise.all([
      fetch("data/agreement_sites.geojson"),
      fetch("data/ranked_sites.geojson"),
      fetch("data/summary.json"),
      fetch("data/variants.json"),
    ]);

    const agreeGj = await agreeRes.json();
    const rankedGj = await rankedRes.json();
    summaryData = await sumRes.json();
    allVariants = await varRes.json();

    agreementFeatures = agreeGj.features || [];
    rankedFeatures = rankedGj.features || [];

    // Populate KPIs & Legend counts
    document.getElementById("kpi-total").textContent = summaryData.total_candidates;
    document.getElementById("kpi-both").textContent = summaryData.counts_per_class.both_high || 0;
    document.getElementById("kpi-front1").textContent = summaryData.pareto_front1_count;
    document.getElementById("kpi-robust").textContent = summaryData.robust_sites_count;

    ["both_high", "ml_only_high", "ahp_only_high", "both_low"].forEach((cls) => {
      document.getElementById(`leg-${cls}`).textContent = summaryData.counts_per_class[cls] || 0;
    });
    document.getElementById("leg-front1").textContent = summaryData.pareto_front1_count;
    document.getElementById("leg-robust").textContent = summaryData.robust_sites_count;

    renderHtmlTable("tbl-comparison", summaryData.comparison_table);
    renderHtmlTable("tbl-single-vs-agree", summaryData.single_vs_agreement_table);
    renderHtmlTable("tbl-equal-size", summaryData.equal_size_table);

    render();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
