"use strict";

(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  let currentZoom = 1.0;
  let lastMission = null;
  let mapConfig = { provider: "tactical_canvas", api_key: null };

  const statusBanner = document.getElementById("status-banner");
  const errorSummary = document.getElementById("error-summary");
  const errorSummaryList = document.getElementById("error-summary-list");
  const tacticalSvg = document.getElementById("tactical-svg");
  const googleCanvas = document.getElementById("google-map-canvas");
  const mapProviderNote = document.getElementById("map-provider-note");

  function setStatus(message) {
    statusBanner.textContent = message;
  }

  function clearErrors() {
    errorSummary.hidden = true;
    errorSummaryList.textContent = "";
    document.querySelectorAll(".field-error").forEach((el) => {
      el.hidden = true;
      el.textContent = "";
    });
  }

  function showErrors(errors) {
    clearErrors();
    if (!errors.length) return;
    errorSummary.hidden = false;
    for (const item of errors) {
      const li = document.createElement("li");
      li.textContent = item.message;
      errorSummaryList.appendChild(li);
      if (item.fieldId) {
        const fieldErr = document.getElementById(item.fieldId);
        if (fieldErr) {
          fieldErr.textContent = item.message;
          fieldErr.hidden = false;
        }
      }
    }
    errorSummary.focus();
  }

  function renderGoogleMap(mission) {
    if (!window.google || !window.google.maps || !mission.priority_zones.length) return;
    const centerZone = mission.priority_zones[0];
    const map = new window.google.maps.Map(googleCanvas, {
      center: { lat: centerZone.center_lat_deg, lng: centerZone.center_lon_deg },
      zoom: 16,
      mapTypeId: "hybrid",
    });
    mission.detections.slice(0, 60).forEach((d) => {
      new window.google.maps.Marker({
        position: { lat: d.lat_deg, lng: d.lon_deg },
        map,
        title: `${d.object_class} (${d.confidence.toFixed(2)})`,
      });
    });
    mission.recommendations.forEach((r) => {
      if (r.route_nodes && r.route_nodes.length >= 2) {
        new window.google.maps.Polyline({
          path: r.route_nodes.map((n) => ({ lat: n.lat_deg, lng: n.lon_deg })),
          strokeColor: "#009e73",
          strokeWeight: 4,
          map,
        });
      }
    });
  }

  async function loadConfig() {
    try {
      const res = await fetch("/api/v1/config");
      if (!res.ok) return;
      const data = await res.json();
      mapConfig = data.maps || mapConfig;
      mapProviderNote.textContent = mapConfig.note || "Tactical map active.";
      if (mapConfig.provider === "google_maps" && mapConfig.api_key) {
        const script = document.createElement("script");
        script.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(mapConfig.api_key)}`;
        script.async = true;
        script.defer = true;
        script.onload = () => {
          if (lastMission) renderGoogleMap(lastMission);
        };
        document.head.appendChild(script);
      }
    } catch (_err) {
      mapProviderNote.textContent = "Offline tactical SVG map active.";
    }
  }

  function projectCoords(points) {
    const lats = points.map((p) => p.lat);
    const lons = points.map((p) => p.lon);
    const minLat = Math.min(...lats) - 0.0008;
    const maxLat = Math.max(...lats) + 0.0008;
    const minLon = Math.min(...lons) - 0.0008;
    const maxLon = Math.max(...lons) + 0.0008;
    const width = 760;
    const height = 420;
    const pad = 35;

    return (lat, lon) => {
      const nx = (lon - minLon) / Math.max(maxLon - minLon, 1e-6);
      const ny = (maxLat - lat) / Math.max(maxLat - minLat, 1e-6);
      const cx = width / 2;
      const cy = height / 2;
      const px = pad + nx * (width - 2 * pad);
      const py = pad + ny * (height - 2 * pad);
      return {
        x: cx + (px - cx) * currentZoom,
        y: cy + (py - cy) * currentZoom,
      };
    };
  }

  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function renderTacticalSvg(mission) {
    while (tacticalSvg.childNodes.length > 2) {
      tacticalSvg.removeChild(tacticalSvg.lastChild);
    }
    const points = [];
    mission.detections.forEach((d) => points.push({ lat: d.lat_deg, lon: d.lon_deg }));
    mission.facilities.forEach((f) => points.push({ lat: f.lat_deg, lon: f.lon_deg }));
    mission.road_edges.forEach((e) => {
      points.push({ lat: e.from_lat_deg, lon: e.from_lon_deg });
      points.push({ lat: e.to_lat_deg, lon: e.to_lon_deg });
    });
    if (!points.length) return;

    const toPx = projectCoords(points);

    mission.road_edges.forEach((edge) => {
      const a = toPx(edge.from_lat_deg, edge.from_lon_deg);
      const b = toPx(edge.to_lat_deg, edge.to_lon_deg);
      tacticalSvg.appendChild(
        svgEl("line", {
          x1: a.x,
          y1: a.y,
          x2: b.x,
          y2: b.y,
          stroke: edge.flooded ? "#d55e00" : "#94a3b8",
          "stroke-width": edge.flooded ? 3.5 : 2,
          "stroke-dasharray": edge.flooded ? "7 5" : "none",
        })
      );
    });

    mission.recommendations.forEach((rec) => {
      if (rec.route_nodes && rec.route_nodes.length >= 2) {
        const pts = rec.route_nodes
          .map((n) => {
            const p = toPx(n.lat_deg, n.lon_deg);
            return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
          })
          .join(" ");
        tacticalSvg.appendChild(
          svgEl("polyline", {
            points: pts,
            fill: "none",
            stroke: "#009e73",
            "stroke-width": 4,
          })
        );
      }
    });

    mission.facilities.forEach((fac) => {
      const p = toPx(fac.lat_deg, fac.lon_deg);
      tacticalSvg.appendChild(
        svgEl("circle", { cx: p.x, cy: p.y, r: 8, fill: "#009e73", stroke: "#ffffff", "stroke-width": 2 })
      );
      const label = svgEl("text", { x: p.x + 11, y: p.y + 4, fill: "#f8fafc", "font-size": 12 });
      label.textContent = fac.name;
      tacticalSvg.appendChild(label);
    });

    const colorMap = {
      person: "#d55e00",
      vehicle: "#e69f00",
      building: "#0072b2",
      flooded_area: "#cc79a7",
    };

    mission.detections.slice(0, 80).forEach((det) => {
      const p = toPx(det.lat_deg, det.lon_deg);
      const color = colorMap[det.object_class] || "#ffffff";
      if (det.object_class === "person") {
        tacticalSvg.appendChild(
          svgEl("polygon", {
            points: `${p.x},${p.y - 6} ${p.x - 5},${p.y + 5} ${p.x + 5},${p.y + 5}`,
            fill: color,
            stroke: "#ffffff",
            "stroke-width": 1,
          })
        );
      } else if (det.object_class === "vehicle") {
        tacticalSvg.appendChild(
          svgEl("rect", {
            x: p.x - 4,
            y: p.y - 4,
            width: 8,
            height: 8,
            fill: color,
            stroke: "#0f172a",
            "stroke-width": 1,
          })
        );
      } else if (det.object_class === "building") {
        tacticalSvg.appendChild(
          svgEl("polygon", {
            points: `${p.x},${p.y - 6} ${p.x + 6},${p.y} ${p.x},${p.y + 6} ${p.x - 6},${p.y}`,
            fill: color,
            stroke: "#ffffff",
            "stroke-width": 1,
          })
        );
      } else {
        tacticalSvg.appendChild(
          svgEl("circle", { cx: p.x, cy: p.y, r: 6, fill: color, opacity: 0.8 })
        );
      }
    });
  }

  function renderMission(mission) {
    lastMission = mission;
    const s = mission.summary;
    document.getElementById("kpi-people").textContent = String(s.people_count);
    document.getElementById("kpi-vehicles").textContent = String(s.vehicles_count);
    document.getElementById("kpi-buildings").textContent = String(s.buildings_count);
    document.getElementById("kpi-flood").textContent = String(s.flooded_areas_count);
    document.getElementById("kpi-damage").textContent = s.overall_damage_grade.toUpperCase();
    document.getElementById("kpi-uncertainty").textContent = `${s.mean_georef_uncertainty_m.toFixed(2)} m`;
    document.getElementById("executive-summary").textContent = s.executive_summary;

    renderTacticalSvg(mission);
    if (mapConfig.provider === "google_maps" && mapConfig.api_key && window.google && window.google.maps) {
      googleCanvas.hidden = false;
      tacticalSvg.hidden = true;
      renderGoogleMap(mission);
    } else {
      googleCanvas.hidden = true;
      tacticalSvg.hidden = false;
    }

    const priBody = document.getElementById("priority-table-body");
    priBody.textContent = "";
    mission.priority_zones.forEach((z) => {
      const tr = document.createElement("tr");
      const b = z.priority_breakdown;
      const cols = [
        `#${z.priority_rank}`,
        z.zone_name,
        z.damage_grade,
        String(z.estimated_population_at_risk),
        z.accessibility_score.toFixed(2),
        `${z.nearest_facility_name} (${z.nearest_facility_distance_m.toFixed(0)} m)`,
        `${b.total_score.toFixed(3)} (D:${b.damage_term.toFixed(2)} + P:${b.population_term.toFixed(2)} + A:${b.inaccessibility_term.toFixed(2)} + F:${b.facility_term.toFixed(2)})`,
      ];
      cols.forEach((val, idx) => {
        const cell = idx === 1 ? document.createElement("th") : document.createElement("td");
        if (idx === 1) cell.setAttribute("scope", "row");
        cell.textContent = val;
        tr.appendChild(cell);
      });
      priBody.appendChild(tr);
    });

    const detBody = document.getElementById("detections-table-body");
    detBody.textContent = "";
    mission.detections.forEach((d) => {
      const tr = document.createElement("tr");
      const cols = [
        d.detection_id,
        d.object_class,
        d.confidence.toFixed(2),
        d.damage_grade,
        d.lat_deg.toFixed(6),
        d.lon_deg.toFixed(6),
        d.uncertainty_m.toFixed(2),
        d.timestamp_utc,
      ];
      cols.forEach((val, idx) => {
        const cell = idx === 0 ? document.createElement("th") : document.createElement("td");
        if (idx === 0) cell.setAttribute("scope", "row");
        cell.textContent = val;
        tr.appendChild(cell);
      });
      detBody.appendChild(tr);
    });

    const recList = document.getElementById("recommendations-list");
    recList.textContent = "";
    mission.recommendations.forEach((r) => {
      const card = document.createElement("article");
      card.className = "rec-card";
      const title = document.createElement("h3");
      title.textContent = `${r.recommendation_id}: ${r.resource_name} -> ${r.target_zone_name}`;
      const reason = document.createElement("p");
      reason.textContent = r.reason;
      const supplies = document.createElement("p");
      supplies.textContent = `Supplies: ${r.supplies.join(", ")}`;
      card.appendChild(title);
      card.appendChild(reason);
      card.appendChild(supplies);
      recList.appendChild(card);
    });

    const traceList = document.getElementById("agent-trace-list");
    traceList.textContent = "";
    mission.agent_messages.forEach((m) => {
      const li = document.createElement("li");
      li.textContent = `${m.sender} (conf ${m.confidence.toFixed(2)}): ${m.explanation}`;
      traceList.appendChild(li);
    });

    const mid = encodeURIComponent(s.mission_id);
    const video = document.getElementById("annotated-video");
    const track = document.getElementById("video-captions-track");
    video.src = `/api/v1/missions/${mid}/export/video`;
    track.src = `/api/v1/missions/${mid}/export/vtt`;
    document.getElementById("video-text-summary").textContent =
      `Annotated UAV video contains ${s.total_detections} georeferenced detections ` +
      `(${s.people_count} people, ${s.vehicles_count} vehicles, ${s.buildings_count} buildings, ` +
      `${s.flooded_areas_count} flooded areas) with overall damage grade '${s.overall_damage_grade}'.`;

    const linkMap = {
      "link-geojson": `/api/v1/missions/${mid}/export/geojson`,
      "link-csv": `/api/v1/missions/${mid}/export/csv`,
      "link-vtt": `/api/v1/missions/${mid}/export/vtt`,
      "link-video": `/api/v1/missions/${mid}/export/video`,
    };
    for (const [elId, href] of Object.entries(linkMap)) {
      const a = document.getElementById(elId);
      a.href = href;
      a.setAttribute("aria-disabled", "false");
    }

    setStatus(`Mission ${s.mission_id} complete: ${s.total_detections} detections, ${s.recommendations_count} recommendations.`);
  }

  document.getElementById("demo-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearErrors();
    const seedVal = Number(document.getElementById("seed-input").value);
    if (!Number.isInteger(seedVal) || seedVal < 0 || seedVal > 1000000) {
      showErrors([{ fieldId: "seed-error", message: "Seed must be an integer between 0 and 1,000,000." }]);
      return;
    }
    setStatus("Running multi-agent demo mission...");
    try {
      const res = await fetch("/api/v1/missions/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed: seedVal }),
      });
      const data = await res.json();
      if (!res.ok) {
        showErrors([{ message: data.detail || "Demo mission failed." }]);
        setStatus("Demo mission failed.");
        return;
      }
      renderMission(data);
    } catch (_err) {
      showErrors([{ message: "Network error communicating with backend API." }]);
    }
  });

  document.getElementById("upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearErrors();
    const fileInput = document.getElementById("media-input");
    const lat = Number(document.getElementById("lat-input").value);
    const lon = Number(document.getElementById("lon-input").value);
    const alt = Number(document.getElementById("alt-input").value);
    const errs = [];
    if (!fileInput.files || !fileInput.files.length) {
      errs.push({ fieldId: "media-error", message: "Select a UAV image or video file to analyze." });
    }
    if (!Number.isFinite(lat) || lat < -90 || lat > 90) {
      errs.push({ fieldId: "lat-error", message: "Latitude must be between -90 and 90 degrees." });
    }
    if (!Number.isFinite(lon) || lon < -180 || lon > 180) {
      errs.push({ fieldId: "lon-error", message: "Longitude must be between -180 and 180 degrees." });
    }
    if (!Number.isFinite(alt) || alt <= 1 || alt > 10000) {
      errs.push({ fieldId: "alt-error", message: "Altitude AGL must be between 1 and 10,000 metres." });
    }
    if (errs.length) {
      showErrors(errs);
      return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("lat_deg", String(lat));
    formData.append("lon_deg", String(lon));
    formData.append("altitude_agl_m", String(alt));
    setStatus("Analyzing uploaded UAV media...");
    try {
      const res = await fetch("/api/v1/missions/analyze", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        showErrors([{ message: data.detail || "Upload analysis failed." }]);
        setStatus("Upload analysis failed.");
        return;
      }
      renderMission(data);
    } catch (_err) {
      showErrors([{ message: "Network error uploading file." }]);
    }
  });

  document.getElementById("zoom-in-btn").addEventListener("click", () => {
    currentZoom = Math.min(3.0, currentZoom + 0.25);
    if (lastMission) renderTacticalSvg(lastMission);
  });
  document.getElementById("zoom-out-btn").addEventListener("click", () => {
    currentZoom = Math.max(0.5, currentZoom - 0.25);
    if (lastMission) renderTacticalSvg(lastMission);
  });
  document.getElementById("zoom-reset-btn").addEventListener("click", () => {
    currentZoom = 1.0;
    if (lastMission) renderTacticalSvg(lastMission);
  });

  loadConfig();
})();
