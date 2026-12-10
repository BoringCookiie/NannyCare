/* NANNYCARE — Logique locale de relecture synchronisee (video = horloge + WebSocket + Canvas 5 Hz interpole)
   Zero appel reseau externe, zero CDN, zero telemetrie. */
(function () {
  "use strict";

  const COCO_EDGES = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  const FACE_CONTOURS = [
    [0, 16, false],   // machoire
    [17, 21, false],  // sourcil G
    [22, 26, false],  // sourcil D
    [27, 30, false],  // arete nez
    [31, 35, false],  // base nez
    [36, 41, true],   // oeil G
    [42, 47, true],   // oeil D
    [48, 59, true],   // levre ext
    [60, 67, true],   // levre int
  ];

  const POSTURE_LABELS = {
    dos: "Dos (Supine)",
    ventre: "Ventre (Prone)",
    autre_assis: "Assis (Sitting)",
    autre_debout: "Debout (Standing)",
    inconnue: "Non détecté",
  };

  let journal = null;
  let currentVariant = "full";
  let variantLabels = {
    full: "Pose : image entière (évaluée)",
    roi: "ROI berceau (caméra fixe, non évaluée sur SyRIP)",
  };
  let displayCfg = {
    min_keypoint_score_reliable: 0.30,
    max_interp_jump_frac_w: 0.15,
    reliable_points_only_default: true,
  };
  let ws = null;
  let lastWsSyncMs = 0;
  let cursorTimer = null;
  let currentView = "dashboard";

  const els = {
    video: document.getElementById("demo-video"),
    canvas: document.getElementById("overlay-canvas"),
    seekBar: document.getElementById("seek-bar"),
    timelineMarkers: document.getElementById("timeline-markers"),
    chapterChips: document.getElementById("chapter-chips"),
    clockReadout: document.getElementById("clock-readout"),
    btnPlay: document.getElementById("btn-play"),
    btnRestart: document.getElementById("btn-restart"),
    btnNextCh: document.getElementById("btn-next-ch"),
    btnFullscreen: document.getElementById("btn-fullscreen"),
    chkPose: document.getElementById("chk-pose"),
    chkReliableOnly: document.getElementById("chk-reliable-only"),
    chkFace: document.getElementById("chk-face"),
    statusPill: document.getElementById("global-status-pill"),
    statusIcon: document.getElementById("global-status-icon"),
    statusText: document.getElementById("global-status-text"),
    activeChLabel: document.getElementById("active-chapter-label"),
    badgeSimule: document.getElementById("badge-simule"),
    badgeCut: document.getElementById("badge-cut"),
    wsStatus: document.getElementById("ws-status"),
    variantSelect: document.getElementById("variant-select"),
    stageVariant: document.getElementById("stage-variant-badge"),
    btnDownloadMorning: document.getElementById("btn-download-morning"),
    stageAlert: document.getElementById("stage-alert-banner"),
    stageWatermark: document.getElementById("stage-sim-watermark"),
    stageCut: document.getElementById("stage-cut-banner"),
    monitorWrapper: document.getElementById("view-monitor-wrapper"),
    navAlertsBadge: document.getElementById("nav-alerts-badge"),
    // Cartes
    postureValidBadge: document.getElementById("posture-valid-badge"),
    postureClass: document.getElementById("posture-class"),
    postureConf: document.getElementById("posture-conf"),
    posturePoseConf: document.getElementById("posture-pose-conf"),
    postureHistBar: document.getElementById("posture-history-bar"),
    respStatusBadge: document.getElementById("resp-status-badge"),
    respRate: document.getElementById("resp-rate"),
    respConf: document.getElementById("resp-conf"),
    respChart: document.getElementById("resp-chart"),
    faceValidBadge: document.getElementById("face-valid-badge"),
    faceState: document.getElementById("face-state"),
    faceConf: document.getElementById("face-conf"),
    faceMouthExp: document.getElementById("face-mouth-exp"),
    faceEyeExp: document.getElementById("face-eye-exp"),
    anomaliesCountBadge: document.getElementById("anomalies-count-badge"),
    anomaliesFeed: document.getElementById("anomalies-feed"),
    missedBox: document.getElementById("missed-injections-box"),
    latDeviceBadge: document.getElementById("latency-device-badge"),
    latF2d: document.getElementById("lat-f2d"),
    latF2dP95: document.getElementById("lat-f2d-p95"),
    latPose: document.getElementById("lat-pose"),
    latPosture: document.getElementById("lat-posture"),
    latFace: document.getElementById("lat-face"),
    latResp: document.getElementById("lat-resp"),
    ctxTitle: document.getElementById("ctx-title"),
    ctxSelNote: document.getElementById("ctx-selection-note"),
    // Pages secondaires
    tableInjectedBody: document.querySelector("#table-injected tbody"),
    tableEventsBody: document.querySelector("#table-events tbody"),
    morningPre: document.getElementById("morning-report-pre"),
    legalNotices: document.getElementById("legal-notices-list"),
    tableModelsActive: document.querySelector("#table-models-active tbody"),
    tableModelsDisabled: document.querySelector("#table-models-disabled tbody"),
  };

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function computeVideoContentRect(stageW, stageH, videoW, videoH) {
    if (!stageW || !stageH || !videoW || !videoH) {
      return { offsetX: 0, offsetY: 0, drawW: stageW || 0, drawH: stageH || 0 };
    }
    const scale = Math.min(stageW / videoW, stageH / videoH);
    const drawW = videoW * scale;
    const drawH = videoH * scale;
    return {
      offsetX: (stageW - drawW) * 0.5,
      offsetY: (stageH - drawH) * 0.5,
      drawW,
      drawH,
    };
  }

  function chapterIdAtTime(chapters, t) {
    if (!chapters || chapters.length === 0) return null;
    for (const ch of chapters) {
      if (Number(ch.start_sec) - 1e-6 <= t && t < Number(ch.end_sec) - 1e-6) {
        return ch.id;
      }
    }
    return chapters[chapters.length - 1].id;
  }

  // Interpolation securisee entre deux echantillons 5 Hz :
  // - jamais a travers une coupure AIR ni un changement de chapitre ;
  // - jamais sur un point qui saute de plus de maxJumpFracW (15 % de la largeur).
  function findInterpolatedSample(arr, t, keyPoints) {
    if (!arr || arr.length === 0) return null;
    let lo = 0;
    let hi = arr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (arr[mid].timestamp <= t + 1e-9) lo = mid;
      else hi = mid - 1;
    }
    const a = arr[lo];
    const b = lo + 1 < arr.length ? arr[lo + 1] : null;
    if (!a || !a.valid) return null;
    const ta = Number(a.timestamp);
    if (t < ta - 1e-6) return null;

    const cuts = (journal && journal.cuts) ? journal.cuts.map((c) => Number(c.timestamp)) : [];
    const chapters = (journal && journal.chapters) || [];

    // Si une coupure est entre a et t (a < cut <= t), masquer jusqu'au premier echantillon apres coupure
    for (const cf of cuts) {
      if (ta < cf - 1e-6 && cf <= t + 1e-6) return null;
    }
    const chA = chapterIdAtTime(chapters, ta);
    const chT = chapterIdAtTime(chapters, t);
    if (chA !== null && chT !== null && chA !== chT) return null;

    if (!b || !b.valid) return a;
    const tb = Number(b.timestamp);
    if (tb <= ta || tb - ta > 0.45) return a;

    // Pas d'interpolation a travers une coupure ni un chapitre : tenir la derniere pose a
    for (const cf of cuts) {
      if (ta < cf - 1e-6 && cf <= tb + 1e-6) return a;
    }
    const chB = chapterIdAtTime(chapters, tb);
    if (chA !== null && chB !== null && chA !== chB) return a;

    const alpha = Math.max(0, Math.min(1, (t - ta) / (tb - ta)));
    const ptsA = a[keyPoints];
    const ptsB = b[keyPoints];
    if (!ptsA || !ptsB || ptsA.length !== ptsB.length) return a;

    const maxJump = Number(displayCfg.max_interp_jump_frac_w || 0.15);
    const vidW = els.video.videoWidth || (journal && journal.meta && journal.meta.resolution && journal.meta.resolution[0]) || 1280;
    const vidH = els.video.videoHeight || (journal && journal.meta && journal.meta.resolution && journal.meta.resolution[1]) || 720;
    const aspectHOverW = vidH / Math.max(vidW, 1);

    const interp = ptsA.map((pa, i) => {
      const pb = ptsB[i];
      const dx = pb[0] - pa[0];
      const dyW = (pb[1] - pa[1]) * aspectHOverW;
      const distW = Math.hypot(dx, dyW);
      if (distW > maxJump) {
        return pa.slice();
      }
      if (pa.length === 3) {
        return [
          pa[0] + dx * alpha,
          pa[1] + (pb[1] - pa[1]) * alpha,
          pa[2] + (pb[2] - pa[2]) * alpha,
        ];
      }
      return [
        pa[0] + dx * alpha,
        pa[1] + (pb[1] - pa[1]) * alpha,
      ];
    });
    return Object.assign({}, a, { [keyPoints]: interp });
  }

  function drawOverlay(t) {
    if (!journal) return;
    const canvas = els.canvas;
    const cssW = canvas.clientWidth;
    const cssH = canvas.clientHeight;
    if (cssW < 10 || cssH < 10) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(cssW * dpr);
    const ch = Math.round(cssH * dpr);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    // Zone exacte du contenu video (hors bandes noires object-fit: contain)
    const vidW = els.video.videoWidth || (journal.meta && journal.meta.resolution && journal.meta.resolution[0]) || 1280;
    const vidH = els.video.videoHeight || (journal.meta && journal.meta.resolution && journal.meta.resolution[1]) || 720;
    const vrect = computeVideoContentRect(cw, ch, vidW, vidH);
    const mapX = (nx) => vrect.offsetX + nx * vrect.drawW;
    const mapY = (ny) => vrect.offsetY + ny * vrect.drawH;

    // Pose 5 Hz (ne dessine jamais un squelette invalide ; seuil score >= 0.30 si "points fiables seulement")
    if (els.chkPose.checked && journal.pose_5hz) {
      const p = findInterpolatedSample(journal.pose_5hz, t, "keypoints_17");
      if (p && p.valid && p.keypoints_17 && p.keypoints_17.length === 17) {
        const pts = p.keypoints_17;
        const reliableOnly = els.chkReliableOnly ? els.chkReliableOnly.checked : true;
        const minScore = reliableOnly ? Number(displayCfg.min_keypoint_score_reliable || 0.30) : 0.05;
        ctx.lineWidth = Math.max(2, 2.5 * dpr);
        ctx.strokeStyle = "rgba(110, 231, 183, 0.90)";
        for (const [i, j] of COCO_EDGES) {
          if (pts[i][2] >= minScore && pts[j][2] >= minScore) {
            ctx.beginPath();
            ctx.moveTo(mapX(pts[i][0]), mapY(pts[i][1]));
            ctx.lineTo(mapX(pts[j][0]), mapY(pts[j][1]));
            ctx.stroke();
          }
        }
        for (let k = 0; k < 17; k++) {
          if (pts[k][2] >= minScore) {
            ctx.fillStyle = k <= 4 ? "#f48fb1" : "#6ee7b7";
            ctx.beginPath();
            ctx.arc(mapX(pts[k][0]), mapY(pts[k][1]), 4 * dpr, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    // 68 reperes visage 5 Hz
    if (els.chkFace.checked && journal.face_5hz) {
      const f = findInterpolatedSample(journal.face_5hz, t, "reperes_68");
      if (f && f.valid && f.reperes_68 && f.reperes_68.length === 68) {
        const pts = f.reperes_68;
        ctx.lineWidth = Math.max(1.5, 1.8 * dpr);
        ctx.strokeStyle = f.couvert ? "#fda4af" : "#c5a3ff";
        for (const [a, b, close] of FACE_CONTOURS) {
          ctx.beginPath();
          for (let k = a; k <= b; k++) {
            const x = mapX(pts[k][0]);
            const y = mapY(pts[k][1]);
            if (k === a) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          if (close) ctx.closePath();
          ctx.stroke();
        }
        ctx.fillStyle = f.couvert ? "#fb7185" : "#f9f6ff";
        for (let k = 0; k < 68; k++) {
          ctx.beginPath();
          ctx.arc(mapX(pts[k][0]), mapY(pts[k][1]), 2 * dpr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  function drawRespChart(motionWin, refWin) {
    const canvas = els.respChart;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Ligne mediane
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    function plotSeries(items, valKey, color, lw) {
      const validPts = (items || []).filter((d) => d[valKey] !== null && d[valKey] !== undefined && Number.isFinite(d[valKey]));
      if (validPts.length < 2) return;
      const tMin = validPts[0].timestamp;
      const tMax = Math.max(tMin + 1, validPts[validPts.length - 1].timestamp);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      validPts.forEach((d, idx) => {
        const x = ((d.timestamp - tMin) / (tMax - tMin)) * (w - 16) + 8;
        const clamped = Math.max(-3, Math.min(3, d[valKey]));
        const y = h / 2 - (clamped / 3.2) * (h / 2 - 10);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    plotSeries(refWin, "waveform_norm", "rgba(110, 231, 183, 0.85)", 2);
    plotSeries(motionWin, "value", "#f48fb1", 2.5);
  }

  function applySnapshot(snap) {
    if (!snap) return;
    const t = snap.t || 0;
    const dur = (journal && journal.meta && journal.meta.duration_sec) || 300;
    els.clockReadout.textContent = `${fmtTime(t)} / ${fmtTime(dur)}`;
    if (!els.seekBar.matches(":active")) {
      els.seekBar.value = String(Math.min(dur, t));
    }

    // Statut global (jamais couleur seule : icone + libelle explicite)
    const lvl = snap.global_level || "NORMAL";
    els.statusPill.className = "status-pill status-" + lvl.toLowerCase();
    if (lvl === "URGENT") {
      els.statusIcon.textContent = "■";
      els.statusText.textContent = "Surveillance active · URGENT";
    } else if (lvl === "ATTENTION") {
      els.statusIcon.textContent = "▲";
      els.statusText.textContent = "Surveillance active · ATTENTION";
    } else if (lvl === "SIGNAL_PERDU") {
      els.statusIcon.textContent = "⊘";
      els.statusText.textContent = "Surveillance active · SIGNAL PERDU";
    } else {
      els.statusIcon.textContent = "●";
      els.statusText.textContent = "Surveillance active · Normal (aucune alerte déclenchée)";
    }

    // Chapitre, SIMULE, COUPURE
    const ch = snap.chapter;
    if (ch) {
      els.activeChLabel.textContent = ch.label;
      const isSim = Boolean(ch.simule);
      els.badgeSimule.classList.toggle("hidden", !isSim);
      els.stageWatermark.classList.toggle("hidden", !isSim);
      document.querySelectorAll(".ch-chip").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.chId === ch.id);
      });
    }
    const hasCut = Boolean(snap.recent_cut);
    els.badgeCut.classList.toggle("hidden", !hasCut);
    els.stageCut.classList.toggle("hidden", !hasCut);

    // Banniere alerte sur la video
    const actEvs = snap.active_events || [];
    if (actEvs.length > 0) {
      const top = actEvs[actEvs.length - 1];
      const tag = top.non_injectee ? "NON INJECTÉE" : "SIMULÉ";
      els.stageAlert.textContent = `${top.niveau} · ${(top.causes || []).join(", ")} (${tag})`;
      els.stageAlert.classList.remove("hidden");
    } else {
      els.stageAlert.classList.add("hidden");
    }

    const rec = snap.record;
    if (!rec) return;

    // 1. Carte Posture (+ confiance pose)
    const p = rec.posture || {};
    const poseObj = rec.pose || {};
    if (els.posturePoseConf) {
      els.posturePoseConf.textContent = rec.pose_valid
        ? `${(Number(poseObj.confidence || 0) * 100).toFixed(1)} %`
        : `— (invalide, ${(Number(poseObj.confidence || 0) * 100).toFixed(1)} %)`;
    }
    if (p.valid) {
      els.postureValidBadge.textContent = "● Valide";
      els.postureValidBadge.className = "mini-badge " + (p.classe === "ventre" ? "badge-urgent" : "badge-normal");
      els.postureClass.textContent = POSTURE_LABELS[p.classe] || p.classe;
      els.postureConf.textContent = `${(Number(p.confiance || 0) * 100).toFixed(1)} %`;
    } else {
      els.postureValidBadge.textContent = "⊘ Non détecté";
      els.postureValidBadge.className = "mini-badge badge-muted";
      els.postureClass.textContent = "Non détecté";
      els.postureConf.textContent = "—";
    }
    const hist = snap.posture_history || [];
    els.postureHistBar.innerHTML = hist.map((item) => {
      let cls = "ph-inconnue";
      if (item.valid) {
        if (item.classe === "dos") cls = "ph-dos";
        else if (item.classe === "ventre") cls = "ph-ventre";
        else cls = "ph-autre";
      }
      return `<div class="ph-seg ${cls}" title="${fmtTime(item.t)} : ${escapeHtml(item.classe)}"></div>`;
    }).join("");

    // 2. Carte Respiration
    const r = rec.respiration || {};
    if (r.valid && r.rate_bpm !== null && r.rate_bpm !== undefined) {
      els.respStatusBadge.textContent = "● Valide";
      els.respStatusBadge.className = "mini-badge badge-normal";
      els.respRate.textContent = `${Number(r.rate_bpm).toFixed(1)} resp/min`;
      els.respConf.textContent = `${(Number(r.confidence || 0) * 100).toFixed(0)} %`;
    } else if (r.status === "en_attente") {
      els.respStatusBadge.textContent = "◷ En attente";
      els.respStatusBadge.className = "mini-badge badge-muted";
      els.respRate.textContent = "En attente : 30 s d'historique";
      els.respConf.textContent = "—";
    } else {
      els.respStatusBadge.textContent = "⊘ Non fiable";
      els.respStatusBadge.className = "mini-badge badge-warn";
      els.respRate.textContent = "Non fiable";
      els.respConf.textContent = `${(Number(r.confidence || 0) * 100).toFixed(0)} %`;
    }
    drawRespChart(snap.motion_window_4hz || [], snap.ref_window_1hz || []);

    // 3. Carte Visage (+ 2 indicateurs geometriques experimentaux, zero emotion)
    const v = rec.visage || {};
    if (v.valid) {
      els.faceValidBadge.textContent = v.couvert ? "■ Couvert" : "● Détecté";
      els.faceValidBadge.className = "mini-badge " + (v.couvert ? "badge-urgent" : "badge-normal");
      els.faceState.textContent = v.couvert ? "Détecté · COUVERT" : "Détecté · Dégagé";
      els.faceConf.textContent = `${(Number(v.confiance || 0) * 100).toFixed(1)} %`;
      els.faceMouthExp.textContent = v.mouth_open_ratio_exp !== null && v.mouth_open_ratio_exp !== undefined
        ? Number(v.mouth_open_ratio_exp).toFixed(3) : "—";
      els.faceEyeExp.textContent = v.eye_open_ratio_exp !== null && v.eye_open_ratio_exp !== undefined
        ? Number(v.eye_open_ratio_exp).toFixed(3) : "—";
    } else {
      els.faceValidBadge.textContent = "⊘ Non détecté";
      els.faceValidBadge.className = "mini-badge badge-muted";
      els.faceState.textContent = "Non détecté";
      els.faceConf.textContent = "—";
      els.faceMouthExp.textContent = "—";
      els.faceEyeExp.textContent = "—";
    }

    // 4. Carte Anomalies (fil chronologique jusqu'a t + injections manquees deja terminees)
    const evsAll = (journal && journal.events) || [];
    const evsSoFar = evsAll.filter((e) => Number(e.timestamp) <= t + 0.05);
    els.navAlertsBadge.textContent = String(evsSoFar.length);
    els.anomaliesCountBadge.textContent = evsSoFar.length === 0
      ? "● 0 alerte"
      : `▲ ${evsSoFar.length} alerte(s)`;
    els.anomaliesCountBadge.className = "mini-badge " + (evsSoFar.length === 0 ? "badge-normal" : "badge-warn");

    if (evsSoFar.length === 0) {
      els.anomaliesFeed.innerHTML = `<div class="empty-msg">Aucune alerte déclenchée jusqu'à ${fmtTime(t)}.</div>`;
    } else {
      els.anomaliesFeed.innerHTML = evsSoFar.slice().reverse().map((e) => {
        const origin = e.non_injectee ? "NON INJECTÉE" : "SIMULÉ";
        const delayTxt = e.delai_depuis_injection_sec !== null && e.delai_depuis_injection_sec !== undefined
          ? ` · délai +${Number(e.delai_depuis_injection_sec).toFixed(1)} s` : "";
        const icon = e.niveau === "URGENT" ? "■" : (e.niveau === "SIGNAL_PERDU" ? "⊘" : "▲");
        return `<div class="anom-item lvl-${escapeHtml(e.niveau)}">
          <strong>${icon} ${escapeHtml(e.niveau)}</strong> à ${fmtTime(e.timestamp)} — ${escapeHtml((e.causes || []).join(", "))}
          <div><span class="muted">${origin}${delayTxt}</span></div>
        </div>`;
      }).join("");
    }

    const missedNow = ((journal && journal.injected_events) || []).filter(
      (inj) => inj.missed === true && Number(inj.end_sec) <= t + 0.5
    );
    if (missedNow.length > 0) {
      els.missedBox.innerHTML = missedNow.map(
        (m) => `<div><strong>✕ CONDITION INJECTÉE MANQUÉE :</strong> ${escapeHtml(m.segment)} (${escapeHtml(m.cause)}, ${fmtTime(m.start_sec)}–${fmtTime(m.end_sec)})</div>`
      ).join("");
      els.missedBox.classList.remove("hidden");
    } else {
      els.missedBox.classList.add("hidden");
    }
  }

  function buildStaticTables() {
    if (!journal) return;
    const meta = journal.meta || {};
    const dur = Number(meta.duration_sec || 300);
    els.seekBar.max = String(dur);

    // Marqueurs de coupures sur la frise
    els.timelineMarkers.innerHTML = (journal.cuts || []).map((c) => {
      const pct = (Number(c.timestamp) / dur) * 100;
      return `<span class="cut-tick" style="left:${pct.toFixed(2)}%" title="Coupure AIR à ${fmtTime(c.timestamp)}"></span>`;
    }).join("");

    // Boutons chapitres cliquables
    els.chapterChips.innerHTML = (journal.chapters || []).map((ch) => {
      const simCls = ch.simule ? " simule" : "";
      return `<button type="button" class="ch-chip${simCls}" data-ch-id="${escapeHtml(ch.id)}" data-start="${ch.start_sec}">${escapeHtml(ch.label)} (${fmtTime(ch.start_sec)})</button>`;
    }).join("");
    els.chapterChips.querySelectorAll(".ch-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = Number(btn.dataset.start || 0);
        els.video.currentTime = s;
        sendWsSync(s, true);
        drawOverlay(s);
      });
    });

    // Carte latence & contexte
    const lat = meta.latency || {};
    els.latDeviceBadge.textContent = `dev · ${lat.device || "local"}`;
    els.latF2d.textContent = lat.frame_to_decision_mean_ms != null ? `${lat.frame_to_decision_mean_ms} ms` : "—";
    els.latF2dP95.textContent = lat.frame_to_decision_p95_ms != null ? `${lat.frame_to_decision_p95_ms} ms` : "—";
    els.latPose.textContent = lat.pose_mean_ms != null ? `${lat.pose_mean_ms} ms` : "—";
    els.latPosture.textContent = lat.posture_mean_ms != null ? `${lat.posture_mean_ms} ms` : "—";
    els.latFace.textContent = lat.face_mean_ms != null ? `${lat.face_mean_ms} ms` : "—";
    els.latResp.textContent = lat.respiration_window_mean_ms != null ? `${lat.respiration_window_mean_ms} ms` : "—";
    els.ctxTitle.textContent = meta.scenario_title || "NANNYCARE";
    els.ctxSelNote.textContent = meta.selection_note || "";

    // Vue Alertes : table injections + table evenements
    els.tableInjectedBody.innerHTML = (journal.injected_events || []).map((inj) => {
      const st = inj.cause
        ? (inj.missed ? "✕ MANQUÉE" : "● Détectée")
        : "● Attendu : aucune alerte seule";
      const cls = inj.missed ? ' class="row-missed"' : "";
      return `<tr${cls}>
        <td><code>${escapeHtml(inj.segment)}</code></td>
        <td>${escapeHtml(inj.cause || "aucune (images gelées)")}</td>
        <td>${fmtTime(inj.start_sec)} – ${fmtTime(inj.end_sec)}</td>
        <td><strong>${st}</strong></td>
        <td>${inj.delay_first_alert_sec != null ? `+${inj.delay_first_alert_sec} s` : "—"}</td>
        <td>${inj.delay_urgent_sec != null ? `+${inj.delay_urgent_sec} s` : "—"}</td>
      </tr>`;
    }).join("");

    els.tableEventsBody.innerHTML = (journal.events || []).map((e) => {
      const origin = e.non_injectee ? "Non injectée" : `Simulé (${e.linked_injection_segment || ""})`;
      return `<tr>
        <td>${fmtTime(e.timestamp)}</td>
        <td><strong>${escapeHtml(e.niveau)}</strong></td>
        <td>${escapeHtml((e.causes || []).join(", "))}</td>
        <td>${escapeHtml(origin)}</td>
        <td>${e.delai_depuis_injection_sec != null ? `+${e.delai_depuis_injection_sec} s` : "—"}</td>
        <td>${Number(e.duree_alerte_sec || 0).toFixed(1)} s</td>
      </tr>`;
    }).join("") || `<tr><td colspan="6">Aucun événement déclenché.</td></tr>`;
  }

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${window.location.host}/ws/replay`);
    ws.onopen = () => {
      els.wsStatus.textContent = "WS : synchronisé";
      sendWsSync(els.video.currentTime || 0, true);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "tick") {
          applySnapshot(msg);
        }
      } catch (_) {}
    };
    ws.onclose = () => {
      els.wsStatus.textContent = "WS : reconnexion…";
      setTimeout(connectWebSocket, 1500);
    };
  }

  function sendWsSync(t, force) {
    const now = performance.now();
    if (!force && now - lastWsSyncMs < 140) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      lastWsSyncMs = now;
      ws.send(JSON.stringify({ type: "sync", t: Number(t || 0), variant: currentVariant }));
    }
  }

  async function switchVariant(newVariant) {
    currentVariant = newVariant === "roi" ? "roi" : "full";
    if (els.variantSelect) els.variantSelect.value = currentVariant;
    if (els.stageVariant) els.stageVariant.textContent = variantLabels[currentVariant] || currentVariant;
    if (els.btnDownloadMorning) {
      els.btnDownloadMorning.href = `/api/morning-report?variant=${currentVariant}&download=1`;
    }
    const [jRes, mRes] = await Promise.all([
      fetch(`/api/journal?variant=${currentVariant}`),
      fetch(`/api/morning-report?variant=${currentVariant}`),
    ]);
    if (jRes.ok) {
      journal = await jRes.json();
      buildStaticTables();
    }
    if (mRes.ok) {
      els.morningPre.textContent = await mRes.text();
    }
    const t = els.video.currentTime || 0;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_variant", variant: currentVariant, t }));
    }
    drawOverlay(t);
  }

  function renderLoop() {
    const t = els.video.currentTime || 0;
    drawOverlay(t);
    if (!els.video.paused) {
      sendWsSync(t, false);
    }
    requestAnimationFrame(renderLoop);
  }

  function switchView(viewName) {
    currentView = viewName;
    document.querySelectorAll(".nav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === viewName);
    });
    const isMonitor = viewName === "dashboard" || viewName === "live";
    els.monitorWrapper.classList.toggle("active", isMonitor);
    els.monitorWrapper.classList.toggle("mode-dashboard", viewName === "dashboard");
    els.monitorWrapper.classList.toggle("mode-live", viewName === "live");
    document.getElementById("view-alerts").classList.toggle("active", viewName === "alerts");
    document.getElementById("view-morning").classList.toggle("active", viewName === "morning");
    document.getElementById("view-models").classList.toggle("active", viewName === "models");
    if (isMonitor) drawOverlay(els.video.currentTime || 0);
  }

  function togglePlay() {
    if (els.video.paused) {
      els.video.play().catch(() => {});
    } else {
      els.video.pause();
    }
  }

  function nextChapter() {
    if (!journal || !journal.chapters) return;
    const t = els.video.currentTime || 0;
    const nxt = journal.chapters.find((c) => Number(c.start_sec) > t + 0.5) || journal.chapters[0];
    els.video.currentTime = Number(nxt.start_sec);
    sendWsSync(els.video.currentTime, true);
    drawOverlay(els.video.currentTime);
  }

  function resetCursorTimer() {
    document.body.classList.remove("cursor-hidden");
    clearTimeout(cursorTimer);
    if (!els.video.paused) {
      cursorTimer = setTimeout(() => {
        if (!els.video.paused) document.body.classList.add("cursor-hidden");
      }, 2500);
    }
  }

  async function init() {
    // Navigation
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Controles lecture & clavier (Espace, F, R, N)
    els.btnPlay.addEventListener("click", togglePlay);
    els.btnRestart.addEventListener("click", () => {
      els.video.currentTime = 0;
      sendWsSync(0, true);
      drawOverlay(0);
    });
    els.btnNextCh.addEventListener("click", nextChapter);
    els.btnFullscreen.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen().catch(() => {});
      } else {
        document.exitFullscreen().catch(() => {});
      }
    });

    els.video.addEventListener("play", () => {
      els.btnPlay.textContent = "❚❚ Pause";
      resetCursorTimer();
    });
    els.video.addEventListener("pause", () => {
      els.btnPlay.textContent = "▶ Lecture";
      document.body.classList.remove("cursor-hidden");
      sendWsSync(els.video.currentTime || 0, true);
    });
    els.video.addEventListener("seeked", () => {
      sendWsSync(els.video.currentTime || 0, true);
      drawOverlay(els.video.currentTime || 0);
    });
    els.seekBar.addEventListener("input", () => {
      const t = Number(els.seekBar.value || 0);
      els.video.currentTime = t;
      sendWsSync(t, true);
      drawOverlay(t);
    });

    document.addEventListener("mousemove", resetCursorTimer);
    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        els.btnFullscreen.click();
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        els.btnRestart.click();
      } else if (e.key === "n" || e.key === "N") {
        e.preventDefault();
        nextChapter();
      }
    });

    // Charger toutes les ressources initiales en parallele puis ouvrir le WebSocket immediatement
    const [vRes, dRes, jRes, mRes, modRes] = await Promise.all([
      fetch("/api/variants"),
      fetch("/api/display-config"),
      fetch("/api/journal"),
      fetch("/api/morning-report"),
      fetch("/api/models"),
    ]);
    if (vRes.ok) {
      const vData = await vRes.json();
      currentVariant = vData.default_variant || "full";
      if (els.variantSelect) {
        for (const item of (vData.variants || [])) {
          variantLabels[item.id] = item.label;
          const opt = els.variantSelect.querySelector(`option[value="${item.id}"]`);
          if (opt) {
            opt.textContent = item.label;
            opt.disabled = !item.available;
          }
        }
        els.variantSelect.value = currentVariant;
        els.variantSelect.addEventListener("change", () => {
          switchVariant(els.variantSelect.value).catch((err) => console.error(err));
        });
      }
      if (els.stageVariant) els.stageVariant.textContent = variantLabels[currentVariant] || currentVariant;
      if (els.btnDownloadMorning) {
        els.btnDownloadMorning.href = `/api/morning-report?variant=${currentVariant}&download=1`;
      }
    }
    if (dRes.ok) {
      displayCfg = Object.assign(displayCfg, await dRes.json());
      if (els.chkReliableOnly) {
        els.chkReliableOnly.checked = Boolean(displayCfg.reliable_points_only_default);
      }
    }
    if (jRes.ok) {
      journal = await jRes.json();
      buildStaticTables();
    }
    if (mRes.ok) {
      els.morningPre.textContent = await mRes.text();
    }

    const modData = await modRes.json();
    els.legalNotices.innerHTML = (modData.legal_notices || []).map((n) => `<div>• ${escapeHtml(n)}</div>`).join("");
    els.tableModelsActive.innerHTML = (modData.active_components || []).map((m) => `<tr>
      <td><strong>${escapeHtml(m.nom)}</strong></td>
      <td>${escapeHtml(m.licence_code)} / ${escapeHtml(m.licence_poids)}</td>
      <td><code>${escapeHtml(String(m.sha256 || "").slice(0, 16))}…</code></td>
      <td>${escapeHtml(m.jeu_entrainement || "—")}</td>
      <td>${escapeHtml(m.demo_dans_jeu_entrainement || "—")}</td>
    </tr>`).join("");
    els.tableModelsDisabled.innerHTML = (modData.disabled_components || []).map((m) => `<tr>
      <td>${escapeHtml(m.nom)}</td>
      <td>${escapeHtml(m.licence_code)}</td>
      <td>${m.present_sur_disque ? "Oui" : "Non (supprimé Phase 0)"}</td>
      <td>${escapeHtml(m.remarque || "")}</td>
    </tr>`).join("");

    connectWebSocket();
    requestAnimationFrame(renderLoop);
  }

  init().catch((err) => {
    console.error("Erreur initialisation NANNYCARE:", err);
    els.activeChLabel.textContent = "Erreur chargement journal local";
  });
})();
