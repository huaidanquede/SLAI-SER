(() => {
  "use strict";

  const HEARD_CUES = [
    "音高偏高",
    "音高偏低",
    "音高起伏大",
    "音量偏大/强",
    "音量偏小/弱",
    "语速偏快",
    "语速偏慢",
    "有明显停顿",
    "声音颤抖/紧张",
    "气声/气泡音",
    "平稳无明显起伏",
  ];

  const ISSUE_TAGS = [
    "真实吻合",
    "套用中性模板",
    "高唤醒跨效价混淆",
    "事实幻觉",
    "闭集词性越界",
    "语速/停顿描述不符",
    "遗漏显著强线索",
  ];

  const state = {
    bundle: null,
    currentRun: "results",
    view: "audit",
    scope: "audit24",
    emotionFilter: "all",
    intensityFilter: "all",
    statusFilter: "all",
    search: "",
    selectedId: null,
    blindMode: false,
    showRefHint: false,
    filteredSamples: [],
    saveTimer: null,
    audioBufferCache: new Map(),
    audioCtx: null,
    waveformPeaks: null,
  };

  const els = {
    runSelect: document.getElementById("runSelect"),
    blindToggleBtn: document.getElementById("blindToggleBtn"),
    blindLabel: document.getElementById("blindLabel"),
    exportCsvLink: document.getElementById("exportCsvLink"),
    exportJsonLink: document.getElementById("exportJsonLink"),
    saveBadge: document.getElementById("saveBadge"),
    scopePills: document.getElementById("scopePills"),
    progressText: document.getElementById("progressText"),
    progressBar: document.getElementById("progressBar"),
    auditView: document.getElementById("auditView"),
    summaryView: document.getElementById("summaryView"),
    searchInput: document.getElementById("searchInput"),
    emotionFilter: document.getElementById("emotionFilter"),
    intensityFilter: document.getElementById("intensityFilter"),
    statusFilter: document.getElementById("statusFilter"),
    sampleCountBar: document.getElementById("sampleCountBar"),
    sampleList: document.getElementById("sampleList"),
    emptyState: document.getElementById("emptyState"),
    clipWorkspace: document.getElementById("clipWorkspace"),
    clipIdTitle: document.getElementById("clipIdTitle"),
    clipMetaTags: document.getElementById("clipMetaTags"),
    truthBadgeWrap: document.getElementById("truthBadgeWrap"),
    prevBtn: document.getElementById("prevBtn"),
    nextBtn: document.getElementById("nextBtn"),
    sentenceText: document.getElementById("sentenceText"),
    origFilename: document.getElementById("origFilename"),
    audioEl: document.getElementById("audioEl"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    replayBtn: document.getElementById("replayBtn"),
    speedGroup: document.getElementById("speedGroup"),
    loopCheckbox: document.getElementById("loopCheckbox"),
    timeDisplay: document.getElementById("timeDisplay"),
    waveformCanvas: document.getElementById("waveformCanvas"),
    heardEmotionSelect: document.getElementById("heardEmotionSelect"),
    featuredCheckbox: document.getElementById("featuredCheckbox"),
    heardCueChips: document.getElementById("heardCueChips"),
    clipCommentInput: document.getElementById("clipCommentInput"),
    acousticWarningBadge: document.getElementById("acousticWarningBadge"),
    acousticGrid: document.getElementById("acousticGrid"),
    toggleRefHintBtn: document.getElementById("toggleRefHintBtn"),
    modelCardsGrid: document.getElementById("modelCardsGrid"),
    summaryAuditMeta: document.getElementById("summaryAuditMeta"),
    humanAuditSummaryTable: document.getElementById("humanAuditSummaryTable"),
    overallMetricsTable: document.getElementById("overallMetricsTable"),
    perEmotionTable: document.getElementById("perEmotionTable"),
    intensityMetricsTable: document.getElementById("intensityMetricsTable"),
    featuredCasesList: document.getElementById("featuredCasesList"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getModels() {
    return state.bundle?.models || [];
  }

  function getAuditScores() {
    return state.bundle?.human_audit?.scores || {};
  }

  function getClipNotes() {
    return state.bundle?.human_audit?.clip_notes || {};
  }

  function ensureClipNote(sid) {
    if (!state.bundle.human_audit.clip_notes[sid]) {
      state.bundle.human_audit.clip_notes[sid] = {
        heard_cues: [],
        heard_emotion: "",
        is_featured_case: false,
        clip_comment: "",
      };
    }
    return state.bundle.human_audit.clip_notes[sid];
  }

  function ensureModelScore(sid, model) {
    if (!state.bundle.human_audit.scores[sid]) {
      state.bundle.human_audit.scores[sid] = {};
    }
    if (!state.bundle.human_audit.scores[sid][model]) {
      state.bundle.human_audit.scores[sid][model] = {
        score: null,
        tags: [],
        rationale: "",
        updated_at: "",
      };
    }
    return state.bundle.human_audit.scores[sid][model];
  }

  function getClipAuditStatus(sid) {
    const models = getModels();
    if (!models.length) return "unscored";
    const sMap = getAuditScores()[sid] || {};
    let scoredCount = 0;
    for (const m of models) {
      const val = sMap[m]?.score;
      if (val === 0 || val === 1 || val === 2) scoredCount += 1;
    }
    if (scoredCount === 0) return "unscored";
    if (scoredCount < models.length) return "partial";
    return "done";
  }

  function hasDisagreementOrInvalid(sid) {
    const models = getModels();
    const preds = new Set();
    let anyInvalid = false;
    let anyWrong = false;
    const sample = state.bundle.samples.find((s) => s.sample_id === sid);
    for (const m of models) {
      const rec = state.bundle.predictions?.[m]?.[sid];
      if (!rec || !rec.valid) anyInvalid = true;
      if (rec) {
        preds.add(rec.pred_emotion);
        if (sample && rec.pred_emotion !== sample.emotion) anyWrong = true;
      }
    }
    return anyInvalid || preds.size > 1 || (anyWrong && preds.size >= 1 && !preds.has(sample?.emotion));
  }

  function hasModelDisagreement(sid) {
    const models = getModels();
    const preds = new Set();
    for (const m of models) {
      const rec = state.bundle.predictions?.[m]?.[sid];
      if (!rec || !rec.valid) return true;
      preds.add(rec.pred_emotion);
    }
    return preds.size > 1;
  }

  function scheduleSave() {
    els.saveBadge.textContent = "保存中...";
    els.saveBadge.classList.add("saving");
    clearTimeout(state.saveTimer);
    state.saveTimer = setTimeout(persistAuditNow, 250);
  }

  async function persistAuditNow() {
    if (!state.bundle) return;
    try {
      const res = await fetch(`/api/audit?run=${encodeURIComponent(state.currentRun)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.bundle.human_audit),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || "Save failed");
      state.bundle.human_audit.updated_at = data.updated_at;
      els.saveBadge.textContent = "已同步到磁盘";
      els.saveBadge.classList.remove("saving");
    } catch (err) {
      els.saveBadge.textContent = "保存失败";
      console.error(err);
    }
  }

  async function loadRun(runName) {
    const res = await fetch(`/api/bundle?run=${encodeURIComponent(runName || "")}`);
    const data = await res.json();
    state.bundle = data;
    state.currentRun = data.current_run;

    els.runSelect.innerHTML = data.runs
      .map((r) => `<option value="${escapeHtml(r)}" ${r === data.current_run ? "selected" : ""}>${escapeHtml(r)}</option>`)
      .join("");
    els.exportCsvLink.href = `/api/export/csv?run=${encodeURIComponent(state.currentRun)}`;
    els.exportJsonLink.href = `/api/export/json?run=${encodeURIComponent(state.currentRun)}`;

    // Populate filters
    els.emotionFilter.innerHTML =
      `<option value="all">全部情绪</option>` +
      data.emotions.map((e) => `<option value="${e}">${e}</option>`).join("");
    els.intensityFilter.innerHTML =
      `<option value="all">全部强度</option>` +
      data.intensities.map((i) => `<option value="${i}">${i}</option>`).join("");

    applyFilters(true);
    updateProgress();
    if (state.view === "summary") renderSummary();
  }

  function applyFilters(resetSelection = false) {
    if (!state.bundle) return;
    const q = state.search.trim().toLowerCase();
    const notes = getClipNotes();

    let list = state.bundle.samples.filter((s) => {
      if (state.scope === "audit24" && !s.in_audit_24) return false;
      if (state.scope === "groups" && !s.group_id) return false;
      if (state.scope === "disagree" && !hasModelDisagreement(s.sample_id)) return false;
      if (state.scope === "featured" && !notes[s.sample_id]?.is_featured_case) return false;

      if (state.emotionFilter !== "all" && s.emotion !== state.emotionFilter) return false;
      if (state.intensityFilter !== "all" && s.intensity !== state.intensityFilter) return false;

      const st = getClipAuditStatus(s.sample_id);
      if (state.statusFilter === "scored" && st !== "done") return false;
      if (state.statusFilter === "unscored" && st === "done") return false;

      if (q) {
        const hay = `${s.sample_id} ${s.sentence_text} ${s.actor_id} ${s.group_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    state.filteredSamples = list;
    els.sampleCountBar.textContent = `当前列表：${list.length} 条样本`;

    if (!list.length) {
      state.selectedId = null;
      renderSampleList();
      els.emptyState.style.display = "block";
      els.clipWorkspace.style.display = "none";
      return;
    }

    els.emptyState.style.display = "none";
    els.clipWorkspace.style.display = "block";

    if (resetSelection || !list.some((s) => s.sample_id === state.selectedId)) {
      state.selectedId = list[0].sample_id;
      loadCurrentAudio();
    }
    renderSampleList();
    renderCurrentClip();
  }

  function updateProgress() {
    if (!state.bundle) return;
    const models = getModels();
    const auditClips = state.bundle.samples.filter((s) => s.in_audit_24);
    const totalPairs = auditClips.length * Math.max(models.length, 1);
    let scoredPairs = 0;
    let doneClips = 0;
    const sMap = getAuditScores();

    for (const s of auditClips) {
      let clipDone = models.length > 0;
      for (const m of models) {
        const v = sMap[s.sample_id]?.[m]?.score;
        if (v === 0 || v === 1 || v === 2) {
          scoredPairs += 1;
        } else {
          clipDone = false;
        }
      }
      if (clipDone) doneClips += 1;
    }

    const pct = totalPairs ? Math.round((scoredPairs / totalPairs) * 100) : 0;
    els.progressText.textContent = `§6.4 核听进度：${scoredPairs}/${totalPairs} 条模型证据 (${doneClips}/${auditClips.length} 条音频)`;
    els.progressBar.style.width = `${pct}%`;
  }

  function renderSampleList() {
    const models = getModels();
    const sMap = getAuditScores();
    const notes = getClipNotes();

    els.sampleList.innerHTML = state.filteredSamples
      .map((s) => {
        const st = getClipAuditStatus(s.sample_id);
        const active = s.sample_id === state.selectedId ? "active" : "";
        const star = notes[s.sample_id]?.is_featured_case ? " ★" : "";
        const truthText = state.blindMode
          ? `${s.sex} · 盲听中`
          : `${s.emotion} · ${s.intensity}`;
        const pills = models
          .map((m) => {
            const sc = sMap[s.sample_id]?.[m]?.score;
            const shortM = m.split(/[- ]/)[0];
            const cls = sc === 0 || sc === 1 || sc === 2 ? `s${sc}` : "";
            const txt = sc === 0 || sc === 1 || sc === 2 ? sc : "-";
            return `<span class="mini-score-pill ${cls}" title="${escapeHtml(m)}">${escapeHtml(shortM)}:${txt}</span>`;
          })
          .join("");

        return `
          <div class="sample-item ${active}" data-sid="${s.sample_id}">
            <div class="sample-item-top">
              <span class="sample-item-id">
                <span class="status-dot ${st}"></span>
                ${s.sample_id}${star}
              </span>
              <span class="mini-scores">${pills}</span>
            </div>
            <div class="sample-item-sub">
              <span>${escapeHtml(truthText)}</span>
              <span>${s.group_id || s.sentence_id}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function getSelectedSample() {
    return state.bundle?.samples.find((s) => s.sample_id === state.selectedId) || null;
  }

  function renderCurrentClip() {
    const s = getSelectedSample();
    if (!s) return;

    els.clipIdTitle.textContent = s.sample_id;
    const metaTags = [
      `<span class="badge">${escapeHtml(s.sex)}</span>`,
      `<span class="badge">演员 ${escapeHtml(s.actor_id)}</span>`,
      `<span class="badge">${s.duration_seconds ? s.duration_seconds.toFixed(2) + "s" : "-"}</span>`,
    ];
    if (s.in_audit_24) metaTags.push(`<span class="badge badge-audit">24条核听集</span>`);
    if (s.group_id) metaTags.push(`<span class="badge badge-group">${escapeHtml(s.group_id)}</span>`);
    els.clipMetaTags.innerHTML = metaTags.join("");

    if (state.blindMode) {
      els.truthBadgeWrap.innerHTML = `<span class="badge badge-blind">盲听已开启（真实标签已隐藏）</span>`;
      els.origFilename.textContent = "";
    } else {
      els.truthBadgeWrap.innerHTML = `
        <span class="badge badge-truth">真实情绪: ${escapeHtml(s.emotion)}</span>
        <span class="badge badge-truth">强度: ${escapeHtml(s.intensity)}</span>
      `;
      els.origFilename.textContent = s.original_filename;
    }

    els.sentenceText.textContent = `“${s.sentence_text}”`;

    // Human observation controls
    const note = ensureClipNote(s.sample_id);
    els.heardEmotionSelect.value = note.heard_emotion || "";
    els.featuredCheckbox.checked = Boolean(note.is_featured_case);
    els.clipCommentInput.value = note.clip_comment || "";

    els.heardCueChips.innerHTML = HEARD_CUES.map((cue) => {
      const sel = note.heard_cues?.includes(cue) ? "selected" : "";
      return `<button class="chip-btn ${sel}" data-cue="${escapeHtml(cue)}" type="button">${escapeHtml(cue)}</button>`;
    }).join("");

    renderAcoustics(s);
    renderModelCards(s);
  }

  function zClass(z) {
    if (z === null || z === undefined) return "";
    if (z >= 1.0) return "z-high";
    if (z <= -1.0) return "z-low";
    return "";
  }

  function fmtZ(z) {
    if (z === null || z === undefined) return "-";
    return (z >= 0 ? "+" : "") + z.toFixed(2) + "z";
  }

  function renderAcoustics(s) {
    const ac = s.acoustics || {};
    if (ac.f0_unreliable) {
      els.acousticWarningBadge.style.display = "inline-block";
      els.acousticWarningBadge.textContent =
        ac.f0_mean_hz === 0
          ? "⚠ F0=0Hz（极弱声/气泡音导致 pYIN 未检出，请以实际听感为准）"
          : "⚠ 浊音占比过低，F0 仅供参考";
    } else {
      els.acousticWarningBadge.style.display = "none";
    }

    const items = [
      {
        label: "平均基频 F0",
        val: ac.f0_mean_hz !== null ? `${ac.f0_mean_hz} Hz` : "-",
        sub: ac.f0_mean_hz === 0 ? "跟踪失效" : `性别内 ${fmtZ(ac.f0_mean_hz_sex_z)}`,
        z: ac.f0_mean_hz === 0 ? null : ac.f0_mean_hz_sex_z,
      },
      {
        label: "音高跨度 / 斜率",
        val: ac.f0_range_semitones !== null ? `${ac.f0_range_semitones} 半音` : "-",
        sub: ac.f0_slope_hz !== null ? `斜率 ${ac.f0_slope_hz > 0 ? "+" : ""}${ac.f0_slope_hz} Hz` : "-",
        z: null,
      },
      {
        label: "平均响度 RMS",
        val: ac.rms_mean_db !== null ? `${ac.rms_mean_db} dB` : "-",
        sub: `性别内 ${fmtZ(ac.rms_mean_db_sex_z)} · 动态 ${ac.dyn_range_db ?? "-"} dB`,
        z: ac.rms_mean_db_sex_z,
      },
      {
        label: "近似语速 (能量峰)",
        val: ac.syllable_rate_hz !== null ? `${ac.syllable_rate_hz} Hz` : "-",
        sub: `性别内 ${fmtZ(ac.syllable_rate_hz_sex_z)}`,
        z: ac.syllable_rate_hz_sex_z,
      },
      {
        label: "句内停顿 (>=120ms)",
        val: ac.pause_count !== null ? `${ac.pause_count} 次` : "-",
        sub: `总停顿 ${ac.pause_total_s ?? 0}s / 语音段 ${ac.speech_span_s ?? "-"}s`,
        z: null,
      },
      {
        label: "频谱质心 / 抖动",
        val: ac.spec_centroid_hz !== null ? `${ac.spec_centroid_hz} Hz` : "-",
        sub: `Jitter ${ac.f0_jitter_pct ?? "-"}% · 浊音比 ${ac.voiced_ratio ?? "-"}`,
        z: null,
      },
    ];

    els.acousticGrid.innerHTML = items
      .map(
        (it) => `
        <div class="ac-metric">
          <div class="ac-label">${escapeHtml(it.label)}</div>
          <div class="ac-val ${zClass(it.z)}">${escapeHtml(it.val)}</div>
          <div class="ac-sub">${escapeHtml(it.sub)}</div>
        </div>
      `
      )
      .join("");
  }

  function renderModelCards(s) {
    const models = getModels();
    const sid = s.sample_id;

    els.modelCardsGrid.innerHTML = models
      .map((model) => {
        const rec = state.bundle.predictions?.[model]?.[sid];
        const scEntry = ensureModelScore(sid, model);
        const refHint = state.bundle.reference_audit?.[sid]?.[model];

        if (!rec) {
          return `
            <div class="model-card">
              <div class="model-card-head">
                <span class="model-name">${escapeHtml(model)}</span>
                <span class="pred-pill pred-invalid">暂无该样本预测记录</span>
              </div>
            </div>
          `;
        }

        const isValid = Boolean(rec.valid) && state.bundle.emotions.includes(rec.pred_emotion);
        const isCorrect = isValid && rec.pred_emotion === s.emotion;

        let predBadge = "";
        if (state.blindMode) {
          predBadge = `<span class="pred-pill pred-neutral">预测: ${escapeHtml(rec.pred_emotion)}</span>`;
        } else if (!isValid) {
          predBadge = `<span class="pred-pill pred-invalid">INVALID (${escapeHtml(rec.error_detail || "格式越界")})</span>`;
        } else if (isCorrect) {
          predBadge = `<span class="pred-pill pred-ok">✓ ${escapeHtml(rec.pred_emotion)}</span>`;
        } else {
          predBadge = `<span class="pred-pill pred-err">✗ ${escapeHtml(rec.pred_emotion)}</span>`;
        }

        const confTxt = rec.confidence !== null && rec.confidence !== undefined ? `置信度 ${rec.confidence}` : "无置信度";
        const latTxt = rec.latency_ms !== null && rec.latency_ms !== undefined ? `${Math.round(rec.latency_ms)} ms` : "";
        const costTxt = rec.cost_usd !== null && rec.cost_usd !== undefined ? `$${rec.cost_usd}` : "";
        const metaTxt = [confTxt, latTxt, costTxt].filter(Boolean).join(" · ");

        const refBlock =
          state.showRefHint && refHint
            ? `
            <div class="ref-hint-box">
              <div>
                <strong>初评参考：${refHint.score} 分</strong> — ${escapeHtml(refHint.rationale)}
              </div>
              <button class="btn btn-sm btn-outline apply-ref-btn" data-model="${escapeHtml(model)}" type="button">填入初评</button>
            </div>`
            : "";

        return `
          <div class="model-card" data-model="${escapeHtml(model)}">
            <div class="model-card-head">
              <span class="model-name">${escapeHtml(model)}</span>
              <div class="model-pred-badges">
                ${predBadge}
                <span class="muted">${escapeHtml(metaTxt)}</span>
              </div>
            </div>

            <div class="evidence-box">${escapeHtml(rec.evidence || "（空 evidence）")}</div>

            <div class="score-btn-group">
              <button class="score-btn ${scEntry.score === 0 ? "active" : ""}" data-score="0" data-model="${escapeHtml(model)}" type="button">
                0 分 · 不符
                <small>矛盾或遗漏显著线索</small>
              </button>
              <button class="score-btn ${scEntry.score === 1 ? "active" : ""}" data-score="1" data-model="${escapeHtml(model)}" type="button">
                1 分 · 笼统
                <small>泛化模板/缺乏细节</small>
              </button>
              <button class="score-btn ${scEntry.score === 2 ? "active" : ""}" data-score="2" data-model="${escapeHtml(model)}" type="button">
                2 分 · 吻合
                <small>具体且符合可听线索</small>
              </button>
            </div>

            <div class="tag-row">
              ${ISSUE_TAGS.map((tag) => {
                const active = scEntry.tags?.includes(tag) ? "selected" : "";
                return `<button class="issue-tag ${active}" data-model="${escapeHtml(model)}" data-tag="${escapeHtml(tag)}" type="button">${escapeHtml(tag)}</button>`;
              }).join("")}
            </div>

            <input
              class="input input-sm rationale-input"
              data-model="${escapeHtml(model)}"
              type="text"
              value="${escapeHtml(scEntry.rationale || "")}"
              placeholder="评分依据（可选，例如：实测音量很弱但模型说平稳正常）..."
            />

            ${refBlock}

            <details class="raw-details">
              <summary>查看 raw_output 原始返回 (${rec.valid ? "valid=true" : "valid=false"})</summary>
              <pre class="raw-pre">${escapeHtml(rec.raw_output || "")}</pre>
            </details>
          </div>
        `;
      })
      .join("");
  }

  /* -------- Audio & Waveform -------- */
  async function loadCurrentAudio() {
    const s = getSelectedSample();
    if (!s) return;
    els.audioEl.pause();
    els.audioEl.src = s.audio_url;
    els.audioEl.playbackRate = getActivePlaybackRate();
    els.audioEl.loop = els.loopCheckbox.checked;
    els.playPauseBtn.textContent = "▶ 播放";
    els.timeDisplay.textContent = `0.00s / ${(s.duration_seconds || 0).toFixed(2)}s`;

    try {
      let buf = state.audioBufferCache.get(s.audio_url);
      if (!buf) {
        if (!state.audioCtx) {
          const Ctx = window.AudioContext || window.webkitAudioContext;
          if (Ctx) state.audioCtx = new Ctx();
        }
        if (state.audioCtx) {
          const resp = await fetch(s.audio_url);
          const arr = await resp.arrayBuffer();
          buf = await state.audioCtx.decodeAudioData(arr);
          state.audioBufferCache.set(s.audio_url, buf);
        }
      }
      if (buf) {
        state.waveformPeaks = computePeaks(buf.getChannelData(0), 220);
        drawWaveform();
      }
    } catch (err) {
      console.warn("Waveform decode fallback:", err);
      state.waveformPeaks = null;
      drawWaveform();
    }
  }

  function computePeaks(samples, bins) {
    const block = Math.max(1, Math.floor(samples.length / bins));
    const peaks = new Float32Array(bins);
    for (let i = 0; i < bins; i++) {
      let maxVal = 0;
      const start = i * block;
      const end = Math.min(samples.length, start + block);
      for (let j = start; j < end; j++) {
        const a = Math.abs(samples[j]);
        if (a > maxVal) maxVal = a;
      }
      peaks[i] = maxVal;
    }
    return peaks;
  }

  function drawWaveform() {
    const canvas = els.waveformCanvas;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, Math.floor(rect.width));
    const height = 76;
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(0, 0, width, height);

    const mid = height / 2;
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(width, mid);
    ctx.stroke();

    const duration = els.audioEl.duration || getSelectedSample()?.duration_seconds || 1;
    const progress = Math.min(1, Math.max(0, (els.audioEl.currentTime || 0) / duration));

    if (state.waveformPeaks) {
      const peaks = state.waveformPeaks;
      const step = width / peaks.length;
      for (let i = 0; i < peaks.length; i++) {
        const x = i * step;
        const barH = Math.max(2, peaks[i] * (height - 10));
        ctx.fillStyle = i / peaks.length <= progress ? "#2563eb" : "#94a3b8";
        ctx.fillRect(x, mid - barH / 2, Math.max(1.5, step - 1), barH);
      }
    }

    const playX = progress * width;
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, height);
    ctx.stroke();
  }

  function getActivePlaybackRate() {
    const btn = els.speedGroup.querySelector(".speed-btn.active");
    return btn ? parseFloat(btn.dataset.rate) : 1.0;
  }

  function togglePlayPause() {
    if (!els.audioEl.src) return;
    if (els.audioEl.paused) {
      els.audioEl.play().catch(console.error);
    } else {
      els.audioEl.pause();
    }
  }

  function navigateClip(delta) {
    if (!state.filteredSamples.length) return;
    const idx = state.filteredSamples.findIndex((s) => s.sample_id === state.selectedId);
    const nextIdx = Math.min(state.filteredSamples.length - 1, Math.max(0, idx + delta));
    if (nextIdx !== idx) {
      state.selectedId = state.filteredSamples[nextIdx].sample_id;
      renderSampleList();
      renderCurrentClip();
      loadCurrentAudio();
      const activeEl = els.sampleList.querySelector(".sample-item.active");
      if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
    }
  }

  /* -------- Summary View Rendering -------- */
  function renderSummary() {
    if (!state.bundle) return;
    const models = getModels();
    const samples = state.bundle.samples;
    const sampleById = Object.fromEntries(samples.map((s) => [s.sample_id, s]));
    const sMap = getAuditScores();
    const notes = getClipNotes();

    // 1. Human Audit Summary
    const humanRows = models.map((model) => {
      let c0 = 0, c1 = 0, c2 = 0;
      let correctTotal = 0, correctLow = 0, wrongHigh = 0;
      const byEmo = Object.fromEntries(state.bundle.emotions.map((e) => [e, []]));

      for (const s of samples) {
        const sc = sMap[s.sample_id]?.[model]?.score;
        if (sc !== 0 && sc !== 1 && sc !== 2) continue;
        if (sc === 0) c0++;
        if (sc === 1) c1++;
        if (sc === 2) c2++;
        byEmo[s.emotion].push(sc);

        const rec = state.bundle.predictions?.[model]?.[s.sample_id];
        const isCorrect = rec && rec.valid && rec.pred_emotion === s.emotion;
        if (isCorrect) {
          correctTotal++;
          if (sc <= 1) correctLow++;
        } else if (sc === 2) {
          wrongHigh++;
        }
      }
      const n = c0 + c1 + c2;
      const mean = n ? ((c1 + 2 * c2) / n).toFixed(2) : "-";
      const lowRatio = correctTotal ? `${correctLow}/${correctTotal} (${Math.round((correctLow / correctTotal) * 100)}%)` : "-";
      const emoStr = state.bundle.emotions
        .map((e) => {
          const arr = byEmo[e];
          const avg = arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2) : "-";
          return `${e}:${avg}`;
        })
        .join(" · ");

      return `
        <tr>
          <td><strong>${escapeHtml(model)}</strong></td>
          <td class="num">${n}</td>
          <td class="num">${c0} (${n ? Math.round((c0 / n) * 100) : 0}%)</td>
          <td class="num">${c1} (${n ? Math.round((c1 / n) * 100) : 0}%)</td>
          <td class="num">${c2} (${n ? Math.round((c2 / n) * 100) : 0}%)</td>
          <td class="num"><strong>${mean}</strong></td>
          <td class="num">${lowRatio}</td>
          <td class="num">${wrongHigh}</td>
          <td class="muted">${escapeHtml(emoStr)}</td>
        </tr>
      `;
    });

    els.summaryAuditMeta.textContent = state.bundle.human_audit.updated_at
      ? `最近保存: ${state.bundle.human_audit.updated_at}`
      : "尚未保存人工评分";

    els.humanAuditSummaryTable.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>模型</th>
            <th class="num">已评条数</th>
            <th class="num">0分(不符)</th>
            <th class="num">1分(笼统)</th>
            <th class="num">2分(吻合)</th>
            <th class="num">均分(/2.0)</th>
            <th class="num">判对但证据≤1分</th>
            <th class="num">判错但证据2分</th>
            <th>各情绪均分</th>
          </tr>
        </thead>
        <tbody>${humanRows.join("")}</tbody>
      </table>
    `;

    // 2. Overall Classification Metrics
    const metrics = state.bundle.metrics || [];
    els.overallMetricsTable.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>模型</th>
            <th class="num">Accuracy</th>
            <th class="num">Macro-F1</th>
            <th class="num">闭集有效率</th>
            <th class="num">纯JSON率</th>
            <th class="num">均值/P95延迟</th>
            <th class="num">置信度(对/错)</th>
            <th class="num">去重证据句</th>
            <th class="num">API费用</th>
          </tr>
        </thead>
        <tbody>
          ${metrics
            .map(
              (m) => `
            <tr>
              <td><strong>${escapeHtml(m.model)}</strong></td>
              <td class="num">${m.accuracy_pct}%</td>
              <td class="num"><strong>${m.macro_f1_pct}%</strong></td>
              <td class="num">${m.valid_rate_pct}% (${m.valid_count}/${m.num_samples})</td>
              <td class="num">${m.strict_json_rate_pct}%</td>
              <td class="num">${m.latency_mean_ms ?? "-"} / ${m.latency_p95_ms ?? "-"} ms</td>
              <td class="num">${m.mean_conf_correct ?? "-"} / ${m.mean_conf_wrong ?? "-"}</td>
              <td class="num">${m.unique_evidence_count}</td>
              <td class="num">${m.total_cost_usd !== null ? "$" + m.total_cost_usd : "-"}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    // 3. Per-Emotion F1
    els.perEmotionTable.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>情绪</th>
            ${metrics.map((m) => `<th class="num">${escapeHtml(m.model)} F1 (P/R)</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${state.bundle.emotions
            .map(
              (e) => `
            <tr>
              <td><strong>${e}</strong></td>
              ${metrics
                .map((m) => {
                  const p = m.per_emotion[e];
                  return `<td class="num"><strong>${p.f1}%</strong> <span class="muted">(${p.precision}/${p.recall})</span></td>`;
                })
                .join("")}
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    // 4. Intensity Table
    els.intensityMetricsTable.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>模型</th>
            <th class="num">Low (25)</th>
            <th class="num">Medium (25)</th>
            <th class="num">High (25)</th>
            <th class="num">Unspecified全集 (45)</th>
            <th class="num">Unspecified去neutral (25)</th>
          </tr>
        </thead>
        <tbody>
          ${metrics
            .map(
              (m) => `
            <tr>
              <td><strong>${escapeHtml(m.model)}</strong></td>
              <td class="num">${m.intensity_accuracy.Low}%</td>
              <td class="num">${m.intensity_accuracy.Medium}%</td>
              <td class="num">${m.intensity_accuracy.High}%</td>
              <td class="num">${m.intensity_accuracy.Unspecified}%</td>
              <td class="num">${m.intensity_non_neutral_accuracy.Unspecified}%</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    // 5. Featured Cases
    const featuredIds = Object.entries(notes)
      .filter(([, v]) => v.is_featured_case)
      .map(([sid]) => sid);

    if (!featuredIds.length) {
      els.featuredCasesList.innerHTML = `<div class="muted">尚未标记任何典型案例。在核听页面勾选“标记为 §6.3 典型错误/分歧案例”后，将自动汇总到此处。</div>`;
    } else {
      els.featuredCasesList.innerHTML = `<div class="featured-list">
        ${featuredIds
          .map((sid) => {
            const s = sampleById[sid];
            const n = notes[sid];
            const predsTxt = models
              .map((m) => `${m}: ${state.bundle.predictions?.[m]?.[sid]?.pred_emotion || "-"}`)
              .join(" | ");
            return `
              <div class="featured-card" data-jump-sid="${sid}">
                <div><strong>${sid}</strong> (${s?.emotion} · ${s?.intensity} · ${s?.sex})</div>
                <div class="muted" style="margin:3px 0;">${escapeHtml(predsTxt)}</div>
                <div>${escapeHtml(n.clip_comment || (n.heard_cues || []).join("、") || "无备注")}</div>
              </div>
            `;
          })
          .join("")}
      </div>`;
    }
  }

  /* -------- Event Wiring -------- */
  els.runSelect.addEventListener("change", (e) => {
    loadRun(e.target.value);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.view = btn.dataset.view;
      if (state.view === "audit") {
        els.auditView.style.display = "grid";
        els.summaryView.style.display = "none";
      } else {
        els.auditView.style.display = "none";
        els.summaryView.style.display = "block";
        renderSummary();
      }
    });
  });

  els.scopePills.addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    els.scopePills.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    state.scope = btn.dataset.scope;
    applyFilters(true);
  });

  els.searchInput.addEventListener("input", (e) => {
    state.search = e.target.value;
    applyFilters(false);
  });
  els.emotionFilter.addEventListener("change", (e) => {
    state.emotionFilter = e.target.value;
    applyFilters(true);
  });
  els.intensityFilter.addEventListener("change", (e) => {
    state.intensityFilter = e.target.value;
    applyFilters(true);
  });
  els.statusFilter.addEventListener("change", (e) => {
    state.statusFilter = e.target.value;
    applyFilters(true);
  });

  els.sampleList.addEventListener("click", (e) => {
    const item = e.target.closest(".sample-item");
    if (!item) return;
    state.selectedId = item.dataset.sid;
    renderSampleList();
    renderCurrentClip();
    loadCurrentAudio();
  });

  els.prevBtn.addEventListener("click", () => navigateClip(-1));
  els.nextBtn.addEventListener("click", () => navigateClip(1));

  els.blindToggleBtn.addEventListener("click", () => {
    state.blindMode = !state.blindMode;
    els.blindToggleBtn.classList.toggle("active-blind", state.blindMode);
    els.blindLabel.textContent = state.blindMode ? "盲听模式：开" : "盲听模式：关";
    renderSampleList();
    renderCurrentClip();
  });

  els.toggleRefHintBtn.addEventListener("click", () => {
    state.showRefHint = !state.showRefHint;
    els.toggleRefHintBtn.textContent = state.showRefHint ? "隐藏现有初评参考" : "显示现有初评参考";
    renderCurrentClip();
  });

  // Audio controls
  els.playPauseBtn.addEventListener("click", togglePlayPause);
  els.replayBtn.addEventListener("click", () => {
    els.audioEl.currentTime = 0;
    els.audioEl.play().catch(console.error);
  });
  els.speedGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".speed-btn");
    if (!btn) return;
    els.speedGroup.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    els.audioEl.playbackRate = parseFloat(btn.dataset.rate);
  });
  els.loopCheckbox.addEventListener("change", () => {
    els.audioEl.loop = els.loopCheckbox.checked;
  });

  els.audioEl.addEventListener("play", () => {
    els.playPauseBtn.textContent = "⏸ 暂停";
    requestAnimationFrame(tickPlayback);
  });
  els.audioEl.addEventListener("pause", () => {
    els.playPauseBtn.textContent = "▶ 播放";
    drawWaveform();
  });
  els.audioEl.addEventListener("ended", () => {
    els.playPauseBtn.textContent = "▶ 播放";
    drawWaveform();
  });
  els.audioEl.addEventListener("timeupdate", () => {
    const dur = els.audioEl.duration || getSelectedSample()?.duration_seconds || 0;
    els.timeDisplay.textContent = `${els.audioEl.currentTime.toFixed(2)}s / ${dur.toFixed(2)}s`;
    drawWaveform();
  });

  function tickPlayback() {
    if (!els.audioEl.paused) {
      drawWaveform();
      requestAnimationFrame(tickPlayback);
    }
  }

  els.waveformCanvas.addEventListener("click", (e) => {
    const rect = els.waveformCanvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const dur = els.audioEl.duration || getSelectedSample()?.duration_seconds || 0;
    if (dur > 0) {
      els.audioEl.currentTime = frac * dur;
      drawWaveform();
    }
  });

  // Human observation inputs
  els.heardCueChips.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    const s = getSelectedSample();
    if (!btn || !s) return;
    const cue = btn.dataset.cue;
    const note = ensureClipNote(s.sample_id);
    const idx = note.heard_cues.indexOf(cue);
    if (idx >= 0) note.heard_cues.splice(idx, 1);
    else note.heard_cues.push(cue);
    renderCurrentClip();
    scheduleSave();
  });

  els.heardEmotionSelect.addEventListener("change", (e) => {
    const s = getSelectedSample();
    if (!s) return;
    ensureClipNote(s.sample_id).heard_emotion = e.target.value;
    scheduleSave();
  });

  els.featuredCheckbox.addEventListener("change", (e) => {
    const s = getSelectedSample();
    if (!s) return;
    ensureClipNote(s.sample_id).is_featured_case = e.target.checked;
    renderSampleList();
    scheduleSave();
  });

  els.clipCommentInput.addEventListener("input", (e) => {
    const s = getSelectedSample();
    if (!s) return;
    ensureClipNote(s.sample_id).clip_comment = e.target.value;
    scheduleSave();
  });

  // Model card scoring & tags
  els.modelCardsGrid.addEventListener("click", (e) => {
    const s = getSelectedSample();
    if (!s) return;

    const scoreBtn = e.target.closest(".score-btn");
    if (scoreBtn) {
      const model = scoreBtn.dataset.model;
      const val = parseInt(scoreBtn.dataset.score, 10);
      const entry = ensureModelScore(s.sample_id, model);
      entry.score = entry.score === val ? null : val;
      entry.updated_at = new Date().toISOString();
      renderCurrentClip();
      renderSampleList();
      updateProgress();
      scheduleSave();
      return;
    }

    const tagBtn = e.target.closest(".issue-tag");
    if (tagBtn) {
      const model = tagBtn.dataset.model;
      const tag = tagBtn.dataset.tag;
      const entry = ensureModelScore(s.sample_id, model);
      const idx = entry.tags.indexOf(tag);
      if (idx >= 0) entry.tags.splice(idx, 1);
      else entry.tags.push(tag);
      entry.updated_at = new Date().toISOString();
      renderCurrentClip();
      scheduleSave();
      return;
    }

    const applyRefBtn = e.target.closest(".apply-ref-btn");
    if (applyRefBtn) {
      const model = applyRefBtn.dataset.model;
      const refHint = state.bundle.reference_audit?.[s.sample_id]?.[model];
      if (!refHint) return;
      const entry = ensureModelScore(s.sample_id, model);
      entry.score = refHint.score;
      entry.rationale = refHint.rationale;
      entry.updated_at = new Date().toISOString();
      renderCurrentClip();
      renderSampleList();
      updateProgress();
      scheduleSave();
    }
  });

  els.modelCardsGrid.addEventListener("input", (e) => {
    const input = e.target.closest(".rationale-input");
    const s = getSelectedSample();
    if (!input || !s) return;
    const entry = ensureModelScore(s.sample_id, input.dataset.model);
    entry.rationale = input.value;
    entry.updated_at = new Date().toISOString();
    scheduleSave();
  });

  els.featuredCasesList.addEventListener("click", (e) => {
    const card = e.target.closest("[data-jump-sid]");
    if (!card) return;
    const sid = card.dataset.jumpSid;
    document.querySelector('.tab-btn[data-view="audit"]').click();
    els.scopePills.querySelector('.pill[data-scope="all"]').click();
    state.selectedId = sid;
    renderSampleList();
    renderCurrentClip();
    loadCurrentAudio();
  });

  // Keyboard shortcuts (ignore while typing in inputs)
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (e.code === "Space") {
      e.preventDefault();
      togglePlayPause();
    } else if (e.key === "a" || e.key === "A") {
      els.audioEl.currentTime = 0;
      els.audioEl.play().catch(console.error);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      navigateClip(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      navigateClip(1);
    } else if (e.key === "r" || e.key === "R") {
      els.blindToggleBtn.click();
    }
  });

  window.addEventListener("resize", drawWaveform);

  loadRun("results").catch((err) => {
    els.progressText.textContent = "加载数据失败，请检查后端服务日志";
    console.error(err);
  });
})();
