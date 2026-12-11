/* Neural Signal Catcher (NSC) UI
 * Local-only research prototype. No external network calls.
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const state = {
    screen: 'dashboard',
    status: null,
    descriptor: null,
    channels: [],
    selectedChannels: new Set(),
    monitorTimer: null,
    monitorPaused: false,
    lastMonitorData: null,
    lastSessions: [],
  };

  function showMessage(id, text, type = 'ok') {
    const el = $(id);
    if (!el) return;
    el.textContent = text;
    el.className = `message show ${type === 'error' ? 'error' : 'ok'}`;
  }
  function clearMessage(id) {
    const el = $(id);
    if (!el) return;
    el.textContent = '';
    el.className = 'message';
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch { data = { ok: false, error: text || res.statusText }; }
    if (!res.ok || data.ok === false) {
      const err = data && data.error ? data.error : `HTTP ${res.status}`;
      throw new Error(err);
    }
    return data;
  }

  function fmt(n, digits = 3) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return '-';
    return Number(n).toFixed(digits);
  }

  function switchScreen(name) {
    state.screen = name;
    $$('.nav-item').forEach((btn) => btn.classList.toggle('active', btn.dataset.screen === name));
    $$('.screen').forEach((s) => s.classList.toggle('active', s.id === `screen-${name}`));
    const titles = {
      dashboard: ['Dashboard', 'Overview of acquisition, experiments, and system status.'],
      monitor: ['Signal Monitor', 'Live synthetic waveform, channel selection, and acquisition controls.'],
      acquisition: ['Acquisition Settings', 'Configure source, session metadata, and recording controls.'],
      experiments: ['Experiment Manager', 'Create, review, and reopen recorded sessions.'],
      processing: ['Signal Processing', 'Filter, inspect PSD/band power, and review quality indicators.'],
      features: ['Feature Explorer', 'Extract numerical features and run the synthetic ML baseline demo.'],
      datasets: ['Dataset Manager', 'Review saved sessions, run integrity checks, and import CSV datasets.'],
      export: ['Export Center', 'Export CSV/JSON bundles or BIDS-inspired metadata bundles.'],
      settings: ['Settings', 'Local application settings, runtime info, and safety scope.'],
    };
    const t = titles[name] || [name, ''];
    $('screen-title').textContent = t[0];
    $('screen-subtitle').textContent = t[1];
    if (name === 'monitor') ensureMonitorRunning();
    if (name === 'experiments' || name === 'dashboard' || name === 'datasets') refreshSessions().catch(() => {});
    if (name === 'settings') refreshStatus().catch(() => {});
  }

  function setStatusPill(status) {
    const pill = $('status-pill');
    const s = (status || 'idle').toLowerCase();
    pill.textContent = s.toUpperCase();
    pill.className = 'status-pill ' + (s === 'running' ? 'running' : s === 'paused' ? 'paused' : s === 'error' ? 'error' : '');
    $('sidebar-status').textContent = `Status: ${s}`;
  }

  async function refreshStatus() {
    try {
      const data = await api('/api/status');
      const st = data.status || {};
      state.status = st;
      setStatusPill(st.state || 'idle');
      $('dash-state').textContent = st.state || 'idle';
      $('dash-source').textContent = `Source: ${st.name || st.source_kind || 'none'} (${st.source_type || '-'})`;
      $('dash-sr').textContent = st.sampling_rate_hz ? String(st.sampling_rate_hz) : '-';
      const samples = st.recorded_samples || 0;
      $('dash-samples').textContent = String(samples);
      const sr = st.sampling_rate_hz || 0;
      $('dash-duration').textContent = `Duration: ${sr ? (samples / sr).toFixed(1) : '0.0'} s`;
      $('dash-last-session').textContent = st.last_saved_experiment_id || 'none';
      $('dash-data-root').textContent = `Data root: ${st.data_root || '-'}`;
      $('monitor-meta').textContent = `Source: ${st.name || '-'} | State: ${st.state || 'idle'} | SR: ${st.sampling_rate_hz || '-'} Hz | Recorded: ${samples} samples`;
      $('settings-runtime').textContent = JSON.stringify(st, null, 2);
      return st;
    } catch (e) {
      $('settings-runtime').textContent = `Status error: ${e.message}`;
    }
  }

  async function loadDescriptor(kind) {
    const data = await api(`/api/source/descriptor?kind=${encodeURIComponent(kind)}`);
    state.descriptor = data.descriptor;
    const d = data.descriptor;
    $('acq-descriptor').textContent = JSON.stringify({ descriptor: d, bandpower_info: data.bandpower_info }, null, 2);
    renderChannelList(d.channels || []);
    return data;
  }

  function renderChannelList(channels) {
    state.channels = channels || [];
    const eeg = state.channels.filter((c) => c.type === 'eeg');
    state.selectedChannels = new Set(eeg.slice(0, 8).map((c) => c.name));
    drawChannelList();
  }

  function drawChannelList() {
    const container = $('channel-list');
    const eeg = state.channels.filter((c) => c.type === 'eeg');
    const list = eeg.length ? eeg : state.channels;
    if (!list.length) {
      container.innerHTML = '<div class="muted small">No channels loaded.</div>';
      return;
    }
    container.innerHTML = '';
    list.forEach((ch) => {
      const row = document.createElement('label');
      row.className = 'channel-item';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = state.selectedChannels.has(ch.name);
      cb.addEventListener('change', () => {
        if (cb.checked) state.selectedChannels.add(ch.name);
        else state.selectedChannels.delete(ch.name);
      });
      const span = document.createElement('span');
      span.textContent = `${ch.name} (row ${ch.row_index}, ${ch.type}, ${ch.units})`;
      row.appendChild(cb);
      row.appendChild(span);
      container.appendChild(row);
    });
  }

  function selectedChannelNames() {
    const names = Array.from(state.selectedChannels);
    return names.length ? names : state.channels.filter((c) => c.type === 'eeg').slice(0, 4).map((c) => c.name);
  }

  function drawWaveform(canvas, seriesMap, timestamps, opts = {}) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#fbfcfd';
    ctx.fillRect(0, 0, w, h);

    const names = Object.keys(seriesMap || {});
    const padL = 48, padR = 12, padT = 12, padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.strokeStyle = '#e5edf4';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i / 4);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    }

    if (!names.length) {
      ctx.fillStyle = '#708299';
      ctx.font = '14px sans-serif';
      ctx.fillText('No signal data', padL + 10, padT + 24);
      return;
    }

    // Compute shared y range across selected series (robust)
    let all = [];
    names.forEach((n) => { (seriesMap[n] || []).forEach((v) => { if (Number.isFinite(v)) all.push(v); }); });
    if (!all.length) return;
    all.sort((a, b) => a - b);
    const q = (p) => all[Math.floor((all.length - 1) * p)];
    let minY = q(0.01), maxY = q(0.99);
    if (!Number.isFinite(minY) || !Number.isFinite(maxY) || minY === maxY) { minY = Math.min(...all); maxY = Math.max(...all); }
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const margin = (maxY - minY) * 0.15;
    minY -= margin; maxY += margin;

    // Y labels
    ctx.fillStyle = '#6a7e91';
    ctx.font = '11px monospace';
    for (let i = 0; i <= 4; i++) {
      const v = maxY - (maxY - minY) * (i / 4);
      const y = padT + (plotH * i / 4);
      ctx.fillText(v.toFixed(1), 4, y + 4);
    }

    // X labels
    const nPts = (seriesMap[names[0]] || []).length;
    const xs = timestamps && timestamps.length === nPts ? timestamps : Array.from({length: nPts}, (_, i) => i);
    const xLabel = (i) => {
      const v = xs[i];
      if (timestamps && timestamps.length === nPts) {
        // show relative seconds from start
        return (v - xs[0]).toFixed(2) + 's';
      }
      return String(v);
    };
    for (let i = 0; i <= 4; i++) {
      const idx = Math.min(nPts - 1, Math.floor((nPts - 1) * i / 4));
      const x = padL + (plotW * i / 4);
      ctx.fillText(xLabel(idx), x - 10, h - 4);
    }

    const colors = ['#1f6f78', '#c05a2b', '#4a6fb3', '#7a4fa0', '#2f8f5b', '#b08a1f', '#c04f7a', '#55606d', '#008b8b', '#8b5a2b'];
    names.forEach((name, ni) => {
      const arr = seriesMap[name] || [];
      if (arr.length < 2) return;
      ctx.strokeStyle = colors[ni % colors.length];
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = padL + (plotW * i / (arr.length - 1));
        const v = arr[i];
        const y = padT + ((maxY - v) / (maxY - minY)) * plotH;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });

    // Legend
    ctx.font = '11px sans-serif';
    let lx = padL + 6, ly = padT + 14;
    names.slice(0, 8).forEach((name, ni) => {
      ctx.fillStyle = colors[ni % colors.length];
      ctx.fillRect(lx, ly - 8, 10, 10);
      ctx.fillStyle = '#40566a';
      ctx.fillText(name, lx + 14, ly);
      lx += ctx.measureText(name).width + 34;
      if (lx > w - 120) { lx = padL + 6; ly += 16; }
    });
  }

  async function monitorTick() {
    if (state.monitorPaused) return;
    try {
      const n = $('monitor-window').value || '500';
      const names = selectedChannelNames();
      const q = names.length ? `&channels=${encodeURIComponent(names.join(','))}` : '';
      const data = await api(`/api/acquisition/latest?n=${encodeURIComponent(n)}${q}`);
      state.lastMonitorData = data;
      drawWaveform($('waveform-canvas'), data.series || {}, data.timestamps || []);
      $('monitor-meta').textContent = `Source: ${data.source_name || '-'} | State: ${data.state || 'idle'} | SR: ${data.sampling_rate_hz || '-'} Hz | Window: ${data.n_samples || 0} samples (display ${data.display_n_samples || 0})`;
    } catch (e) {
      // keep quiet on transient errors during polling
      $('monitor-meta').textContent = `Monitor error: ${e.message}`;
    }
  }

  function ensureMonitorRunning() {
    const interval = Number($('monitor-refresh').value || 500);
    if (state.monitorTimer) clearInterval(state.monitorTimer);
    state.monitorTimer = setInterval(monitorTick, interval);
    monitorTick();
  }

  async function startAcquisition(from = 'acq') {
    const kind = (from === 'acq' ? $('acq-source-kind').value : $('set-source-kind').value) || 'brainflow_synthetic';
    const body = {
      kind,
      config: {
        sampling_rate_hz: Number($('acq-sr').value || 250),
        n_channels: Number($('acq-nch').value || 8),
      },
      participant_pseudonym: $('acq-participant').value || 'participant_001',
      task_description: $('acq-task').value || 'Synthetic acquisition session',
      notes: $('acq-notes').value || '',
      operator_label: $('acq-operator').value || 'project_owner',
    };
    const msg = from === 'mon' ? 'monitor-message' : (from === 'dash' ? 'dash-message' : 'acq-message');
    clearMessage(msg);
    try {
      await api('/api/acquisition/start', { method: 'POST', body: JSON.stringify(body) });
      showMessage(msg, `Acquisition started (${kind}).`, 'ok');
      await refreshStatus();
      await loadDescriptor(kind).catch(() => {});
      ensureMonitorRunning();
    } catch (e) {
      showMessage(msg, e.message, 'error');
    }
  }

  async function stopAcquisition(msgId) {
    clearMessage(msgId);
    try {
      await api('/api/acquisition/stop', { method: 'POST', body: '{}' });
      showMessage(msgId, 'Acquisition stopped.', 'ok');
      await refreshStatus();
    } catch (e) { showMessage(msgId, e.message, 'error'); }
  }

  async function saveRecording(msgId) {
    clearMessage(msgId);
    try {
      const body = {
        participant_pseudonym: $('acq-participant').value || 'participant_001',
        task_description: $('acq-task').value || 'Synthetic acquisition session',
        notes: $('acq-notes').value || '',
        operator_label: $('acq-operator').value || 'project_owner',
      };
      const data = await api('/api/recording/save', { method: 'POST', body: JSON.stringify(body) });
      showMessage(msgId, `Saved session ${data.experiment_id} (${data.samples} samples).`, 'ok');
      await refreshStatus();
      await refreshSessions();
    } catch (e) { showMessage(msgId, e.message, 'error'); }
  }

  async function refreshSessions() {
    try {
      const data = await api('/api/experiments');
      state.lastSessions = data.experiments || [];
      renderSessionsTable($('dash-sessions-table').querySelector('tbody'), state.lastSessions, false);
      renderSessionsTable($('exp-table').querySelector('tbody'), state.lastSessions, true);
      renderDatasetTable($('ds-table').querySelector('tbody'), state.lastSessions);
    } catch (e) {
      // ignore on startup
    }
  }

  function renderSessionsTable(tbody, sessions, withAction) {
    tbody.innerHTML = '';
    if (!sessions.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = withAction ? 7 : 7;
      td.className = 'muted';
      td.textContent = 'No sessions yet.';
      tr.appendChild(td); tbody.appendChild(tr);
      return;
    }
    sessions.slice(0, 50).forEach((s) => {
      const tr = document.createElement('tr');
      const cols = [s.experiment_id, s.created_at_utc || '-', s.status || '-', s.source_type || '-', s.data_origin || '-', s.sampling_rate_hz ?? '-', s.task_description || '-'];
      cols.forEach((v) => { const td = document.createElement('td'); td.textContent = String(v); tr.appendChild(td); });
      if (withAction) {
        // replace last col by task and add action
        // actually we built 7 cols; add action as 7th? adjust: table header has 7 cols including action
        tr.removeChild(tr.lastChild);
        const tdTask = document.createElement('td'); tdTask.textContent = String(s.task_description || '-'); tr.appendChild(tdTask);
        const tdBtn = document.createElement('td');
        const btn = document.createElement('button');
        btn.className = 'link-btn'; btn.textContent = 'Open';
        btn.addEventListener('click', () => loadExperiment(s.experiment_id));
        tdBtn.appendChild(btn); tr.appendChild(tdBtn);
      }
      tbody.appendChild(tr);
    });
  }

  function renderDatasetTable(tbody, sessions) {
    tbody.innerHTML = '';
    if (!sessions.length) {
      const tr = document.createElement('tr'); const td = document.createElement('td');
      td.colSpan = 6; td.className = 'muted'; td.textContent = 'No sessions yet.'; tr.appendChild(td); tbody.appendChild(tr); return;
    }
    sessions.forEach((s) => {
      const tr = document.createElement('tr');
      [s.experiment_id, s.created_at_utc || '-', s.data_origin || '-', s.sampling_rate_hz ?? '-', s.status || '-'].forEach((v) => {
        const td = document.createElement('td'); td.textContent = String(v); tr.appendChild(td);
      });
      const td = document.createElement('td');
      const btn = document.createElement('button');
      btn.className = 'link-btn'; btn.textContent = 'Check';
      btn.addEventListener('click', async () => {
        try {
          const data = await api('/api/experiments/integrity', { method: 'POST', body: JSON.stringify({ experiment_id: s.experiment_id }) });
          $('ds-integrity').textContent = JSON.stringify(data.report, null, 2);
        } catch (e) {
          $('ds-integrity').textContent = `Error: ${e.message}`;
        }
      });
      td.appendChild(btn); tr.appendChild(td);
      tbody.appendChild(tr);
    });
  }

  async function loadExperiment(id) {
    try {
      const data = await api(`/api/experiments/load?id=${encodeURIComponent(id)}`);
      $('exp-details').textContent = JSON.stringify({ manifest: data.manifest, integrity: data.integrity }, null, 2);
      $('export-exp-id').value = id;
    } catch (e) {
      $('exp-details').textContent = `Error: ${e.message}`;
    }
  }

  async function runProcessing() {
    clearMessage('proc-message');
    try {
      const body = {
        window_s: Number($('proc-window').value || 4),
        detrend: $('proc-detrend').checked,
        notch: $('proc-notch').value !== 'off',
        notch_type: $('proc-notch').value === 'off' ? 'fifty' : $('proc-notch').value,
        bandpass: $('proc-bandpass').checked,
        low_hz: Number($('proc-low').value || 1.0),
        high_hz: Number($('proc-high').value || 40.0),
        baseline: $('proc-baseline').checked,
      };
      const data = await api('/api/processing/run', { method: 'POST', body: JSON.stringify(body) });
      $('proc-results').textContent = JSON.stringify({
        steps: data.steps,
        bandpowers: data.bandpowers,
        quality: data.quality,
        notes: data.notes,
        sampling_rate_hz: data.sampling_rate_hz,
        window_s: data.window_s,
        n_samples: data.n_samples,
      }, null, 2);
      drawWaveform($('proc-raw-canvas'), data.preview?.raw || {}, null);
      drawWaveform($('proc-out-canvas'), data.preview?.processed || {}, null);
      // PSD plot
      if (data.psd && data.psd.freqs_hz && data.psd.mean_psd) {
        drawPsd($('proc-psd-canvas'), data.psd.freqs_hz, data.psd.mean_psd);
      }
      showMessage('proc-message', 'Processing completed (raw data unchanged).', 'ok');
    } catch (e) {
      showMessage('proc-message', e.message, 'error');
    }
  }

  function drawPsd(canvas, freqs, values) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#fbfcfd'; ctx.fillRect(0, 0, w, h);
    const padL = 55, padR = 12, padT = 12, padB = 28;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const n = Math.min(freqs.length, values.length);
    if (n < 2) return;
    const maxF = Math.min(60, freqs[n-1]);
    const pts = [];
    for (let i = 0; i < n; i++) { if (freqs[i] <= maxF) pts.push({x: freqs[i], y: values[i]}); }
    if (pts.length < 2) return;
    const ys = pts.map(p => p.y);
    let minY = Math.min(...ys), maxY = Math.max(...ys);
    if (minY === maxY) { maxY = minY + 1; }
    const margin = (maxY - minY) * 0.1;
    minY -= margin; maxY += margin;
    ctx.strokeStyle = '#e5edf4'; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) { const y = padT + plotH * i/4; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w-padR, y); ctx.stroke(); }
    ctx.fillStyle = '#6a7e91'; ctx.font = '11px monospace';
    for (let i = 0; i <= 4; i++) { const v = maxY - (maxY-minY)*i/4; ctx.fillText(v.toExponential(1), 2, padT + plotH*i/4 + 4); }
    for (let f = 0; f <= maxF; f += 10) { const x = padL + (f/maxF)*plotW; ctx.fillText(String(f)+'Hz', x-10, h-4); ctx.strokeStyle='#eef3f7'; ctx.beginPath(); ctx.moveTo(x,padT); ctx.lineTo(x,padT+plotH); ctx.stroke(); }
    ctx.strokeStyle = '#1f6f78'; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.forEach((p, i) => {
      const x = padL + (p.x / maxF) * plotW;
      const y = padT + ((maxY - p.y) / (maxY - minY)) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  async function runFeatures() {
    clearMessage('feat-message');
    try {
      const body = {
        window_s: Number($('feat-window').value || 4),
        detrend: $('feat-detrend').checked,
        bandpass: $('feat-bandpass').checked,
        low_hz: 1.0, high_hz: 40.0,
      };
      const data = await api('/api/features/run', { method: 'POST', body: JSON.stringify(body) });
      const res = data.result;
      $('feat-details').textContent = JSON.stringify(res, null, 2);
      const tbody = $('feat-table').querySelector('tbody');
      tbody.innerHTML = '';
      (res.features || []).forEach((f) => {
        const tr = document.createElement('tr');
        const vals = [f.channel_name, f.mean, f.std, f.rms, f.signal_power, f.relative_band_power_alpha, f.relative_band_power_beta, f.spectral_entropy];
        vals.forEach((v, i) => {
          const td = document.createElement('td');
          td.textContent = i === 0 ? String(v) : (v === null || v === undefined ? '-' : fmt(v, 4));
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      showMessage('feat-message', `Extracted features for ${(res.features || []).length} channels.`, 'ok');
    } catch (e) {
      showMessage('feat-message', e.message, 'error');
    }
  }

  async function runMlDemo() {
    clearMessage('ml-message');
    $('ml-result').textContent = 'Running synthetic ML demo...';
    try {
      const data = await api('/api/ml/run_demo', { method: 'POST', body: JSON.stringify({ seed: 42 }) });
      $('ml-result').textContent = JSON.stringify(data.report, null, 2);
      showMessage('ml-message', 'ML demo completed (synthetic labels only).', 'ok');
    } catch (e) {
      showMessage('ml-message', e.message, 'error');
      $('ml-result').textContent = `Error: ${e.message}`;
    }
  }

  async function runExport() {
    clearMessage('export-message');
    try {
      const body = {
        experiment_id: $('export-exp-id').value.trim(),
        kind: $('export-kind').value,
      };
      const data = await api('/api/export/bundle', { method: 'POST', body: JSON.stringify(body) });
      $('export-result').textContent = JSON.stringify(data, null, 2);
      showMessage('export-message', `Export created at: ${data.path}`, 'ok');
    } catch (e) {
      showMessage('export-message', e.message, 'error');
    }
  }

  async function importCsv() {
    clearMessage('import-message');
    try {
      const body = {
        csv_path: $('import-path').value.trim(),
        sampling_rate_hz: Number($('import-sr').value || 250),
        participant_pseudonym: $('import-participant').value || 'participant_imported',
        task_description: $('import-task').value || 'Imported dataset',
        notes: $('import-notes').value || '',
      };
      const data = await api('/api/experiments/import_csv', { method: 'POST', body: JSON.stringify(body) });
      showMessage('import-message', `Imported as ${data.manifest.experiment_id}`, 'ok');
      await refreshSessions();
    } catch (e) {
      showMessage('import-message', e.message, 'error');
    }
  }

  function bindEvents() {
    $$('.nav-item').forEach((btn) => btn.addEventListener('click', () => switchScreen(btn.dataset.screen)));
    $('dash-start').addEventListener('click', () => startAcquisition('acq'));
    $('dash-stop').addEventListener('click', () => stopAcquisition('dash-message'));
    $('dash-save').addEventListener('click', () => saveRecording('dash-message'));
    $('dash-open-monitor').addEventListener('click', () => switchScreen('monitor'));
    $('dash-refresh-sessions').addEventListener('click', () => refreshSessions());

    $('monitor-toggle').addEventListener('click', () => {
      state.monitorPaused = !state.monitorPaused;
      $('monitor-toggle').textContent = state.monitorPaused ? 'Resume view' : 'Pause view';
      if (!state.monitorPaused) monitorTick();
    });
    $('monitor-refresh').addEventListener('change', () => ensureMonitorRunning());
    $('monitor-select-all').addEventListener('click', () => {
      const eeg = state.channels.filter((c) => c.type === 'eeg');
      state.selectedChannels = new Set(eeg.map((c) => c.name));
      drawChannelList();
    });
    $('mon-start').addEventListener('click', () => startAcquisition('mon'));
    $('mon-stop').addEventListener('click', () => stopAcquisition('monitor-message'));
    $('mon-pause').addEventListener('click', async () => {
      clearMessage('monitor-message');
      try { await api('/api/acquisition/pause', { method: 'POST', body: '{}' }); showMessage('monitor-message', 'Paused.', 'ok'); await refreshStatus(); }
      catch (e) { showMessage('monitor-message', e.message, 'error'); }
    });
    $('mon-resume').addEventListener('click', async () => {
      clearMessage('monitor-message');
      try { await api('/api/acquisition/resume', { method: 'POST', body: '{}' }); showMessage('monitor-message', 'Resumed.', 'ok'); await refreshStatus(); }
      catch (e) { showMessage('monitor-message', e.message, 'error'); }
    });
    $('mon-marker').addEventListener('click', async () => {
      clearMessage('monitor-message');
      try {
        await api('/api/acquisition/marker', { method: 'POST', body: JSON.stringify({ label: $('marker-label').value || 'marker', value: 1.0 }) });
        showMessage('monitor-message', 'Marker inserted.', 'ok');
        $('marker-label').value = '';
      } catch (e) { showMessage('monitor-message', e.message, 'error'); }
    });

    $('acq-load-descriptor').addEventListener('click', async () => {
      clearMessage('acq-message');
      try { await loadDescriptor($('acq-source-kind').value); showMessage('acq-message', 'Descriptor loaded.', 'ok'); }
      catch (e) { showMessage('acq-message', e.message, 'error'); }
    });
    $('acq-start').addEventListener('click', () => startAcquisition('acq'));
    $('acq-stop').addEventListener('click', () => stopAcquisition('acq-message'));
    $('acq-save').addEventListener('click', () => saveRecording('acq-message'));

    $('exp-refresh').addEventListener('click', () => refreshSessions());
    $('ds-refresh').addEventListener('click', () => refreshSessions());
    $('proc-run').addEventListener('click', runProcessing);
    $('feat-run').addEventListener('click', runFeatures);
    $('ml-run').addEventListener('click', runMlDemo);
    $('export-run').addEventListener('click', runExport);
    $('import-run').addEventListener('click', importCsv);
    $('settings-apply').addEventListener('click', async () => {
      $('acq-source-kind').value = $('set-source-kind').value;
      $('monitor-window').value = $('set-monitor-window').value;
      showMessage('settings-message', 'UI settings applied.', 'ok');
      try { await loadDescriptor($('set-source-kind').value); } catch {}
    });
  }

  async function init() {
    bindEvents();
    // clock
    const tickClock = () => { $('clock').textContent = new Date().toISOString().replace('T', ' ').replace(/\.\d+Z$/, ' UTC'); };
    tickClock(); setInterval(tickClock, 1000);

    await refreshStatus();
    try {
      await loadDescriptor($('acq-source-kind').value);
    } catch (e) {
      // If BrainFlow is unavailable, fall back to simulated source descriptor.
      try {
        $('acq-source-kind').value = 'synthetic_nsc';
        $('set-source-kind').value = 'synthetic_nsc';
        await loadDescriptor('synthetic_nsc');
        showMessage('dash-message', `BrainFlow unavailable; using NSC simulated fallback. (${e.message})`, 'error');
      } catch (e2) {
        showMessage('dash-message', `No signal source available: ${e2.message}`, 'error');
      }
    }
    await refreshSessions();
    ensureMonitorRunning();
    setInterval(refreshStatus, 2000);
  }

  init().catch((e) => {
    console.error(e);
    showMessage('dash-message', `UI init error: ${e.message}`, 'error');
  });
})();
