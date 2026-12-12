(() => {
  const $ = (id) => document.getElementById(id);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const state = { lastSim: null, lastReport: null, experiments: [], vizPlaying: false, vizT: 0, vizTimer: null };

  function msg(id, text, type='ok'){ const el=$(id); if(!el) return; el.textContent=text; el.className='msg show '+(type==='error'?'error':'ok'); }
  function clearMsg(id){ const el=$(id); if(!el) return; el.textContent=''; el.className='msg'; }
  async function api(path, opts={}){
    const res = await fetch(path, {headers:{'Content-Type':'application/json'}, ...opts});
    const data = await res.json();
    if(!res.ok || data.ok===false) throw new Error(data.error || ('HTTP '+res.status));
    return data;
  }

  function switchScreen(name){
    $$('.nav-item').forEach(b=>b.classList.toggle('active', b.dataset.screen===name));
    $$('.screen').forEach(s=>s.classList.toggle('active', s.id==='screen-'+name));
    const titles = {
      dashboard:['Dashboard','Overview of the NeuroCore experiment platform.'],
      simulator:['Neural Simulator','Configure and run the hidden spiking simulator.'],
      visualizer:['Activity Visualizer','Real simulation activity: network, spikes, population signals.'],
      measurements:['Measurement Monitor','Measurement catalog and gateway-filtered observation schema.'],
      experiment:['Experiment Builder','Run blind decoding experiments with feedback.'],
      datasets:['Dataset Manager','Generate, version, verify, and export observation datasets.'],
      validation:['Validation & Robustness','Splits, ablations, negative controls, and robustness sweeps.'],
      decoder:['AI Decoder / Training','Compare baselines, supervised, and reward-modulated decoders.'],
      evaluation:['Evaluation Dashboard','Confusion matrix and per-model metrics.'],
      history:['Experiment History','Saved experiment records.'],
      settings:['Config & Settings','Scope, safety, and runtime info.'],
    };
    const t=titles[name]||[name,'']; $('title').textContent=t[0]; $('subtitle').textContent=t[1];
    if(name==='measurements') loadCatalog().catch(()=>{});
    if(name==='history') loadHistory().catch(()=>{});
    if(name==='datasets') loadDatasets().catch(()=>{});
    if(name==='validation') loadSplits().catch(()=>{});
    if(name==='settings') loadStatus().catch(()=>{});
  }

  async function loadStatus(){
    try{ const d=await api('/api/status'); $('settings-runtime').textContent=JSON.stringify(d,null,2); return d; }catch(e){ $('settings-runtime').textContent='Error: '+e.message; }
  }

  async function loadCatalog(){
    if($('measurement-catalog').textContent !== 'Loading...') return;
    try{ const d=await api('/api/measurement_catalog'); $('measurement-catalog').textContent = JSON.stringify(d,null,2); }
    catch(e){ $('measurement-catalog').textContent='Error: '+e.message; }
  }

  function getSimConfig(prefix){
    return {
      stimulus: $(prefix+'stimulus')?.value || 'cat',
      model: $(prefix+'model')?.value || 'lif',
      n_excitatory: Number($(prefix+'exc')?.value || 80),
      n_inhibitory: Number($(prefix+'inh')?.value || 20),
      duration_ms: Number($(prefix+'duration')?.value || 300),
      dt_ms: Number($(prefix+'dt')?.value || 1),
      noise_std_mv: Number($(prefix+'noise')?.value || 0.8),
      seed: Number($(prefix+'seed')?.value || 7),
      modality: $(prefix+'modality')?.value || 'extracellular_sim',
    };
  }

  function drawNetwork(viz, tMs){
    const c=$('network-canvas'); const ctx=c.getContext('2d'); const w=c.width,h=c.height;
    ctx.clearRect(0,0,w,h); ctx.fillStyle='#fbfcfd'; ctx.fillRect(0,0,w,h);
    if(!viz){ ctx.fillStyle='#708299'; ctx.font='14px sans-serif'; ctx.fillText('Run a simulation to see network activity.', 20, 30); return; }
    const pos = new Map((viz.positions||[]).map(p=>[p.id,p]));
    // edges
    ctx.strokeStyle='rgba(120,140,160,0.15)'; ctx.lineWidth=0.6;
    (viz.edges||[]).forEach(e=>{
      const a=pos.get(e.pre), b=pos.get(e.post); if(!a||!b) return;
      ctx.beginPath(); ctx.moveTo(a.x+150,a.y+20); ctx.lineTo(b.x+150,b.y+20); ctx.stroke();
    });
    // active spikes at current time
    const active = new Set();
    (viz.raster||[]).forEach(r=>{
      const times=r.times_ms||[];
      // active if spiked within last 10ms
      for(let i=0;i<times.length;i++){ if(times[i] <= tMs && times[i] >= tMs-10){ active.add(r.neuron); break; } }
    });
    // nodes
    (viz.positions||[]).forEach(p=>{
      const x=p.x+150, y=p.y+20;
      const isActive = active.has(p.id);
      ctx.beginPath();
      ctx.arc(x,y, isActive?7:4, 0, Math.PI*2);
      if(isActive){ ctx.fillStyle = p.type==='inh' ? '#ff8a3d' : '#39c46a'; }
      else { ctx.fillStyle = p.type==='inh' ? '#e7b08a' : '#9cc9ad'; }
      ctx.fill();
      ctx.strokeStyle = p.type==='inh' ? '#b86a3a' : '#5d9c77';
      ctx.lineWidth=1;
      ctx.stroke();
    });
    // legend
    ctx.fillStyle='#40566a'; ctx.font='12px sans-serif';
    ctx.fillText('Green=excitatory, Orange=inhibitory, Bright=spike near current time', 16, h-12);
    ctx.fillText(`t = ${tMs.toFixed(0)} ms`, 16, 20);
  }

  function drawSeries(canvas, series, labels, colors, opts={}){
    const ctx=canvas.getContext('2d'); const w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h); ctx.fillStyle='#fbfcfd'; ctx.fillRect(0,0,w,h);
    const padL=45,padR=10,padT=10,padB=24,plotW=w-padL-padR,plotH=h-padT-padB;
    if(!series || !series.length || !series[0] || series[0].length===0){ ctx.fillStyle='#708299'; ctx.font='13px sans-serif'; ctx.fillText('No data',20,30); return; }
    const all = series.flat().filter(v=>Number.isFinite(v));
    let minY=Math.min(...all), maxY=Math.max(...all); if(minY===maxY){minY-=1;maxY+=1;} const m=(maxY-minY)*0.1; minY-=m; maxY+=m;
    ctx.strokeStyle='#e5edf4'; for(let i=0;i<=4;i++){ const y=padT+plotH*i/4; ctx.beginPath(); ctx.moveTo(padL,y); ctx.lineTo(w-padR,y); ctx.stroke(); }
    ctx.fillStyle='#6a7e91'; ctx.font='11px monospace';
    for(let i=0;i<=4;i++){ const v=maxY-(maxY-minY)*i/4; ctx.fillText(v.toFixed(1),4,padT+plotH*i/4+4); }
    const n=series[0].length; const xs=(opts.x||Array.from({length:n},(_,i)=>i));
    for(let i=0;i<=4;i++){ const idx=Math.min(n-1,Math.floor((n-1)*i/4)); const x=padL+plotW*i/4; ctx.fillText(String(Math.round(xs[idx])),x-8,h-4); }
    series.forEach((arr,si)=>{
      ctx.strokeStyle=colors[si%colors.length]; ctx.lineWidth=1.4; ctx.beginPath();
      arr.forEach((v,i)=>{ const x=padL+plotW*i/(arr.length-1||1); const y=padT+((maxY-v)/(maxY-minY))*plotH; if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
      ctx.stroke();
    });
    labels.forEach((lab,i)=>{ ctx.fillStyle=colors[i%colors.length]; ctx.fillRect(padL+6+i*120,padT+4,10,10); ctx.fillStyle='#40566a'; ctx.fillText(lab,padL+20+i*120,padT+13); });
  }

  function renderViz(viz){
    state.lastSimViz = viz;
    $('viz-time').max = String(viz?.time_ms?.[viz.time_ms.length-1] || 300);
    $('viz-time').value = '0'; state.vizT = 0;
    $('viz-meta').textContent = viz ? `Showing ${viz.n_neurons_shown} neurons, ${viz.n_steps_shown} time points. Data from actual simulation.` : 'No data.';
    drawNetwork(viz, 0);
    drawSeries($('pop-canvas'), [viz?.population_rate_hz||[]], ['population rate (Hz)'], ['#2a5f78'], {x: viz?.time_ms||[]});
    const mem = viz?.membrane_sample || {};
    const keys = Object.keys(mem).slice(0,4);
    drawSeries($('mem-canvas'), keys.map(k=>mem[k]), keys.map(k=>'n'+k), ['#2a5f78','#c05a2b','#4a6fb3','#7a4fa0'], {x: viz?.time_ms||[]});
  }

  function setVizTime(t){
    state.vizT = t; $('viz-time').value = String(t); $('viz-time-label').textContent = `${Math.round(t)} ms`;
    drawNetwork(state.lastSimViz, t);
  }

  function playViz(){
    if(state.vizPlaying) return;
    state.vizPlaying = true;
    const maxT = Number($('viz-time').max || 300);
    state.vizTimer = setInterval(()=>{
      if(!state.vizPlaying) return;
      let t = state.vizT + 5;
      if(t > maxT) t = 0;
      setVizTime(t);
    }, 60);
  }
  function pauseViz(){ state.vizPlaying=false; if(state.vizTimer){ clearInterval(state.vizTimer); state.vizTimer=null; } }

  async function runSimulation(){
    clearMsg('sim-msg');
    try{
      msg('dash-msg','Running simulation...','ok');
      const body = getSimConfig('sim-');
      const d = await api('/api/simulate', {method:'POST', body: JSON.stringify(body)});
      state.lastSim = d;
      $('sim-summary').textContent = JSON.stringify({controller_ground_truth: d.controller_ground_truth, observation_summary: d.observation_summary, observation_schema: d.observation_schema, notes: d.notes}, null, 2);
      $('measurement-summary').textContent = JSON.stringify({observation_schema: d.observation_schema, observation_summary: d.observation_summary}, null, 2);
      renderViz(d.visualization);
      msg('sim-msg', `Simulation complete for stimulus "${d.controller_ground_truth.stimulus}". Observation exported via gateway.`, 'ok');
      msg('dash-msg', `Simulation complete (stimulus: ${d.controller_ground_truth.stimulus}). Open visualizer to inspect.`, 'ok');
    }catch(e){ msg('sim-msg', e.message, 'error'); msg('dash-msg', e.message, 'error'); }
  }

  function renderComparison(report){
    state.lastReport = report;
    const tbody = $('decoder-table').querySelector('tbody'); tbody.innerHTML='';
    const results = report.results || {};
    const notes = {
      random:'Chance baseline (no learning).',
      majority:'Always predicts most common training label.',
      rate_centroid:'Nearest centroid on observation feature vector.',
      softmax_supervised:'Supervised logistic regression on observation features.',
      temporal_conv:'Small causal temporal-conv decoder (TCN-lite, NumPy) on observation sequences.',
      reward_modulated:'Reward-feedback online decoder (decoder-side reward-modulated updates).',
      negative_control_shuffled_labels_softmax:'Negative control: trained on shuffled labels (should be near chance).'
    };
    const rows = Object.entries(results).map(([name,r])=>({name, acc:r.accuracy, f1:r.macro_f1, notes: notes[name]||''}));
    rows.forEach(r=>{
      const tr=document.createElement('tr');
      const res = (state.lastReport.results||{})[r.name] || {};
      const ci = res.confidence_intervals && res.confidence_intervals.accuracy;
      const accTxt = (r.acc*100).toFixed(1)+'%' + (ci ? ` [${(ci.low*100).toFixed(1)}-${(ci.high*100).toFixed(1)}]` : '');
      [r.name, accTxt, (r.f1*100).toFixed(1)+'%', r.notes].forEach(v=>{ const td=document.createElement('td'); td.textContent=v; tr.appendChild(td); });
      tbody.appendChild(tr);
    });
    $('decoder-details').textContent = JSON.stringify(results, null, 2);
    $('dash-result').textContent = JSON.stringify({
      experiment_id: report.experiment_id, modality: report.modality, stimuli: report.stimuli,
      evaluation_mode: report.evaluation_mode || 'within_config',
      n_train: report.n_train, n_test: report.n_test, elapsed_seconds: report.elapsed_seconds,
      accuracy: Object.fromEntries(Object.entries(results).map(([k,v])=>[k, v.accuracy]))
    }, null, 2);
    $('dash-last-exp').textContent = report.experiment_id || 'n/a';
    const nonControl = rows.filter(r => !r.name.startsWith('negative_control'));
    const best = (nonControl.length?nonControl:rows).reduce((a,b)=>a.acc>b.acc?a:b, (nonControl.length?nonControl:rows)[0]);
    $('dash-last-acc').textContent = best ? `Best (non-control): ${best.name} ${(best.acc*100).toFixed(1)}%` : '-';

    // evaluation
    const sel=$('eval-model'); sel.innerHTML='';
    Object.keys(results).forEach(name=>{ const o=document.createElement('option'); o.value=name; o.textContent=name; sel.appendChild(o); });
    sel.onchange = ()=>renderConfusion(report, sel.value);
    if(Object.keys(results).length) { sel.value='softmax_supervised' in results ? 'softmax_supervised' : Object.keys(results)[0]; renderConfusion(report, sel.value); }
  }

  function renderConfusion(report, modelName){
    const r = (report.results||{})[modelName]; if(!r) return;
    const labels = r.labels || [];
    const cm = r.confusion_matrix || [];
    let html = '<table class="cm"><tr><th>True \\ Pred</th>' + labels.map(l=>`<th>${l}</th>`).join('') + '</tr>';
    labels.forEach((lab,i)=>{
      html += `<tr><th>${lab}</th>` + labels.map((_,j)=>{ const v=(cm[i]&&cm[i][j])||0; const bg = i===j ? 'background:#e8f6ef;font-weight:700' : (v>0?'background:#fff7f0':''); return `<td style="${bg}">${v}</td>`; }).join('') + '</tr>';
    });
    html += '</table>';
    $('confusion-matrix').innerHTML = html;
    $('eval-metrics').textContent = JSON.stringify(r, null, 2);
  }

  async function runExperiment(){
    clearMsg('exp-msg');
    msg('exp-msg','Running experiment (simulation + training + evaluation)... this may take a moment.','ok');
    try{
      const body = {
        stimuli: $('exp-stimuli').value,
        modality: $('exp-modality').value,
        model: $('exp-model').value,
        repeats_train: Number($('exp-train').value||6),
        repeats_test: Number($('exp-test').value||3),
        n_excitatory: Number($('exp-exc').value||80),
        n_inhibitory: Number($('exp-inh').value||20),
        duration_ms: Number($('exp-duration').value||300),
        dt_ms: 1.0,
        noise_std_mv: Number($('exp-noise').value||0.8),
        seed: Number($('exp-seed').value||42),
        evaluation_mode: $('exp-eval-mode').value || 'within_config',
      };
      const d = await api('/api/experiment/run', {method:'POST', body: JSON.stringify(body)});
      renderComparison(d.report);
      msg('exp-msg', `Experiment ${d.report.experiment_id} complete (${d.report.evaluation_mode}).`, 'ok');
      await loadHistory();
      switchScreen('decoder');
    }catch(e){ msg('exp-msg', e.message, 'error'); }
  }

  async function loadHistory(){
    try{
      const d = await api('/api/experiments');
      state.experiments = d.experiments||[];
      const tbody = $('history-table').querySelector('tbody'); tbody.innerHTML='';
      if(!state.experiments.length){ tbody.innerHTML='<tr><td colspan="6" class="muted">No saved experiments yet.</td></tr>'; return; }
      state.experiments.forEach(exp=>{
        const tr=document.createElement('tr');
        [exp.experiment_id, exp.saved_at_utc||'-', exp.modality||'-', (exp.stimuli||[]).join(','), `${exp.n_train||'-'}/${exp.n_test||'-'}`].forEach(v=>{ const td=document.createElement('td'); td.textContent=String(v); tr.appendChild(td); });
        const td=document.createElement('td'); const btn=document.createElement('button'); btn.className='link-btn'; btn.textContent='Open';
        btn.onclick=async()=>{ try{ const r=await api('/api/experiments/get?id='+encodeURIComponent(exp.experiment_id)); $('history-detail').textContent=JSON.stringify(r.experiment,null,2); renderComparison(r.experiment); }catch(e){ $('history-detail').textContent='Error: '+e.message; } };
        td.appendChild(btn); tr.appendChild(td); tbody.appendChild(tr);
      });
    }catch(e){ /* ignore */ }
  }

  async function loadDatasets(){
    try{
      const d = await api('/api/datasets');
      const list = d.datasets || [];
      const tbody = $('ds-table').querySelector('tbody'); tbody.innerHTML='';
      if(!list.length){ tbody.innerHTML='<tr><td colspan="6" class="muted">No datasets saved yet.</td></tr>'; return; }
      list.forEach(ds=>{
        const tr=document.createElement('tr');
        const m = ds.manifest || {};
        [ds.dataset_id, ds.saved_at_utc||'-', ds.n_records??'-', m.modality||'-', ds.integrity_ok ? 'OK' : 'FAILED'].forEach(v=>{ const td=document.createElement('td'); td.textContent=String(v); tr.appendChild(td); });
        const td=document.createElement('td');
        const btn=document.createElement('button'); btn.className='link-btn'; btn.textContent='Open';
        btn.onclick=async()=>{ try{ const r=await api('/api/datasets/get?id='+encodeURIComponent(ds.dataset_id)); $('ds-detail').textContent=JSON.stringify(r.dataset,null,2); }catch(e){ $('ds-detail').textContent='Error: '+e.message; } };
        const exp=document.createElement('button'); exp.className='link-btn'; exp.style.marginLeft='6px'; exp.textContent='Export';
        exp.onclick=async()=>{ try{ const r=await api('/api/datasets/export',{method:'POST',body:JSON.stringify({id:ds.dataset_id})}); msg('ds-msg','Exported to '+r.exported_path,'ok'); }catch(e){ msg('ds-msg',e.message,'error'); } };
        td.appendChild(btn); td.appendChild(exp); tr.appendChild(td); tbody.appendChild(tr);
      });
    }catch(e){ /* ignore */ }
  }

  async function generateDataset(){
    clearMsg('ds-msg');
    msg('ds-msg','Generating dataset (running simulator + gateway)...','ok');
    try{
      const body = {
        name: $('ds-name').value.trim() || undefined,
        stimuli: $('ds-stimuli').value,
        modality: $('ds-modality').value,
        model: $('ds-model').value,
        repeats: Number($('ds-repeats').value||5),
        n_excitatory: Number($('ds-exc').value||80),
        n_inhibitory: Number($('ds-inh').value||20),
        duration_ms: Number($('ds-duration').value||300),
        dt_ms: 1.0,
        noise_std_mv: Number($('ds-noise').value||0.8),
        seed: Number($('ds-seed').value||42),
      };
      const d = await api('/api/datasets/generate', {method:'POST', body: JSON.stringify(body)});
      msg('ds-msg', `Dataset saved: ${d.saved.dataset_id} (${d.saved.n_records} records). Integrity: ${d.saved.integrity.payload_hash.slice(0,16)}...`, 'ok');
      await loadDatasets();
    }catch(e){ msg('ds-msg', e.message, 'error'); }
  }

  async function loadSplits(){
    try{
      const d = await api('/api/splits');
      const tbody = $('sp-table').querySelector('tbody'); tbody.innerHTML='';
      const list = d.splits || [];
      if(!list.length){ tbody.innerHTML='<tr><td colspan="5" class="muted">No splits yet.</td></tr>'; return; }
      list.forEach(sp=>{
        const tr=document.createElement('tr');
        const counts = sp.counts||{};
        [sp.split_id, sp.evaluation_mode||'-', sp.modality||'-', `tr=${counts.train||'-'} val=${counts.validation||'-'} blind=${counts.blind_test||'-'}`].forEach(v=>{ const td=document.createElement('td'); td.textContent=String(v); tr.appendChild(td); });
        const td=document.createElement('td'); const btn=document.createElement('button'); btn.className='link-btn'; btn.textContent='Open';
        btn.onclick=async()=>{ try{ const r=await api('/api/splits/get?id='+encodeURIComponent(sp.split_id)); $('sp-detail').textContent=JSON.stringify(r.split,null,2);}catch(e){ $('sp-detail').textContent='Error: '+e.message; } };
        td.appendChild(btn); tr.appendChild(td); tbody.appendChild(tr);
      });
    }catch(e){ /* ignore */ }
  }

  async function generateSplit(){
    clearMsg('sp-msg'); msg('sp-msg','Generating split artifacts...','ok');
    try{
      const body = {
        stimuli: $('sp-stimuli').value, modality: $('sp-modality').value,
        n_train_per_class: Number($('sp-train').value||6), n_val_per_class: Number($('sp-val').value||2), n_test_per_class: Number($('sp-test').value||3),
        seed: Number($('sp-seed').value||42), evaluation_mode: $('sp-eval-mode').value || 'within_config'
      };
      const d = await api('/api/splits/generate', {method:'POST', body: JSON.stringify(body)});
      msg('sp-msg', `Split saved: ${d.split.split_id}. Blind labels stored separately (sealed).`, 'ok');
      $('sp-detail').textContent = JSON.stringify({manifest:d.manifest, files:d.split.files}, null, 2);
      await loadSplits();
    }catch(e){ msg('sp-msg', e.message, 'error'); }
  }

  async function runAblation(){
    clearMsg('ab-msg'); msg('ab-msg','Running ablation study (this may take a moment)...','ok');
    try{
      const body = { stimuli: $('ab-stimuli').value, modality: $('ab-modality').value, repeats_train:Number($('ab-train').value||6), repeats_test:Number($('ab-test').value||3), seed:Number($('ab-seed').value||42), evaluation_mode:$('ab-eval-mode').value||'within_config' };
      const d = await api('/api/experiment/ablation', {method:'POST', body: JSON.stringify(body)});
      $('ab-result').textContent = JSON.stringify(d.report, null, 2);
      msg('ab-msg', `Ablation ${d.report.experiment_id} complete.`, 'ok');
    }catch(e){ msg('ab-msg', e.message, 'error'); }
  }

  async function runNegativeControl(){
    clearMsg('rb-msg'); msg('rb-msg','Running shuffled-label negative control...','ok');
    try{
      const body = { stimuli: $('rb-stimuli').value, modality: $('rb-modality').value, repeats_train:Number($('rb-train').value||4), repeats_test:Number($('rb-test').value||2), seed:42, evaluation_mode:'within_config' };
      const d = await api('/api/experiment/negative_control', {method:'POST', body: JSON.stringify(body)});
      $('rb-result').textContent = JSON.stringify(d.report, null, 2);
      msg('rb-msg', `Negative control ${d.report.experiment_id} complete.`, 'ok');
    }catch(e){ msg('rb-msg', e.message, 'error'); }
  }

  async function runRobustness(){
    clearMsg('rb-msg'); msg('rb-msg','Running robustness sweep (multiple seeds/noise/held-out configs)...','ok');
    try{
      const body = { stimuli: $('rb-stimuli').value, modality: $('rb-modality').value, repeats_train:Number($('rb-train').value||4), repeats_test:Number($('rb-test').value||2), seeds:$('rb-seeds').value, noise_levels:$('rb-noise').value, held_out:true };
      const d = await api('/api/experiment/robustness', {method:'POST', body: JSON.stringify(body)});
      $('rb-result').textContent = JSON.stringify(d.report, null, 2);
      msg('rb-msg', `Robustness ${d.report.experiment_id} complete.`, 'ok');
    }catch(e){ msg('rb-msg', e.message, 'error'); }
  }

  async function loadReplay(){
    const detail = $('history-detail').textContent || '';
    const m = detail.match(/"experiment_id"\s*:\s*"([^"]+)"/);
    const expId = m ? m[1] : null;
    if(!expId){ $('replay-meta').textContent = 'Select an experiment first.'; return; }
    try{
      const d = await api('/api/experiments/replay?id='+encodeURIComponent(expId));
      const ex = d.replay_examples || [];
      if(!ex.length){ $('replay-meta').textContent = 'No replay examples saved for this experiment.'; $('replay-detail').textContent=''; return; }
      $('replay-meta').textContent = `Showing ${ex.length} saved trial snapshot(s) for ${expId}. Controller labels shown for audit; decoder did not receive them before prediction.`;
      // draw first example
      const ex0 = ex[0];
      drawSeries($('replay-pop'), [ex0.population_rate_hz||[]], ['population rate (Hz)'], ['#2a5f78'], {});
      drawSeries($('replay-lfp'), [ex0.lfp_proxy_mv||[]], ['LFP proxy (mV)'], ['#8a4b2a'], {});
      $('replay-detail').textContent = JSON.stringify(ex, null, 2);
    }catch(e){ $('replay-meta').textContent = 'Error: '+e.message; }
  }

  function bind(){
    $$('.nav-item').forEach(b=>b.addEventListener('click', ()=>switchScreen(b.dataset.screen)));
    $('quick-sim').addEventListener('click', async ()=>{ switchScreen('simulator'); await runSimulation(); switchScreen('visualizer'); });
    $('quick-run').addEventListener('click', async ()=>{ switchScreen('experiment'); await runExperiment(); });
    $('run-sim').addEventListener('click', runSimulation);
    $('viz-play').addEventListener('click', playViz);
    $('viz-pause').addEventListener('click', pauseViz);
    $('viz-time').addEventListener('input', e=>{ pauseViz(); setVizTime(Number(e.target.value)); });
    $('run-exp').addEventListener('click', runExperiment);
    $('ds-generate').addEventListener('click', generateDataset);
    $('ds-refresh').addEventListener('click', loadDatasets);
    $('refresh-history').addEventListener('click', loadHistory);
    $('sp-generate').addEventListener('click', generateSplit);
    $('sp-refresh').addEventListener('click', loadSplits);
    $('ab-run').addEventListener('click', runAblation);
    $('neg-run').addEventListener('click', runNegativeControl);
    $('rb-run').addEventListener('click', runRobustness);
    $('replay-load').addEventListener('click', loadReplay);
  }

  async function init(){
    bind();
    await loadStatus();
    await loadCatalog();
    await loadHistory();
  }
  init().catch(e=>{ console.error(e); msg('dash-msg','Init error: '+e.message,'error'); });
})();