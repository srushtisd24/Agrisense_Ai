/* AgriSense AI — Frontend Logic */
const API_BASE = '';

/* ─── App State ─── */
const appState = {
  detection: null,
  forecast: null,
  recommendation: null,
};

/* ─── Helpers ─── */
function $(id) { return document.getElementById(id); }

function toast(msg, type = 'info') {
  // Remove existing toasts
  document.querySelectorAll('.toast').forEach(t => t.remove());
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.classList.add('toast-show'), 10);
  setTimeout(() => { el.classList.remove('toast-show'); setTimeout(() => el.remove(), 300); }, 4000);
}

function setBtnLoading(btn, loading, loadText, idleText) {
  btn.disabled = loading;
  btn.textContent = loading ? loadText : idleText;
}

/* ─── Navbar scroll observer ─── */
const navObserver = new IntersectionObserver((entries) => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
      const link = document.querySelector(`.nav-link[href="#${e.target.id}"]`);
      if (link) link.classList.add('active');
    }
  });
}, { threshold: 0.4 });
document.querySelectorAll('section[id], header[id]').forEach(s => navObserver.observe(s));

/* ══════════════════════════════
   DISEASE DETECTION
══════════════════════════════ */
let selectedFile = null;
const uploadZone  = $('uploadZone');
const fileInput   = $('fileInput');
const previewWrap = $('previewWrap');
const previewImg  = $('previewImg');
const detectBtn   = $('detectBtn');

uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('dragover',  e => { e.preventDefault(); uploadZone.classList.add('dragover'); });
uploadZone.addEventListener('dragleave', ()  => uploadZone.classList.remove('dragover'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('dragover');
  handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    toast('Please upload a valid image file.', 'error');
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    uploadZone.classList.add('hidden');
    previewWrap.classList.remove('hidden');
    detectBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

$('clearBtn').addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src  = '';
  previewWrap.classList.add('hidden');
  uploadZone.classList.remove('hidden');
  detectBtn.disabled = true;
  appState.detection = null;
  $('resultEmpty').classList.remove('hidden');
  $('resultContent').classList.add('hidden');
  refreshReportBtn();
});

detectBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  setBtnLoading(detectBtn, true, 'Analyzing…', 'Analyze Disease');
  try {
    const formData = new FormData();
    formData.append('file', selectedFile);
    const res = await fetch(`${API_BASE}/detect`, { method: 'POST', body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${res.status}`);
    }
    const data = await res.json();
    appState.detection = data;
    renderDetection(data);
    // Auto-fill recommend inputs
    $('diseaseInput').value  = data.disease || '';
    $('recCropInput').value  = data.crop    || '';
    toast('✅ Disease detected!', 'success');
  } catch (err) {
    toast(`Detection failed: ${err.message}`, 'error');
    const demo = demoDetection();
    appState.detection = demo;
    renderDetection(demo);
  } finally {
    setBtnLoading(detectBtn, false, '', 'Analyze Disease');
    detectBtn.disabled = false; // re-enable since file still selected
    refreshReportBtn();
  }
});

function renderDetection(data) {
  $('resultEmpty').classList.add('hidden');
  $('resultContent').classList.remove('hidden');
  const sev   = (data.severity || 'mild').toLowerCase();
  const badge = $('resultSeverity');
  badge.textContent = data.severity || 'Mild';
  badge.className   = `result-badge ${sev}`;
  $('resultConf').textContent    = data.confidence ? `${(data.confidence * 100).toFixed(1)}% confidence` : '';
  $('resultDisease').textContent = data.disease || 'Unknown';
  $('resultCrop').textContent    = data.crop    || 'Unknown';
  const bars = $('predBars');
  bars.innerHTML = '';
  (data.top_predictions || []).forEach(p => {
    const pct = Math.round(p.confidence * 100);
    bars.innerHTML += `
      <div class="pred-bar-item">
        <div class="pred-bar-label"><span>${p.label}</span><span>${pct}%</span></div>
        <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct}%"></div></div>
      </div>`;
  });
}

function demoDetection() {
  return {
    disease: 'Late Blight', crop: 'Tomato', severity: 'Moderate', confidence: 0.921,
    top_predictions: [
      { label: 'Tomato___Late_Blight',  confidence: 0.921 },
      { label: 'Tomato___Early_Blight', confidence: 0.054 },
      { label: 'Tomato___healthy',      confidence: 0.025 },
    ]
  };
}

/* ══════════════════════════════
   FORECASTING
══════════════════════════════ */
let forecastChart = null;

$('forecastBtn').addEventListener('click', async () => {
  const crop = $('cropSelect').value;
  if (!crop) { toast('Please select a crop.', 'error'); return; }
  const btn = $('forecastBtn');
  setBtnLoading(btn, true, 'Forecasting…', 'Run Forecast');
  try {
    const params = new URLSearchParams({
      crop,
      region: $('regionInput').value.trim(),
      season: $('seasonSelect').value,
      days:   $('windowSelect').value,
    });
    const res = await fetch(`${API_BASE}/forecast?${params}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${res.status}`);
    }
    const data = await res.json();
    appState.forecast = data;
    renderForecast(data);
    toast('✅ Forecast generated!', 'success');
  } catch (err) {
    toast(`Forecast failed: ${err.message}`, 'error');
    const demo = demoForecast();
    appState.forecast = demo;
    renderForecast(demo);
  } finally {
    setBtnLoading(btn, false, '', 'Run Forecast');
    refreshReportBtn();
  }
});

function renderForecast(data) {
  $('forecastEmpty').classList.add('hidden');
  $('forecastData').classList.remove('hidden');
  $('forecastKPIs').innerHTML = (data.kpis || []).map(k => `
    <div class="kpi-card">
      <div class="kpi-val">${k.value}</div>
      <div class="kpi-label">${k.label}</div>
    </div>`).join('');

  if (forecastChart) forecastChart.destroy();
  forecastChart = new Chart($('forecastChart').getContext('2d'), {
    type: 'line',
    data: {
      labels: data.labels || [],
      datasets: [
        { label: 'Disease Risk %', data: data.risk || [], borderColor: '#f87171', backgroundColor: 'rgba(248,113,113,0.08)', tension: 0.4, fill: true, pointRadius: 3, pointBackgroundColor: '#f87171' },
        { label: 'Yield Index',    data: data.yield_index || [], borderColor: '#4ade80', backgroundColor: 'rgba(74,222,128,0.06)', tension: 0.4, fill: true, pointRadius: 3, pointBackgroundColor: '#4ade80' },
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: '#7a9970', font: { family: 'DM Mono', size: 11 } } },
        tooltip: { backgroundColor: '#111610', borderColor: '#1f2d1a', borderWidth: 1, titleColor: '#e8f5e1', bodyColor: '#7a9970' }
      },
      scales: {
        x: { ticks: { color: '#4a6040', font: { family: 'DM Mono', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#4a6040', font: { family: 'DM Mono', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
      }
    }
  });
}

function demoForecast() {
  const n = parseInt($('windowSelect').value) || 14;
  const labels   = Array.from({ length: n }, (_, i) => `Day ${i+1}`);
  const risk     = labels.map(() => Math.round(20 + Math.random() * 50));
  const yieldIdx = labels.map(() => Math.round(60 + Math.random() * 30));
  return {
    crop: $('cropSelect').value || 'Tomato', region: $('regionInput').value || 'General',
    season: $('seasonSelect').value || 'kharif', forecast_days: n,
    kpis: [
      { label: 'Avg Disease Risk',  value: `${Math.round(risk.reduce((a,b)=>a+b,0)/n)}%` },
      { label: 'Peak Risk Day',     value: `Day ${risk.indexOf(Math.max(...risk))+1}` },
      { label: 'Yield Forecast',    value: `${yieldIdx[yieldIdx.length-1]}` },
    ],
    labels, risk, yield_index: yieldIdx,
  };
}

/* ══════════════════════════════
   RECOMMENDATIONS
══════════════════════════════ */
$('recommendBtn').addEventListener('click', async () => {
  const disease = $('diseaseInput').value.trim();
  const crop    = $('recCropInput').value.trim();
  if (!disease) { toast('Please enter a disease name.', 'error'); return; }
  const btn = $('recommendBtn');
  setBtnLoading(btn, true, 'Generating…', 'Get Recommendations');
  try {
    const res = await fetch(`${API_BASE}/recommend`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ disease, crop: crop || null, query: $('queryInput').value.trim() || null }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${res.status}`);
    }
    const data = await res.json();
    appState.recommendation = data;
    renderRecommendations(data);
    toast('✅ Recommendations ready!', 'success');
  } catch (err) {
    toast(`Recommendation failed: ${err.message}`, 'error');
    const demo = demoRecommendations(disease, crop);
    appState.recommendation = demo;
    renderRecommendations(demo);
  } finally {
    setBtnLoading(btn, false, '', 'Get Recommendations');
    refreshReportBtn();
  }
});

function renderRecommendations(data) {
  $('recommendEmpty').classList.add('hidden');
  $('recommendContent').classList.remove('hidden');

  ['treatment', 'prevention', 'organic'].forEach(key => {
    const el    = $(`panel-${key}`);
    const items = data[key] || [];
    el.innerHTML = items.length
      ? `<ul>${items.map(i => `<li>${i}</li>`).join('')}</ul>`
      : '<p style="color:#6b7280">No data available.</p>';
  });

  // RAG answer block
  const ragSection = document.querySelector('.rag-section');
  const ragBlock   = $('ragAnswerBlock');
  if (ragSection && ragBlock) {
    if (data.rag_answer && data.rag_answer.trim()) {
      ragBlock.textContent = data.rag_answer;
      ragSection.classList.remove('hidden');
    } else {
      ragSection.classList.add('hidden');
    }
  }

  // Sources
  $('recSources').innerHTML = (data.sources || []).map(s => `<span class="source-tag">${s}</span>`).join('');

  // Model version badge
  const verEl = $('ragModelVersion');
  if (verEl) verEl.textContent = data.model_version || '';
}

function demoRecommendations(disease, crop) {
  return {
    disease: disease || 'Late Blight', crop: crop || 'Tomato',
    treatment: [
      'Apply copper-based fungicide (Bordeaux mixture) every 7–10 days',
      'Remove and destroy all infected plant material immediately',
      'Use chlorothalonil or mancozeb as protective sprays',
      'Ensure proper drainage to reduce moisture around roots',
      'Apply systemic fungicide (metalaxyl) for severe infections',
    ],
    prevention: [
      'Rotate crops annually — avoid same location for 2+ years',
      'Use certified disease-resistant seed varieties',
      'Maintain plant spacing for adequate air circulation',
      'Avoid overhead irrigation; use drip irrigation',
      'Scout fields weekly, especially during humid conditions',
    ],
    organic: [
      'Neem oil spray (2%) — apply early morning or evening',
      'Trichoderma-based biocontrol applied to soil at planting',
      'Compost tea spray to boost plant immune response',
      'Garlic extract solution as preventive foliar spray',
    ],
    sources: ['PlantVillage DB', 'ICAR Guidelines', 'FAO Agro-manual'],
    rag_answer: null,
    model_version: 'demo',
  };
}

/* ─── Rec Tabs ─── */
document.querySelectorAll('.rec-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.rec-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.rec-panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    $(`panel-${tab.dataset.tab}`).classList.add('active');
  });
});

/* ══════════════════════════════
   DOWNLOAD REPORT
══════════════════════════════ */
function refreshReportBtn() {
  const btn = $('downloadReportBtn');
  if (!btn) return;
  const hasData = !!(appState.detection || appState.forecast || appState.recommendation);
  btn.disabled      = !hasData;
  btn.style.opacity = hasData ? '1' : '0.45';
  btn.style.cursor  = hasData ? 'pointer' : 'not-allowed';
  btn.title         = hasData
    ? 'Download full analysis report'
    : 'Run at least one analysis first';
}

const reportBtn = $('downloadReportBtn');
if (reportBtn) {
  reportBtn.addEventListener('click', async () => {
    const hasData = !!(appState.detection || appState.forecast || appState.recommendation);
    if (!hasData) {
      toast('Run at least one analysis first.', 'error');
      return;
    }

    const prev = reportBtn.textContent;
    reportBtn.textContent = '⏳ Generating…';
    reportBtn.disabled    = true;

    try {
      const res = await fetch(`${API_BASE}/report`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          detection:      appState.detection,
          forecast:       appState.forecast,
          recommendation: appState.recommendation,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Report error: ${res.status}`);
      }

      const html = await res.text();

      // Try opening in new tab (auto-prints)
      const tab = window.open('', '_blank');
      if (tab) {
        tab.document.write(html);
        tab.document.close();
        toast('✅ Report opened — use Print → Save as PDF', 'success');
      } else {
        // Fallback: direct file download
        const blob = new Blob([html], { type: 'text/html' });
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href     = url;
        a.download = `AgriSense_Report_${new Date().toISOString().slice(0,10)}.html`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        toast('✅ Report downloaded! Open in browser and print to PDF.', 'success');
      }
    } catch (err) {
      toast(`Report failed: ${err.message}`, 'error');
      console.error('Report error:', err);
    } finally {
      reportBtn.textContent = prev;
      refreshReportBtn(); // restore enabled state
    }
  });
}

/* ─── Smooth scroll ─── */
document.querySelectorAll('a[href^="#"]').forEach(a => {
  a.addEventListener('click', e => {
    e.preventDefault();
    const t = document.querySelector(a.getAttribute('href'));
    if (t) t.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
});

/* ─── Init ─── */
refreshReportBtn();
