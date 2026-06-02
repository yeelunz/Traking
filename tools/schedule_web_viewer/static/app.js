const STANDALONE_GROUP_KEY = '__standalone__';
const SHOW_LOCALIZATION_DEBUG = false;
const SIDEBAR_RENDER_LIMIT = 180;
const GROUP_CARD_LIMIT = 48;
const GROUP_TABLE_LIMIT = 250;
const CHART_POINT_LIMIT = 140;
const GALLERY_ITEM_LIMIT = 60;

const state = {
  experiments: [],
  filtered: [],
  groups: [],
  selectedGroup: null,
  searchTerm: '',
  current: null,
  currentView: { mode: 'single', expId: null, label: '' },
  noteAutosaveTimer: null,
  currentClassificationPredictions: [],
  assetExpId: null,
  detectionChart: null,
  segmentationChart: null,
  classificationChart: null,
  groupDetectionChart: null,
  groupSegmentationChart: null,
  groupClassificationChart: null,
  losoDetectionChart: null,
  losoSegmentationChart: null,
  losoClassificationChart: null,
  detectionCategory: 'detection_visualizations',
  segmentationCategory: 'segmentation_overlays',
  groupChartSelections: {},
  losoChartSelections: {},
  currentOverviewCsv: '',
  currentFeatureImportance: null,
  featureImportanceMode: 'top',
  searchTimer: null,
  latestSelectionToken: 0
};

const DETECTION_SUMMARY_FIELDS = [
  { label: 'IoU', key: 'iou_mean', std: 'iou_std', percent: true },
  { label: 'Center Error (pix)', key: 'ce_mean', std: 'ce_std' },
  { label: 'SR@0.5', key: 'success_rate_50', std: 'success_rate_50_std', percent: true },
  { label: 'SR@0.75', key: 'success_rate_75', std: 'success_rate_75_std', percent: true },
  { label: 'AUROC', key: 'success_auc', std: 'success_auc_std' },
  { label: 'ROI Fallback (Eval frames)', key: 'roi_eval_fallback_rate', percent: true, numerator: 'roi_eval_fallback_frames', denominator: 'roi_eval_total_frames' },
  { label: 'ROI Fallback (All frames)', key: 'roi_all_fallback_rate', percent: true, numerator: 'roi_all_fallback_frames', denominator: 'roi_all_total_frames' },
  { label: 'FPS', key: 'fps', std: 'fps_std' },
  { label: 'Drift Rate', key: 'drift_rate' }
];

const SEGMENTATION_SUMMARY_FIELDS = [
  { label: 'Dice', key: 'dice_mean', std: 'dice_std', percent: true },
  { label: 'IoU', key: 'iou_mean', std: 'iou_std', percent: true },
  { label: 'Centroid (pix)', key: 'centroid_mean', std: 'centroid_std' },
  { label: 'FPS', key: 'fps_mean', std: 'fps_std' }
];

const CLASSIFICATION_SUMMARY_FIELDS = [
  { label: 'Accuracy', key: 'accuracy', std: 'accuracy_std', percent: true },
  { label: 'Balanced Acc', key: 'balanced_accuracy', std: 'balanced_accuracy_std', percent: true },
  { label: 'Precision', key: 'precision_positive', std: 'precision_positive_std', percent: true },
  { label: 'Recall', key: 'recall_positive', std: 'recall_positive_std', percent: true },
  { label: 'Specificity', key: 'specificity', std: 'specificity_std', percent: true, allowNull: true, chartExclude: true },
  { label: 'F1', key: 'f1_positive', std: 'f1_positive_std', percent: true },
  { label: 'ROC AUC', key: 'roc_auc', std: 'roc_auc_std', percent: true, allowNull: true },
  { label: 'Brier Score', key: 'brier_score', decimals: 4 },
  { label: 'Reliability', key: 'reliability', decimals: 4 },
  { label: 'Resolution', key: 'resolution', decimals: 4 },
  { label: 'Uncertainty', key: 'uncertainty', decimals: 4 },
  { label: 'Threshold', key: 'threshold_used', decimals: 4, chartExclude: true },
  { label: "Youden's J", key: 'youden_j', decimals: 4, chartExclude: true },
];

const TRAJECTORY_FILTER_FIELDS = [
  { label: 'Jitter CX', key: 'jitter_cx', decimals: 2 },
  { label: 'Jitter CY', key: 'jitter_cy', decimals: 2 },
  { label: 'Jitter W', key: 'jitter_w', decimals: 2 },
  { label: 'Jitter H', key: 'jitter_h', decimals: 2 },
  { label: 'Smoothness CX', key: 'smoothness_cx', decimals: 2 },
  { label: 'Smoothness CY', key: 'smoothness_cy', decimals: 2 },
  { label: 'Area Stability', key: 'area_stability', percent: true },
  { label: 'Path Length', key: 'path_length', decimals: 1 },
];

const SUMMARY_COLORS = ['#2563eb', '#0f766e', '#b45309', '#be123c', '#7c3aed', '#15803d'];
const METRIC_ALIASES = {
  accuracy: ['acc'],
  balanced_accuracy: ['balanced_acc'],
  precision_positive: ['precision'],
  recall_positive: ['sensitivity', 'sens', 'senst', 'recall'],
  specificity: ['speci', 'spec'],
  f1_positive: ['f1'],
  roc_auc: ['auc', 'auroc']
};

function withCacheBust(url, cacheBust) {
  if (!cacheBust) return url;
  const joiner = url.includes('?') ? '&' : '?';
  return `${url}${joiner}_=${Date.now()}`;
}

async function fetchJSON(url, options = {}) {
  const { cacheBust, ...fetchOptions } = options || {};
  const res = await fetch(withCacheBust(url, cacheBust), {
    ...fetchOptions,
    ...(cacheBust ? { cache: 'no-store' } : {}),
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  return res.json();
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function setStatusText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function truncateMiddle(value, maxLength = 96) {
  const text = String(value ?? '');
  if (text.length <= maxLength) return text;
  const keep = Math.max(12, Math.floor((maxLength - 1) / 2));
  return `${text.slice(0, keep)}…${text.slice(-keep)}`;
}

function downsampleRows(rows, limit = CHART_POINT_LIMIT) {
  if (!Array.isArray(rows) || rows.length <= limit) return rows || [];
  const sampled = [];
  const last = rows.length - 1;
  for (let i = 0; i < limit; i += 1) {
    sampled.push(rows[Math.round((i / (limit - 1)) * last)]);
  }
  return sampled;
}

function defer(fn) {
  if (typeof window !== 'undefined' && 'requestIdleCallback' in window) {
    window.requestIdleCallback(fn, { timeout: 900 });
    return;
  }
  window.setTimeout(fn, 0);
}

function ensureScheduleNotePanel() {
  let panel = document.getElementById('schedule-note-panel');
  if (panel) return panel;
  const main = document.querySelector('main');
  if (!main) return null;
  panel = document.createElement('section');
  panel.id = 'schedule-note-panel';
  panel.className = 'panel hidden';
  panel.innerHTML = `
    <div class="section-header">
      <div>
        <h2 id="schedule-note-title">Schedule note</h2>
        <p id="schedule-note-path"></p>
      </div>
      <div class="note-actions">
        <span id="schedule-note-status" class="note-status"></span>
      </div>
    </div>
    <textarea id="schedule-note-input" rows="4" placeholder="Add notes for this schedule"></textarea>
  `;
  main.insertBefore(panel, main.firstChild);
  return panel;
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined) return '—';
  return Number(value).toFixed(digits);
}

function formatWithStd(value, std, digits = 3) {
  if (value === null || value === undefined) return '—';
  const base = formatNumber(value, digits);
  if (std === null || std === undefined) return base;
  return `${base} ± ${formatNumber(std, digits)}`;
}

function formatPercent(value, digits = 2) {
  if (value === null || value === undefined) return '—';
  return `${(value * 100).toFixed(digits)}%`;
}

function formatPercentWithCount(value, numerator, denominator, digits = 2) {
  const base = formatPercent(value, digits);
  if (base === '—') return base;
  const n = Number(numerator);
  const d = Number(denominator);
  if (Number.isFinite(n) && Number.isFinite(d) && d > 0) {
    return `${base} (${Math.round(n)}/${Math.round(d)})`;
  }
  return base;
}

function formatPercentWithStd(value, std, digits = 2) {
  if (value === null || value === undefined) return '—';
  const base = formatPercent(value, digits);
  if (std === null || std === undefined) return base;
  return `${base} ± ${(std * 100).toFixed(digits)}%`;
}

function formatPercentValue(value, digits = 2) {
  if (value === null || value === undefined) return '—';
  return `${Number(value).toFixed(digits)}%`;
}

function hasChartJs() {
  return typeof Chart !== 'undefined';
}

function configureChartTheme() {
  if (!hasChartJs()) return;
  Chart.defaults.color = 'rgba(245, 245, 247, 0.76)';
  Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.12)';
  Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif';
  Chart.defaults.plugins.legend.labels.color = 'rgba(245, 245, 247, 0.78)';
}

function clamp01(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return null;
  return Math.max(0, Math.min(1, num));
}

function formatDatasetValueForExport(value, dataset) {
  if (value === null || value === undefined || Number.isNaN(value)) return '';
  const numeric = Number(value);
  if (dataset.percent) {
    return `${numeric.toFixed(2)}%`;
  }
  return formatNumber(numeric, 3);
}

function rowsToCSV(rows) {
  return rows
    .map((row) =>
      row
        .map((cell) => {
          if (cell === null || cell === undefined) return '';
          const text = String(cell);
          if (/[",\n]/.test(text)) {
            return `"${text.replace(/"/g, '""')}"`;
          }
          return text;
        })
        .join(',')
    )
    .join('\n');
}

function formatCsvCell(value) {
  if (value === null || value === undefined || value === '??') return '';
  return String(value).replace(/\s+/g, ' ').trim();
}

async function copyTextToClipboard(text) {
  if (!text) return;
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.focus();
  textarea.select();
  try {
    document.execCommand('copy');
  } finally {
    document.body.removeChild(textarea);
  }
}

async function copyChartData(chartKey, format = 'csv') {
  if (!chartKey) {
    alert('Chart not found');
    return;
  }
  const chart = state[chartKey];
  if (!chart) {
    alert('Chart is not loaded yet');
    return;
  }
  const labels = chart.data?.labels || [];
  if (!labels.length) {
    alert('No data to export');
    return;
  }
  const datasetEntries = (chart.data.datasets || [])
    .map((dataset, index) => {
      const visible = typeof chart.isDatasetVisible === 'function' ? chart.isDatasetVisible(index) !== false : dataset.hidden !== true;
      return { dataset, index, visible };
    })
    .filter((entry) => entry.visible);
  if (!datasetEntries.length) {
    alert('All series are hidden; nothing to export.');
    return;
  }
  const header = ['Label', ...datasetEntries.map((entry) => entry.dataset.label || `Series ${entry.index + 1}`)];
  const rows = [header];
  labels.forEach((label, rowIndex) => {
    const row = [label ?? `Row ${rowIndex + 1}`];
    datasetEntries.forEach(({ dataset }) => {
      const source = dataset.data;
      const value = source && typeof source === 'object' ? source[rowIndex] : undefined;
      row.push(formatDatasetValueForExport(value, dataset));
    });
    rows.push(row);
  });
  let payload = '';
  if (format === 'json') {
    const jsonRows = rows.slice(1).map((row) => {
      const obj = { label: row[0] };
      row.slice(1).forEach((value, idx) => {
        obj[header[idx + 1]] = value;
      });
      return obj;
    });
    payload = JSON.stringify(jsonRows, null, 2);
  } else {
    payload = rowsToCSV(rows);
  }
  try {
    await copyTextToClipboard(payload);
    alert('Chart data copied');
  } catch (err) {
    console.error(err);
    alert('Copy failed: ' + err.message);
  }
}

function sanitizeFilename(name) {
  const fallback = 'chart';
  if (!name) return fallback;
  const cleaned = name.replace(/[^a-z0-9_\-]+/gi, '_').replace(/^_+|_+$/g, '');
  return cleaned || fallback;
}

function downloadChartImage(chartKey, canvasId, filenameBase) {
  const chartInstance = chartKey ? state[chartKey] : null;
  const canvas = chartInstance?.canvas || document.getElementById(canvasId);
  if (!canvas || !canvas.width || !canvas.height) {
    alert('Chart is not loaded; cannot export.');
    return;
  }
  const exportCanvas = document.createElement('canvas');
  exportCanvas.width = canvas.width;
  exportCanvas.height = canvas.height;
  const ctx = exportCanvas.getContext('2d');
  if (!ctx) {
    alert('Canvas export is not supported by this browser.');
    return;
  }
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
  ctx.drawImage(canvas, 0, 0);
  const link = document.createElement('a');
  const safeName = sanitizeFilename(filenameBase);
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  link.download = `${safeName}_${timestamp}.png`;
  link.href = exportCanvas.toDataURL('image/png', 1.0);
  link.click();
}

function setupDownloadButtons() {
  const buttons = document.querySelectorAll('[data-chart-key][data-canvas-id]');
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const chartKey = btn.dataset.chartKey;
      const canvasId = btn.dataset.canvasId;
      const filename = btn.dataset.filename || chartKey;
      downloadChartImage(chartKey, canvasId, filename);
    });
  });
}

function setupDataExportButtons() {
  const buttons = document.querySelectorAll('[data-export-chart]');
  buttons.forEach((btn) => {
    btn.addEventListener('click', async () => {
      const chartKey = btn.dataset.exportChart;
      const format = btn.dataset.exportFormat || 'csv';
      const originalText = btn.textContent;
      btn.disabled = true;
      try {
        await copyChartData(chartKey, format);
        btn.textContent = 'Copied';
        setTimeout(() => {
          btn.textContent = originalText;
        }, 1500);
      } finally {
        btn.disabled = false;
      }
    });
  });
}


function renderExperiments() {
  const list = document.getElementById('experiment-list');
  if (!list) return;
  list.textContent = '';
  if (!state.filtered.length) {
    const empty = document.createElement('li');
    empty.textContent = 'No experiments match the current filter.';
    empty.classList.add('empty');
    list.appendChild(empty);
    setStatusText('experiment-count', '0');
    return;
  }

  const visible = state.filtered.slice(0, SIDEBAR_RENDER_LIMIT);
  const fragment = document.createDocumentFragment();
  visible.forEach((exp) => {
    const li = document.createElement('li');
    const foldSuffix = exp.is_loso && exp.fold_count ? ` (LOSO x ${exp.fold_count})` : '';
    li.dataset.id = exp.id;
    const title = document.createElement('strong');
    title.textContent = `${exp.name}${foldSuffix}`;
    const path = document.createElement('small');
    path.textContent = exp.relative_path || exp.id;
    li.appendChild(title);
    li.appendChild(path);
    if (state.current && state.current.id === exp.id) {
      li.classList.add('active');
    }
    fragment.appendChild(li);
  });

  if (state.filtered.length > visible.length) {
    const more = document.createElement('li');
    more.className = 'empty';
    more.textContent = `Showing ${visible.length} of ${state.filtered.length}; refine search to narrow results.`;
    fragment.appendChild(more);
  }
  list.appendChild(fragment);
  setStatusText('experiment-count', `${visible.length}/${state.filtered.length}`);
}

function getSelectedGroup() {
  return state.groups.find((g) => g.key === state.selectedGroup) || null;
}

function getScheduleNoteContext() {
  const group = getSelectedGroup();
  if (!group) return null;
  if (group.key === STANDALONE_GROUP_KEY) {
    if (group.experiments.length !== 1) {
      return null;
    }
    const exp = group.experiments[0];
    return {
      group,
      groupPath: '',
      expId: exp.id,
      label: exp.name || exp.relative_path || exp.id,
      pathLabel: exp.relative_path || exp.id,
      note: exp.schedule_note || '',
    };
  }
  return {
    group,
    groupPath: group.key,
    expId: group.experiments[0]?.id || null,
    label: group.label,
    pathLabel: group.key,
    note: group.note || '',
  };
}


function renderScheduleNotePanel() {
  ensureScheduleNotePanel();
  const panel = document.getElementById('schedule-note-panel');
  const title = document.getElementById('schedule-note-title');
  const path = document.getElementById('schedule-note-path');
  const input = document.getElementById('schedule-note-input');
  const status = document.getElementById('schedule-note-status');
  if (!panel || !title || !path || !input || !status) return;
  const ctx = getScheduleNoteContext();
  if (!ctx) {
    panel.classList.add('hidden');
    input.value = '';
    path.textContent = '';
    status.textContent = '';
    status.className = 'note-status';
    return;
  }
  panel.classList.remove('hidden');
  title.textContent = `Schedule note: ${ctx.label}`;
  path.textContent = ctx.pathLabel || 'single experiment';
  input.value = ctx.note || '';
  status.textContent = '';
  status.className = 'note-status';
}

async function saveCurrentScheduleNote() {
  const input = document.getElementById('schedule-note-input');
  const status = document.getElementById('schedule-note-status');
  const ctx = getScheduleNoteContext();
  if (!input || !status || !ctx) return;
  const text = input.value;
  status.textContent = 'Saving';
  status.className = 'note-status saving';
  try {
    await fetchJSON('/api/schedules/note', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        group_path: ctx.groupPath,
        exp_id: ctx.expId,
        text,
      }),
    });
    if (ctx.group) {
      ctx.group.note = text;
      ctx.group.experiments.forEach((exp) => {
        exp.schedule_note = text;
      });
    }
    renderGroups();
    status.textContent = 'Saved';
    status.className = 'note-status saved';
  } catch (err) {
    console.error(err);
    status.textContent = 'Error';
    status.className = 'note-status error';
  }
}

function queueScheduleNoteAutosave() {
  const status = document.getElementById('schedule-note-status');
  if (state.noteAutosaveTimer) {
    clearTimeout(state.noteAutosaveTimer);
  }
  if (status) {
    status.textContent = 'Unsaved';
    status.className = 'note-status';
  }
  state.noteAutosaveTimer = setTimeout(() => {
    state.noteAutosaveTimer = null;
    saveCurrentScheduleNote();
  }, 700);
}

function applySearch(term) {
  state.searchTerm = term;
  const activeGroup = getSelectedGroup();
  const pool = activeGroup ? activeGroup.experiments : state.experiments;
  const t = (term || '').trim().toLowerCase();
  state.filtered = pool.filter((exp) => {
    if (!t) return true;
    return (
      String(exp.name || '').toLowerCase().includes(t) ||
      (exp.models || []).join(' ').toLowerCase().includes(t) ||
      (exp.preprocs || []).join(' ').toLowerCase().includes(t) ||
      String(exp.relative_path || '').toLowerCase().includes(t)
    );
  });
  renderExperiments();
  if (activeGroup && activeGroup.experiments.length > 1) {
    renderGroupOverview();
  }
}


function normalizeGroupLabel(key) {
  if (!key || key === STANDALONE_GROUP_KEY) {
    return 'Standalone experiments';
  }
  return key.replace(/\0/g, '').split('/').filter(Boolean).join(' / ');
}

function buildGroups() {
  const buckets = new Map();
  state.experiments.forEach((exp) => {
    const key = exp.group_path ? exp.group_path : STANDALONE_GROUP_KEY;
    if (!buckets.has(key)) {
      buckets.set(key, { key, label: normalizeGroupLabel(key), experiments: [], note: '' });
    }
    const bucket = buckets.get(key);
    bucket.experiments.push(exp);
    if (!bucket.note && exp.schedule_note) {
      bucket.note = exp.schedule_note;
    }
  });
  state.groups = Array.from(buckets.values()).sort((a, b) => {
    if (a.key === STANDALONE_GROUP_KEY && b.key !== STANDALONE_GROUP_KEY) return 1;
    if (b.key === STANDALONE_GROUP_KEY && a.key !== STANDALONE_GROUP_KEY) return -1;
    const aTime = a.experiments[0]?.created_at || '';
    const bTime = b.experiments[0]?.created_at || '';
    if (aTime !== bTime) return bTime.localeCompare(aTime);
    return a.label.localeCompare(b.label);
  });
  state.groups.forEach((group) => {
    group.experiments.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''));
  });
  if (!state.selectedGroup || !buckets.has(state.selectedGroup)) {
    state.selectedGroup = state.groups.length ? state.groups[0].key : null;
  }
}


function renderGroups() {
  const list = document.getElementById('group-list');
  if (!list) return;
  list.textContent = '';
  if (!state.groups.length) {
    const li = document.createElement('li');
    li.textContent = 'No schedules found.';
    li.classList.add('empty');
    list.appendChild(li);
    setStatusText('group-count', '0');
    return;
  }

  const fragment = document.createDocumentFragment();
  state.groups.forEach((group) => {
    const li = document.createElement('li');
    li.dataset.key = group.key;
    const title = document.createElement('div');
    const strong = document.createElement('strong');
    strong.textContent = group.label;
    const count = document.createElement('small');
    count.textContent = ` (${group.experiments.length})`;
    title.appendChild(strong);
    title.appendChild(count);
    li.appendChild(title);
    const note = document.createElement('div');
    note.className = 'group-note-preview';
    note.textContent = group.note || 'No schedule note';
    li.appendChild(note);
    if (state.selectedGroup === group.key) {
      li.classList.add('active');
    }
    fragment.appendChild(li);
  });
  list.appendChild(fragment);
  setStatusText('group-count', `${state.groups.length}`);
}

function selectGroup(key) {
  state.selectedGroup = key;
  state.current = null;
  renderGroups();
  renderScheduleNotePanel();
  applySearch(state.searchTerm);
  renderGroupOverview();
  const group = getSelectedGroup();
  if (group && group.experiments.length === 1) {
    selectExperiment(group.experiments[0].id);
    return;
  }
  const welcome = document.getElementById('welcome');
  const details = document.getElementById('experiment-details');
  if (welcome) welcome.classList.toggle('hidden', Boolean(group));
  if (details) details.classList.add('hidden');
}

function showWelcome() {
  document.getElementById('welcome').classList.remove('hidden');
  document.getElementById('experiment-details').classList.add('hidden');
}

function hideWelcome() {
  document.getElementById('welcome').classList.add('hidden');
  document.getElementById('experiment-details').classList.remove('hidden');
}

function resetFoldControls() {
  const controls = document.getElementById('fold-controls');
  if (controls) controls.classList.add('hidden');
}

function hideLosoOverview() {
  const section = document.getElementById('loso-overview');
  if (section) section.classList.add('hidden');
  const subtitle = document.getElementById('loso-subtitle');
  if (subtitle) subtitle.textContent = '';
  const controls = document.getElementById('loso-chart-controls');
  if (controls) {
    controls.classList.add('hidden');
    controls.innerHTML = '';
  }
  const table = document.getElementById('loso-fold-table');
  if (table) table.innerHTML = '';
  renderGroupSummaryChart('loso-detection-chart', [], 'detection', DETECTION_SUMMARY_FIELDS, 'losoDetectionChart');
  renderGroupSummaryChart('loso-segmentation-chart', [], 'segmentation', SEGMENTATION_SUMMARY_FIELDS, 'losoSegmentationChart');
  renderGroupSummaryChart('loso-classification-chart', [], 'classification', CLASSIFICATION_SUMMARY_FIELDS, 'losoClassificationChart');
}

function showLosoOverview() {
  const section = document.getElementById('loso-overview');
  if (section) section.classList.remove('hidden');
}

function foldPreviewMetric(fold, section, key) {
  return summaryMetricValue(fold?.preview?.[section], key);
}

function renderLosoFoldTable(folds) {
  const table = document.getElementById('loso-fold-table');
  if (!table) return;
  if (!folds || !folds.length) {
    table.innerHTML = '<tr><td>No fold data</td></tr>';
    return;
  }
  const columns = [
    { label: 'Fold', format: (f) => f.fold || f.exp_id },
    { label: 'Det IoU', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'detection', 'iou_mean'), foldPreviewMetric(f, 'detection', 'iou_std')) },
    { label: 'Det Center Err', format: (f) => formatWithStd(foldPreviewMetric(f, 'detection', 'ce_mean'), foldPreviewMetric(f, 'detection', 'ce_std')) },
    { label: 'Det SR@0.5', format: (f) => formatPercent(foldPreviewMetric(f, 'detection', 'success_rate_50')) },
    { label: 'Det ROI FB (Eval)', format: (f) => formatPercentWithCount(foldPreviewMetric(f, 'detection', 'roi_eval_fallback_rate'), foldPreviewMetric(f, 'detection', 'roi_eval_fallback_frames'), foldPreviewMetric(f, 'detection', 'roi_eval_total_frames')) },
    { label: 'Det ROI FB (All)', format: (f) => formatPercentWithCount(foldPreviewMetric(f, 'detection', 'roi_all_fallback_rate'), foldPreviewMetric(f, 'detection', 'roi_all_fallback_frames'), foldPreviewMetric(f, 'detection', 'roi_all_total_frames')) },
    { label: 'Seg Dice', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'segmentation', 'dice_mean'), foldPreviewMetric(f, 'segmentation', 'dice_std')) },
    { label: 'Seg IoU', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'segmentation', 'iou_mean'), foldPreviewMetric(f, 'segmentation', 'iou_std')) },
    { label: 'Seg Centroid', format: (f) => formatWithStd(foldPreviewMetric(f, 'segmentation', 'centroid_mean'), foldPreviewMetric(f, 'segmentation', 'centroid_std')) },
    { label: 'Cls Acc', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'classification', 'accuracy'), foldPreviewMetric(f, 'classification', 'accuracy_std')) },
    { label: 'Cls Sensitivity', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'classification', 'recall_positive'), foldPreviewMetric(f, 'classification', 'recall_positive_std')) },
    { label: 'Cls AUC', format: (f) => formatNumber(foldPreviewMetric(f, 'classification', 'roc_auc'), 4) },
    { label: 'Cls Specificity', format: (f) => formatPercentWithStd(foldPreviewMetric(f, 'classification', 'specificity'), foldPreviewMetric(f, 'classification', 'specificity_std')) }
  ];
  const thead = '<tr>' + columns.map((c) => `<th>${c.label}</th>`).join('') + '</tr>';
  const tbody = folds
    .map((fold) => {
      const cells = columns.map((c) => `<td>${c.format(fold)}</td>`).join('');
      return `<tr data-exp-id="${escapeHtml(fold.exp_id)}">${cells}</tr>`;
    })
    .join('');
  table.innerHTML = thead + tbody;
}

function previewMetric(exp, section, key) {
  return summaryMetricValue(exp?.preview?.[section], key);
}

function summaryMetricValue(summary, key) {
  if (!summary || !key) return undefined;
  const direct = summary[key];
  if (direct !== null && direct !== undefined) return direct;
  const mean = summary[`${key}_mean`];
  if (mean !== null && mean !== undefined) return mean;
  for (const alias of (METRIC_ALIASES[key] || [])) {
    const aliasValue = summary[alias];
    if (aliasValue !== null && aliasValue !== undefined) return aliasValue;
    const aliasMean = summary[`${alias}_mean`];
    if (aliasMean !== null && aliasMean !== undefined) return aliasMean;
  }
  return direct;
}

function summaryMetricStd(summary, field) {
  if (!summary || !field) return undefined;
  const stdKey = field.std || (field.key ? `${field.key}_std` : null);
  if (!stdKey) return undefined;
  const direct = summary[stdKey];
  if (direct !== null && direct !== undefined) return direct;
  if (field.key && field.key.endsWith('_mean')) {
    return summary[`${field.key.slice(0, -5)}_std`];
  }
  for (const alias of (METRIC_ALIASES[field.key] || [])) {
    const aliasStd = summary[`${alias}_std`];
    if (aliasStd !== null && aliasStd !== undefined) return aliasStd;
  }
  return undefined;
}

function initializeGroupChartSelection(group) {
  if (!group) return;
  const validIds = new Set(group.experiments.map((exp) => exp.id));
  const existing = state.groupChartSelections[group.key];
  if (!existing) {
    state.groupChartSelections[group.key] = new Set(validIds);
    return;
  }
  const filtered = new Set();
  existing.forEach((id) => {
    if (validIds.has(id)) {
      filtered.add(id);
    }
  });
  if (!filtered.size && existing.size) {
    state.groupChartSelections[group.key] = new Set(validIds);
  } else {
    state.groupChartSelections[group.key] = filtered;
  }
}

function getGroupChartSelection(group) {
  initializeGroupChartSelection(group);
  return state.groupChartSelections[group?.key] || new Set();
}

function setGroupChartSelection(groupKey, ids) {
  state.groupChartSelections[groupKey] = new Set(ids);
}

function initializeLosoChartSelection(expId, folds) {
  if (!expId) return;
  const validIds = new Set((folds || []).map((f) => f.exp_id).filter(Boolean));
  const existing = state.losoChartSelections[expId];
  if (!existing) {
    state.losoChartSelections[expId] = new Set(validIds);
    return;
  }
  const filtered = new Set();
  existing.forEach((id) => {
    if (validIds.has(id)) {
      filtered.add(id);
    }
  });
  if (!filtered.size && existing.size) {
    state.losoChartSelections[expId] = new Set(validIds);
  } else {
    state.losoChartSelections[expId] = filtered;
  }
}

function getLosoChartSelection(expId, folds) {
  initializeLosoChartSelection(expId, folds);
  return state.losoChartSelections[expId] || new Set();
}

function setLosoChartSelection(expId, ids) {
  state.losoChartSelections[expId] = new Set(ids);
}

function getSelectedLosoFolds(expId, folds) {
  if (!expId) return folds || [];
  const selection = getLosoChartSelection(expId, folds);
  return (folds || []).filter((f) => selection.has(f.exp_id));
}

function updateLosoCharts(expId, folds) {
  const selected = getSelectedLosoFolds(expId, folds);
  const foldAsExperiments = selected.map((f) => ({
    name: f.fold || f.exp_id,
    preview: f.preview || {},
    has_detection: !!f.has_detection,
    has_segmentation: !!f.has_segmentation,
    has_classification: !!f.has_classification
  }));
  renderGroupSummaryChart('loso-detection-chart', foldAsExperiments, 'detection', DETECTION_SUMMARY_FIELDS, 'losoDetectionChart');
  renderGroupSummaryChart('loso-segmentation-chart', foldAsExperiments, 'segmentation', SEGMENTATION_SUMMARY_FIELDS, 'losoSegmentationChart');
  renderGroupSummaryChart('loso-classification-chart', foldAsExperiments, 'classification', CLASSIFICATION_SUMMARY_FIELDS, 'losoClassificationChart');
}

function renderLosoChartControls(expId, folds) {
  const container = document.getElementById('loso-chart-controls');
  if (!container) return;
  if (!expId || !folds || folds.length <= 1) {
    container.classList.add('hidden');
    container.innerHTML = '';
    return;
  }
  const selection = getLosoChartSelection(expId, folds);
  container.classList.remove('hidden');
  container.innerHTML = '';
  const header = document.createElement('div');
  header.className = 'chart-controls-header';
  const title = document.createElement('h4');
  title.textContent = `Chart folds (${selection.size}/${folds.length})`;
  header.appendChild(title);
  const actions = document.createElement('div');
  const selectAll = document.createElement('button');
  selectAll.type = 'button';
  selectAll.className = 'ghost-button compact';
  selectAll.textContent = 'Select all';
  selectAll.addEventListener('click', () => {
    setLosoChartSelection(expId, folds.map((f) => f.exp_id).filter(Boolean));
    renderLosoChartControls(expId, folds);
    updateLosoCharts(expId, folds);
  });
  const clearAll = document.createElement('button');
  clearAll.type = 'button';
  clearAll.className = 'ghost-button compact';
  clearAll.textContent = 'Clear';
  clearAll.addEventListener('click', () => {
    setLosoChartSelection(expId, []);
    renderLosoChartControls(expId, folds);
    updateLosoCharts(expId, folds);
  });
  actions.appendChild(selectAll);
  actions.appendChild(clearAll);
  header.appendChild(actions);
  container.appendChild(header);
  const toggleList = document.createElement('div');
  toggleList.className = 'chart-toggle-list';
  folds.forEach((fold) => {
    const foldId = fold.exp_id;
    if (!foldId) return;
    const label = document.createElement('label');
    label.className = 'chart-toggle';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = selection.has(foldId);
    input.addEventListener('change', () => {
      const currentSelection = getLosoChartSelection(expId, folds);
      if (input.checked) {
        currentSelection.add(foldId);
      } else {
        currentSelection.delete(foldId);
      }
      renderLosoChartControls(expId, folds);
      updateLosoCharts(expId, folds);
    });
    const span = document.createElement('span');
    span.textContent = fold.fold || foldId;
    label.appendChild(input);
    label.appendChild(span);
    toggleList.appendChild(label);
  });
  container.appendChild(toggleList);
}

function getSelectedGroupExperiments(group) {
  if (!group) return [];
  const selection = getGroupChartSelection(group);
  return group.experiments.filter((exp) => selection.has(exp.id));
}

function metricNumber(exp, section, key) {
  const value = previewMetric(exp, section, key);
  const num = Number(value);
  return Number.isFinite(num) ? num : null;
}

function sortExperimentsForOverview(experiments) {
  return (experiments || [])
    .map((exp, index) => ({ exp, index }))
    .sort((a, b) => {
      const bAcc = metricNumber(b.exp, 'classification', 'accuracy') ?? -Infinity;
      const aAcc = metricNumber(a.exp, 'classification', 'accuracy') ?? -Infinity;
      if (bAcc !== aAcc) return bAcc - aAcc;
      const bSens = metricNumber(b.exp, 'classification', 'recall_positive') ?? -Infinity;
      const aSens = metricNumber(a.exp, 'classification', 'recall_positive') ?? -Infinity;
      if (bSens !== aSens) return bSens - aSens;
      const bSpec = metricNumber(b.exp, 'classification', 'specificity') ?? -Infinity;
      const aSpec = metricNumber(a.exp, 'classification', 'specificity') ?? -Infinity;
      if (bSpec !== aSpec) return bSpec - aSpec;
      const bDet = metricNumber(b.exp, 'detection', 'iou_mean') ?? -Infinity;
      const aDet = metricNumber(a.exp, 'detection', 'iou_mean') ?? -Infinity;
      if (bDet !== aDet) return bDet - aDet;
      return a.index - b.index;
    })
    .map((item) => item.exp);
}

function buildOverviewTableModel(rankedExperiments) {
  const columnGroups = [
    {
      label: 'Final decision',
      columns: [
        { label: 'Accuracy', format: (exp) => formatPercentWithStd(previewMetric(exp, 'classification', 'accuracy'), previewMetric(exp, 'classification', 'accuracy_std')) },
        { label: 'Sensitivity', format: (exp) => formatPercentWithStd(previewMetric(exp, 'classification', 'recall_positive'), previewMetric(exp, 'classification', 'recall_positive_std')) },
        { label: 'Specificity', format: (exp) => formatPercentWithStd(previewMetric(exp, 'classification', 'specificity'), previewMetric(exp, 'classification', 'specificity_std')) },
        { label: 'AUC', format: (exp) => formatPercentWithStd(previewMetric(exp, 'classification', 'roc_auc'), previewMetric(exp, 'classification', 'roc_auc_std')) },
      ],
    },
    {
      label: 'Detection',
      columns: [
        { label: 'IoU', format: (exp) => formatPercentWithStd(previewMetric(exp, 'detection', 'iou_mean'), previewMetric(exp, 'detection', 'iou_std')) },
        { label: 'Center err', format: (exp) => formatWithStd(previewMetric(exp, 'detection', 'ce_mean'), previewMetric(exp, 'detection', 'ce_std')) },
        { label: 'ROI eval', format: (exp) => formatPercentWithCount(previewMetric(exp, 'detection', 'roi_eval_fallback_rate'), previewMetric(exp, 'detection', 'roi_eval_fallback_frames'), previewMetric(exp, 'detection', 'roi_eval_total_frames')) },
        { label: 'ROI all', format: (exp) => formatPercentWithCount(previewMetric(exp, 'detection', 'roi_all_fallback_rate'), previewMetric(exp, 'detection', 'roi_all_fallback_frames'), previewMetric(exp, 'detection', 'roi_all_total_frames')) },
        { label: 'FPS', format: (exp) => formatWithStd(previewMetric(exp, 'detection', 'fps_mean') ?? previewMetric(exp, 'detection', 'fps'), previewMetric(exp, 'detection', 'fps_std')) },
      ],
    },
    {
      label: 'Segmentation',
      columns: [
        { label: 'Dice', format: (exp) => formatPercentWithStd(previewMetric(exp, 'segmentation', 'dice_mean'), previewMetric(exp, 'segmentation', 'dice_std')) },
        { label: 'IoU', format: (exp) => formatPercentWithStd(previewMetric(exp, 'segmentation', 'iou_mean'), previewMetric(exp, 'segmentation', 'iou_std')) },
        { label: 'Centroid', format: (exp) => formatWithStd(previewMetric(exp, 'segmentation', 'centroid_mean'), previewMetric(exp, 'segmentation', 'centroid_std')) },
        { label: 'FPS', format: (exp) => formatWithStd(previewMetric(exp, 'segmentation', 'fps_mean'), previewMetric(exp, 'segmentation', 'fps_std')) },
      ],
    },
  ];
  return {
    columnGroups,
    columns: columnGroups.flatMap((groupDef) => groupDef.columns),
    rows: (rankedExperiments || []).slice(0, GROUP_TABLE_LIMIT),
  };
}

function buildOverviewCsv(rows, columns) {
  const groupHeader = [
    'Rank',
    'Experiment',
    'Final decision',
    '',
    '',
    '',
    'Detection',
    '',
    '',
    '',
    '',
    'Segmentation',
    '',
    '',
    '',
  ];
  const metricHeader = [
    '',
    '',
    ...columns.map((col) => col.label),
  ];
  const body = rows.map((exp, index) => [
    index + 1,
    exp.name,
    ...columns.map((col) => formatCsvCell(col.format(exp))),
  ]);
  return rowsToCSV([groupHeader, metricHeader, ...body]);
}

function bestByMetric(experiments, section, key) {
  let best = null;
  let bestValue = -Infinity;
  (experiments || []).forEach((exp) => {
    const value = metricNumber(exp, section, key);
    if (value !== null && value > bestValue) {
      best = exp;
      bestValue = value;
    }
  });
  return best ? { exp: best, value: bestValue } : null;
}

function averageMetric(experiments, section, key) {
  const values = (experiments || [])
    .map((exp) => metricNumber(exp, section, key))
    .filter((value) => value !== null);
  if (!values.length) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function scoreToneClass(value) {
  if (value === null || value === undefined) return 'score-muted';
  if (value >= 0.85) return 'score-great';
  if (value >= 0.7) return 'score-good';
  if (value >= 0.55) return 'score-watch';
  return 'score-low';
}

function scoreBarStyle(value) {
  const clamped = clamp01(value);
  return `width: ${((clamped ?? 0) * 100).toFixed(1)}%`;
}

function overviewMetric(label, value, options = {}) {
  const text = options.raw ? formatNumber(value, options.digits ?? 3) : formatPercent(value, options.digits ?? 2);
  return `
    <div class="overview-mini ${scoreToneClass(options.raw ? null : value)}">
      <div><span>${escapeHtml(label)}</span><strong>${text}</strong></div>
      ${options.raw ? '' : `<div class="score-track"><i style="${scoreBarStyle(value)}"></i></div>`}
    </div>`;
}

function experimentChips(exp) {
  const name = String(exp?.name || '');
  const lower = name.toLowerCase();
  const chips = [];
  const tsc = lower.match(/tscv\d+/);
  const steps = lower.match(/(?:^|_)(32|64|128|256|512)(?:_|$)/);
  if (tsc) chips.push(tsc[0].toUpperCase());
  if (steps) chips.push(`${steps[1]} step`);
  if (lower.includes('patchtst')) chips.push('PatchTST');
  if (lower.includes('multirocket')) chips.push('MultiRocket');
  if (lower.includes('tabv8')) chips.push('TabV8');
  (exp?.models || []).slice(0, 1).forEach((model) => chips.push(model));
  return Array.from(new Set(chips.filter(Boolean))).slice(0, 4);
}

function rankBadgeClass(index) {
  if (index === 0) return 'rank-1';
  if (index === 1) return 'rank-2';
  if (index === 2) return 'rank-3';
  return 'rank-other';
}

function renderOverviewHighlights(group, experiments) {
  const container = document.getElementById('overview-highlights');
  if (!container) return;
  const ranked = sortExperimentsForOverview(experiments);
  const bestOverall = ranked[0] ? { exp: ranked[0], value: metricNumber(ranked[0], 'classification', 'accuracy') } : null;
  const bestSensitivity = bestByMetric(experiments, 'classification', 'recall_positive');
  const bestSpecificity = bestByMetric(experiments, 'classification', 'specificity');
  const bestDetection = bestByMetric(experiments, 'detection', 'iou_mean');
  const bestSegmentation = bestByMetric(experiments, 'segmentation', 'dice_mean');
  const avgAccuracy = averageMetric(experiments, 'classification', 'accuracy');
  const avgDetection = averageMetric(experiments, 'detection', 'iou_mean');
  const avgSegmentation = averageMetric(experiments, 'segmentation', 'dice_mean');

  const summaryCards = [
    { label: 'Avg accuracy', value: avgAccuracy, sub: `${experiments.length}/${group.experiments.length} shown` },
    { label: 'Avg detection', value: avgDetection, sub: 'IoU' },
    { label: 'Avg segmentation', value: avgSegmentation, sub: 'Dice' },
    { label: 'Best sensitivity', value: bestSensitivity?.value, sub: bestSensitivity?.exp?.name, exp: bestSensitivity?.exp },
    { label: 'Best specificity', value: bestSpecificity?.value, sub: bestSpecificity?.exp?.name, exp: bestSpecificity?.exp },
  ];

  const heroName = bestOverall?.exp?.name || 'No classification result';
  const heroValue = bestOverall?.value;
  container.innerHTML = `
    <article class="overview-highlight overview-highlight-main ${bestOverall?.exp ? 'clickable' : ''}" ${bestOverall?.exp ? `data-id="${escapeHtml(bestOverall.exp.id)}"` : ''}>
      <div>
        <span class="overview-label">Best overall</span>
        <strong>${formatPercent(heroValue)}</strong>
        <p title="${escapeHtml(heroName)}">${escapeHtml(heroName)}</p>
      </div>
      <div class="overview-hero-metrics">
        ${overviewMetric('Sensitivity', bestOverall?.exp ? metricNumber(bestOverall.exp, 'classification', 'recall_positive') : null)}
        ${overviewMetric('Specificity', bestOverall?.exp ? metricNumber(bestOverall.exp, 'classification', 'specificity') : null)}
        ${overviewMetric('Detection IoU', bestDetection?.value)}
        ${overviewMetric('Seg Dice', bestSegmentation?.value)}
      </div>
    </article>
    ${summaryCards.map((item) => `
      <article class="overview-highlight ${item.exp ? 'clickable' : ''}" ${item.exp ? `data-id="${escapeHtml(item.exp.id)}"` : ''}>
        <span class="overview-label">${escapeHtml(item.label)}</span>
        <strong>${formatPercent(item.value)}</strong>
        <p title="${escapeHtml(item.sub || '')}">${escapeHtml(truncateMiddle(item.sub || 'No data', 42))}</p>
        <div class="score-track"><i style="${scoreBarStyle(item.value)}"></i></div>
      </article>`).join('')}
  `;
}

function renderGroupChartControls(group) {
  const container = document.getElementById('group-chart-controls');
  if (!container) return;
  if (!group || group.experiments.length <= 1) {
    container.classList.add('hidden');
    container.innerHTML = '';
    return;
  }
  const selection = getGroupChartSelection(group);
  container.classList.remove('hidden');
  container.innerHTML = '';
  const header = document.createElement('div');
  header.className = 'chart-controls-header';
  const title = document.createElement('h4');
  title.textContent = `Chart experiments (${selection.size}/${group.experiments.length})`;
  header.appendChild(title);
  const actions = document.createElement('div');
  const selectAll = document.createElement('button');
  selectAll.type = 'button';
  selectAll.className = 'ghost-button compact';
  selectAll.textContent = 'Select all';
  selectAll.addEventListener('click', () => {
    setGroupChartSelection(group.key, group.experiments.map((exp) => exp.id));
    renderGroupChartControls(group);
    updateGroupCharts(group);
  });
  const clearAll = document.createElement('button');
  clearAll.type = 'button';
  clearAll.className = 'ghost-button compact';
  clearAll.textContent = 'Clear';
  clearAll.addEventListener('click', () => {
    setGroupChartSelection(group.key, []);
    renderGroupChartControls(group);
    updateGroupCharts(group);
  });
  actions.appendChild(selectAll);
  actions.appendChild(clearAll);
  header.appendChild(actions);
  container.appendChild(header);
  const toggleList = document.createElement('div');
  toggleList.className = 'chart-toggle-list';
  group.experiments.forEach((exp) => {
    const label = document.createElement('label');
    label.className = 'chart-toggle';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = selection.has(exp.id);
    input.addEventListener('change', () => {
      const currentSelection = getGroupChartSelection(group);
      if (input.checked) {
        currentSelection.add(exp.id);
      } else {
        currentSelection.delete(exp.id);
      }
      renderGroupChartControls(group);
      updateGroupCharts(group);
    });
    const span = document.createElement('span');
    span.textContent = exp.name;
    label.appendChild(input);
    label.appendChild(span);
    toggleList.appendChild(label);
  });
  container.appendChild(toggleList);
}

function updateGroupCharts(group) {
  const wrapper = document.getElementById('group-chart-grid');
  if (!wrapper) return;
  if (!group || group.experiments.length <= 1) {
    wrapper.classList.add('hidden');
    return;
  }
  const selected = getSelectedGroupExperiments(group);
  const detectionExperiments = selected.filter((exp) => exp.has_detection);
  const segmentationExperiments = selected.filter((exp) => exp.has_segmentation);
  const classificationExperiments = selected.filter((exp) => exp.has_classification);
  renderGroupSummaryChart('group-detection-chart', detectionExperiments, 'detection', DETECTION_SUMMARY_FIELDS, 'groupDetectionChart');
  renderGroupSummaryChart('group-segmentation-chart', segmentationExperiments, 'segmentation', SEGMENTATION_SUMMARY_FIELDS, 'groupSegmentationChart');
  renderGroupSummaryChart('group-classification-chart', classificationExperiments, 'classification', CLASSIFICATION_SUMMARY_FIELDS, 'groupClassificationChart');
  if (!detectionExperiments.length && !segmentationExperiments.length && !classificationExperiments.length) {
    wrapper.classList.add('hidden');
  } else {
    wrapper.classList.remove('hidden');
  }
}


function renderGroupOverview() {
  const section = document.getElementById('group-overview');
  const highlights = document.getElementById('overview-highlights');
  const grid = document.getElementById('compare-grid');
  const table = document.getElementById('compare-table');
  const charts = document.getElementById('group-chart-grid');
  const controls = document.getElementById('group-chart-controls');
  const title = document.getElementById('group-title');
  const subtitle = document.getElementById('group-subtitle');
  if (!section) return;
  const group = state.groups.find((g) => g.key === state.selectedGroup);
  if (!group || group.experiments.length <= 1) {
    section.classList.add('hidden');
    state.currentOverviewCsv = '';
    if (highlights) highlights.textContent = '';
    if (grid) grid.textContent = '';
    if (table) table.textContent = '';
    if (charts) charts.classList.add('hidden');
    if (controls) {
      controls.classList.add('hidden');
      controls.textContent = '';
    }
    renderGroupSummaryChart('group-detection-chart', [], 'detection', DETECTION_SUMMARY_FIELDS, 'groupDetectionChart');
    renderGroupSummaryChart('group-segmentation-chart', [], 'segmentation', SEGMENTATION_SUMMARY_FIELDS, 'groupSegmentationChart');
    renderGroupSummaryChart('group-classification-chart', [], 'classification', CLASSIFICATION_SUMMARY_FIELDS, 'groupClassificationChart');
    if (title) title.textContent = 'Schedule comparison';
    if (subtitle) subtitle.textContent = '';
    return;
  }

  section.classList.remove('hidden');
  const filteredForGroup = state.searchTerm ? state.filtered.filter((exp) => exp.group_path === group.key || (!exp.group_path && group.key === STANDALONE_GROUP_KEY)) : group.experiments;
  const overviewExperiments = state.searchTerm ? filteredForGroup : group.experiments;
  const rankedExperiments = sortExperimentsForOverview(overviewExperiments);
  if (title) title.textContent = group.label;
  if (subtitle) {
    const filteredNote = overviewExperiments.length === group.experiments.length
      ? `${group.experiments.length} experiments`
      : `${overviewExperiments.length} of ${group.experiments.length} experiments`;
    subtitle.textContent = `${filteredNote}, ranked by final decision accuracy. Sensitivity and specificity show the classifier tradeoff.`;
  }
  initializeGroupChartSelection(group);
  renderOverviewHighlights(group, overviewExperiments);

  if (grid) {
    grid.textContent = '';
    grid.className = 'compare-grid overview-list';
    const fragment = document.createDocumentFragment();
    if (!rankedExperiments.length) {
      const empty = document.createElement('div');
      empty.className = 'compare-card overview-row overview-notice';
      empty.innerHTML = `<div></div><div><h4>No experiments match this search</h4><p>Clear or adjust the search term.</p></div>`;
      fragment.appendChild(empty);
    }
    rankedExperiments.slice(0, GROUP_CARD_LIMIT).forEach((exp, index) => {
      const acc = metricNumber(exp, 'classification', 'accuracy');
      const sens = metricNumber(exp, 'classification', 'recall_positive');
      const spec = metricNumber(exp, 'classification', 'specificity');
      const det = metricNumber(exp, 'detection', 'iou_mean');
      const seg = metricNumber(exp, 'segmentation', 'dice_mean');
      const auc = metricNumber(exp, 'classification', 'roc_auc');
      const chips = experimentChips(exp)
        .map((chip) => `<span>${escapeHtml(chip)}</span>`)
        .join('');
      const card = document.createElement('div');
      card.className = `compare-card overview-row ${scoreToneClass(acc)}`;
      card.dataset.id = exp.id;
      if (state.current && state.current.id === exp.id) card.classList.add('active');
      card.innerHTML = `
        <div class="overview-rank"><span class="rank-badge ${rankBadgeClass(index)}">${index + 1}</span></div>
        <div class="overview-name">
          <h4>${escapeHtml(exp.name)}</h4>
          <p title="${escapeHtml(exp.relative_path || '')}">${escapeHtml(truncateMiddle(exp.relative_path || '', 96))}</p>
          <div class="overview-chips">${chips}</div>
        </div>
        <div class="overview-score">
          <span>Accuracy</span>
          <strong>${formatPercent(acc)}</strong>
          <div class="score-track"><i style="${scoreBarStyle(acc)}"></i></div>
        </div>
        <div class="overview-metric-strip">
          ${overviewMetric('Sensitivity', sens)}
          ${overviewMetric('Specificity', spec)}
          ${overviewMetric('Det IoU', det)}
          ${overviewMetric('Seg Dice', seg)}
          ${overviewMetric('AUC', auc)}
        </div>`;
      fragment.appendChild(card);
    });
    if (rankedExperiments.length > GROUP_CARD_LIMIT) {
      const notice = document.createElement('div');
      notice.className = 'compare-card overview-row overview-notice';
      notice.innerHTML = `<div></div><div><h4>${rankedExperiments.length - GROUP_CARD_LIMIT} more experiments</h4><p>Use search to focus this schedule.</p></div>`;
      fragment.appendChild(notice);
    }
    grid.appendChild(fragment);
  }

  if (table) {
    table.className = 'overview-table';
    const { columnGroups, columns, rows } = buildOverviewTableModel(rankedExperiments);
    state.currentOverviewCsv = buildOverviewCsv(rows, columns);
    const groupHead = `
      <tr class="overview-table-groups">
        <th rowspan="2">Rank</th>
        <th rowspan="2">Experiment</th>
        ${columnGroups.map((groupDef) => `<th colspan="${groupDef.columns.length}">${escapeHtml(groupDef.label)}</th>`).join('')}
      </tr>`;
    const metricHead = `<tr>${columns.map((c) => `<th>${escapeHtml(c.label)}</th>`).join('')}</tr>`;
    const tbody = rows.map((exp, index) => {
      const rowClass = index < 3 ? 'top-rank' : '';
      const nameCell = `
        <td class="exp-cell">
          <strong>${escapeHtml(exp.name)}</strong>
          <small title="${escapeHtml(exp.relative_path || '')}">${escapeHtml(truncateMiddle(exp.relative_path || '', 86))}</small>
        </td>`;
      return `
        <tr class="${rowClass}" data-exp-id="${escapeHtml(exp.id)}">
          <td><span class="rank-badge ${rankBadgeClass(index)}">${index + 1}</span></td>
          ${nameCell}
          ${columns.map((col) => `<td>${col.format(exp)}</td>`).join('')}
        </tr>`;
    }).join('');
    const footer = rankedExperiments.length > rows.length
      ? `<tr><td colspan="${columns.length + 2}">Showing ${rows.length} of ${rankedExperiments.length}. Use search to narrow the table.</td></tr>`
      : '';
    table.innerHTML = groupHead + metricHead + tbody + footer;
  }
  renderGroupChartControls(group);
  defer(() => updateGroupCharts(group));
}


async function loadExperiments(options = {}) {
  const data = await fetchJSON('/api/experiments', { cacheBust: !!options.cacheBust });
  state.experiments = data.experiments;
  state.groupChartSelections = {};
  state.current = null;
  buildGroups();
  renderGroups();
  renderScheduleNotePanel();
  document.getElementById('root-path').textContent = `Results root: ${data.root}`;
  renderGroupOverview();
  const searchInput = document.getElementById('search');
  applySearch(searchInput ? searchInput.value : '');
  const group = getSelectedGroup();
  if (group && group.experiments.length === 1) {
    await selectExperiment(group.experiments[0].id, { cacheBust: !!options.cacheBust });
  } else if (group) {
    const welcome = document.getElementById('welcome');
    const details = document.getElementById('experiment-details');
    if (welcome) welcome.classList.add('hidden');
    if (details) details.classList.add('hidden');
  } else {
    showWelcome();
  }
}

async function forceRefreshViewer() {
  const currentExpId = state.currentView?.expId || state.current?.id || null;
  await fetchJSON('/api/experiments/refresh', { method: 'POST', cacheBust: true });
  await loadExperiments({ cacheBust: true });
  if (currentExpId) {
    await selectExperiment(currentExpId, { cacheBust: true });
  }
}

function buildCards(metrics) {
  const cards = document.getElementById('metric-cards');
  if (!cards) return;
  cards.innerHTML = '';
  const detection = metrics.detection?.summary;
  const segmentation = metrics.segmentation?.summary;
  const classification = metrics.classification?.summary;

  const groups = [
    {
      title: 'Detection',
      intent: 'Can the ROI be found reliably?',
      primaryLabel: 'IoU',
      primaryValue: detection ? formatPercentWithStd(detection.iou_mean, detection.iou_std) : 'N/A',
      rows: [
        { label: 'Center error', value: detection ? formatWithStd(detection.ce_mean, detection.ce_std) : 'N/A' },
        { label: 'Success @0.5', value: detection ? formatPercentWithStd(detection.success_rate_50, detection.success_rate_50_std) : 'N/A' },
        { label: 'ROI fallback (eval)', value: detection ? formatPercentWithCount(detection.roi_eval_fallback_rate, detection.roi_eval_fallback_frames, detection.roi_eval_total_frames) : 'N/A' },
        { label: 'ROI fallback (all)', value: detection ? formatPercentWithCount(detection.roi_all_fallback_rate, detection.roi_all_fallback_frames, detection.roi_all_total_frames) : 'N/A' },
        { label: 'FPS', value: detection ? formatWithStd(detection.fps || detection.fps_mean, detection.fps_std) : 'N/A' },
      ],
    },
    {
      title: 'Segmentation',
      intent: 'How cleanly is the nerve mask recovered?',
      primaryLabel: 'Dice',
      primaryValue: segmentation ? formatPercentWithStd(segmentation.dice_mean, segmentation.dice_std) : 'N/A',
      rows: [
        { label: 'IoU', value: segmentation ? formatPercentWithStd(segmentation.iou_mean, segmentation.iou_std) : 'N/A' },
        { label: 'Centroid error', value: segmentation ? formatWithStd(segmentation.centroid_mean, segmentation.centroid_std) : 'N/A' },
        { label: 'FPS', value: segmentation ? formatWithStd(segmentation.fps_mean, segmentation.fps_std) : 'N/A' },
      ],
    },
    {
      title: 'Classification',
      intent: 'How well does the final decision separate classes?',
      primaryLabel: 'Accuracy',
      primaryValue: classification ? formatPercentWithStd(classification.accuracy, classification.accuracy_std) : 'N/A',
      rows: [
        { label: 'Sensitivity', value: classification ? formatPercentWithStd(classification.recall_positive, classification.recall_positive_std) : 'N/A' },
        { label: 'Specificity', value: classification ? formatPercentWithStd(classification.specificity, classification.specificity_std) : 'N/A' },
        { label: 'ROC AUC', value: classification ? formatWithStd(classification.roc_auc, classification.roc_auc_std, 4) : 'N/A' },
      ],
    },
  ];

  const fragment = document.createDocumentFragment();
  groups.forEach((group) => {
    const div = document.createElement('section');
    div.className = 'insight-card';
    const rows = group.rows
      .map((row) => `<div class="insight-row"><span>${row.label}</span><strong>${row.value}</strong></div>`)
      .join('');
    div.innerHTML = `
      <div class="insight-card-head">
        <div>
          <h4>${group.title}</h4>
          <p>${group.intent}</p>
        </div>
      </div>
      <div class="insight-primary">
        <span>${group.primaryLabel}</span>
        <strong>${group.primaryValue}</strong>
      </div>
      <div class="insight-rows">${rows}</div>
    `;
    fragment.appendChild(div);
  });
  cards.appendChild(fragment);
}


function clearVisuals() {
  const det = document.getElementById('detection-gallery');
  const seg = document.getElementById('segmentation-gallery');
  if (det) det.innerHTML = '<p class="hint">Select a concrete experiment or LOSO fold to view detection assets.</p>';
  if (seg) seg.innerHTML = '<p class="hint">Select a concrete experiment or LOSO fold to view segmentation assets.</p>';
}

function clearPerVideoTablesAndCharts() {
  buildTable('detection-table', [], [{ label: 'Video', format: (row) => row.video }]);
  buildTable('segmentation-table', [], [{ label: 'Video', format: (row) => row.video }]);
  state.detectionChart = buildChart('detection-chart', state.detectionChart, [], []);
  state.segmentationChart = buildChart('segmentation-chart', state.segmentationChart, [], []);
}


async function renderDetailSections(payload, expIdForAssets, options = {}) {
  const cacheBust = !!options.cacheBust;
  state.assetExpId = expIdForAssets || null;

  const detectionRows = payload.detection?.per_video || [];
  const segmentationRows = payload.segmentation?.per_video || [];

  buildTable('detection-table', detectionRows, [
    { label: 'Video', format: (row) => escapeHtml(row.video) },
    { label: 'IoU (mean +/- sd)', format: (row) => formatPercentWithStd(row.metrics?.iou_mean, row.metrics?.iou_std) },
    { label: 'Center Err (px)', format: (row) => formatWithStd(row.metrics?.ce_mean, row.metrics?.ce_std) },
    { label: 'SR@0.5', format: (row) => formatPercent(row.metrics?.success_rate_50) },
    { label: 'ROI Fallback (Eval frames)', format: (row) => formatPercentWithCount(row.metrics?.roi_eval_fallback_rate, row.metrics?.roi_eval_fallback_frames, row.metrics?.roi_eval_total_frames) },
    { label: 'ROI Fallback (All frames)', format: (row) => formatPercentWithCount(row.metrics?.roi_all_fallback_rate, row.metrics?.roi_all_fallback_frames, row.metrics?.roi_all_total_frames) }
  ]);

  buildTable('segmentation-table', segmentationRows, [
    { label: 'Video', format: (row) => escapeHtml(row.video) },
    { label: 'Dice (mean +/- sd)', format: (row) => formatPercentWithStd(row.metrics?.dice_mean, row.metrics?.dice_std) },
    { label: 'IoU (mean +/- sd)', format: (row) => formatPercentWithStd(row.metrics?.iou_mean, row.metrics?.iou_std) },
    { label: 'Centroid (px)', format: (row) => formatWithStd(row.metrics?.centroid_mean, row.metrics?.centroid_std) }
  ]);

  state.detectionChart = buildChart('detection-chart', state.detectionChart, detectionRows, [
    { key: 'iou_mean', label: 'IoU', color: '#2563eb', percent: true },
    { key: 'success_rate_50', label: 'SR@0.5', color: '#b45309', percent: true },
    { key: 'success_rate_75', label: 'SR@0.75', color: '#7c3aed', percent: true },
    { key: 'ce_mean', label: 'Center Err (px)', color: '#0f766e', axisId: 'y1' }
  ], {
    axes: {
      y: { percent: true, percentDigits: 2 },
      y1: { position: 'right', beginAtZero: true, grid: { drawOnChartArea: false } }
    }
  });

  state.segmentationChart = buildChart('segmentation-chart', state.segmentationChart, segmentationRows, [
    { key: 'dice_mean', label: 'Dice', color: '#0f766e', percent: true },
    { key: 'iou_mean', label: 'IoU', color: '#7c3aed', percent: true },
    { key: 'centroid_mean', label: 'Centroid', color: '#be123c', axisId: 'y1' }
  ], {
    axes: {
      y: { percent: true, percentDigits: 2 },
      y1: { position: 'right', beginAtZero: true, grid: { drawOnChartArea: false } }
    }
  });

  if (!expIdForAssets) {
    clearVisuals();
    return;
  }

  const det = document.getElementById('detection-gallery');
  const seg = document.getElementById('segmentation-gallery');
  if (det) det.innerHTML = '<p class="hint">Loading detection visuals...</p>';
  if (seg) seg.innerHTML = '<p class="hint">Loading segmentation visuals...</p>';
  defer(() => {
    Promise.all([
      loadGallery('detection-gallery', expIdForAssets, state.detectionCategory, { cacheBust }),
      loadGallery('segmentation-gallery', expIdForAssets, state.segmentationCategory, { cacheBust }),
    ]).then(() => {
      renderVisualTabs('detection-gallery', 'detectionCategory');
      renderVisualTabs('segmentation-gallery', 'segmentationCategory');
    }).catch((err) => console.warn('Visual loading failed:', err));
  });
}


async function renderExperimentPayload(payload, expIdForAssets, viewLabel, options = {}) {
  document.getElementById('exp-name').textContent = payload.experiment?.name || viewLabel || expIdForAssets || '';
  document.getElementById('exp-path').textContent = payload.experiment?.output_dir || '';

  // Each section rendering is wrapped in try-catch so that a failure in one
  // section (e.g. classification) does NOT prevent subsequent sections
  // (e.g. detection per-video tables) from rendering.
  try { buildCards(payload); } catch (e) { console.error('[Viewer] buildCards error:', e); }
  try {
    const detTitle = document.querySelector('#detection-summary-table')?.closest('div')?.querySelector('h3');
    if (detTitle) detTitle.textContent = 'Detection summary';
  } catch (e) { console.error('[Viewer] detection title error:', e); }
  try { renderSummaryTable('detection-summary-table', payload.detection?.summary, DETECTION_SUMMARY_FIELDS); } catch (e) { console.error('[Viewer] detection summary error:', e); }
  try { renderSummaryTable('segmentation-summary-table', payload.segmentation?.summary, SEGMENTATION_SUMMARY_FIELDS); } catch (e) { console.error('[Viewer] segmentation summary error:', e); }
  try {
    const _fdSec = document.getElementById('filtered-detection-section');
    const _fdData = payload.filtered_detection?.summary;
    if (SHOW_LOCALIZATION_DEBUG && _fdData) {
      renderSummaryTable('filtered-detection-summary-table', _fdData, DETECTION_SUMMARY_FIELDS);
      if (_fdSec) _fdSec.classList.remove('hidden');
    } else {
      if (_fdSec) _fdSec.classList.add('hidden');
    }
  } catch (e) { console.error('[Viewer] filtered detection summary error:', e); }
  try { renderTrajectoryFilterSection(SHOW_LOCALIZATION_DEBUG ? payload.trajectory_filter : null); } catch (e) { console.error('[Viewer] trajectory filter section error:', e); }
  try { renderClassificationSection(payload.classification); } catch (e) { console.error('[Viewer] classification section error:', e); }

  try {
    await renderDetailSections(payload, expIdForAssets, { cacheBust: !!options.cacheBust });
  } catch (e) {
    console.error('[Viewer] renderDetailSections error:', e);
  }
}

function normalizeClassificationPredictions(predictions) {
  const grouped = new Map();
  (predictions || []).forEach((p, index) => {
    const rawVideoId = p.video_id || p.video || p.subject_id || p.entity_id || `video_${index + 1}`;
    const videoId = String(rawVideoId);
    if (!grouped.has(videoId)) {
      grouped.set(videoId, {
        video: videoId,
        label_true: null,
        probs: [],
        preds: [],
        rows: [],
      });
    }
    const row = grouped.get(videoId);
    if (p.label_true !== null && p.label_true !== undefined && row.label_true === null) {
      row.label_true = Number(p.label_true);
    }
    const prob = clamp01(p.prob_positive);
    if (prob !== null) {
      row.probs.push(prob);
    }
    if (p.label_pred !== null && p.label_pred !== undefined) {
      row.preds.push(Number(p.label_pred));
    }
    row.rows.push(p);
  });

  return Array.from(grouped.values())
    .sort((a, b) => a.video.localeCompare(b.video))
    .map((row) => {
      const avgProb = row.probs.length
        ? row.probs.reduce((sum, value) => sum + value, 0) / row.probs.length
        : null;
      const vote = row.preds.length
        ? (row.preds.reduce((acc, value) => acc + value, 0) >= (row.preds.length / 2) ? 1 : 0)
        : (avgProb !== null ? (avgProb >= 0.5 ? 1 : 0) : null);
      const labelTrue = row.label_true;
      const correct = (vote !== null && labelTrue !== null) ? vote === labelTrue : null;
      return {
        id: row.video,
        video: row.video,
        label_true: labelTrue,
        label_pred: vote,
        prob_positive: avgProb,
        correct,
        sample_count: row.rows.length,
      };
    });
}

function computeRocAucFromPredictions(predictions) {
  const points = [];
  (predictions || []).forEach((item) => {
    const prob = clamp01(item?.prob_positive);
    if (prob === null) return;
    if (item?.label_true === null || item?.label_true === undefined) return;
    const truthRaw = Number(item.label_true);
    if (!Number.isFinite(truthRaw)) return;
    points.push({ prob, truth: truthRaw === 1 ? 1 : 0 });
  });

  if (points.length < 2) return null;
  const nPos = points.reduce((sum, row) => sum + (row.truth === 1 ? 1 : 0), 0);
  const nNeg = points.length - nPos;
  if (nPos <= 0 || nNeg <= 0) return null;

  // Mann-Whitney U equivalent with tie-aware average ranks.
  const sorted = points.slice().sort((a, b) => a.prob - b.prob);
  let sumPosRanks = 0;
  let rankStart = 1;
  for (let i = 0; i < sorted.length; ) {
    let j = i + 1;
    while (j < sorted.length && Math.abs(sorted[j].prob - sorted[i].prob) <= 1e-12) {
      j += 1;
    }
    const count = j - i;
    const avgRank = rankStart + ((count - 1) / 2);
    for (let k = i; k < j; k += 1) {
      if (sorted[k].truth === 1) sumPosRanks += avgRank;
    }
    rankStart += count;
    i = j;
  }

  const auc = (sumPosRanks - ((nPos * (nPos + 1)) / 2)) / (nPos * nNeg);
  if (!Number.isFinite(auc)) return null;
  return Math.max(0, Math.min(1, auc));
}

function classificationMetricsAtThreshold(rows, threshold) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  (rows || []).forEach((row) => {
    const pred = (row.prob_positive ?? 0) >= threshold ? 1 : 0;
    const truth = Number(row.label_true);
    if (pred === 1 && truth === 1) tp += 1;
    else if (pred === 1 && truth === 0) fp += 1;
    else if (pred === 0 && truth === 1) fn += 1;
    else tn += 1;
  });
  const total = tp + fp + fn + tn;
  const accuracy = total ? (tp + tn) / total : null;
  const precision = (tp + fp) ? tp / (tp + fp) : 0;
  const recall = (tp + fn) ? tp / (tp + fn) : 0;
  const f1 = (precision + recall) ? (2 * precision * recall) / (precision + recall) : 0;
  return { threshold, accuracy, precision, recall, f1, tp, fp, fn, tn, total };
}

function suggestClassificationThreshold(predictions) {
  const rows = normalizeClassificationPredictions(predictions);
  if (!rows.length) return null;
  const uniqueProbs = Array.from(new Set(rows.map((row) => Number(row.prob_positive).toFixed(6)))).map(Number).sort((a, b) => a - b);
  const candidates = new Set([0, 0.5, 1]);
  uniqueProbs.forEach((p) => candidates.add(p));
  for (let i = 0; i < uniqueProbs.length - 1; i += 1) {
    candidates.add((uniqueProbs[i] + uniqueProbs[i + 1]) / 2);
  }
  const evaluated = Array.from(candidates)
    .map((threshold) => classificationMetricsAtThreshold(rows, threshold))
    .sort((a, b) => {
      if ((b.f1 ?? -1) !== (a.f1 ?? -1)) return (b.f1 ?? -1) - (a.f1 ?? -1);
      if ((b.accuracy ?? -1) !== (a.accuracy ?? -1)) return (b.accuracy ?? -1) - (a.accuracy ?? -1);
      return Math.abs(a.threshold - 0.5) - Math.abs(b.threshold - 0.5);
    });
  return {
    best: evaluated[0],
    baseline: classificationMetricsAtThreshold(rows, 0.5),
    rowCount: rows.length,
  };
}


function renderClassificationThresholdSuggestion(predictions, summary) {
  const panel = document.getElementById('classification-threshold-panel');
  const basis = document.getElementById('classification-threshold-basis');
  const value = document.getElementById('classification-threshold-value');
  const sample = document.getElementById('classification-threshold-sample');
  const acc = document.getElementById('classification-threshold-acc');
  const precision = document.getElementById('classification-threshold-precision');
  const recall = document.getElementById('classification-threshold-recall');
  const f1 = document.getElementById('classification-threshold-f1');
  const globalAcc = document.getElementById('classification-threshold-global-acc');
  const globalPrecision = document.getElementById('classification-threshold-global-precision');
  const globalRecall = document.getElementById('classification-threshold-global-recall');
  const globalF1 = document.getElementById('classification-threshold-global-f1');
  const note = document.getElementById('classification-threshold-note');
  if (!panel || !basis || !value || !sample || !acc || !precision || !recall || !f1 || !note || !globalAcc || !globalPrecision || !globalRecall || !globalF1) return;

  const rows = normalizeClassificationPredictions(predictions);
  const suggestion = suggestClassificationThreshold(predictions);
  if (!suggestion && !summary) {
    panel.classList.add('hidden');
    return;
  }
  panel.classList.remove('hidden');

  const actualRow = document.getElementById('classification-threshold-actual-row');
  const actualBadge = document.getElementById('classification-threshold-actual-method-badge');
  const actualValue = document.getElementById('classification-threshold-actual-value');
  const actualJ = document.getElementById('classification-threshold-actual-j');
  const actualAcc = document.getElementById('classification-threshold-actual-acc');
  const actualPrec = document.getElementById('classification-threshold-actual-precision');
  const actualRec = document.getElementById('classification-threshold-actual-recall');
  const actualF1 = document.getElementById('classification-threshold-actual-f1');

  const trainThreshold = summary?.threshold_used ?? null;
  const trainMethod = summary?.threshold_method ?? null;
  const youdenJ = summary?.youden_j ?? null;
  const nLoo = summary?.threshold_n_loo_predictions ?? null;

  if (actualRow && trainThreshold != null) {
    actualRow.classList.remove('hidden');
    if (actualBadge) {
      actualBadge.textContent = trainMethod === 'youden' ? "Youden's Index (LOO)" : (trainMethod === 'fixed' ? 'Fixed' : trainMethod || 'Training');
      actualBadge.className = 'threshold-method-badge threshold-method-' + (trainMethod || 'fixed');
    }
    if (actualValue) actualValue.textContent = Number(trainThreshold).toFixed(3);
    if (actualJ) {
      const jStr = youdenJ != null ? `J = ${Number(youdenJ).toFixed(3)}` : '';
      const looStr = nLoo != null ? `n_loo = ${nLoo}` : '';
      actualJ.textContent = [jStr, looStr].filter(Boolean).join(' | ');
    }
    if (rows.length) {
      const m = classificationMetricsAtThreshold(rows, trainThreshold);
      if (actualAcc) actualAcc.textContent = formatPercent(m.accuracy);
      if (actualPrec) actualPrec.textContent = formatPercent(m.precision);
      if (actualRec) actualRec.textContent = formatPercent(m.recall);
      if (actualF1) actualF1.textContent = formatPercent(m.f1);
    }
  } else if (actualRow) {
    actualRow.classList.add('hidden');
  }

  if (!suggestion) {
    basis.textContent = '';
    return;
  }
  basis.textContent = `${suggestion.rowCount} predictions`;
  value.textContent = Number(suggestion.best.threshold).toFixed(3);
  sample.textContent = 'Max-F1 on pooled predictions';
  acc.textContent = formatPercent(suggestion.best.accuracy);
  precision.textContent = formatPercent(suggestion.best.precision);
  recall.textContent = formatPercent(suggestion.best.recall);
  f1.textContent = formatPercent(suggestion.best.f1);

  const compareThresh = trainThreshold ?? 0.5;
  const baseline = classificationMetricsAtThreshold(rows, compareThresh);
  const globalBaseline = classificationMetricsAtThreshold(rows, 0.5);
  globalAcc.textContent = formatPercent(globalBaseline.accuracy);
  globalPrecision.textContent = formatPercent(globalBaseline.precision);
  globalRecall.textContent = formatPercent(globalBaseline.recall);
  globalF1.textContent = formatPercent(globalBaseline.f1);
  const baseLabel = trainThreshold != null ? `training threshold ${Number(trainThreshold).toFixed(3)}` : 'threshold 0.500';
  note.textContent = `${baseLabel}: Acc ${formatPercent(baseline.accuracy)}, Precision ${formatPercent(baseline.precision)}, Recall ${formatPercent(baseline.recall)}, F1 ${formatPercent(baseline.f1)}.`;
}


function renderTrajectoryFilterSection(tf) {
  const section = document.getElementById('trajectory-filter-section');
  if (!section) return;
  const summary = tf?.summary;
  if (!summary || (!summary.before && !summary.after)) {
    section.classList.add('hidden');
    return;
  }
  section.classList.remove('hidden');

  // Render before / after tables
  renderSummaryTable('trajectory-filter-before-table', summary.before, TRAJECTORY_FILTER_FIELDS);
  renderSummaryTable('trajectory-filter-after-table', summary.after, TRAJECTORY_FILTER_FIELDS);

  // Show config details
  const configEl = document.getElementById('trajectory-filter-config');
  if (configEl && summary.config) {
    const strategy = summary.config.bbox_strategy || 'N/A';
    configEl.innerHTML = `<small>BBox Strategy: <strong>${escapeHtml(strategy)}</strong></small>`;
  }

  // Per-video table
  const perVideo = tf?.per_video || [];
  buildTable('trajectory-filter-table', perVideo, [
    { label: 'Model', format: (r) => r.model || '' },
    { label: 'Video', format: (r) => r.video || '' },
    { label: 'Frames', format: (r) => r.frames ?? '' },
    { label: 'Jitter CX (B→A)', format: (r) => `${formatNumber(r.before?.jitter_cx, 2)} → ${formatNumber(r.after?.jitter_cx, 2)}` },
    { label: 'Jitter CY (B→A)', format: (r) => `${formatNumber(r.before?.jitter_cy, 2)} → ${formatNumber(r.after?.jitter_cy, 2)}` },
    { label: 'Area Stab (B→A)', format: (r) => `${formatPercent(r.before?.area_stability)} → ${formatPercent(r.after?.area_stability)}` },
  ]);
}


function renderClassificationSection(classification) {
  const section = document.getElementById('classification-section');
  const thresholdPanel = document.getElementById('classification-threshold-panel');
  const explain = document.getElementById('classification-summary-explain');
  const stats = document.getElementById('classification-video-stats');
  if (!section) return;
  const combined = classification?.combined;
  const summary = combined || classification?.summary;
  const predictions = classification?.predictions || [];
  state.currentClassificationPredictions = predictions;

  if (!summary) {
    section.classList.add('hidden');
    renderFeatureImportanceSection(null);
    if (thresholdPanel) thresholdPanel.classList.add('hidden');
    if (explain) explain.textContent = '';
    if (stats) stats.textContent = '';
    if (state.classificationChart && state.classificationChart.destroy) {
      state.classificationChart.destroy();
      state.classificationChart = null;
    }
    return;
  }
  section.classList.remove('hidden');

  const videoRows = normalizeClassificationPredictions(predictions);
  const correctCount = videoRows.filter((row) => row.correct === true).length;
  const wrongCount = videoRows.filter((row) => row.correct === false).length;
  if (stats) {
    const accuracy = videoRows.length ? (correctCount / videoRows.length) : null;
    stats.textContent = videoRows.length
      ? `${videoRows.length} videos, ${correctCount} correct, ${wrongCount} wrong, pooled video accuracy ${formatPercent(accuracy)}`
      : 'No prediction rows available.';
  }

  const summaryForDisplay = { ...(summary || {}) };
  const aucFromProb = computeRocAucFromPredictions(predictions);
  if (aucFromProb !== null && summaryForDisplay.roc_auc_std == null) summaryForDisplay.roc_auc = aucFromProb;
  if (summaryForDisplay.specificity == null) {
    const tn = Number(summaryForDisplay.tn);
    const fp = Number(summaryForDisplay.fp);
    if (Number.isFinite(tn) && Number.isFinite(fp) && (tn + fp) > 0) {
      summaryForDisplay.specificity = tn / (tn + fp);
    }
  }

  if (explain) {
    const th = summary?.threshold_used;
    const method = summary?.threshold_method || 'unknown';
    const thText = th !== null && th !== undefined ? Number(th).toFixed(3) : 'N/A';
    explain.textContent = combined
      ? `LOSO aggregate shown from pooled fold predictions. Threshold ${thText}, method ${method}.`
      : (summaryForDisplay.roc_auc_std != null
        ? `K-fold aggregate shown as fold mean +/- population std. Threshold ${thText}, method ${method}.`
        : `Single experiment classification summary. Threshold ${thText}, method ${method}.`);
  }

  renderSummaryTable('classification-summary-table', summaryForDisplay, CLASSIFICATION_SUMMARY_FIELDS);
  renderFeatureImportanceSection(classification?.feature_importance);
  renderClassificationThresholdSuggestion(predictions, summary);
  renderConfusionMatrix('confusion-matrix', summaryForDisplay);
  renderPredictionsTable('classification-predictions-table', predictions);
  state.classificationChart = buildClassificationProbChart('classification-chart', state.classificationChart, predictions);
}



function renderConfusionMatrix(containerId, summary) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const tp = Math.round(summary.tp ?? 0);
  const fp = Math.round(summary.fp ?? 0);
  const fn = Math.round(summary.fn ?? 0);
  const tn = Math.round(summary.tn ?? 0);
  const total = tp + fp + fn + tn || 1;
  container.innerHTML = `
    <table class="cm-table">
      <thead><tr><th></th><th>Pred positive</th><th>Pred negative</th></tr></thead>
      <tbody>
        <tr><th>True positive</th><td class="cm-tp">${tp}<small>${(tp / total * 100).toFixed(1)}%</small></td><td class="cm-fn">${fn}<small>${(fn / total * 100).toFixed(1)}%</small></td></tr>
        <tr><th>True negative</th><td class="cm-fp">${fp}<small>${(fp / total * 100).toFixed(1)}%</small></td><td class="cm-tn">${tn}<small>${(tn / total * 100).toFixed(1)}%</small></td></tr>
      </tbody>
    </table>`;
}

function renderPredictionsTable(tableId, predictions) {
  const table = document.getElementById(tableId);
  if (!table) return;
  const rows = normalizeClassificationPredictions(predictions);
  if (!rows.length) {
    table.innerHTML = '<tr><td>No predictions</td></tr>';
    return;
  }
  const header = '<tr><th>Video</th><th>True</th><th>Pred</th><th>P(Positive)</th><th>Result</th><th>Samples</th></tr>';
  const labelMap = { 0: 'Negative (0)', 1: 'Positive (1)' };
  const body = rows.map((row) => {
    const correct = row.correct === true;
    const predLabel = row.label_pred === null || row.label_pred === undefined ? 'N/A' : (labelMap[row.label_pred] ?? row.label_pred);
    const trueLabel = row.label_true === null || row.label_true === undefined ? 'N/A' : (labelMap[row.label_true] ?? row.label_true);
    const probText = row.prob_positive === null || row.prob_positive === undefined ? 'N/A' : `${(row.prob_positive * 100).toFixed(1)}%`;
    const correctText = row.correct === null ? 'N/A' : (correct ? 'Correct' : 'Wrong');
    return `<tr class="${correct ? 'pred-correct' : 'pred-wrong'}">
      <td>${escapeHtml(row.video)}</td>
      <td>${trueLabel}</td>
      <td>${predLabel}</td>
      <td>${probText}</td>
      <td>${correctText}</td>
      <td>${row.sample_count}</td>
    </tr>`;
  }).join('');
  table.innerHTML = header + body;
}



function renderFeatureImportanceSection(featureImportance) {
  state.currentFeatureImportance = featureImportance || null;
  const panel = document.getElementById('classification-feature-importance');
  const topTable = document.getElementById('classification-fi-top-table');
  const bottomTable = document.getElementById('classification-fi-bottom-table');
  const bottomPanel = document.getElementById('classification-fi-bottom-panel');
  const title = document.getElementById('classification-fi-table-title');
  const modeControl = document.getElementById('classification-fi-mode');
  const meta = document.getElementById('classification-fi-meta');
  if (!panel || !topTable || !bottomTable || !meta) return;

  const topRows = featureImportance?.top || [];
  const bottomRows = featureImportance?.bottom || [];
  const allRows = featureImportance?.all || topRows || [];
  if (!topRows.length && !bottomRows.length && !allRows.length) {
    panel.classList.add('hidden');
    topTable.innerHTML = '';
    bottomTable.innerHTML = '';
    meta.textContent = '';
    return;
  }

  panel.classList.remove('hidden');
  const metaInfo = featureImportance?.meta || {};
  if (metaInfo.mode === 'loso_mean') {
    const used = metaInfo.folds_used ?? 'N/A';
    const total = metaInfo.folds_total ?? 'N/A';
    meta.textContent = `LOSO mean feature importance, folds used: ${used}/${total}.`;
  } else {
    meta.textContent = 'Single experiment feature importance.';
  }

  if (modeControl) {
    modeControl.querySelectorAll('button[data-fi-mode]').forEach((button) => {
      button.classList.toggle('active', button.dataset.fiMode === state.featureImportanceMode);
    });
  }

  const renderRows = (rows, limit = null) => {
    const header = '<tr><th>#</th><th>Feature</th><th>SHAP abs</th><th>Helpful</th></tr>';
    const selected = limit ? rows.slice(0, limit) : rows;
    const body = selected.map((row, idx) => {
      const feature = escapeHtml(row?.feature ?? '');
      const shapValue = Number(row?.shap ?? row?.importance ?? 0);
      const helpful = row?.helpful_delta;
      const helpfulText = helpful === null || helpful === undefined ? 'N/A' : formatNumber(Number(helpful), 6);
      return `<tr><td>${idx + 1}</td><td>${feature}</td><td>${formatNumber(shapValue, 6)}</td><td>${helpfulText}</td></tr>`;
    }).join('');
    return header + (body || '<tr><td colspan="4">No data</td></tr>');
  };

  if (state.featureImportanceMode === 'detail') {
    if (title) title.textContent = `All features (${allRows.length})`;
    if (bottomPanel) bottomPanel.classList.add('hidden');
    topTable.innerHTML = allRows.length ? renderRows(allRows, null) : '<tr><td>No data</td></tr>';
  } else {
    if (title) title.textContent = 'Top features';
    if (bottomPanel) bottomPanel.classList.remove('hidden');
    topTable.innerHTML = topRows.length ? renderRows(topRows, 10) : '<tr><td>No data</td></tr>';
    bottomTable.innerHTML = bottomRows.length ? renderRows(bottomRows, 10) : '<tr><td>No data</td></tr>';
  }
}


function buildClassificationProbChart(canvasId, chartRef, predictions) {
  const canvas = document.getElementById(canvasId);
  if (chartRef && chartRef.destroy) chartRef.destroy();
  const rows = normalizeClassificationPredictions(predictions);
  if (!canvas || !rows.length) return null;
  if (!hasChartJs()) {
    console.warn('[Viewer] Chart.js not available; skip classification probability chart.');
    return null;
  }

  const chartRows = downsampleRows(rows, CHART_POINT_LIMIT);
  const labels = chartRows.map((row) => truncateMiddle(row.video, 44));
  const probs = chartRows.map((row) => (row.prob_positive === null ? null : row.prob_positive * 100));
  const colors = chartRows.map((row) => row.correct === false ? '#be123c' : '#15803d');

  return new Chart(canvas, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'P(Positive) %', data: probs, backgroundColor: colors, borderRadius: 4 }]
    },
    options: {
      animation: false,
      normalized: true,
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => `P(Positive): ${ctx.parsed.y.toFixed(1)}%`,
            afterLabel: (ctx) => {
              const row = chartRows[ctx.dataIndex];
              const trueLabel = row.label_true === 1 ? 'Positive' : 'Negative';
              const predLabel = row.label_pred === 1 ? 'Positive' : 'Negative';
              const correct = row.correct ? 'Correct' : 'Wrong';
              return `${row.video}\nTrue: ${trueLabel} | Pred: ${predLabel} | ${correct}`;
            }
          }
        }
      },
      scales: {
        y: { beginAtZero: true, max: 100, ticks: { callback: (v) => `${v}%` }, title: { display: true, text: 'Positive probability (%)' } },
        x: { ticks: { autoSkip: true, maxRotation: 0 }, title: { display: true, text: 'Video' } }
      }
    }
  });
}


function buildTable(el, rows, columns) {
  const table = document.getElementById(el);
  if (!table) return;
  if (!rows || rows.length === 0) {
    table.innerHTML = '<tr><td>No data</td></tr>';
    return;
  }
  const thead = '<tr>' + columns.map((c) => `<th>${escapeHtml(c.label)}</th>`).join('') + '</tr>';
  const bodyRows = rows.map((row) => {
    const cells = columns.map((col) => `<td>${col.format(row)}</td>`).join('');
    return `<tr>${cells}</tr>`;
  });
  table.innerHTML = thead + bodyRows.join('');
}

function renderSummaryTable(tableId, summary, fields) {
  const table = document.getElementById(tableId);
  if (!table) return;
  if (!summary) {
    table.innerHTML = '<tr><td>No data</td></tr>';
    return;
  }
  const rows = fields
    .map((field) => {
      const value = summaryMetricValue(summary, field.key);
      if (value == null && !field.allowNull) return '';
      if (value == null) {
        return `<tr><th>${escapeHtml(field.label)}</th><td>N/A</td></tr>`;
      }
      const std = summaryMetricStd(summary, field);
      const formatted = field.percent && field.numerator && field.denominator
        ? formatPercentWithCount(value, summary[field.numerator], summary[field.denominator])
        : field.percent
          ? formatPercentWithStd(value, std)
          : formatWithStd(value, std, field.decimals ?? 3);
      return `<tr><th>${escapeHtml(field.label)}</th><td>${formatted}</td></tr>`;
    })
    .filter(Boolean)
    .join('');
  table.innerHTML = rows || '<tr><td>No displayable values</td></tr>';
}



function renderGroupSummaryChart(canvasId, experiments, sectionKey, fields, chartRefKey) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  if (state[chartRefKey] && state[chartRefKey].destroy) {
    state[chartRefKey].destroy();
    state[chartRefKey] = null;
  }
  const validExperiments = downsampleRows((experiments || []).filter((exp) => exp.preview?.[sectionKey]), CHART_POINT_LIMIT);
  if (!validExperiments.length) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  if (!hasChartJs()) {
    console.warn('[Viewer] Chart.js not available; skip group summary chart render.');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const labels = validExperiments.map((exp) => truncateMiddle(exp.name, 42));
  const chartFields = fields.filter((f) => !f.chartExclude);
  const datasets = chartFields.map((field, idx) => {
    const color = SUMMARY_COLORS[idx % SUMMARY_COLORS.length];
    const stdValues = labels.map((_, i) => {
      const exp = validExperiments[i];
      const rawStd = summaryMetricStd(exp.preview?.[sectionKey], field) ?? null;
      if (rawStd === null || rawStd === undefined) return rawStd;
      return field.percent ? rawStd * 100 : rawStd;
    });
    return {
      label: field.label,
      data: labels.map((_, i) => {
        const val = summaryMetricValue(validExperiments[i].preview?.[sectionKey], field.key) ?? null;
        if (val === null || val === undefined) return val;
        return field.percent ? val * 100 : val;
      }),
      backgroundColor: color,
      borderRadius: 4,
      stdValues,
      percent: !!field.percent,
    };
  });
  state[chartRefKey] = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets },
    options: {
      animation: false,
      normalized: true,
      responsive: true,
      plugins: {
        legend: { position: 'bottom', labels: { boxWidth: 10, usePointStyle: true } },
        tooltip: {
          callbacks: {
            label: (context) => {
              const value = context.parsed.y;
              const stdArray = context.dataset.stdValues;
              const std = stdArray ? stdArray[context.dataIndex] : null;
              if (context.dataset.percent) {
                if (std !== null && std !== undefined) {
                  return `${context.dataset.label}: ${formatPercentValue(value, 2)} +/- ${formatPercentValue(std, 2)}`;
                }
                return `${context.dataset.label}: ${formatPercentValue(value, 2)}`;
              }
              if (std !== null && std !== undefined) {
                return `${context.dataset.label}: ${formatNumber(value)} +/- ${formatNumber(std)}`;
              }
              return `${context.dataset.label}: ${formatNumber(value)}`;
            }
          }
        }
      },
      scales: {
        x: { ticks: { autoSkip: true, maxRotation: 0 } },
        y: { beginAtZero: true }
      }
    }
  });
}



function buildChart(ctxId, chartRef, rows, metricKeys, options = {}) {
  const canvas = document.getElementById(ctxId);
  if (chartRef && chartRef.destroy) {
    chartRef.destroy();
  }
  if (!canvas || !rows || rows.length === 0) {
    return null;
  }
  if (!hasChartJs()) {
    console.warn('[Viewer] Chart.js not available; skip chart render.');
    return null;
  }
  const chartRows = downsampleRows(rows, CHART_POINT_LIMIT);
  const labels = chartRows.map((r) => truncateMiddle(r.video, 44));
  const datasets = metricKeys.map((metric) => {
    const values = chartRows.map((row) => {
      const raw = row.metrics?.[metric.key];
      if (raw === null || raw === undefined) return null;
      return metric.percent ? raw * 100 : raw;
    });
    return {
      label: metric.label,
      data: values,
      borderColor: metric.color,
      backgroundColor: metric.color,
      tension: 0.22,
      fill: false,
      yAxisID: metric.axisId || 'y',
      percent: !!metric.percent,
      pointRadius: chartRows.length > 80 ? 0 : 2,
    };
  });
  const axisOptions = options.axes || {};
  const axisIds = new Set([
    ...datasets.map((d) => d.yAxisID || 'y'),
    ...Object.keys(axisOptions)
  ]);
  if (!axisIds.size) axisIds.add('y');
  const scales = {};
  axisIds.forEach((axisId) => {
    const axisConfig = axisOptions[axisId] || {};
    const config = {
      beginAtZero: axisConfig.beginAtZero ?? true,
      position: axisConfig.position,
      grid: axisConfig.grid,
      ticks: axisConfig.ticks ? { ...axisConfig.ticks } : undefined
    };
    if (axisConfig.percent) {
      const digits = axisConfig.percentDigits ?? 0;
      config.ticks = config.ticks || {};
      const originalCallback = config.ticks.callback;
      config.ticks.callback = (val) => originalCallback ? originalCallback(val) : formatPercentValue(val, digits);
    }
    scales[axisId] = config;
  });
  if (!scales.y) scales.y = { beginAtZero: true };
  return new Chart(canvas, {
    type: 'line',
    data: { labels, datasets },
    options: {
      animation: false,
      normalized: true,
      responsive: true,
      plugins: {
        legend: { position: 'bottom', labels: { boxWidth: 10, usePointStyle: true } },
        tooltip: {
          callbacks: {
            label: (context) => {
              const value = context.parsed.y;
              if (value === null || value === undefined) {
                return `${context.dataset.label}: N/A`;
              }
              if (context.dataset.percent) {
                return `${context.dataset.label}: ${formatPercentValue(value, 2)}`;
              }
              return `${context.dataset.label}: ${formatNumber(value)}`;
            }
          }
        }
      },
      interaction: { mode: 'index', intersect: false },
      scales
    }
  });
}


function renderVisualTabs(galleryId, categoryStateKey) {
  const gallery = document.getElementById(galleryId);
  if (!gallery) return;
  const tabsContainer = gallery.parentElement?.querySelector('.tabs');
  if (!tabsContainer) return;
  tabsContainer.querySelectorAll('button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.category === state[categoryStateKey]);
    btn.onclick = async () => {
      // In LOSO aggregate mode we don't have per-fold assets; visuals are only
      // available when a concrete experiment (single or fold) is selected.
      if (state.currentView?.mode === 'aggregate') {
        return;
      }

      state[categoryStateKey] = btn.dataset.category;
      tabsContainer.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');

      const expIdForAssets = state.assetExpId || state.currentView?.expId || state.current?.id;
      if (!expIdForAssets) {
        return;
      }
      await loadGallery(galleryId, expIdForAssets, state[categoryStateKey]);
    };
  });
}

function slugify(value) {
  if (!value) return 'group';
  return (
    value
      .toString()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'group'
  );
}

const RESERVED_GALLERY_SEGMENTS = [
  'visualizations',
  'visualizations_roi',
  'visualization',
  'overlay',
  'overlays',
  'error',
  'errors',
  'metrics',
  'predictions',
  'detection',
  'segmentation'
];

function deriveGalleryGroup(label) {
  if (!label) return 'Unnamed';
  const parts = label.split('/');
  if (parts.length <= 1) return label;
  const folders = parts.slice(0, -1);
  for (let i = folders.length - 1; i >= 0; i -= 1) {
    const segment = folders[i];
    const normalized = segment.toLowerCase();
    const isReserved = RESERVED_GALLERY_SEGMENTS.some((kw) => normalized.includes(kw));
    if (!isReserved) {
      return segment;
    }
  }
  return folders[folders.length - 1] || 'Unnamed';
}


async function loadGallery(galleryId, expId, category, options = {}) {
  const gallery = document.getElementById(galleryId);
  if (!gallery) return;
  gallery.innerHTML = '<p class="hint">Loading visuals...</p>';
  try {
    const params = new URLSearchParams({ exp_id: expId, category, limit: String(GALLERY_ITEM_LIMIT) });
    const data = await fetchJSON(`/api/experiments/visuals?${params.toString()}`, { cacheBust: !!options.cacheBust });
    if (state.assetExpId && expId !== state.assetExpId) return;
    if (!data.items.length) {
      gallery.innerHTML = '<p class="hint">No visuals available.</p>';
      return;
    }
    const grouped = new Map();
    data.items.forEach((item) => {
      const groupName = deriveGalleryGroup(item.label);
      if (!grouped.has(groupName)) grouped.set(groupName, []);
      grouped.get(groupName).push(item);
    });
    const entries = Array.from(grouped.entries());
    if (!entries.length) {
      gallery.innerHTML = '<p class="hint">No visuals available.</p>';
      return;
    }

    gallery.textContent = '';
    const nav = document.createElement('div');
    nav.className = 'gallery-nav';
    const groupsContainer = document.createElement('div');
    groupsContainer.className = 'gallery-groups';
    const navFrag = document.createDocumentFragment();
    const groupFrag = document.createDocumentFragment();
    let renderedTotal = 0;

    entries.forEach(([groupName, items], idx) => {
      const groupId = `${galleryId}-${slugify(groupName)}`;
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = groupName;
      if (idx === 0) button.classList.add('active');
      button.addEventListener('click', () => {
        nav.querySelectorAll('button').forEach((btn) => btn.classList.remove('active'));
        button.classList.add('active');
        const target = groupsContainer.querySelector(`[data-group-id="${groupId}"]`);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      navFrag.appendChild(button);

      const block = document.createElement('div');
      block.className = 'gallery-group';
      block.dataset.groupId = groupId;
      const heading = document.createElement('h4');
      const visibleItems = items.slice(0, Math.max(0, GALLERY_ITEM_LIMIT - renderedTotal));
      heading.textContent = `${groupName} (${visibleItems.length}/${items.length})`;
      block.appendChild(heading);
      const grid = document.createElement('div');
      grid.className = 'gallery-group-grid';
      visibleItems.forEach((item) => {
        renderedTotal += 1;
        const figure = document.createElement('figure');
        const link = document.createElement('a');
        link.href = item.url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.title = 'Open visual';
        const img = document.createElement('img');
        img.src = item.url;
        img.alt = item.label || 'visual';
        img.loading = 'lazy';
        img.decoding = 'async';
        link.appendChild(img);
        figure.appendChild(link);
        const caption = document.createElement('figcaption');
        const lines = [item.label];
        if (item.ce_px !== null && item.ce_px !== undefined) {
          lines.push(`CE: ${formatNumber(item.ce_px, 2)} px`);
        }
        caption.textContent = lines.filter(Boolean).join('\n');
        figure.appendChild(caption);
        grid.appendChild(figure);
      });
      if (!visibleItems.length) return;
      block.appendChild(grid);
      groupFrag.appendChild(block);
    });

    nav.appendChild(navFrag);
    groupsContainer.appendChild(groupFrag);
    gallery.appendChild(nav);
    gallery.appendChild(groupsContainer);
    if (entries.length <= 1) nav.classList.add('hidden');
    if (data.items.length > renderedTotal) {
      const note = document.createElement('p');
      note.className = 'hint';
      note.textContent = `Showing ${renderedTotal} of ${data.items.length} visuals for responsiveness.`;
      gallery.appendChild(note);
    }
  } catch (err) {
    gallery.innerHTML = `<p class="error">Failed to load visuals: ${escapeHtml(err.message)}</p>`;
  }
}


// ---------------------------------------------------------------------------

async function selectExperiment(expId, options = {}) {
  const target = state.experiments.find((exp) => exp.id === expId);
  if (!target) {
    console.warn('Experiment not found in current index', expId);
    return;
  }
  const token = ++state.latestSelectionToken;
  state.current = target;
  state.currentView = { mode: 'single', expId, label: '' };
  renderScheduleNotePanel();
  renderExperiments();
  hideWelcome();
  resetFoldControls();
  hideLosoOverview();

  const details = document.getElementById('experiment-details');
  if (details) details.classList.add('is-loading');

  try {
    const params = new URLSearchParams({ exp_id: expId });
    const res = await fetchJSON(`/api/experiments/metrics?${params.toString()}`, { cacheBust: !!options.cacheBust });
    if (token !== state.latestSelectionToken) return;

    if (res && res.mode === 'aggregate' && Array.isArray(res.folds) && res.folds.length) {
      state.currentView = { mode: 'aggregate', expId, label: '' };
      await renderExperimentPayload(res, null, `${res.experiment?.name || expId}`, { cacheBust: !!options.cacheBust });
      if (token !== state.latestSelectionToken) return;
      clearPerVideoTablesAndCharts();
      showLosoOverview();
      const subtitle = document.getElementById('loso-subtitle');
      if (subtitle) subtitle.textContent = `${res.folds.length} folds. Click a row to inspect that fold.`;
      renderLosoFoldTable(res.folds);
      renderLosoChartControls(expId, res.folds);
      defer(() => updateLosoCharts(expId, res.folds));

      const table = document.getElementById('loso-fold-table');
      if (table) {
        table.querySelectorAll('tr[data-exp-id]').forEach((row) => {
          row.addEventListener('click', async () => {
            const foldId = row.getAttribute('data-exp-id');
            if (!foldId) return;
            const foldToken = ++state.latestSelectionToken;
            state.currentView = { mode: 'fold', expId: foldId, label: '' };
            const foldParams = new URLSearchParams({ exp_id: foldId });
            const foldRes = await fetchJSON(`/api/experiments/metrics?${foldParams.toString()}`, { cacheBust: !!options.cacheBust });
            if (foldToken !== state.latestSelectionToken) return;
            await renderDetailSections(foldRes, foldId, { cacheBust: !!options.cacheBust });
            if (foldRes.classification) renderClassificationSection(foldRes.classification);
            const subtitle = document.getElementById('loso-subtitle');
            if (subtitle) subtitle.textContent = `${res.folds.length} folds. Selected ${row.querySelector('td')?.textContent || foldId}.`;
          });
        });
      }
    } else {
      await renderExperimentPayload(res, expId, `${res.experiment?.name || expId}`, { cacheBust: !!options.cacheBust });
      if (token !== state.latestSelectionToken) return;
    }
    renderGroupOverview();
  } finally {
    if (details) details.classList.remove('is-loading');
  }
}


async function init() {
  ensureScheduleNotePanel();
  configureChartTheme();
  setupDownloadButtons();
  setupDataExportButtons();

  const groupList = document.getElementById('group-list');
  if (groupList) {
    groupList.addEventListener('click', (event) => {
      const item = event.target.closest('li[data-key]');
      if (item) selectGroup(item.dataset.key);
    });
  }

  const experimentList = document.getElementById('experiment-list');
  if (experimentList) {
    experimentList.addEventListener('click', (event) => {
      const item = event.target.closest('li[data-id]');
      if (item) selectExperiment(item.dataset.id);
    });
  }

  const compareGrid = document.getElementById('compare-grid');
  if (compareGrid) {
    compareGrid.addEventListener('click', (event) => {
      const card = event.target.closest('.compare-card[data-id]');
      if (card) selectExperiment(card.dataset.id);
    });
  }

  const overviewHighlights = document.getElementById('overview-highlights');
  if (overviewHighlights) {
    overviewHighlights.addEventListener('click', (event) => {
      const card = event.target.closest('.overview-highlight[data-id]');
      if (card) selectExperiment(card.dataset.id);
    });
  }

  const compareTable = document.getElementById('compare-table');
  if (compareTable) {
    compareTable.addEventListener('click', (event) => {
      const row = event.target.closest('tr[data-exp-id]');
      if (row) selectExperiment(row.dataset.expId);
    });
  }

  const copyOverviewCsv = document.getElementById('copy-overview-csv');
  if (copyOverviewCsv) {
    copyOverviewCsv.addEventListener('click', async () => {
      if (!state.currentOverviewCsv) {
        alert('No overview table data to copy');
        return;
      }
      try {
        await copyTextToClipboard(state.currentOverviewCsv);
        const original = copyOverviewCsv.textContent;
        copyOverviewCsv.textContent = 'Copied';
        window.setTimeout(() => {
          copyOverviewCsv.textContent = original || 'Copy CSV';
        }, 1200);
      } catch (err) {
        console.error(err);
        alert('Copy failed: ' + err.message);
      }
    });
  }

  const featureImportanceMode = document.getElementById('classification-fi-mode');
  if (featureImportanceMode) {
    featureImportanceMode.addEventListener('click', (event) => {
      const button = event.target.closest('button[data-fi-mode]');
      if (!button) return;
      state.featureImportanceMode = button.dataset.fiMode === 'detail' ? 'detail' : 'top';
      renderFeatureImportanceSection(state.currentFeatureImportance);
    });
  }

  await loadExperiments();

  const search = document.getElementById('search');
  if (search) {
    search.addEventListener('input', (e) => {
      if (state.searchTimer) clearTimeout(state.searchTimer);
      const value = e.target.value;
      state.searchTimer = setTimeout(() => applySearch(value), 140);
    });
  }

  const noteInput = document.getElementById('schedule-note-input');
  if (noteInput) {
    noteInput.addEventListener('input', queueScheduleNoteAutosave);
    noteInput.addEventListener('blur', () => {
      if (state.noteAutosaveTimer) {
        clearTimeout(state.noteAutosaveTimer);
        state.noteAutosaveTimer = null;
      }
      saveCurrentScheduleNote();
    });
    noteInput.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        saveCurrentScheduleNote();
      }
    });
  }

  const refreshBtn = document.getElementById('refresh-btn');
  if (refreshBtn) {
    refreshBtn.addEventListener('click', async () => {
      refreshBtn.disabled = true;
      try {
        await fetchJSON('/api/experiments/refresh', { method: 'POST' });
        await loadExperiments({ cacheBust: true });
      } finally {
        refreshBtn.disabled = false;
      }
    });
  }

  const forceRefreshBtn = document.getElementById('force-refresh-btn');
  if (forceRefreshBtn) {
    forceRefreshBtn.addEventListener('click', async () => {
      forceRefreshBtn.disabled = true;
      const originalText = forceRefreshBtn.textContent;
      forceRefreshBtn.textContent = 'Refreshing';
      try {
        await forceRefreshViewer();
      } finally {
        forceRefreshBtn.disabled = false;
        forceRefreshBtn.textContent = originalText;
      }
    });
  }
}


init().catch((err) => {
  console.error(err);
  alert('Viewer failed to initialize: ' + err.message);
});
