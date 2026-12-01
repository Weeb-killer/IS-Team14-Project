const app = document.querySelector('#app');
const toast = document.querySelector('#toast');
const gateway = 'http://127.0.0.1:18080';
const filters = {period: '24h', q: '', ip: '', label: '', review: '', page: 1, scope: 'live', traffic: 'triage'};
const labels = {benign: 'Benign', confirmed_attack: 'Confirmed attack', false_positive: 'False positive'};
let account, viewToken = 0, blockPage = 1, blockDraft = null, waiting = false, toastTimer, detailPending = false;
let drawTraffic = null, activeDetail = null;

const escape = value => String(value ?? '').replace(/[&<>"']/g,
  char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[char]);
const nice = value => String(value || '—').replaceAll('_', ' ');
const titleCase = value => nice(value).replace(/\b\w/g, char => char.toUpperCase());
const fmt = value => new Intl.NumberFormat().format(value ?? 0);
const date = value => value ? new Intl.DateTimeFormat(undefined, {
  month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit'
}).format(new Date(value)) : '—';
const time = value => new Intl.DateTimeFormat(undefined, {hour: 'numeric', minute: '2-digit'}).format(new Date(value));
const badge = (value, color = 'muted') => '<span class="badge ' + color + '">' + escape(value) + '</span>';
const nav = () => (location.hash.slice(1) || 'overview').split('/');
const isAdmin = () => account?.role === 'Admin';
const csrf = () => document.cookie.split('; ').find(item => item.startsWith('team14_soc_csrf='))?.split('=')[1] || '';

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf()},
    body: JSON.stringify(body)
  };
  const response = await fetch('/api/' + path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && path !== 'login') {
      account = null;
      render();
    }
    throw Error(result.error || 'Request failed (' + response.status + ').');
  }
  return result;
}

function notify(message, failed = false) {
  toast.textContent = message;
  toast.className = failed ? 'visible failed' : 'visible';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.className = ''; }, 4500);
}

function brand() {
  return '<div class="brand"><span class="brand-icon" aria-hidden="true"><i></i></span>' +
    '<span><strong>SecBERT Monitor</strong><small>TEAM 14 · SECURITY OPERATIONS</small></span></div>';
}

function loginScreen() {
  return '<main class="login-wrap"><section class="login-side">' + brand() +
    '<div class="login-visual" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>' +
    '<h1>HTTP security<br>operations.</h1><p>Monitor request activity, review detection evidence, and manage temporary IP blocks.</p>' +
    '</section><section class="login-panel"><form id="login-form" class="form-stack">' +
    '<h2>Sign in</h2><p>Team 14 local console</p>' +
    '<label>Username<input name="username" autocomplete="username" required autofocus></label>' +
    '<label>Password<input type="password" name="password" autocomplete="current-password" required></label>' +
    '<button class="primary" type="submit">Sign in</button><p id="login-error" class="form-error" role="alert"></p>' +
    '</form></section></main>';
}

function shell(section) {
  const menu = [['overview', 'Overview', '◫'], ['requests', 'Requests', '≡'], ['blocks', 'IP Management', '◇']];
  return '<div class="shell"><aside class="sidebar">' + brand() + '<nav aria-label="Main navigation">' +
    menu.map(([id, label, icon]) => '<a href="#' + id + '"' +
      (id === section ? ' class="selected" aria-current="page"' : '') +
      '><span aria-hidden="true">' + icon + '</span>' + label + '</a>').join('') +
    '</nav><div class="sidebar-bottom"><a class="external" href="' + gateway +
    '" target="_blank" rel="noopener">Open test website <span>↗</span></a>' +
    '<div class="account"><span class="avatar">' + escape(account.user[0].toUpperCase()) + '</span><div><strong>' +
    escape(account.user) + '</strong><small>' + escape(account.role) +
    '</small></div><button class="icon-button" title="Sign out" aria-label="Sign out" data-click="logout">↪</button></div>' +
    '</div></aside><main class="workspace"><div id="screen" aria-busy="true"><p class="loading">Loading…</p></div></main></div>';
}

function head(title, sub, controls = '') {
  return '<header class="page-head"><div><h1>' + title + '</h1><p>' + sub + '</p></div>' +
    (controls ? '<div class="controls">' + controls + '</div>' : '') + '</header>';
}

function select(name, caption, options, chosen) {
  return '<label>' + caption + '<select name="' + name + '">' + options.map(([value, label]) =>
    '<option value="' + escape(value) + '"' + (String(chosen) === String(value) ? ' selected' : '') + '>' +
    escape(label) + '</option>').join('') + '</select></label>';
}

function periodSelect() {
  return select('period', 'Time range', [['1h', 'Last hour'], ['24h', 'Last 24 hours'], ['7d', 'Last 7 days']], filters.period);
}
function statusBadge(event) {
  if (event.detection === 'pending') return badge('Pending', 'warning');
  if (event.detection === 'skipped') return badge('Skipped');
  if (event.detection === 'disabled') return badge('Disabled');
  if (event.flagged) return badge('Suspicious', 'warning');
  return event.detection === 'complete' ? badge('Below threshold', 'ok') : badge('Unknown');
}
function actionBadge(event) {
  if (event.reason === 'manual_ip_block' || event.reason === 'automatic_ip_block') return badge('Blocked by IP list', 'danger');
  if (event.reason === 'model_attack') return badge('Blocked by SecBERT', 'danger');
  return badge(titleCase(event.action), event.action === 'blocked' || event.action === 'error' ? 'danger' :
    event.action === 'forwarded' ? 'ok' : 'muted');
}
function empty(message) {
  return '<div class="empty">' + escape(message) + '</div>';
}
function eventsTable(events) {
  if (!events.length) return empty('No requests match this view. Open the test website to generate traffic.');
  return '<div class="table-wrap"><table><thead><tr><th>Time</th><th>Request</th><th>Source IP</th>' +
    '<th>Detection</th><th>Action</th><th>Review</th></tr></thead><tbody>' +
    events.map(e => '<tr><td class="mono time">' + escape(date(e.received)) + '</td><td><a class="request-link" href="#requests/' +
      escape(e.id) + '"><span class="method">' + escape(e.method) + '</span><code>' + escape(e.path) +
      '</code><span class="row-arrow" aria-hidden="true">↗</span></a>' +
      (e.traffic === 'socketio' ? '<small>Socket.IO</small>' : '') +
      (e.labels.length ? '<small>' + e.labels.map(label => escape(titleCase(label))).join(' · ') + '</small>' : '') +
      '</td><td class="mono">' + escape(e.ip || 'Unknown') + '</td><td>' + statusBadge(e) +
      '</td><td>' + actionBadge(e) +
      (e.http ? '<small>HTTP ' + e.http + '</small>' : '') + '</td><td>' +
      escape(labels[e.verdict] || (e.flagged ? 'Awaiting review' : '—')) + '</td></tr>').join('') +
    '</tbody></table></div>';
}

function gatewayModeControl(d) {
  if (isAdmin()) {
    return select('gateway-mode', 'Gateway mode', [['observe', 'Observe'], ['enforce', 'Enforce']], d.mode);
  }
  return '<div class="mode"><i></i> ' + escape(titleCase(d.mode)) + ' mode</div>';
}

function overviewScreen(d, controls = true) {
  const average = d.totals.average_ms;
  const cards = [
    ['Requests', d.totals.requests, 'Observed by the gateway', '◫', ''],
    ['Suspicious', d.totals.alerts, 'Model or rule alerts', '△', 'amber'],
    ['Blocked', d.totals.blocked, 'Rejected by gateway policy', '◇', 'red'],
    ['Awaiting review', d.totals.pending, 'Alerts with no analyst verdict', '≡', 'mint'],
  ];
  const maximum = Math.max(1, ...d.categories.map(item => item.count));
  const categoryRows = d.categories.map(item => '<div class="category"><div><strong>' +
    escape(titleCase(item.label)) + '</strong>' +
    '<span>' + fmt(item.count) + '</span></div><progress max="' + maximum + '" value="' + item.count +
    '" aria-label="' + escape(titleCase(item.label)) + '"></progress></div>').join('');
  return (controls ? head('Security Overview', 'HTTP activity and analyst workload',
    '<div id="gateway-mode" data-mode="' + escape(d.mode) + '">' + gatewayModeControl(d) + '</div>' +
    '<div class="period">' + periodSelect() + '</div>') : '') +
    '<div class="status-rail">' +
    (d.cleared_at ? '<span>Log cleared ' + escape(date(d.cleared_at)) + '</span>' : '') +
    '<span>' + fmt(d.totals.unresolved) + ' unscored</span><span>' +
    (average === null ? '—' : Math.round(average) + ' ms') + ' avg. forward time</span><span>' +
    fmt(d.active_blocks) + ' active IP blocks</span></div><div class="metrics">' +
    cards.map(([label, count, desc, icon, color]) => '<article class="metric ' + color +
      '"><div><span>' + label + '</span><span class="metric-icon" aria-hidden="true">' + icon +
      '</span></div><strong>' + fmt(count) + '</strong><small>' + desc + '</small></article>').join('') +
    '</div><div class="analytics"><section class="panel chart-panel"><div class="panel-head"><div>' +
    '<h2>Request traffic</h2><p>Requests and suspicious events over time</p></div>' +
    '<div class="legend"><span>Requests</span><span>Suspicious</span></div></div>' +
    '<p class="chart-tooltip" id="chart-tip">Hover over the chart to inspect a time bucket.</p>' +
    '<canvas id="traffic" role="img" aria-label="Time-series chart of requests and suspicious events"></canvas></section>' +
    '<section class="panel category-panel"><div class="panel-head"><div><h2>Triggered labels</h2>' +
    '<p>Counts by detection label and source</p></div></div>' +
    (categoryRows || empty('No attack labels in this period.')) + '</section></div>' +
    '<section class="panel"><div class="panel-head"><div><h2>Recent requests</h2>' +
    '<p>Latest events in the triage view</p></div><a class="button" href="#requests">Request log ↗</a></div>' +
    eventsTable(d.recent) + '</section>';
}

function mountChart(points) {
  const canvas = document.querySelector('#traffic');
  if (!canvas || !points.length) return;
  const tip = document.querySelector('#chart-tip');
  let cursor = null;
  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (width < 80) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    const left = 39, right = width - 17, top = 10, bottom = height - 28;
    const max = Math.max(4, ...points.map(point => point.requests));
    const step = Math.ceil(max / 4), limit = step * 4;
    const x = i => left + (right - left) * i / Math.max(1, points.length - 1);
    const y = count => bottom - (bottom - top) * count / limit;
    ctx.font = '11px system-ui';
    for (let i = 0; i <= 4; i++) {
      ctx.beginPath();
      ctx.strokeStyle = '#263b40';
      ctx.moveTo(left, y(i * step));
      ctx.lineTo(right, y(i * step));
      ctx.stroke();
      ctx.fillStyle = '#91a7a3';
      ctx.fillText(i * step, 5, y(i * step) + 4);
    }
    for (const i of [0, Math.floor((points.length - 1) / 2), points.length - 1]) {
      const text = filters.period === '7d' ? new Date(points[i].time).toLocaleDateString(undefined, {
        month: 'short', day: 'numeric'
      }) : time(points[i].time);
      const px = Math.min(width - ctx.measureText(text).width - 4, Math.max(2, x(i) - ctx.measureText(text).width / 2));
      ctx.fillText(text, px, height - 6);
    }
    function trace(key) {
      ctx.beginPath();
      points.forEach((point, i) => i ? ctx.lineTo(x(i), y(point[key])) : ctx.moveTo(x(i), y(point[key])));
    }
    trace('requests');
    ctx.lineTo(right, bottom);
    ctx.lineTo(left, bottom);
    ctx.closePath();
    const gradient = ctx.createLinearGradient(0, top, 0, bottom);
    gradient.addColorStop(0, '#63d8b05c');
    gradient.addColorStop(1, '#63d8b006');
    ctx.fillStyle = gradient;
    ctx.fill();
    for (const [key, color] of [['requests', '#71dfb8'], ['alerts', '#f5c276']]) {
      trace(key);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (cursor !== null) {
      const i = Math.max(0, Math.min(points.length - 1, Math.round((cursor - left) /
        (right - left) * (points.length - 1))));
      const point = points[i];
      ctx.beginPath();
      ctx.strokeStyle = '#9bb7b1';
      ctx.moveTo(x(i), top);
      ctx.lineTo(x(i), bottom);
      ctx.stroke();
      tip.textContent = date(point.time) + ' · ' + point.requests + ' requests · ' + point.alerts + ' suspicious';
    }
  }
  canvas.onpointermove = event => { cursor = event.offsetX; draw(); };
  canvas.onpointerleave = () => { cursor = null; tip.textContent = 'Hover over the chart to inspect a time bucket.'; draw(); };
  drawTraffic = draw;
  draw();
}

function requestScreens(d) {
  const filtersHtml = '<form id="filters" class="filters">' +
    '<label>Search<input name="q" placeholder="Path or method" value="' + escape(filters.q) + '"></label>' +
    '<label>Source IP<input name="ip" placeholder="IPv4 or IPv6" value="' + escape(filters.ip) + '"></label>' +
    periodSelect() + select('label', 'Triggered label', [['', 'All labels'], ...d.labels.map(label => [label, titleCase(label)])], filters.label) +
    select('review', 'Review', [['', 'All reviews'], ['pending', 'Awaiting review'], ...Object.entries(labels)], filters.review) +
    select('traffic', 'Traffic', [['triage', 'Triage'], ['socketio', 'Socket.IO'], ['all', 'All traffic']], filters.traffic) +
    '<button class="button" type="submit">Apply filters</button></form>';
  return head('HTTP Requests', 'Inspect requests captured by the local gateway.', '<div class="mode"><i></i> Refreshes every 5s</div>') +
    '<section class="panel">' + filtersHtml + '<div id="request-results">' + listContent(d) + '</div></section>';
}

function pagination(d, section) {
  return '<nav class="pagination" aria-label="Pagination"><span>Page ' + d.page + ' of ' + d.pages + '</span><div>' +
    '<button type="button" data-click="' + section + '-page" data-page="' + (d.page - 1) + '"' +
    (d.page <= 1 ? ' disabled' : '') + '>Previous</button>' +
    '<button type="button" data-click="' + section + '-page" data-page="' + (d.page + 1) + '"' +
    (d.page >= d.pages ? ' disabled' : '') + '>Next</button></div></nav>';
}

function listContent(d) {
  const history = d.history ? '<button type="button" data-click="request-log-live">Live log</button>' :
    d.cleared_at ? '<button type="button" data-click="request-log-history">View history</button>' : '';
  const clear = isAdmin() && !d.history ?
    '<button type="button" class="clear-log" data-click="clear-request-log">Clear request log</button>' : '';
  const scope = d.history ? ' · History' : d.cleared_at ? ' · Since ' + date(d.cleared_at) : '';
  const hidden = d.hidden_socket_io ? '<p>' + fmt(d.hidden_socket_io) +
    ' Socket.IO requests hidden in Triage</p>' : '';
  const results = !d.count && (d.history || d.hidden_socket_io) ?
    empty('No requests match this view.') : eventsTable(d.results);
  return '<div class="panel-head"><div><h2>Request log</h2><p>' + fmt(d.count) +
    ' matching requests' + escape(scope) + '</p>' + hidden + '</div><div class="log-actions">' +
    history + clear + '</div></div>' + pagination(d, 'requests') + results;
}

function requestContent(e, c) {
  const heading = '<div class="panel-head"><h2>Request content</h2></div>';
  if (!c) return '<section class="panel">' + heading +
    empty('No saved preview. Content was not captured or its 7-day retention period has ended.') + '</section>';
  const block = value => '<pre>' + escape(value) + '</pre>';
  const pairs = encoded => Array.from(new URLSearchParams(encoded),
    ([name, value]) => name + ' = ' + value).join('\n');
  const query = c.target.includes('?') ? c.target.slice(c.target.indexOf('?') + 1) : '';
  const headers = c.headers.map(([name, value]) => name + ': ' + value).join('\n');
  const note = {empty: 'No request body', withheld: 'Sensitive text withheld',
    unsupported: 'No text preview for this content type', invalid: 'Content could not be parsed safely'};
  let parsed = note[c.kind] || c.body;
  if (c.kind === 'json' && !c.body_cut) parsed = JSON.stringify(JSON.parse(c.body), null, 2);
  if (c.kind === 'form') parsed = pairs(c.body);
  const line = e.method + ' ' + c.target + ' ' + c.version;
  const httpBody = c.kind === 'empty' ? '' : note[c.kind] ? '[' + note[c.kind] + ']' : c.body;
  const reconstructed = line + '\r\n' + headers + '\r\n\r\n' + httpBody;
  return '<section class="panel preview">' + heading +
    '<div class="preview-controls" role="group" aria-label="Request view">' +
    '<button data-click="preview-parsed" aria-pressed="true">Parsed view</button>' +
    '<button data-click="preview-http" aria-pressed="false">HTTP view</button>' +
    '<button data-click="copy-preview">Copy HTTP</button></div>' +
    '<p class="panel-note">Reconstructed by the gateway. Sensitive fields are masked. Retained for 7 days.</p>' +
    (c.body_cut || c.target_cut ? '<p class="panel-note">Preview truncated at 32 KiB.</p>' : '') +
    (c.kind === 'multipart' ? '<p class="panel-note">Upload summary only. File contents omitted.</p>' : '') +
    '<div class="preview-data" id="preview-parsed">' + block(line) +
    '<h3>Query parameters</h3>' + block(query ? pairs(query) : 'No query parameters') +
    '<details><summary>Request headers (' + c.headers.length + ')</summary>' + block(headers) + '</details>' +
    '<h3>Request body · ' + fmt(e.body_bytes) + ' bytes</h3>' + block(parsed) + '</div>' +
    '<div class="preview-data" id="preview-http" hidden>' + block(reconstructed) + '</div></section>';
}

function details(d) {
  const e = d.event, m = d.evidence.model || {}, rule = d.evidence.crs || {};
  const pct = score => (score * 100).toFixed(1) + '%';
  const scores = m.scores?.length ? '<div class="table-wrap"><table><thead><tr>' +
    '<th>Label</th><th>Score</th><th>Threshold</th><th>Result</th></tr></thead><tbody>' +
    m.scores.map(s => '<tr><td>' + escape(titleCase(s.label)) + '</td><td>' + pct(s.probability) +
      '</td><td>' + pct(s.threshold) + '</td><td>' + (s.active ? badge('Triggered', 'warning') :
        badge('Below threshold')) + '</td></tr>').join('') + '</tbody></table></div>' :
    empty(m.error ? titleCase(m.error) : 'No model scores for this request.');
  const rules = rule.hits?.length ? '<ul class="evidence-list">' +
    rule.hits.map(hit => '<li><code>' + escape(hit.rule_id) +
      '</code> ' + escape(hit.name) + ' <small>' + escape(hit.field) + '</small></li>').join('') + '</ul>' :
    empty(rule.status === 'complete' ? 'No rule hits.' : 'No CRS result for this request.');
  const concepts = m.concepts?.scores?.length ? '<h3>Concept probe responses</h3><ul class="evidence-list">' +
    m.concepts.scores.map(score => '<li>' + escape(titleCase(score.name)) + ' · ' +
      score.score.toFixed(3) + ' · threshold ' + score.threshold.toFixed(3) + '</li>').join('') + '</ul>' : '';
  const agreement = m.status === 'complete' && rule.status === 'complete' ?
    badge(m.would_block === rule.would_block ? 'Model and CRS agree' : 'Model and CRS disagree', 'warning') : '';
  const stats = [['Request ID', e.id], ['Received (UTC)', new Date(e.received).toISOString()], ['IP address', e.ip || 'Unknown'],
    ['Response', e.http ? 'HTTP ' + e.http : 'Pending'], ['Gateway time', e.ms == null ? '—' : e.ms + ' ms'],
    ['Body size', fmt(e.body_bytes) + ' bytes'], ['Gateway mode', titleCase(e.gateway_mode)],
    ['Action reason', titleCase(e.reason)]];
  const block = isAdmin() && e.ip ? '<button data-click="block-event">Temporarily block IP</button>' : '';
  const actions = e.action !== 'processing' && e.detection !== 'pending' ?
    '<form id="review-form" class="form-stack">' +
    select('verdict', 'Verdict', Object.entries(labels).filter(([id]) => id !== 'false_positive' || e.flagged), e.verdict) +
    '<label>Analyst notes<textarea name="notes" maxlength="1000" rows="3" placeholder="What did you observe?"></textarea></label>' +
    '<button class="primary" type="submit">Save review</button></form>' : empty('Review becomes available after processing.');
  const history = d.reviews.length ? '<ul class="evidence-list history">' + d.reviews.map(r =>
    '<li><strong>' + escape(labels[r.verdict]) + '</strong><small>' + escape(r.analyst__username) + ' · ' +
    escape(date(r.created_at)) + '</small>' + (r.notes ? '<p>' + escape(r.notes) + '</p>' : '') + '</li>').join('') +
    '</ul>' : empty('No reviews yet.');
  return '<a class="back" href="#requests">← All requests</a>' +
    head(escape(e.method) + ' ' + escape(e.path), 'Request investigation', block) +
    '<div class="status-rail">' + statusBadge(e) + actionBadge(e) + agreement + '</div>' +
    '<div class="detail-grid"><div class="stack">' + requestContent(e, d.request_content) +
    '<section class="panel"><div class="panel-head"><h2>SecBERT analysis</h2></div>' +
    scores + concepts +
    '</section><section class="panel"><div class="panel-head"><h2>CRS evidence</h2></div>' + rules + '</section>' +
    '<section class="panel"><div class="panel-head"><h2>Request information</h2></div><dl>' +
    stats.map(([name, value]) => '<dt>' + name + '</dt><dd>' + escape(value) + '</dd>').join('') +
    '</dl></section></div>' +
    '<div class="stack"><section class="panel form-panel"><div class="panel-head"><h2>Human review</h2></div>' +
    actions + '</section><section class="panel"><div class="panel-head"><h2>Review history</h2></div>' +
    history + '</section></div></div>';
}

function blocksScreen(d) {
  const form = isAdmin() ? '<section class="panel form-panel"><div class="panel-head"><div><h2>Temporary block</h2>' +
    '<p>Applies immediately to new requests through the gateway.</p></div></div><form id="block-form" class="form-stack">' +
    '<label>Source IP<input name="ip" placeholder="127.0.0.1" required maxlength="45" value="' + escape(blockDraft?.ip || '') + '"></label>' +
    '<label>Reason<input name="reason" required maxlength="240" placeholder="Describe the review finding"></label>' +
    '<label>Duration (minutes)<input type="number" name="minutes" value="10" min="1" max="1440" required></label>' +
    (blockDraft ? '<small>Linked request ' + escape(blockDraft.id) + '</small>' : '') +
    '<button class="primary" type="submit">Block IP</button></form></section>' : '';
  return head('IP Management', 'Review active and historical gateway blocks.', '<span id="active-block-count">' + badge(d.active + ' active', 'ok') + '</span>') +
    '<div class="' + (isAdmin() ? 'detail-grid' : 'stack') + '"><section class="panel"><div class="panel-head"><h2>Block history</h2></div>' +
    '<div id="block-history">' + blockHistory(d) + '</div></section>' + form + '</div>';
}

function blockHistory(d) {
  return d.results.length ? '<div class="table-wrap"><table><thead><tr><th>IP / reason</th><th>State</th><th>Expires / by</th><th>Action</th>' +
    '</tr></thead><tbody>' + d.results.map(b => '<tr><td><code>' + escape(b.ip) + '</code><small>' + escape(b.reason) + '</small></td>' +
      '<td>' + badge(titleCase(b.status), b.status === 'active' ? 'danger' : 'muted') + '</td><td>' + escape(date(b.expires)) +
      '<small>' + escape(b.by) + '</small></td><td>' + (isAdmin() && b.status === 'active' ?
        '<button data-click="revoke" data-id="' + b.id + '">Unblock</button>' : '—') + '</td></tr>').join('') +
      '</tbody></table></div>' + pagination(d, 'blocks') : empty('No temporary blocks recorded.');
}

function currentRequest() {
  return 'events?' + new URLSearchParams(filters);
}

async function render() {
  const token = ++viewToken;
  drawTraffic = null;
  detailPending = false;
  if (!account) {
    app.innerHTML = loginScreen();
    return;
  }
  const [section, id] = nav();
  app.innerHTML = shell(section);
  const screen = document.querySelector('#screen');
  try {
    let html, chart;
    if (section === 'requests' && id) {
      const d = await api('events/' + encodeURIComponent(id));
      activeDetail = d.event;
      detailPending = d.event.action === 'processing' || d.event.detection === 'pending';
      html = details(d);
    } else if (section === 'requests') {
      html = requestScreens(await api(currentRequest()));
    } else if (section === 'blocks') {
      html = blocksScreen(await api('blocks?page=' + blockPage));
    } else {
      const d = await api('overview?period=' + filters.period);
      html = overviewScreen(d);
      chart = d.timeline;
    }
    if (token !== viewToken) return;
    if (chart) {
      const split = html.indexOf('<div class="status-rail">');
      html = html.slice(0, split) + '<div id="overview-results">' + html.slice(split) + '</div>';
    }
    screen.innerHTML = html;
    if (chart) mountChart(chart);
  } catch (error) {
    if (token === viewToken) screen.innerHTML = empty(error.message);
  } finally {
    screen.setAttribute('aria-busy', 'false');
  }
}

document.addEventListener('submit', async event => {
  const form = event.target;
  if (!['login-form', 'filters', 'review-form', 'block-form'].includes(form.id)) return;
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form));
  if (form.id === 'filters') {
    Object.assign(filters, values, {page: 1});
    render();
    return;
  }
  const button = form.querySelector('button[type=submit]');
  button.disabled = true;
  try {
    if (form.id === 'login-form') {
      const result = await api('login', values);
      account = result.account;
    } else if (form.id === 'review-form') {
      await api('events/' + nav()[1] + '/reviews', values);
      notify('Review saved. Original evidence is available in the request detail.');
    } else {
      await api('blocks', {...values, minutes: Number(values.minutes),
        request_id: blockDraft?.ip === values.ip.trim() ? blockDraft.id : ''});
      blockDraft = null;
      blockPage = 1;
      notify('Temporary IP block applied.');
    }
    render();
  } catch (error) {
    if (form.id === 'login-form') {
      const feedback = document.querySelector('#login-error');
      if (feedback) feedback.textContent = error.message;
    } else {
      notify(error.message, true);
    }
  } finally {
    button.disabled = false;
  }
});

document.addEventListener('click', async event => {
  const button = event.target.closest('[data-click]');
  if (!button) return;
  const {click, page, id} = button.dataset;
  try {
    if (click === 'preview-http' || click === 'preview-parsed') {
      for (const id of ['preview-http', 'preview-parsed']) {
        document.getElementById(id).hidden = id !== click;
        document.querySelector('[data-click="' + id + '"]').setAttribute('aria-pressed', String(id === click));
      }
      return;
    }
    if (click === 'copy-preview') {
      await navigator.clipboard.writeText(document.querySelector('#preview-http pre').textContent);
      notify('Redacted HTTP preview copied.');
      return;
    }
    if (click === 'logout') {
      await api('logout', {});
      account = null;
    } else if (click === 'requests-page') {
      filters.page = Number(page);
    } else if (click === 'request-log-history' || click === 'request-log-live') {
      filters.scope = click === 'request-log-history' ? 'history' : 'live';
      filters.page = 1;
    } else if (click === 'clear-request-log') {
      if (button.disabled || !window.confirm(
        'Clear the live log and restart Overview request counts for all users? Previous requests and reviews remain available in View history.'
      )) return;
      button.disabled = true;
      try {
        await api('events/clear', {});
        Object.assign(filters, {scope: 'live', page: 1, q: '', ip: '', label: '', review: ''});
        notify('Request log cleared. New requests will appear here.');
      } finally {
        button.disabled = false;
      }
    } else if (click === 'blocks-page') {
      blockPage = Number(page);
    } else if (click === 'block-event') {
      blockDraft = {ip: activeDetail.ip, id: activeDetail.id};
      location.hash = 'blocks';
      return;
    } else if (click === 'revoke') {
      await api('blocks/' + id + '/revoke', {});
      notify('IP unblocked. New requests still follow the current gateway mode.');
    }
    render();
  } catch (error) {
    notify(error.message, true);
  }
});

document.addEventListener('change', async event => {
  const field = event.target;
  if (field.closest('#gateway-mode') && field.name === 'gateway-mode') {
    const mode = field.value;
    const previous = [...field.options].find(option => option.defaultSelected)?.value || 'observe';
    if (mode === 'enforce' && !window.confirm(
      'Enable Enforce? A SecBERT attack detection blocks the request and its source IP for 10 minutes. Admins can unblock it in IP Management.'
    )) {
      field.value = previous;
      return;
    }
    field.disabled = true;
    try {
      const result = await api('gateway-mode', {mode});
      notify('Gateway switched to ' + titleCase(result.mode) + '.');
      render();
    } catch (error) {
      field.value = previous;
      notify(error.message, true);
    } finally {
      field.disabled = false;
    }
  } else if (field.closest('.period') && field.name === 'period') {
    filters.period = field.value;
    filters.page = 1;
    render();
  }
});
window.addEventListener('hashchange', render);
window.addEventListener('resize', () => drawTraffic?.());
setInterval(async () => {
  if (!account || document.hidden || waiting) return;
  const token = viewToken;
  const [section, id] = nav();
  waiting = true;
  try {
    if (section === 'requests' && !id) {
      const target = document.querySelector('#request-results');
      if (!target || target.contains(document.activeElement)) return;
      const d = await api(currentRequest());
      if (token === viewToken) target.innerHTML = listContent(d);
    }
    if (section === 'requests' && id && detailPending) await render();
    if (section === 'blocks') {
      const target = document.querySelector('#block-history');
      if (!target || target.contains(document.activeElement)) return;
      const d = await api('blocks?page=' + blockPage);
      if (token === viewToken) {
        target.innerHTML = blockHistory(d);
        document.querySelector('#active-block-count').innerHTML = badge(d.active + ' active', 'ok');
      }
    }
    if (section === 'overview' && document.querySelector('#overview-results')) {
      const target = document.querySelector('#overview-results');
      if (target.contains(document.activeElement) || target.querySelector('canvas:hover')) return;
      const d = await api('overview?period=' + filters.period);
      if (token === viewToken) {
        const mode = document.querySelector('#gateway-mode');
        if (mode && mode.dataset.mode !== d.mode &&
            !mode.contains(document.activeElement) && !mode.querySelector('select:disabled')) {
          mode.innerHTML = gatewayModeControl(d);
          mode.dataset.mode = d.mode;
        }
        target.innerHTML = overviewScreen(d, false);
        mountChart(d.timeline);
      }
    }
  } catch (error) {
    if (account) notify(error.message, true);
  } finally {
    waiting = false;
  }
}, 5000);

api('session').then(result => {
  account = result.account;
  render();
}).catch(error => { app.innerHTML = empty(error.message); });
