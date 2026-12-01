const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const { createViewer, rows } = require('./test_bending_viewer.cjs');

const geometry = { bounding_box: [30, 40, 130, 60], contours: [[[30, 40], [130, 40], [130, 60], [30, 60]]] };
function makeWire(id, status = 'ok', heightOk = true) {
  return {
    instance_id: id,
    class_name: 'wire',
    mask_2d: geometry,
    bending_2d: {
      is_valid: true,
      is_ok: status === 'ok',
      status,
      mask_ratio: status === 'ok' ? 0.92 : 0.31,
      rectangle: [[30, 40], [130, 40], [130, 60], [30, 60]],
    },
    height_3d: { height_diff_mm: heightOk ? 0.35 : 0.88, is_valid: true, is_ok: heightOk, reference: 'platform' },
  };
}

test('viewer measurement filters and search hide non-matching rows while keeping DOM structure', () => {
  const view = createViewer({
    response: { ok: true },
    pieces: [{
      piece_id: 1,
      image_2d_size: [200, 150],
      wire_measurements: [
        makeWire(1, 'ok', true),
        makeWire(2, 'bending_out_of_range', true),
        makeWire(3, 'ok', false),
      ],
    }],
  });

  const allRows = rows(view);
  assert.equal(allRows.length, 3);
  assert.deepEqual(allRows.map(r => r.hidden), [false, false, false]);

  view.nodes['mfilter-ng'].click();
  assert.deepEqual(rows(view).map(r => r.hidden), [true, false, false]);
  assert.equal(view.nodes['measurement-filter-count'].textContent, '显示 2 / 3');

  view.nodes['mfilter-bend-ng'].click();
  assert.deepEqual(rows(view).map(r => r.hidden), [true, false, true]);

  view.nodes['mfilter-height-ng'].click();
  assert.deepEqual(rows(view).map(r => r.hidden), [true, true, false]);

  view.nodes['mfilter-all'].click();
  view.nodes['measurement-search'].listeners.input({ target: { value: '#2' } });
  assert.deepEqual(rows(view).map(r => r.hidden), [true, false, true]);
});

test('viewer NG piece filter and prev/next navigation step through NG pieces', () => {
  const view = createViewer({
    response: { ok: true },
    pieces: [
      { piece_id: 1, is_ok: true, image_2d_size: [200, 150] },
      { piece_id: 2, is_ok: false, image_2d_size: [200, 150] },
      { piece_id: 3, is_ok: true, image_2d_size: [200, 150] },
      { piece_id: 4, is_ok: false, image_2d_size: [200, 150] },
    ],
  });

  assert.equal(view.nodes['piece-title'].textContent, '片 1');
  view.nodes['filter-ng-pieces'].listeners.change({ target: { checked: true } });
  assert.equal(view.nodes['piece-title'].textContent, '片 2');
  assert.match(view.nodes.pieces.children[0].className, /piece-dimmed/);

  view.nodes['next-piece'].click();
  assert.equal(view.nodes['piece-title'].textContent, '片 4');

  view.nodes['next-piece'].click();
  assert.equal(view.nodes['piece-title'].textContent, '片 2');
});

test('viewer theme toggle and dual-canvas affine sync work cleanly', () => {
  const view = createViewer({
    response: { ok: true },
    pieces: [{
      piece_id: 1,
      is_ok: true,
      image_2d_size: [400, 300],
      preview_2d: { width: 400, height: 300, url: 'data:2D' },
      preview_3d: { width: 200, height: 150, url: 'data:3D' },
      registration: { is_valid: true, homography_2d_to_3d: [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]] },
    }],
  });

  assert.equal(view.nodes['viewer-root'].dataset.theme, 'light');
  view.nodes['toggle-theme'].click();
  assert.equal(view.nodes['viewer-root'].dataset.theme, 'dark');

  view.nodes['sync-views'].listeners.change({ target: { checked: true } });
  view.nodes['zoom-1x-2d'].click();
  assert.equal(view.nodes['hud-2d'].textContent, '100%');
});

test('validation_lab drag-drop, sort, node duplicate, presets, and layout controls work', async () => {
  const dir = path.join(__dirname, '../validation_lab');
  const html = fs.readFileSync(path.join(dir, 'index.html'), 'utf8');
  const nodes = new Map();
  const uploads = [];

  class Node {
    constructor() {
      this.value = '';
      this.textContent = '';
      this.hidden = false;
      this.disabled = false;
      this.children = [];
      this.dataset = {};
      this.className = '';
    }
    set id(v) { this._id = v; nodes.set(v, this); }
    get id() { return this._id; }
    append(...c) { this.children.push(...c); }
    replaceChildren(...c) { this.children = c; }
    setAttribute(k, v) { this[k] = v; }
  }

  for (const m of html.matchAll(/<[a-z]+\b([^>]*\bid="([^"]+)"[^>]*)>/g)) {
    const n = new Node();
    n.id = m[2];
    n.hidden = /\bhidden\b/.test(m[1]);
    n.disabled = /\bdisabled\b/.test(m[1]);
  }
  for (const m of html.matchAll(/<select\b[^>]*id="([^"]+)"[^>]*>(.*?)<\/select>/gs)) {
    nodes.get(m[1]).value = m[2].match(/<option\b[^>]*value="([^"]*)"/)?.[1] || '';
  }

  const storage = new Map();
  const ctx = vm.createContext({
    console,
    structuredClone,
    setTimeout: fn => setImmediate(fn),
    window: {
      localStorage: { getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) },
      confirm: () => true,
    },
    document: {
      getElementById: id => { if (!nodes.has(id)) throw Error(id); return nodes.get(id); },
      createElement: () => new Node(),
    },
    fetch: async (url, opt) => {
      if (url === '/api/defaults') {
        return { ok: true, json: async () => ({ piece_count: 3, samples: [], pitch: { enabled_3d: true, angle_deg: 30, scan_pitch_mm: 0.01 } }) };
      }
      if (url === '/api/history') return { ok: true, json: async () => [] };
      if (url.startsWith('/api/upload?')) {
        const u = new URL(url, 'http://local');
        const kind = u.searchParams.get('kind');
        const name = opt.body.name;
        uploads.push([name, kind]);
        const m = name.match(/^(.+)_(\d+)\./);
        return {
          ok: true,
          json: async () => ({
            kind,
            name,
            path: '/uploads/' + name,
            board_id: kind === '3d' ? name.split('.')[0] : m?.[1] || '',
            piece_id: kind === '2d' && m ? Number(m[2]) : null,
          }),
        };
      }
      throw Error(url);
    },
  });

  vm.runInContext(fs.readFileSync(path.join(dir, 'pairing.js'), 'utf8'), ctx);
  vm.runInContext(fs.readFileSync(path.join(dir, 'app.js'), 'utf8'), ctx);
  await new Promise(setImmediate);

  // Drag-and-drop auto-classifies 2D vs 3D and sorts cleanly
  nodes.get('fileDropZone').ondrop({
    preventDefault() {},
    dataTransfer: { files: [{ name: '5.png' }, { name: '5_2.png' }, { name: '5_1.jpg' }] },
  });
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  assert.deepEqual(uploads, [['5.png', '3d'], ['5_2.png', '2d'], ['5_1.jpg', '2d']]);

  nodes.get('sortFiles').onclick();
  assert.deepEqual(nodes.get('files').children.map(tr => tr.children[0].textContent), ['5_1.jpg', '5_2.png', '5.png']);

  // Presets & node duplication
  nodes.get('presetStandardFlow').onclick();
  assert.equal(nodes.get('flowNodes').children.length, 3);
  assert.equal(nodes.get('flowNodeCount').textContent, '3 个节点');

  // Duplicate first node via footer.children[2]
  nodes.get('flowNodes').children[0].children[2].children[2].onclick();
  assert.equal(nodes.get('flowNodes').children.length, 4);

  // Save and delete template
  nodes.get('workflowName').value = '临时模板';
  nodes.get('workflowName').oninput();
  nodes.get('saveWorkflow').onclick();
  assert.equal(nodes.get('savedWorkflow').value, '临时模板');
  assert.equal(nodes.get('deleteWorkflow').disabled, false);
  nodes.get('deleteWorkflow').onclick();
  assert.equal(nodes.get('savedWorkflow').value, '');

  // Layout toggles
  nodes.get('toggleSidebar').onclick();
  assert.match(nodes.get('mainLayout').className, /sidebar-collapsed/);
  nodes.get('toggleSplitDir').onclick();
  assert.equal(nodes.get('workspaceRoot').dataset.splitDir, 'horizontal');
  nodes.get('fullscreenReport').onclick();
  assert.match(nodes.get('reportSection').className, /report-fullscreen/);
});
