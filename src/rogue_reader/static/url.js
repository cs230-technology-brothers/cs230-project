// Pure URL helpers shared by the shell and the pages: the page paths, the shared filters as query parameters (repeated
// keys, the same names the API takes), and the parsers for page-local controls.

export const FILTERS = ['source', 'provenance', 'author', 'harness', 'model', 'trajectory_label', 'step_label'];
export const NONE = '(none)'; // a filter choice that stands for NULL
export const EXPLORE = ['sources', 'runs', 'commands', 'provenance']; // the pages with the filters rail
// The Lab's screens are pages of their own, 'lab' (the Board) and 'lab-<screen>', each at /lab/<screen>.
export const PAGE_PATHS = {
  home: '/', sources: '/sources', runs: '/runs', commands: '/commands', provenance: '/provenance', lab: '/lab', help: '/help',
  'lab-splits': '/lab/splits', 'lab-inputs': '/lab/inputs', 'lab-shortcuts': '/lab/shortcuts', 'lab-pairs': '/lab/pairs',
  'lab-compare': '/lab/compare', 'lab-errors': '/lab/errors',
};

const IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
const LAB = /^\/lab(?:\/([a-z]+))?\/?$/;
const decode = text => { try { return decodeURIComponent(text); } catch { return text; } };

// Which page a path names, and the run ('source/id') when it is a run page; an unknown Lab screen reads as the Board
// and any other unknown path as the home page.
export function parsePath(pathname) {
  const m = pathname.match(/^\/run\/(.+)$/);
  if (m) return { page: 'run', run: decode(m[1]) };
  const lab = pathname.match(LAB);
  if (lab) return { page: lab[1] && PAGE_PATHS['lab-' + lab[1]] ? 'lab-' + lab[1] : 'lab', run: null };
  const page = Object.keys(PAGE_PATHS).find(name => PAGE_PATHS[name] === pathname) || 'home';
  return { page, run: null };
}

export const isLab = page => page === 'lab' || page.startsWith('lab-');

// A well-formed extra pair, as the API checks it: an identifier key, then '=', then any value.
export function extraOk(text) {
  const i = text.indexOf('=');
  return i > 0 && IDENT.test(text.slice(0, i).trim());
}

// The shared filters in a query string: {source: [...], ..., extra: 'key=value'}, keys present only when non-empty.
function readFilters(params) {
  const filters = {};
  for (const name of FILTERS) {
    const values = params.getAll(name).filter(Boolean);
    if (values.length) filters[name] = values;
  }
  const extra = (params.get('extra') || '').trim();
  if (extra && extraOk(extra)) filters.extra = extra;
  return filters;
}

// The shared filters and, apart from them, the page's own parameters.
export function splitParams(params) {
  const local = new URLSearchParams();
  for (const [key, value] of params) if (!FILTERS.includes(key) && key !== 'extra') local.append(key, value);
  return { filters: readFilters(params), local };
}

const skip = value => value == null || value === '' || value === false;
// URLSearchParams escapes a few characters that are safe in a query and read better plain: (none), "source, id", ids
// with a slash, extra=entered=false (a pair splits at its first '=').
const pretty = query => query.replace(/%28/g, '(').replace(/%29/g, ')').replace(/%2C/g, ',').replace(/%2F/g, '/').replace(/%3A/g, ':').replace(/%3D/g, '=');

// A page URL: the filters first as repeated keys in FILTERS order, then extra, then the page's own entries (an
// object or URLSearchParams); null, undefined, '' and false are left out, so the caller omits defaults by passing them.
export function buildUrl(path, filters = {}, local) {
  const p = new URLSearchParams();
  for (const name of FILTERS) for (const value of filters[name] || []) if (!skip(value)) p.append(name, value);
  if (filters.extra) p.append('extra', filters.extra);
  const entries = local instanceof URLSearchParams ? local : Object.entries(local || {});
  for (const [key, value] of entries) if (!skip(value)) p.append(key, value === true ? 'true' : String(value));
  const query = pretty(p.toString());
  return query ? path + '?' + query : path;
}

export const countFilters = filters => FILTERS.filter(name => (filters[name] || []).length).length + (filters.extra ? 1 : 0);

// A run key 'source/trajectory_id' as path segments; ids may themselves contain '/'.
export const encodeKey = key => key.split('/').map(encodeURIComponent).join('/');

export const runHref = (key, local) => buildUrl('/run/' + encodeKey(key), {}, local);

export function intParam(params, key, dflt, lo = 0, hi = Infinity) {
  const raw = params.get(key);
  if (raw == null || !/^-?\d+$/.test(raw.trim())) return dflt;
  const n = Number(raw);
  return n >= lo && n <= hi ? n : dflt;
}
export function choiceParam(params, key, options, dflt) {
  const value = params.get(key);
  return value != null && options.includes(value) ? value : dflt;
}
export const flagParam = (params, key) => params.get(key) === 'true';
export const textParam = (params, key, dflt = '') => params.get(key) ?? dflt;
