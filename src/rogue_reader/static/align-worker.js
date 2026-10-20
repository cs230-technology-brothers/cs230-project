// Similar-command alignment off the main thread: {key, a, b} in, {key, rows} out (rows null above the cap).
import { alignSimilar } from './align.js';

onmessage = e => postMessage({ key: e.data.key, rows: alignSimilar(e.data.a, e.data.b) });
