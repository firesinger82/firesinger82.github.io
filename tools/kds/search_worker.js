// 의미검색 Web Worker (P3) — e5-small 을 브라우저에서 로드해 질의를 임베딩하고
// 배포된 조문 벡터(kds_vec.bin)와 코사인 검색한다. 메인 스레드를 막지 않는다.
//
// 파서티(D1): 조문 벡터는 Node(ORT-node)로 빌드, 질의는 여기서 ORT-web(WASM)으로 임베딩.
//   실측 최소코사인 0.99904. 사용자 브라우저에서 kds_probe.json 기준벡터와 코사인을 재보고,
//   demote_min_cosine(0.99) 미달이면 강등 신호를 보낸다(메인은 BM25-only 로 폴백).
//
// 무비용·무백엔드: transformers.js 는 pinned CDN, 모델은 HF CDN(1회 캐시). 서버 없음.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6';

env.allowLocalModels = false;

let extractor = null, vecs = null, meta = null, sections = null;

function cos(a, b) { let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; return d; } // 정규화 벡터 → 내적=코사인
async function embed(text) { const r = await extractor(text, { pooling: 'mean', normalize: true }); return r.data; }

async function init(base) {
  extractor = await pipeline('feature-extraction', 'Xenova/multilingual-e5-small', { dtype: 'q8' });
  const [binRes, metaRes, probeRes] = await Promise.all([
    fetch(base + 'kds_vec.bin'), fetch(base + 'kds_vec.meta.json'), fetch(base + 'kds_probe.json'),
  ]);
  const buf = await binRes.arrayBuffer();
  meta = await metaRes.json();
  if (meta.schema !== 'kds-vec v1') throw new Error('벡터 메타 스키마 불일치: ' + meta.schema);
  if (meta.model !== 'Xenova/multilingual-e5-small') throw new Error('벡터 모델 불일치: ' + meta.model);
  // 자산 무결성 — SHA-256 이 meta 와 일치하는지(손상·부분다운로드·스테일 검출). count 만으로는 부족.
  if (meta.vec_sha256 && self.crypto && self.crypto.subtle) {
    const hb = await self.crypto.subtle.digest('SHA-256', buf);
    const hex = [...new Uint8Array(hb)].map((b) => b.toString(16).padStart(2, '0')).join('');
    if (hex !== meta.vec_sha256) throw new Error('kds_vec.bin SHA 불일치(손상/스테일)');
  }
  vecs = new Float32Array(buf);
  if (vecs.length !== meta.count * meta.dim) throw new Error('kds_vec.bin 크기가 meta 와 불일치');
  // 청크 → 조문 집계 키. id = "code/secOrd/field/ci" → secKey = "code/secOrd".
  sections = meta.chunks.map((c) => ({ code: c.code, no: c.no, h: c.h, gubun: c.gubun, field: c.field,
    secKey: c.id.split('/').slice(0, 2).join('/') }));

  // 런타임 파서티 probe — 이 브라우저의 질의 임베딩이 빌드 기준과 얼마나 어긋나나.
  const probe = await probeRes.json();
  let minCosine = 1;
  for (const it of probe.items) minCosine = Math.min(minCosine, cos(await embed(it.query), it.vector));
  const demoted = minCosine < (probe.demote_min_cosine ?? 0.99);
  return { demoted, minCosine, count: meta.count, dim: meta.dim };
}

async function rank(q, topSec, scope) {
  const qv = await embed('query: ' + q);
  const best = new Map();                         // secKey → 최고 청크 점수(+메타)
  const dim = meta.dim;
  for (let i = 0; i < meta.count; i++) {
    if (scope !== 'all' && sections[i].field === 'r') continue;   // "본문만" 이면 해설(r) 청크 제외
    let d = 0; const off = i * dim;
    for (let j = 0; j < dim; j++) d += qv[j] * vecs[off + j];
    const s = sections[i]; const cur = best.get(s.secKey);
    if (!cur || d > cur.score) best.set(s.secKey, { score: d, secKey: s.secKey, code: s.code, no: s.no, h: s.h, gubun: s.gubun });
  }
  return [...best.values()].sort((a, b) => b.score - a.score).slice(0, topSec || 50);
}

self.onmessage = async (e) => {
  const { type, id, payload } = e.data || {};
  try {
    if (type === 'init') self.postMessage({ type, id, ok: true, ...(await init(payload.base)) });
    else if (type === 'rank') self.postMessage({ type, id, ok: true, results: await rank(payload.q, payload.topSec, payload.scope) });
  } catch (err) {
    self.postMessage({ type, id, ok: false, error: String((err && err.stack) || err) });
  }
};
