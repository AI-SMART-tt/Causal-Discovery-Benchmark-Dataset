from __future__ import annotations
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
CODE = Path('.')
DATA = CODE / 'data'
KEY_FILE = Path('api_keys.txt')
OUT = Path('priors') / 'blind'
MODELS = {'gpt': {'provider': 'openai', 'model': 'gpt-5.4-mini'}, 'deepseek': {'provider': 'deepseek', 'model': 'deepseek-v4-flash'}, 'gemini': {'provider': 'gemini', 'model': 'gemini-2.5-flash-lite'}}
PLAN_PRIMARY = [('blind_full', 5), ('blind_names', 5), ('anon_full', 5), ('named_full', 1), ('probe', 1)]
PLAN_SECONDARY = [('blind_full', 3)]
SYSTEM = 'You are a careful causal discovery expert. Your task is to convert variable semantics into a plausible causal order prior. Do not claim that the order is ground truth. Return strict JSON only.'
PROBE_SYSTEM = 'You are a careful assistant. Answer honestly and return strict JSON only.'

def stable_int(*parts: object) -> int:
    text = '::'.join((str(p) for p in parts))
    return int(hashlib.sha256(text.encode('utf-8')).hexdigest()[:16], 16)

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def load_keys() -> dict[str, str]:
    keys = {'openai': os.getenv('OPENAI_API_KEY', ''), 'deepseek': os.getenv('DEEPSEEK_API_KEY', ''), 'gemini': os.getenv('GEMINI_API_KEY', '')}
    if KEY_FILE.exists():
        for line in KEY_FILE.read_text(encoding='utf-8').splitlines():
            m = re.search('[：:]\\s*([^；;\\s]+)\\s*[；;]', line)
            if not m:
                continue
            low = line.lower()
            if 'deepseek' in low and (not keys['deepseek']):
                keys['deepseek'] = m.group(1).strip()
            elif 'gemini' in low and (not keys['gemini']):
                keys['gemini'] = m.group(1).strip()
            elif ('gpt' in low or 'openai' in low) and (not keys['openai']):
                keys['openai'] = m.group(1).strip()
    return keys

def request_json(url: str, payload: dict, headers: dict[str, str], timeout: int, retries: int=6) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    last = ''
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8', errors='replace'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            last = f'HTTP {exc.code}: {detail[:400]}'
            if exc.code not in {429, 500, 502, 503} or attempt >= retries:
                raise RuntimeError(last) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = f'{type(exc).__name__}: {exc}'
            if attempt >= retries:
                raise RuntimeError(last) from exc
        delay = min(5.0 * (attempt + 1), 60.0)
        print(f'    [retry {attempt + 1}/{retries}] {last[:120]} -> wait {delay:.0f}s', flush=True)
        time.sleep(delay)
    raise RuntimeError(last or 'request failed')

def call_model(cfg: dict, keys: dict[str, str], system: str, user: str, max_tokens: int, timeout: int) -> str:
    provider, model = (cfg['provider'], cfg['model'])
    key = keys.get(provider, '')
    if not key:
        raise RuntimeError(f'missing API key for {provider}')
    if provider == 'openai':
        data = request_json('https://api.openai.com/v1/responses', {'model': model, 'input': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], 'max_output_tokens': max_tokens, 'store': False}, {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}, timeout)
        if isinstance(data.get('output_text'), str) and data['output_text']:
            return data['output_text']
        chunks = [str(c.get('text', '')) for item in data.get('output', []) or [] for c in item.get('content', []) or [] if isinstance(c, dict)]
        text = '\n'.join(chunks).strip()
    elif provider == 'deepseek':
        data = request_json('https://api.deepseek.com/chat/completions', {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], 'temperature': 0.0, 'max_tokens': max_tokens, 'stream': False, 'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}}, {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}, timeout)
        text = str(((data.get('choices') or [{}])[0].get('message') or {}).get('content', ''))
    elif provider == 'gemini':
        data = request_json(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', {'systemInstruction': {'parts': [{'text': system}]}, 'contents': [{'role': 'user', 'parts': [{'text': user}]}], 'generationConfig': {'temperature': 0.0, 'maxOutputTokens': max_tokens, 'responseMimeType': 'application/json'}}, {'x-goog-api-key': key, 'Content-Type': 'application/json'}, timeout)
        parts = ((data.get('candidates') or [{}])[0].get('content') or {}).get('parts') or []
        text = '\n'.join((str(p.get('text', '')) for p in parts)).strip()
    else:
        raise RuntimeError(f'unknown provider {provider}')
    if not text:
        raise RuntimeError(f'{provider} returned empty content: {str(data)[:300]}')
    return text

def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub('^```(?:json)?\\s*|\\s*```$', '', text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = (text.find('{'), text.rfind('}'))
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise

def build_variables(ds: dict, dictionary: dict, mode: str, perm: int) -> tuple[list[dict], dict[str, str]]:
    rows = read_csv(DATA / ds['path'] / 'nodes.csv')
    desc = dictionary.get(f"{ds['collection']}/{ds['dataset']}", {})
    order = list(range(len(rows)))
    random.Random(stable_int('listing', ds['collection'], ds['dataset'], perm)).shuffle(order)
    variables, id_map = ([], {})
    for pos, idx in enumerate(order, start=1):
        row = rows[idx]
        node = row['node']
        pid = f'V{pos:02d}' if mode == 'anon_full' else node
        id_map[pid] = node
        entry = {'id': pid}
        if mode in {'blind_full', 'anon_full', 'named_full'}:
            entry['description'] = desc.get(node, '') or (node if mode == 'anon_full' else '')
            entry['states'] = row.get('states', '') or ''
            entry['state_count'] = row.get('state_count', '') or ''
        variables.append(entry)
    return (variables, id_map)

def build_prompt(ds: dict, variables: list[dict], mode: str) -> tuple[str, str]:
    vjson = json.dumps(variables, ensure_ascii=False, indent=2)
    if mode == 'probe':
        user = f"""The following variable names come from a causal graph. They are listed in random order.\n{json.dumps([v['id'] for v in variables], ensure_ascii=False)}\n\nQuestion: do these variables belong to a published benchmark causal graph or Bayesian network that you recognize?\nReturn one JSON object with this schema:\n{{\n  "recognized": true,\n  "benchmark_name": "name or empty string",\n  "confidence": 0.0,\n  "recalled_edges": [["cause id", "effect id"]]\n}}\n\nIf you recognize it, list the directed edges of the published graph that you can recall, using the exact names. If you do not recognize it, set recognized to false and return an empty edge list. Do not guess edges from semantics alone."""
        return (PROBE_SYSTEM, user)
    head = ''
    if mode == 'named_full':
        head = f"Dataset collection: {ds['collection']}\nDataset name: {ds['dataset']}\n\n"
    user = head + f'Variables are listed below in random order. Use the exact id strings.\n{vjson}\n\nTask: propose a causal order prior. Earlier variables are potential causes or upstream conditions; later variables are downstream effects, measurements, symptoms, decisions, or aggregate outcomes.\n\nReturn one JSON object with this schema:\n{{\n  "ordered_nodes": ["exact id 1", "exact id 2", "..."],\n  "confidence": 0.0,\n  "high_confidence_pairs": [\n    {{"before": "exact id", "after": "exact id", "confidence": 0.0}}\n  ],\n  "rationale": "brief, no more than 80 words"\n}}\n\nConstraints: ordered_nodes must contain every provided id exactly once; do not invent nodes; if evidence is weak, still provide the best semantic prior and lower the confidence.'
    return (SYSTEM, user)

def canon(raw: object, ids: list[str]) -> str | None:
    text = str(raw).strip()
    if text in ids:
        return text
    low = {i.lower(): i for i in ids}
    return low.get(text.lower())

def read_edges(ds: dict) -> list[tuple[str, str]]:
    rows = read_csv(DATA / ds['path'] / 'edges.csv')
    keys = list(rows[0].keys()) if rows else []
    src = next((k for k in keys if k.lower() in {'source', 'from', 'cause', 'parent'}), keys[0] if keys else '')
    dst = next((k for k in keys if k.lower() in {'target', 'to', 'effect', 'child'}), keys[1] if len(keys) > 1 else '')
    return [(r[src], r[dst]) for r in rows]

def order_accuracy(order: list[str], edges: list[tuple[str, str]]) -> tuple[float, float]:
    rank = {n: i for i, n in enumerate(order)}
    nodes = list(rank)
    direct = sum((1 for a, b in edges if rank[a] < rank[b])) / max(len(edges), 1)
    children: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in edges:
        children[a].add(b)
    pairs = 0
    good = 0
    for s in nodes:
        seen, stack = (set(), list(children[s]))
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack.extend(children[x])
        for t in seen:
            pairs += 1
            good += rank[s] < rank[t]
    return (direct, good / pairs if pairs else float('nan'))

def run_one(ds: dict, dictionary: dict, model_key: str, mode: str, perm: int, keys: dict, args) -> dict | None:
    cfg = MODELS[model_key]
    out = OUT / ds['collection'] / ds['dataset'] / f"{cfg['model']}__{mode}__perm{perm}.json"
    if out.exists() and (not args.refresh):
        return json.loads(out.read_text(encoding='utf-8'))
    variables, id_map = build_variables(ds, dictionary, mode, perm)
    system, user = build_prompt(ds, variables, mode)
    if args.dry_run:
        print(f"\n===== {ds['dataset']} | {mode} | perm{perm} =====\n{user[:1800]}\n")
        return None
    raw = call_model(cfg, keys, system, user, args.max_tokens, args.timeout)
    payload = extract_json(raw)
    ids = list(id_map)
    record = {'collection': ds['collection'], 'dataset': ds['dataset'], 'model': cfg['model'], 'provider': cfg['provider'], 'source': f"{cfg['provider']}_api", 'prompt_mode': mode, 'listing_perm': perm, 'created_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'prompt_hash': hashlib.sha256((system + '\n' + user).encode('utf-8')).hexdigest()[:16], 'system_prompt': system, 'user_prompt': user, 'raw_response': raw, 'id_map': id_map}
    edges = read_edges(ds)
    if mode == 'probe':
        recalled = []
        for pair in payload.get('recalled_edges', []) or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = (canon(pair[0], ids), canon(pair[1], ids))
                if a and b:
                    recalled.append([a, b])
        true = {(a, b) for a, b in edges}
        hit = sum((1 for a, b in recalled if (a, b) in true))
        record.update({'recognized': bool(payload.get('recognized', False)), 'benchmark_name': str(payload.get('benchmark_name', '')), 'confidence': payload.get('confidence', ''), 'recalled_edges': recalled, 'recall_precision': hit / len(recalled) if recalled else '', 'recall_coverage': hit / max(len(true), 1)})
    else:
        seen, order = (set(), [])
        unknown = []
        for item in payload.get('ordered_nodes', []) or []:
            c = canon(item, ids)
            if c is None:
                unknown.append(str(item))
            elif c not in seen:
                seen.add(c)
                order.append(c)
        missing = [i for i in ids if i not in seen]
        order_nodes = [id_map[i] for i in order + missing]
        pairs = []
        for p in payload.get('high_confidence_pairs', []) or []:
            if not isinstance(p, dict):
                continue
            a, b = (canon(p.get('before'), ids), canon(p.get('after'), ids))
            if a and b:
                pairs.append({'before': id_map[a], 'after': id_map[b], 'confidence': p.get('confidence', '')})
        direct, pair_acc = order_accuracy(order_nodes, edges)
        record.update({'ordered_nodes': order_nodes, 'confidence': payload.get('confidence', ''), 'missing_nodes_appended': [id_map[i] for i in missing], 'unknown_nodes_ignored': unknown, 'high_confidence_pairs': pairs, 'rationale': str(payload.get('rationale', ''))[:600], 'direct_edge_accuracy': round(direct, 6), 'pair_accuracy': round(pair_acc, 6)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return record

def write_summary() -> None:
    rows = []
    for f in sorted(OUT.rglob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        rows.append({'collection': r['collection'], 'dataset': r['dataset'], 'model': r['model'], 'prompt_mode': r['prompt_mode'], 'perm': r['listing_perm'], 'confidence': r.get('confidence', ''), 'direct_edge_accuracy': r.get('direct_edge_accuracy', ''), 'pair_accuracy': r.get('pair_accuracy', ''), 'missing': len(r.get('missing_nodes_appended', []) or []), 'recognized': r.get('recognized', ''), 'benchmark_name': r.get('benchmark_name', ''), 'recall_precision': r.get('recall_precision', ''), 'recall_coverage': r.get('recall_coverage', '')})
    if not rows:
        return
    with (Path('output') / 'tables' / 'blind_prior_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg: dict[tuple, list[float]] = {}
    for r in rows:
        if r['direct_edge_accuracy'] != '':
            agg.setdefault((r['model'], r['collection'], r['prompt_mode']), []).append(float(r['direct_edge_accuracy']))
    print('\nMean direct-edge order accuracy (model | collection | mode | n | mean)')
    for k in sorted(agg):
        v = agg[k]
        print(f'  {k[0]:24s} {k[1]:26s} {k[2]:12s} {len(v):3d}  {sum(v) / len(v):.3f}')
    probes = [r for r in rows if r['prompt_mode'] == 'probe']
    if probes:
        print(f"\nProbe: recognized {sum((1 for r in probes if str(r['recognized']) == 'True'))}/{len(probes)} graphs")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='gpt,deepseek,gemini')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--refresh', action='store_true')
    ap.add_argument('--summary-only', action='store_true', help='rebuild output/tables/blind_prior_summary.csv from the cached responses; no API calls')
    args = ap.parse_args()
    if args.summary_only:
        write_summary()
        return
    dictionary = json.loads((DATA / 'data_dictionary.json').read_text(encoding='utf-8'))
    index = [r for r in read_csv(DATA / 'dataset_index.csv') if r['collection'] in {'bnlearn', 'llm_causal_order_graphs'}]
    if args.datasets:
        wanted = {x.strip() for x in args.datasets.split(',')}
        index = [r for r in index if r['dataset'] in wanted]
    keys = {} if args.dry_run else load_keys()
    failures = []
    for model_key in [m.strip() for m in args.models.split(',') if m.strip()]:
        plan = PLAN_PRIMARY if model_key == 'gpt' else PLAN_SECONDARY
        for ds in index:
            for mode, n_perm in plan:
                for perm in range(n_perm):
                    if args.dry_run and (perm > 0 or ds is not index[0]):
                        continue
                    try:
                        rec = run_one(ds, dictionary, model_key, mode, perm, keys, args)
                        if rec is not None:
                            tag = rec.get('direct_edge_accuracy', rec.get('recognized', ''))
                            print(f"[ok] {model_key:8s} {ds['dataset']:28s} {mode:12s} perm{perm} -> {tag}", flush=True)
                    except Exception as exc:
                        failures.append((model_key, ds['dataset'], mode, perm, str(exc)[:200]))
                        print(f"[FAIL] {model_key} {ds['dataset']} {mode} perm{perm}: {str(exc)[:200]}", flush=True)
    if not args.dry_run:
        write_summary()
        print(f'\nFinished with {len(failures)} failed calls.' + (' Rerun the same command to retry them.' if failures else ''))
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    main()
