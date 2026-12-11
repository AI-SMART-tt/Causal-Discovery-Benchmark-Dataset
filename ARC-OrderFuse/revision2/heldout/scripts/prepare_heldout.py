import argparse, csv, gzip, importlib.util, json, re, shutil
from pathlib import Path

HELDOUT = {
    'hepar2': {'title': 'HEPAR II', 'context': 'Diagnosis of liver disorders.', 'reference': 'A. Onisko, Probabilistic Causal Models in Medicine: Application to Diagnosis of Liver Disorders, PhD thesis, 2003.'},
    'win95pts': {'title': 'WIN95PTS', 'context': 'Printer troubleshooting in Windows 95.', 'reference': 'Microsoft Research printer troubleshooting network (bnlearn repository).'},
    'hailfinder': {'title': 'HAILFINDER', 'context': 'Forecasting severe summer hail in northeastern Colorado.', 'reference': 'B. Abramson et al., Hailfinder: A Bayesian system for forecasting severe weather, 1996.'},
    'water': {'title': 'WATER', 'context': 'Model of the biological processes of a water purification plant.', 'reference': 'F. V. Jensen et al., Expert systems for the control of a wastewater treatment plant, 1989.'},
}

def net_labels(net_path):
    if not net_path.exists(): return {}
    text = net_path.read_text(encoding='utf-8', errors='replace')
    out = {}
    for m in re.finditer(r'node\s+(\S+)\s*\{(.*?)\}', text, flags=re.S):
        lab = re.search(r'label\s*=\s*"(.*?)"\s*;', m.group(2), flags=re.S)
        if lab and lab.group(1).strip() and lab.group(1).strip() != m.group(1):
            out[m.group(1)] = ' '.join(lab.group(1).split())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release', required=True); ap.add_argument('--download-script', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--networks', default=','.join(HELDOUT))
    a = ap.parse_args()
    rel, out = Path(a.release), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for sub in ('src', 'scripts'):
        if not (out / sub).exists(): shutil.copytree(rel / sub, out / sub)
    shutil.copy2(rel / 'requirements.txt', out / 'requirements.txt')
    (out / 'priors' / 'blind').mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('dl', a.download_script); dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
    dl.DATA_DIR = out / 'data'
    index, dictionary, report = [], {}, {}
    for name in [x.strip() for x in a.networks.split(',') if x.strip()]:
        meta = dict(HELDOUT[name], nodes=0, arcs=0, parameters=0)
        try:
            dl.save_bnlearn_dataset(name, meta, index)
        except Exception as exc:
            report[name] = f'FAILED: {exc!r}'[:300]; continue
        raw = out / 'data' / 'bnlearn' / name / 'raw'
        labels = net_labels(raw / f'{name}.net')
        dictionary[f'bnlearn/{name}'] = labels
        n_nodes = sum(1 for _ in csv.DictReader(open(out / 'data' / 'bnlearn' / name / 'nodes.csv', encoding='utf-8')))
        report[name] = {'nodes': n_nodes, 'edges': index[-1]['edges'], 'nodes_with_author_label': len(labels)}
    with open(out / 'data' / 'dataset_index.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['collection', 'dataset', 'nodes', 'edges', 'csv_files', 'path', 'notes']); w.writeheader(); w.writerows(index)
    (out / 'data' / 'data_dictionary.json').write_text(json.dumps(dictionary, indent=1, ensure_ascii=False), encoding='utf-8')
    (out / 'heldout_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))

if __name__ == '__main__':
    main()
