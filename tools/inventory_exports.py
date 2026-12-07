"""List PLAUD exports (nn~ TorchScript .ts) on disk and classify them without loading their weights.

For each .ts it reads the archive's TorchScript code and tells: the synths (sine bank, STFT noise, noise bands,
filterbank), the prior kind (flow, discrete, mu-law, none), whether it has a post-net and an encoder, and which side
files sit next to it (<base>.json and its top-level keys, <base>_terrain.png).

  python tools/inventory_exports.py ROOT [ROOT ...] [--csv out.csv]
"""
import argparse, csv, glob, json, os, sys, time, zipfile

SYNTHS = {'sine_bank_synth': 'sine_bank', 'stft_synth': 'stft_noise', 'noise_band': 'noise_bands',
          'filterbank': 'filterbank', 'harmonic': 'harmonic', 'sinusoidal': 'sinusoidal'}


def classify(path):
  z = zipfile.ZipFile(path)
  code = [n for n in z.namelist() if '/code/__torch__' in n and n.endswith('.py')]
  root = z.read([n for n in code if n.endswith('code/__torch__.py')][0]).decode('utf8', 'replace') \
    if any(n.endswith('code/__torch__.py') for n in code) else ''
  allc = ' '.join(code)
  body = ''.join(z.read(n).decode('utf8', 'replace') for n in code if '/ddsp/' in n or n.endswith('__torch__.py'))
  if 'ScriptedDDSP' not in body and 'ScriptedDDSP' not in root:
    return None
  synths = sorted({v for k, v in SYNTHS.items() if k in allc or f'class {k}' in body.lower()})
  if 'synths.py' in allc and not synths:
    synths = ['legacy_synths']
  if 'FlowPriorWrapper' in body: prior = 'flow'
  elif 'PriorDiscreteWrapper' in body: prior = 'discrete'
  elif 'class PriorWrapper' in body: prior = 'mulaw'
  else: prior = 'none'
  return {'synths': '+'.join(synths) or '?', 'prior': prior,
          'postnet': 'StreamingSpecTransform' in body or 'has_stage2 : Final[bool] = True' in body,
          'encode': 'def encode' in body, 'tonal_balance': 'tonal_balance' in body,
          'bend_range': 'bend_range_lo' in body}


def side(path):
  base = os.path.splitext(path)[0]
  j = base + '.json'; png = base + '_terrain.png'
  keys = []
  if os.path.exists(j):
    try:
      with open(j) as f: keys = sorted(json.load(f).keys())
    except Exception: keys = ['<unreadable>']
  return {'json': os.path.exists(j), 'json_keys': ' '.join(keys), 'terrain_png': os.path.exists(png),
          'terrain': 'styles' in keys and 'features' in keys, 'controls': 'controls' in keys}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('roots', nargs='+')
  ap.add_argument('--csv', default=None)
  a = ap.parse_args()
  rows = []
  for r in a.roots:
    for p in sorted(glob.glob(os.path.join(r, '**', '*.ts'), recursive=True)):
      if os.path.getsize(p) < 1 << 20: continue
      try:
        c = classify(p)
      except Exception as e:
        c = {'synths': f'unreadable: {type(e).__name__}', 'prior': '?'}
      if c is None: continue
      row = {'path': p, 'mb': round(os.path.getsize(p) / 1e6, 1),
             'date': time.strftime('%Y-%m-%d', time.localtime(os.path.getmtime(p))), **c, **side(p)}
      rows.append(row)
      print(f"{row['date']} {row['mb']:8.1f} MB  {row['synths']:28s} {row['prior']:9s} "
            f"{'T' if row.get('terrain') else '-'}{'C' if row.get('controls') else '-'}  {p}")
  if a.csv:
    with open(a.csv, 'w', newline='') as f:
      w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
      w.writeheader(); w.writerows(rows)
  print(f'{len(rows)} PLAUD exports')


if __name__ == '__main__':
  main()
