"""Prepare a character-level dataset: download/copy the text, build the char tokenizer, write the train/val split.

Protocol (identical to the research runs): vocabulary = sorted set of all characters in the file; ids are the
positions in that sorted list; the first 90% of the character stream is train, the last 10% is validation.

Usage:
  python prepare.py --dataset shakespeare                      # downloads Karpathy's tiny-shakespeare (1,115,394 chars)
  python prepare.py --dataset pycode --src /path/to/pycode.txt # pycode is not distributed: supply your own local file
                                                               # (its sha256 is checked against the research corpus)
Outputs in <data-dir>/<dataset>/: input.txt, train.bin, val.bin (uint16 little-endian ids), tokenizer.json, tokenizer_config.json
"""
import argparse
import array
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

SHAKESPEARE_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
SHA256 = {   # of the exact files used in the research runs
    'shakespeare': '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed',
    'pycode': '5265fd6d11b55f45305312e8a9c93d6a47beda190b551e7aa604afe48fe00546',
}


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @classmethod
    def from_file(cls, path):
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(d['chars'])

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return ''.join(self.chars[i] for i in ids)

    def save(self, folder, model_max_length=128):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'tokenizer.json').write_text(json.dumps(dict(type='char', chars=self.chars, vocab=self.stoi), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        (folder / 'tokenizer_config.json').write_text(json.dumps(dict(
            tokenizer_class='CharTokenizer', vocab_size=self.vocab_size, model_max_length=model_max_length,
            unk_token=None, bos_token=None, eos_token=None, note='ids = index in the sorted character set of the training corpus'), indent=2) + '\n')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['shakespeare', 'pycode'], default='shakespeare')
    ap.add_argument('--src', default=None, help='local text file to use instead of downloading (required for pycode)')
    ap.add_argument('--data-dir', default='data')
    args = ap.parse_args()
    out = Path(args.data_dir) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    txt = out / 'input.txt'
    if args.src:
        shutil.copyfile(args.src, txt)
    elif not txt.exists():
        if args.dataset != 'shakespeare':
            sys.exit('the pycode corpus is not distributed; pass a local file with --src /path/to/pycode.txt')
        print('downloading', SHAKESPEARE_URL)
        urllib.request.urlretrieve(SHAKESPEARE_URL, txt)
    h = sha256(txt)
    if h != SHA256[args.dataset]:
        print(f'WARNING: sha256 {h} differs from the research file {SHA256[args.dataset]}; results will not be comparable')
    text = txt.read_text(encoding='utf-8')
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    n = int(len(ids) * 0.9)
    for name, part in (('train.bin', ids[:n]), ('val.bin', ids[n:])):
        a = array.array('H', part)
        if sys.byteorder != 'little':
            a.byteswap()
        (out / name).write_bytes(a.tobytes())
    tok.save(out)
    print(f'{args.dataset}: {len(ids):,} chars, vocab {tok.vocab_size}, train {n:,}, val {len(ids) - n:,} -> {out}')


if __name__ == '__main__':
    main()
