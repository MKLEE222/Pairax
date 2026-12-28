"""Export ordinary byte-level BPE ranks from tiktoken 0.12.0 for Pairax."""
import argparse
import json
import tiktoken

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("encoding", choices=["cl100k_base", "o200k_base"])
parser.add_argument("output")
args = parser.parse_args()
enc = tiktoken.get_encoding(args.encoding)
ranks = enc._mergeable_ranks
visible = [*range(33,127), *range(161,173), *range(174,256)]
alphabet = {i: chr(i) for i in visible}
for i in range(256):
    if i not in alphabet:
        alphabet[i] = chr(256 + len(alphabet) - len(visible))
names = {key: ''.join(alphabet[b] for b in key) for key in ranks}
vocab, merges = {}, []
for key, rank in sorted(ranks.items(), key=lambda x: x[1]):
    if rank != len(vocab):
        raise ValueError("Non-dense rank table")
    vocab[names[key]] = rank
    for i in range(1, len(key)):
        a, b = key[:i], key[i:]
        if a in names and b in names and max(ranks[a], ranks[b]) < rank:
            merges.append([names[a], names[b]])
doc = {"pre_tokenizer": {"type":"Split","pattern":{"Regex":enc._pat_str}},
       "model":{"type":"BPE","vocab":vocab,"merges":merges}}
with open(args.output, 'x', encoding='utf8') as f:
    json.dump(doc, f, ensure_ascii=False, separators=(',', ':'))
