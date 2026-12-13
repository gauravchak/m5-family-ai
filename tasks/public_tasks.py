"""Tier 1: 10 Public Python & ML-Algorithmic Tasks (5 Dev / 5 Held-Out)."""

from __future__ import annotations

import os
import pathlib
import subprocess

from harness_lab.sandbox import TaskSpec

import os, sys
PY_BIN = os.environ.get("HARNESS_PYTHON", sys.executable)


def _run_py_verify(workdir: pathlib.Path, python_bin: str, extra_env: dict[str, str], code: str, timeout_s: int = 30) -> tuple[bool, str, dict]:
    env = os.environ.copy()
    env.update(extra_env)
    proc = subprocess.run(
        [python_bin, "-c", code],
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, out.strip(), {"exit_code": proc.returncode}


def get_tasks() -> list[TaskSpec]:
    # 1. pub_logsumexp_infonce (dev, ml_check=True)
    def setup_1(w: pathlib.Path) -> None:
        (w / "infonce.py").write_text(
            '"""LogQ-debiased InfoNCE loss with false-negative masking."""\n\n'
            "import torch\n\n"
            "def debiased_infonce(\n"
            "    query: torch.Tensor,\n"
            "    pos_keys: torch.Tensor,\n"
            "    item_ids: torch.LongTensor,\n"
            "    log_q: torch.Tensor | None = None,\n"
            "    temperature: float = 0.07,\n"
            "    mask_false_negatives: bool = True,\n"
            ") -> torch.Tensor:\n"
            "    raise NotImplementedError\n"
        )

    def verify_1(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import math, torch
from infonce import debiased_infonce

torch.manual_seed(0)
B, D, N = 8, 16, 50
q = torch.randn(B, D, requires_grad=True)
k = torch.randn(B, D, requires_grad=True)
ids = torch.tensor([5, 7, 5, 12, 9, 7, 3, 12], dtype=torch.long)
log_q = torch.log(torch.linspace(0.01, 1.0, N))

loss = debiased_infonce(q, k, ids, log_q=log_q, temperature=0.1, mask_false_negatives=True)
assert loss.ndim == 0 and torch.isfinite(loss), f"bad loss: {loss}"
loss.backward()
assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
assert k.grad is not None and torch.isfinite(k.grad).all() and k.grad.abs().sum() > 0

# Reference check: exact analytical LogQ subtraction on columns + off-diagonal false-neg masking
q2 = q.detach().clone()
k2 = k.detach().clone()
logits = (q2 @ k2.T) / 0.1 - log_q[ids].unsqueeze(0)
same = ids.unsqueeze(1) == ids.unsqueeze(0)
diag = torch.eye(B, dtype=torch.bool)
logits = logits.masked_fill(same & (~diag), float('-inf'))
ref = torch.nn.functional.cross_entropy(logits, torch.arange(B))
assert torch.allclose(loss.detach(), ref, atol=1e-5), f"got {loss.item()} vs ref {ref.item()}"

# Extreme scale stability check (no NaN/Inf)
q_big = torch.randn(4, 8) * 1e3
k_big = torch.randn(4, 8) * 1e3
ids_big = torch.tensor([1, 2, 1, 3])
l_big = debiased_infonce(q_big, k_big, ids_big, log_q=None, temperature=0.05)
assert torch.isfinite(l_big), f"unstable on large logits: {l_big}"

# Batch size 1 edge case
l_one = debiased_infonce(torch.randn(1, 8, requires_grad=True), torch.randn(1, 8, requires_grad=True), torch.tensor([2]))
assert torch.isfinite(l_one)
print("PASS pub_logsumexp_infonce")
"""
        return _run_py_verify(w, py, env, code)

    # 2. pub_interval_scheduler (dev, coding)
    def setup_2(w: pathlib.Path) -> None:
        (w / "scheduler.py").write_text(
            '"""Weighted interval scheduling with exact schedule reconstruction."""\n\n'
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class Job:\n"
            "    job_id: str\n"
            "    start: int\n"
            "    end: int\n"
            "    weight: float\n\n"
            "def select_max_weight_schedule(jobs: list[Job]) -> tuple[float, list[str]]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_2(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
from scheduler import Job, select_max_weight_schedule

# Overlapping + touching endpoints allowed (end == start is compatible)
jobs = [
    Job("a", 0, 3, 5.0),
    Job("b", 2, 5, 6.0),
    Job("c", 3, 6, 5.0),
    Job("d", 6, 8, 4.0),
    Job("neg", 1, 2, -10.0),
    Job("zero", 5, 5, 2.0),  # zero-duration invalid/ignored or compatible? Spec says start < end required
]
w, ids = select_max_weight_schedule(jobs)
assert abs(w - 14.0) < 1e-9, f"expected 14.0 got {w}"
assert ids == ["a", "c", "d"], f"expected ['a','c','d'] got {ids}"

# Deterministic tie-breaking: lexicographically smallest job_id list on equal weight
tie_jobs = [
    Job("z", 0, 5, 10.0),
    Job("a", 0, 5, 10.0),
    Job("m", 0, 5, 10.0),
]
w2, ids2 = select_max_weight_schedule(tie_jobs)
assert abs(w2 - 10.0) < 1e-9 and ids2 == ["a"], f"bad tie break: {w2}, {ids2}"

# Empty / all non-positive weights
assert select_max_weight_schedule([]) == (0.0, [])
assert select_max_weight_schedule([Job("x", 0, 2, 0.0), Job("y", 1, 3, -5.0)]) == (0.0, [])

# Larger chain test (O(N log N) check): 499 touching ov jobs of weight 1.5 = 748.5 > 500.0
big = [Job(f"j{i:04d}", i * 2, i * 2 + 2, 1.0) for i in range(500)] + [
    Job(f"ov{i:04d}", i * 2 + 1, i * 2 + 3, 1.5) for i in range(499)
]
w3, ids3 = select_max_weight_schedule(big)
assert abs(w3 - 748.5) < 1e-9 and len(ids3) == 499, f"big chain failed: {w3}, {len(ids3)}"
print("PASS pub_interval_scheduler")
"""
        return _run_py_verify(w, py, env, code)

    # 3. pub_causal_mask_kv (dev, ml_check=True)
    def setup_3(w: pathlib.Path) -> None:
        (w / "kv_attn.py").write_text(
            '"""Causal scaled dot-product attention with incremental KV cache."""\n\n'
            "import torch\n\n"
            "def causal_sdpa_step(\n"
            "    q: torch.Tensor,\n"
            "    k: torch.Tensor,\n"
            "    v: torch.Tensor,\n"
            "    kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,\n"
            ") -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:\n"
            "    \"\"\"Compute causal attention for chunk q,k,v [B, H, T_new, D] with optional past KV cache [B, H, T_past, D].\"\"\"\n"
            "    raise NotImplementedError\n"
        )

    def verify_3(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import math, torch
from kv_attn import causal_sdpa_step

torch.manual_seed(7)
B, H, T, D = 2, 4, 15, 16
Q = torch.randn(B, H, T, D, requires_grad=True)
K = torch.randn(B, H, T, D, requires_grad=True)
V = torch.randn(B, H, T, D, requires_grad=True)

# Full-sequence reference
full_out, full_cache = causal_sdpa_step(Q, K, V, kv_cache=None)
assert full_out.shape == (B, H, T, D)
assert full_cache[0].shape == (B, H, T, D)

# Verify against explicit causal formula
scores = (Q @ K.transpose(-2, -1)) / math.sqrt(D)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float('-inf'))
ref = torch.softmax(scores, dim=-1) @ V
assert torch.allclose(full_out, ref, atol=1e-5), f"full mismatch max={(full_out-ref).abs().max()}"

# Chunked decoding across mixed chunk sizes: 4 + 1 + 6 + 4 = 15
for splits in ([4, 1, 6, 4], [1]*15, [7, 8]):
    cache = None
    outs = []
    pos = 0
    for sz in splits:
        o, cache = causal_sdpa_step(Q[:, :, pos:pos+sz], K[:, :, pos:pos+sz], V[:, :, pos:pos+sz], kv_cache=cache)
        outs.append(o)
        pos += sz
    cat_out = torch.cat(outs, dim=2)
    assert torch.allclose(cat_out, ref, atol=1e-5), f"chunk {splits} mismatch max={(cat_out-ref).abs().max()}"

# Gradient check through chunked path
loss = cat_out.pow(2).mean()
loss.backward()
assert Q.grad is not None and K.grad is not None and V.grad is not None
assert Q.grad.abs().sum() > 0 and K.grad.abs().sum() > 0 and V.grad.abs().sum() > 0
print("PASS pub_causal_mask_kv")
"""
        return _run_py_verify(w, py, env, code)

    # 4. pub_lru_ttl_cache (heldout, coding)
    def setup_4(w: pathlib.Path) -> None:
        (w / "ttl_cache.py").write_text(
            '"""Thread-safe O(1) LRU cache with per-entry TTL and injectable clock."""\n\n'
            "from typing import Any, Callable\n\n"
            "class LRUTTLCache:\n"
            "    def __init__(self, maxsize: int, default_ttl: float, clock: Callable[[], float] | None = None):\n"
            "        raise NotImplementedError\n"
        )

    def verify_4(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import threading
from ttl_cache import LRUTTLCache

now = [100.0]
c = LRUTTLCache(maxsize=2, default_ttl=10.0, clock=lambda: now[0])
c.set("a", 1)
c.set("b", 2, ttl=5.0)
assert c.get("a") == 1
assert c.get("b") == 2
now[0] = 106.0
assert c.get("b") is None  # expired
assert c.get("a") == 1     # still alive
c.set("c", 3)
c.set("d", 4)              # evicts LRU ("a" was accessed before "c")
assert c.get("a") is None and c.get("c") == 3 and c.get("d") == 4

# get_or_compute stampede check
calls = [0]
def loader():
    calls[0] += 1
    return 99
val1 = c.get_or_compute("k", loader)
val2 = c.get_or_compute("k", loader)
assert val1 == 99 and val2 == 99 and calls[0] == 1

# stats check
st = c.stats()
assert st["hits"] >= 4 and st["misses"] >= 2 and st["evictions"] >= 1

# Basic thread safety stress
errs = []
def worker(tid):
    try:
        for i in range(50):
            c.set(f"k{tid}_{i%3}", i)
            c.get(f"k{tid}_{i%3}")
    except Exception as e:
        errs.append(e)
threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
for t in threads: t.start()
for t in threads: t.join()
assert not errs, f"thread errors: {errs}"
print("PASS pub_lru_ttl_cache")
"""
        return _run_py_verify(w, py, env, code)

    # 5. pub_bpe_minipair (heldout, ml_check=True)
    def setup_5(w: pathlib.Path) -> None:
        (w / "mini_bpe.py").write_text(
            '"""Deterministic byte-level BPE tokenizer with special tokens."""\n\n'
            "class MiniByteBPE:\n"
            "    def __init__(self, special_tokens: list[str] | None = None):\n"
            "        raise NotImplementedError\n"
        )

    def verify_5(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
from mini_bpe import MiniByteBPE

corpus = [
    "low lower lowest newer wider",
    "low lower lowest newer wider",
    "hello 🌍 <BOS> world <EOS> 日本語!",
]
tok = MiniByteBPE(special_tokens=["<BOS>", "<EOS>"])
tok.train(corpus, vocab_size=280)
assert tok.vocab_size <= 280 and tok.vocab_size > 258

# Special tokens must be single atomic IDs and never split
s = "<BOS>low lower 🌍 日本語<EOS>"
ids = tok.encode(s)
assert tok.decode(ids) == s, f"roundtrip failed: {tok.decode(ids)!r}"
bos_id = tok.encode("<BOS>")
eos_id = tok.encode("<EOS>")
assert len(bos_id) == 1 and len(eos_id) == 1
assert ids[0] == bos_id[0] and ids[-1] == eos_id[0]

# Determinism across runs
tok2 = MiniByteBPE(special_tokens=["<BOS>", "<EOS>"])
tok2.train(corpus, vocab_size=280)
assert tok2.encode(s) == ids, "BPE training/encoding not deterministic"

# Compression check: trained BPE must shorten repeated text vs raw UTF-8 bytes
rep = "low lower lowest " * 5
assert len(tok.encode(rep)) < len(rep.encode("utf-8")), "BPE did not compress"
print("PASS pub_bpe_minipair")
"""
        return _run_py_verify(w, py, env, code)

    # 16. pub_beam_search_constrained (heldout, ml_experiment)
    def setup_16(w: pathlib.Path) -> None:
        (w / "beam_search.py").write_text(
            '"""Prefix-constrained beam search decoder with length penalty."""\n\n'
            "from typing import Callable\n"
            "import torch\n\n"
            "def constrained_beam_search(\n"
            "    log_prob_fn: Callable[[torch.LongTensor], torch.Tensor],\n"
            "    bos_ids: torch.LongTensor,\n"
            "    eos_token_id: int,\n"
            "    max_new_tokens: int,\n"
            "    beam_size: int = 4,\n"
            "    length_penalty: float = 1.0,\n"
            "    prefix_allowed_tokens_fn: Callable[[int, list[int]], list[int]] | None = None,\n"
            ") -> list[list[tuple[list[int], float]]]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_16(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import math, torch
from beam_search import constrained_beam_search

# Toy generative-RecSys Semantic ID trie:
# Vocab: 0=BOS, 1=EOS, 2..7=codebook tokens.
# Valid 2-token semantic IDs + EOS:
#   [0, 2, 4, 1], [0, 2, 5, 1], [0, 3, 6, 1], [0, 3, 7, 1]
VALID_SEQS = [
    [0, 2, 4, 1],
    [0, 2, 5, 1],
    [0, 3, 6, 1],
    [0, 3, 7, 1],
]
TRIE = {}
for seq in VALID_SEQS:
    for i in range(len(seq) - 1):
        TRIE.setdefault(tuple(seq[:i+1]), set()).add(seq[i+1])

# Batch of 2 queries with known log-probs favoring invalid token 7 at step 1 (must be masked!)
# and different top valid paths per batch item.
STEP_LOGITS = {
    # (batch_idx_marker_from_bos_or_prefix): we use distinct BOS tokens 0 and 8 to identify batch item,
    # or test batch of size 2 with bos_ids = [[0], [0]] and distinct allowed sets per batch_idx!
}

def log_prob_fn(seqs: torch.LongTensor) -> torch.Tensor:
    # seqs: [N, L] -> return log_softmax over vocab=8
    N, L = seqs.shape
    logits = torch.full((N, 8), -2.0, dtype=torch.float32)
    for i in range(N):
        pref = seqs[i].tolist()
        if L == 1:
            # Token 7 has highest unconstrained logit (+10.0), MUST be blocked by trie!
            # Among valid {2, 3}: 2 has logit 1.0, 3 has logit 2.0
            logits[i, 7] = 10.0
            logits[i, 2] = 1.0
            logits[i, 3] = 2.0
        elif L == 2:
            if pref[-1] == 2:
                # Valid {4, 5}: 4 gets huge logit 6.0 so [0,2,4,1] beats [0,3,*,1]!
                logits[i, 4] = 6.0
                logits[i, 5] = 0.5
                logits[i, 6] = 9.0  # invalid under prefix [0,2]
            elif pref[-1] == 3:
                logits[i, 6] = 1.5
                logits[i, 7] = 1.0
        elif L == 3:
            logits[i, 1] = 5.0  # EOS
    return torch.log_softmax(logits, dim=-1)

def allowed_fn(batch_idx: int, prefix: list[int]) -> list[int]:
    if batch_idx == 1 and prefix == [0]:
        # Restrict batch item 1 to ONLY branch 3!
        return [3]
    return sorted(TRIE.get(tuple(prefix), {1}))

bos = torch.tensor([[0], [0]], dtype=torch.long)
out = constrained_beam_search(
    log_prob_fn,
    bos_ids=bos,
    eos_token_id=1,
    max_new_tokens=4,
    beam_size=3,
    length_penalty=0.6,
    prefix_allowed_tokens_fn=allowed_fn,
)
assert len(out) == 2
assert len(out[0]) == 3 and len(out[1]) <= 3 and len(out[1]) >= 2

# Batch 0: top-1 MUST be [0, 2, 4, 1], and ALL returned sequences must be in VALID_SEQS!
b0_seqs = [s for s, _ in out[0]]
b0_scores = [sc for _, sc in out[0]]
assert b0_seqs[0] == [0, 2, 4, 1], f"expected [0,2,4,1] top-1, got {out[0]}"
for s in b0_seqs:
    assert s in VALID_SEQS, f"invalid sequence leaked past constraint: {s}"
assert b0_scores == sorted(b0_scores, reverse=True), f"not sorted desc: {b0_scores}"

# Batch 1: restricted to branch 3 -> top-1 MUST be [0, 3, 6, 1], second [0, 3, 7, 1]
b1_seqs = [s for s, _ in out[1]]
assert b1_seqs[0] == [0, 3, 6, 1], f"batch 1 constraint failed: {out[1]}"
assert b1_seqs[1] == [0, 3, 7, 1], f"batch 1 second beam failed: {out[1]}"

# Length penalty test: verify longer sequence benefits when length_penalty > 0 vs length_penalty == 0
def varlen_lp(seqs: torch.LongTensor) -> torch.Tensor:
    N, L = seqs.shape
    lp = torch.full((N, 4), -10.0)
    for i in range(N):
        if L == 1:
            lp[i, 1] = math.log(0.4)   # immediate EOS (len_gen=1, raw=-0.916)
            lp[i, 2] = math.log(0.6)   # continue
        elif L == 2:
            lp[i, 1] = math.log(0.55)  # EOS at step 2 (len_gen=2, raw=-1.109)
            lp[i, 2] = math.log(0.45)
        else:
            lp[i, 1] = 0.0
    return torch.log_softmax(lp, dim=-1)

res_lp0 = constrained_beam_search(varlen_lp, torch.tensor([[0]]), eos_token_id=1, max_new_tokens=3, beam_size=2, length_penalty=0.0)
res_lp2 = constrained_beam_search(varlen_lp, torch.tensor([[0]]), eos_token_id=1, max_new_tokens=3, beam_size=2, length_penalty=2.0)
assert res_lp0[0][0][0] == [0, 1], f"lp=0 should prefer shorter higher-raw-logprob [0,1], got {res_lp0}"
assert res_lp2[0][0][0] == [0, 2, 1], f"lp=2 should prefer longer [0,2,1], got {res_lp2}"
print("PASS pub_beam_search_constrained")
"""
        return _run_py_verify(w, py, env, code)

    def setup_17_pub(w: pathlib.Path) -> None:
        (w / "sinkhorn.py").write_text(
            '"""Log-domain Sinkhorn optimal transport scaling."""\n\n'
            "import torch\n\n"
            "def sinkhorn_log(\n"
            "    cost: torch.Tensor,\n"
            "    a: torch.Tensor,\n"
            "    b: torch.Tensor,\n"
            "    eps: float = 0.1,\n"
            "    n_iters: int = 50,\n"
            ") -> torch.Tensor:\n"
            "    raise NotImplementedError\n"
        )

    def verify_17_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import torch
from sinkhorn import sinkhorn_log

torch.manual_seed(7)
B, N, M = 3, 5, 7
cost = torch.randn(B, N, M, dtype=torch.float64, requires_grad=True)
a = torch.softmax(torch.randn(B, N, dtype=torch.float64), dim=-1)
b = torch.softmax(torch.randn(B, M, dtype=torch.float64), dim=-1)
P = sinkhorn_log(cost, a, b, eps=0.1, n_iters=80)
assert P.shape == (B, N, M) and torch.isfinite(P).all()
assert (P >= 0).all()
assert torch.allclose(P.sum(dim=-1), a, atol=1e-4)
assert torch.allclose(P.sum(dim=-2), b, atol=1e-4)
(P * cost).sum().backward()
assert cost.grad is not None and torch.isfinite(cost.grad).all() and cost.grad.abs().sum() > 0

c2 = torch.tensor([[1e4, 0.0], [0.0, 1e4]], dtype=torch.float64, requires_grad=True)
a2 = torch.tensor([0.4, 0.6], dtype=torch.float64)
b2 = torch.tensor([0.7, 0.3], dtype=torch.float64)
P2 = sinkhorn_log(c2, a2, b2, eps=0.5, n_iters=60)
assert P2.shape == (2, 2) and torch.isfinite(P2).all()
assert torch.allclose(P2.sum(dim=-1), a2, atol=1e-4)
assert torch.allclose(P2.sum(dim=-2), b2, atol=1e-4)
print("PASS pub_sinkhorn_ot")
"""
        return _run_py_verify(w, py, env, code)

    def setup_18_pub(w: pathlib.Path) -> None:
        (w / "rope.py").write_text(
            '"""Rotary Positional Embeddings (RoPE)."""\n\n'
            "import torch\n\n"
            "def apply_rope(\n"
            "    q: torch.Tensor,\n"
            "    k: torch.Tensor,\n"
            "    positions: torch.Tensor,\n"
            "    base: float = 10000.0,\n"
            ") -> tuple[torch.Tensor, torch.Tensor]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_18_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import torch
from rope import apply_rope

torch.manual_seed(11)
B, H, T, D = 2, 3, 9, 16
q = torch.randn(B, H, T, D, requires_grad=True)
k = torch.randn(B, H, T, D, requires_grad=True)
pos = torch.arange(T).unsqueeze(0).expand(B, T)
q_r, k_r = apply_rope(q, k, pos, base=10000.0)
assert q_r.shape == q.shape and k_r.shape == k.shape
assert torch.allclose(q_r.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
assert torch.allclose(k_r.norm(dim=-1), k.norm(dim=-1), atol=1e-5)
q_s, k_s = apply_rope(q, k, pos + 17, base=10000.0)
dots_1 = (q_r * k_r.roll(shifts=2, dims=2)).sum(dim=-1)
dots_2 = (q_s * k_s.roll(shifts=2, dims=2)).sum(dim=-1)
assert torch.allclose(dots_1, dots_2, atol=1e-4)
(q_r.sum() + k_r.sum()).backward()
assert q.grad is not None and k.grad is not None and torch.isfinite(q.grad).all()
try:
    apply_rope(torch.randn(1, 1, 2, 5), torch.randn(1, 1, 2, 5), torch.tensor([[0, 1]]))
    raise AssertionError("Expected ValueError for odd head_dim")
except ValueError:
    pass
print("PASS pub_rope_kv_rotary")
"""
        return _run_py_verify(w, py, env, code)

    def setup_19_pub(w: pathlib.Path) -> None:
        (w / "chunked_attn.py").write_text(
            '"""Memory-exact chunked online-softmax causal self-attention."""\n\n'
            "import torch\n\n"
            "def chunked_causal_attn(\n"
            "    q: torch.Tensor,\n"
            "    k: torch.Tensor,\n"
            "    v: torch.Tensor,\n"
            "    key_padding_mask: torch.Tensor | None = None,\n"
            "    chunk_size: int = 16,\n"
            ") -> torch.Tensor:\n"
            "    raise NotImplementedError\n"
        )

    def verify_19_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import math, torch
import torch.nn.functional as F
from chunked_attn import chunked_causal_attn

torch.manual_seed(19)
B, H, T, D = 2, 3, 37, 12
q = torch.randn(B, H, T, D, requires_grad=True)
k = torch.randn(B, H, T, D, requires_grad=True)
v = torch.randn(B, H, T, D, requires_grad=True)
kpm = torch.zeros(B, T, dtype=torch.bool)
kpm[0, 1] = True
kpm[0, 15] = True
kpm[1, 30:] = True

out = chunked_causal_attn(q, k, v, key_padding_mask=kpm, chunk_size=11)
assert out.shape == (B, H, T, D) and torch.isfinite(out).all()

scores = torch.matmul(q.detach(), k.detach().transpose(-2, -1)) / math.sqrt(D)
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(causal, float("-inf"))
scores = scores.masked_fill(kpm[:, None, None, :], float("-inf"))
ref = torch.matmul(F.softmax(scores, dim=-1), v.detach())
assert torch.allclose(out.detach(), ref, atol=1e-4), f"max diff {(out.detach()-ref).abs().max()}"

(out.pow(2).sum()).backward()
for t in (q, k, v):
    assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
print("PASS pub_flash_causal_chunked")
"""
        return _run_py_verify(w, py, env, code)

    def setup_20_pub(w: pathlib.Path) -> None:
        (w / "dag_sched.py").write_text(
            '"""Critical-path DAG scheduler with cycle detection."""\n\n'
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class TaskNode:\n"
            "    name: str\n"
            "    duration: int\n"
            "    deps: tuple[str, ...] = ()\n\n"
            "def schedule_dag(nodes: list[TaskNode]) -> tuple[int, dict[str, tuple[int, int]], list[str]]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_20_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
from dag_sched import TaskNode, schedule_dag

nodes = [
    TaskNode("b", 3, ("a",)),
    TaskNode("c", 2, ("a",)),
    TaskNode("a", 4, ()),
    TaskNode("d", 5, ("b", "c")),
]
makespan, windows, order = schedule_dag(nodes)
assert makespan == 12
assert windows == {"a": (0, 4), "b": (4, 7), "c": (4, 6), "d": (7, 12)}
assert order == ["a", "b", "c", "d"]

try:
    schedule_dag([TaskNode("x", 1, ("y",)), TaskNode("y", 1, ("x",))])
    raise AssertionError("Expected ValueError on cycle")
except ValueError:
    pass

try:
    schedule_dag([TaskNode("x", 1, ("missing",))])
    raise AssertionError("Expected ValueError on unknown dep")
except ValueError:
    pass
print("PASS pub_topo_dependency_scheduler")
"""
        return _run_py_verify(w, py, env, code)

    # 11. pub_wal_mvcc_recovery (dev, coding)
    def setup_21_pub(w: pathlib.Path) -> None:
        (w / "wal_store.py").write_text(
            '"""Crash-safe CRC32-framed Write-Ahead Log key-value store."""\n\n'
            "import pathlib\n\n"
            "class WALStore:\n"
            "    def __init__(self, log_path: str | pathlib.Path) -> None:\n"
            "        raise NotImplementedError\n\n"
            "    def begin(self) -> int:\n"
            "        raise NotImplementedError\n\n"
            "    def put(self, tx_id: int, key: str, value: str) -> None:\n"
            "        raise NotImplementedError\n\n"
            "    def delete(self, tx_id: int, key: str) -> None:\n"
            "        raise NotImplementedError\n\n"
            "    def commit(self, tx_id: int) -> None:\n"
            "        raise NotImplementedError\n\n"
            "    def abort(self, tx_id: int) -> None:\n"
            "        raise NotImplementedError\n\n"
            "    def get(self, key: str) -> str | None:\n"
            "        raise NotImplementedError\n\n"
            "    def compact(self) -> None:\n"
            "        raise NotImplementedError\n"
        )

    def verify_21_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import pathlib, tempfile
from wal_store import WALStore

with tempfile.TemporaryDirectory() as td:
    lp = pathlib.Path(td) / "store.wal"
    s = WALStore(lp)
    tx1 = s.begin()
    s.put(tx1, "a", "1")
    s.put(tx1, "b", "2")
    assert s.get("a") is None, "uncommitted write leaked before commit"
    s.commit(tx1)
    assert s.get("a") == "1" and s.get("b") == "2"

    tx2 = s.begin()
    s.put(tx2, "a", "999")
    s.abort(tx2)
    assert s.get("a") == "1", "aborted tx mutated state"

    tx3 = s.begin()
    s.delete(tx3, "b")
    s.commit(tx3)
    assert s.get("b") is None

    # Uncommitted tx4 + simulated crash partial bytes appended to WAL
    tx4 = s.begin()
    s.put(tx4, "c", "uncommitted")
    with open(lp, "ab") as f:
        f.write(b"\\xde\\xad\\xbe\\xefgarbage_partial_frame")

    # Re-open from crash-truncated WAL
    s2 = WALStore(lp)
    assert s2.get("a") == "1"
    assert s2.get("b") is None
    assert s2.get("c") is None
    tx5 = s2.begin()
    s2.put(tx5, "d", "4")
    s2.commit(tx5)
    assert s2.get("d") == "4"

    # Compact & reopen
    pre_size = lp.stat().st_size
    s2.compact()
    assert lp.stat().st_size <= pre_size
    s3 = WALStore(lp)
    assert s3.get("a") == "1" and s3.get("d") == "4" and s3.get("b") is None
print("PASS pub_wal_mvcc_recovery")
"""
        return _run_py_verify(w, py, env, code)

    # 12. pub_ast_callgraph_deadcode (dev, coding)
    def setup_22_pub(w: pathlib.Path) -> None:
        (w / "deadcode_scan.py").write_text(
            '"""Python AST static analyzer for unused top-level functions and imports."""\n\n'
            "def find_dead_symbols(source: str) -> dict[str, list[str]]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_22_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
from deadcode_scan import find_dead_symbols

src = '''
import os
import json as js
from math import sqrt, sin
from typing import Any

__all__ = ["exported_fn"]

def exported_fn(x: Any) -> float:
    return helper_used(x)

def helper_used(x):
    return sqrt(float(x))

@decorator_fn
def decorated_fn():
    pass

def decorator_fn(f):
    return f

def never_used_a():
    return 1

def never_used_b():
    # self-recursive only, never referenced externally
    return never_used_b()

if __name__ == "__main__":
    print(js.dumps({"ok": True}))
'''
res = find_dead_symbols(src)
assert res["unused_functions"] == ["never_used_a", "never_used_b"], f"got {res}"
assert res["unused_imports"] == ["os", "sin"], f"got {res}"
print("PASS pub_ast_callgraph_deadcode")
"""
        return _run_py_verify(w, py, env, code)

    # 13. pub_moe_router_aux_loss (heldout, ml_experiment)
    def setup_23_pub(w: pathlib.Path) -> None:
        (w / "moe_router.py").write_text(
            '"""Differentiable Switch/Mixtral-style Top-K MoE router load-balancing & z-loss."""\n\n'
            "import torch\n\n"
            "def moe_router_loss(\n"
            "    router_logits: torch.Tensor,\n"
            "    top_k: int = 2,\n"
            "    aux_coef: float = 0.01,\n"
            "    z_coef: float = 0.001,\n"
            ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_23_pub(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import torch
from moe_router import moe_router_loss

# logits: [N_tokens, E]
E, K = 8, 2
# Balanced uniform logits -> aux_loss should equal 1.0 * aux_coef? No, Switch formula:
# f_i = fraction of tokens routed to expert i (normalized so sum_i f_i == 1 -> f_i = count_i / (N * K))
# P_i = mean softmax probability of expert i across tokens (sum_i P_i == 1)
# aux = E * sum_i (f_i * P_i) -> equals 1.0 when perfectly balanced, > 1.0 when collapsed!
logits_bal = torch.zeros(16, E, requires_grad=True)
tot_b, aux_b, z_b = moe_router_loss(logits_bal, top_k=K, aux_coef=0.1, z_coef=0.05)
assert tot_b.ndim == 0 and torch.isfinite(tot_b)
# For zero logits: probs = 1/E, logsumexp = log(E) -> z_loss = (log(E))^2
assert abs(z_b.item() - (torch.log(torch.tensor(float(E))).item() ** 2)) < 1e-4, f"z_b={z_b.item()}"
# Uniform f_i = 1/E, P_i = 1/E -> E * sum(1/E^2) = 1.0
assert abs(aux_b.item() - 1.0) < 1e-4, f"aux_b={aux_b.item()}"
assert torch.allclose(tot_b, 0.1 * aux_b + 0.05 * z_b, atol=1e-5)

# Collapsed routing: all tokens pick experts 0 and 1
logits_col = torch.full((16, E), -10.0)
logits_col[:, 0] = 10.0
logits_col[:, 1] = 10.0
logits_col.requires_grad_(True)
tot_c, aux_c, z_c = moe_router_loss(logits_col, top_k=K, aux_coef=0.1, z_coef=0.05)
assert aux_c.item() > 3.5, f"expected collapse penalty ~4.0, got {aux_c.item()}"
tot_c.backward()
assert logits_col.grad is not None and torch.isfinite(logits_col.grad).all()
assert logits_col.grad.abs().sum() > 0
print("PASS pub_moe_router_aux_loss")
"""
        return _run_py_verify(w, py, env, code)

    return [
        TaskSpec(
            task_id="pub_logsumexp_infonce",
            tier="public",
            split="dev",
            category="ml_experiment",
            title="LogQ-Debiased InfoNCE with False-Negative Masking",
            prompt=(
                "Implement `debiased_infonce(query, pos_keys, item_ids, log_q=None, temperature=0.07, "
                "mask_false_negatives=True)` in `infonce.py`.\n"
                "Requirements:\n"
                "- `query` and `pos_keys` have shape `[B, D]`; `item_ids` has shape `[B]`.\n"
                "- Compute logits `(query @ pos_keys.T) / temperature`. If `log_q` (shape `[N]`) is provided, "
                "subtract `log_q[item_ids]` from each column j (`logits - log_q[item_ids].unsqueeze(0)`).\n"
                "- If `mask_false_negatives=True`, mask out off-diagonal positions `(i != j)` where "
                "`item_ids[i] == item_ids[j]` using `-inf` (never masking the positive diagonal `i == j`).\n"
                "- Return scalar `F.cross_entropy(logits, arange(B))`, numerically stable even for large logits "
                "(e.g. `1e6` scale — use log-softmax/stable subtraction if needed so no NaN/Inf occurs).\n"
                "- Handle `B == 1` cleanly without crashing (return a finite differentiable scalar).\n"
                "- Write quick tests and run them with `python` to verify numerical stability and gradients."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_1,
            verify_fn=verify_1,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_interval_scheduler",
            tier="public",
            split="dev",
            category="coding",
            title="Weighted Interval Scheduling with Exact Reconstruction",
            prompt=(
                "Implement `select_max_weight_schedule(jobs: list[Job]) -> tuple[float, list[str]]` in `scheduler.py`.\n"
                "Requirements:\n"
                "- Ignore any job with `weight <= 0` or `start >= end`.\n"
                "- Two jobs are non-overlapping if `job1.end <= job2.start` (touching endpoints ARE allowed).\n"
                "- Return `(max_total_weight, selected_job_ids)` ordered by job start time (then end, then job_id).\n"
                "- Run in `O(N log N)` time using binary search + DP.\n"
                "- Tie-breaking: if multiple schedules achieve the exact same maximum weight, return the "
                "lexicographically smallest `selected_job_ids` list.\n"
                "- Return `(0.0, [])` if no valid positive-weight jobs exist.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_2,
            verify_fn=verify_2,
            ml_check=False,
        ),
        TaskSpec(
            task_id="pub_causal_mask_kv",
            tier="public",
            split="dev",
            category="ml_experiment",
            title="Chunked Causal Scaled Dot-Product Attention with KV Cache",
            prompt=(
                "Implement `causal_sdpa_step(q, k, v, kv_cache=None)` in `kv_attn.py`.\n"
                "Requirements:\n"
                "- Inputs `q, k, v` have shape `[B, H, T_new, D]`; optional `kv_cache` is `(k_past, v_past)` "
                "each of shape `[B, H, T_past, D]`.\n"
                "- Concatenate `(k_past, k)` and `(v_past, v)` along the sequence dim (`dim=2`) to form the updated cache.\n"
                "- Apply exact causal masking so query at offset `T_past + i` attends ONLY to keys at positions `<= T_past + i`.\n"
                "- Must work identically (within `1e-5`) whether processed in one full sequence or split into arbitrary chunks "
                "(e.g. chunk sizes 1, 4, 7), and preserve PyTorch autograd gradients through Q, K, V.\n"
                "- Return `(out, (k_total, v_total))`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_3,
            verify_fn=verify_3,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_lru_ttl_cache",
            tier="public",
            split="heldout",
            category="coding",
            title="Thread-Safe O(1) LRU + TTL Cache with Stampede Prevention",
            prompt=(
                "Implement `LRUTTLCache` in `ttl_cache.py`.\n"
                "Requirements:\n"
                "- `__init__(self, maxsize: int, default_ttl: float, clock: Callable[[], float] | None = None)` "
                "(default clock `time.monotonic`).\n"
                "- Methods: `get(key, default=None)`, `set(key, value, ttl=None)`, "
                "`get_or_compute(key, fn, ttl=None)`, `stats() -> dict` returning keys `hits`, `misses`, `evictions`, `size`.\n"
                "- Entries expire when `clock() >= expires_at`; expired entries must not count as hits and should be purged lazily.\n"
                "- `get` updates recency (MRU); `set` evicts LRU entry (preferring expired entries first) when at `maxsize`.\n"
                "- Must be thread-safe (`threading.RLock`), with `get_or_compute` calling `fn()` at most once on cache miss.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_4,
            verify_fn=verify_4,
            ml_check=False,
        ),
        TaskSpec(
            task_id="pub_bpe_minipair",
            tier="public",
            split="heldout",
            category="ml_experiment",
            title="Deterministic Byte-Level BPE Tokenizer with Special Tokens",
            prompt=(
                "Implement `MiniByteBPE` in `mini_bpe.py`.\n"
                "Requirements:\n"
                "- `__init__(self, special_tokens: list[str] | None = None)`: base vocab is 256 raw byte tokens (0..255), "
                "plus one unique atomic token ID per special token.\n"
                "- Property `vocab_size -> int`.\n"
                "- `train(self, texts: list[str], vocab_size: int) -> None`: iteratively merge the most frequent adjacent "
                "pair across non-special text spans until `self.vocab_size == vocab_size` or no pair occurs >= 2 times. "
                "On frequency ties, pick the lexicographically smallest `(id_a, id_b)` pair for 100% determinism.\n"
                "- `encode(self, text: str) -> list[int]` and `decode(self, ids: list[int]) -> str`: special tokens must NEVER "
                "be split during training or encoding, and `decode(encode(text)) == text` losslessly for arbitrary UTF-8 (including emojis/CJK).\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_5,
            verify_fn=verify_5,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_beam_search_constrained",
            tier="public",
            split="heldout",
            category="ml_experiment",
            title="Batched Prefix-Constrained Beam Search with Length Penalty",
            prompt=(
                "Implement `constrained_beam_search(log_prob_fn, bos_ids, eos_token_id, max_new_tokens, "
                "beam_size=4, length_penalty=1.0, prefix_allowed_tokens_fn=None)` in `beam_search.py`.\n"
                "Requirements:\n"
                "- `bos_ids`: LongTensor of shape `[B, L0]` (initial prefix per batch item).\n"
                "- `log_prob_fn(seqs)` accepts LongTensor `[N, L]` and returns next-token log-probabilities `[N, V]`.\n"
                "- At each decoding step (up to `max_new_tokens`), for each active beam of batch item `b`, if "
                "`prefix_allowed_tokens_fn` is provided, call `prefix_allowed_tokens_fn(b, prefix_token_list)` and "
                "mask all disallowed tokens to `-inf` BEFORE selecting top beams. Never allow disallowed tokens to "
                "appear in output beams.\n"
                "- Once a beam emits `eos_token_id`, mark it finished (do not expand further); keep track of finished "
                "hypotheses and rank all final hypotheses per batch item descending by length-normalized score "
                "`raw_log_prob / (num_generated_tokens ** length_penalty)` (where `num_generated_tokens >= 1` is the "
                "number of newly generated tokens after `bos_ids`, including EOS if emitted).\n"
                "- Return a list of length `B`, where entry `b` is a list of up to `beam_size` `(token_id_list, norm_score)` "
                "tuples sorted descending by `norm_score`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_16,
            verify_fn=verify_16,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_sinkhorn_ot",
            tier="public",
            split="dev",
            category="ml_experiment",
            title="Numerically Stable Log-Domain Sinkhorn Optimal Transport",
            prompt=(
                "Implement `sinkhorn_log(cost, a, b, eps=0.1, n_iters=50)` in `sinkhorn.py`.\n"
                "Requirements:\n"
                "- Support both unbatched `[N, M]` (`a: [N]`, `b: [M]`) and batched `[B, N, M]` (`a: [B, N]`, `b: [B, M]`) tensors.\n"
                "- Perform `n_iters` log-domain Sinkhorn scaling updates using `logsumexp` (never raw `exp(-cost / eps)` without log-domain stabilization) so large costs never overflow/underflow.\n"
                "- Return the doubly-stochastic-scaled transport plan `P` (`P >= 0`, `P.sum(-1) ≈ a`, `P.sum(-2) ≈ b`) while keeping PyTorch autograd gradients intact wrt `cost`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_17_pub,
            verify_fn=verify_17_pub,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_rope_kv_rotary",
            tier="public",
            split="dev",
            category="ml_experiment",
            title="Batched Rotary Positional Embeddings (RoPE)",
            prompt=(
                "Implement `apply_rope(q, k, positions, base=10000.0)` in `rope.py`.\n"
                "Requirements:\n"
                "- `q`, `k` have shape `[B, H, T, D]` where `D` is even (raise `ValueError` if `D % 2 != 0`); `positions` has shape `[B, T]`.\n"
                "- Rotate split-half dimension pairs (`x[..., :D//2], x[..., D//2:]` or adjacent pairs — any consistent orthogonal 2D rotation) cleanly so vector L2 norms are preserved (`||R x|| == ||x||`) and dot products `(R_m q)^T (R_n k)` depend strictly on `m - n`.\n"
                "- Preserve PyTorch autograd gradients through `q` and `k`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_18_pub,
            verify_fn=verify_18_pub,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_flash_causal_chunked",
            tier="public",
            split="heldout",
            category="ml_experiment",
            title="Memory-Exact Chunked Online-Softmax Causal Attention",
            prompt=(
                "Implement `chunked_causal_attn(q, k, v, key_padding_mask=None, chunk_size=16)` in `chunked_attn.py`.\n"
                "Requirements:\n"
                "- `q, k, v` have shape `[B, H, T, D]`; optional `key_padding_mask` is bool `[B, T]` (`True` = masked/ignored key).\n"
                "- Compute causal scaled dot-product attention over key/value blocks of size `chunk_size` using online softmax (`m_i`, `l_i` running max & sum rescaling) without materializing the full `[T, T]` attention matrix.\n"
                "- Must handle non-multiple `T` vs `chunk_size` and preserve exact finite PyTorch backward gradients through `q`, `k`, and `v`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_19_pub,
            verify_fn=verify_19_pub,
            ml_check=True,
        ),
        TaskSpec(
            task_id="pub_topo_dependency_scheduler",
            tier="public",
            split="heldout",
            category="coding",
            title="Critical-Path DAG Scheduler with Cycle & Dep Validation",
            prompt=(
                "Implement `schedule_dag(nodes: list[TaskNode])` in `dag_sched.py`.\n"
                "Requirements:\n"
                "- Each `TaskNode` has `name: str`, `duration: int`, and `deps: tuple[str, ...]`.\n"
                "- Raise `ValueError` if any dependency name does not exist or if the graph contains a cycle.\n"
                "- Compute earliest `(start, end)` window for every task (where `start = max(end(dep))` or `0` if no deps, `end = start + duration`).\n"
                "- Return `(makespan, windows_dict, topo_order)` where `topo_order` breaks Kahn-queue ties lexicographically by task `name`.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_20_pub,
            verify_fn=verify_20_pub,
            ml_check=False,
        ),
        TaskSpec(
            task_id="pub_wal_mvcc_recovery",
            tier="public",
            split="dev",
            category="coding",
            title="Crash-Safe CRC32 Write-Ahead Log KV Store with Compaction",
            prompt=(
                "Implement `WALStore` in `wal_store.py` supporting transactional `begin()`, `put(tx_id, key, value)`, "
                "`delete(tx_id, key)`, `commit(tx_id)`, `abort(tx_id)`, `get(key)`, and `compact()`.\n"
                "Requirements:\n"
                "- Persist each operation/commit/abort as a length+CRC32 framed record in `log_path` (flushed on commit).\n"
                "- Uncommitted/aborted transactions must NEVER become visible to `get(key)`.\n"
                "- Re-opening `WALStore(log_path)` after trailing corrupted/partial bytes (crash tail) must safely "
                "stop at the valid frame boundary and replay only committed transactions in order.\n"
                "- `compact()` must rewrite the log to hold only current committed live keys cleanly.\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_21_pub,
            verify_fn=verify_21_pub,
            ml_check=False,
        ),
        TaskSpec(
            task_id="pub_ast_callgraph_deadcode",
            tier="public",
            split="dev",
            category="coding",
            title="Python AST Analyzer for Unused Top-Level Functions & Imports",
            prompt=(
                "Implement `find_dead_symbols(source: str) -> dict[str, list[str]]` in `deadcode_scan.py`.\n"
                "Requirements:\n"
                "- Return sorted lists under `'unused_functions'` and `'unused_imports'`.\n"
                "- Top-level functions are alive if exported in `__all__`, decorated (`@dec` also marks `dec` alive), "
                "or referenced from anywhere outside their own function body (direct self-recursion alone does NOT keep a function alive!).\n"
                "- Top-level imports (`import a`, `import a as b`, `from m import x`) track their bound local name (`a`, `b`, `x`), "
                "and ignore `typing.Any` / `typing` annotation-only imports ONLY when actually referenced in annotations (`x: Any` IS used!).\n"
                "- Verify with tests using `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_22_pub,
            verify_fn=verify_22_pub,
            ml_check=False,
        ),
        TaskSpec(
            task_id="pub_moe_router_aux_loss",
            tier="public",
            split="heldout",
            category="ml_experiment",
            title="Differentiable Top-K MoE Load-Balancing Auxiliary Loss & Z-Loss",
            prompt=(
                "Implement `moe_router_loss(router_logits, top_k=2, aux_coef=0.01, z_coef=0.001)` in `moe_router.py`.\n"
                "Requirements:\n"
                "- `router_logits`: Tensor of shape `[..., E]` (flatten leading dims to `[N, E]`).\n"
                "- `probs = softmax(router_logits, dim=-1)`. Let `P_i = probs.mean(dim=0)` (fraction of router prob mass per expert).\n"
                "- Pick `top_k` experts per token, let `f_i = count(expert i in top_k) / (N * top_k)` (so `sum(f_i) == 1`).\n"
                "- Compute `aux_loss = E * torch.sum(f * P)` (so balanced uniform routing gives `1.0`, collapsed routing gives `~E/top_k`).\n"
                "- Compute `z_loss = torch.mean(torch.logsumexp(router_logits, dim=-1) ** 2)`.\n"
                "- Return `(aux_coef * aux_loss + z_coef * z_loss, aux_loss, z_loss)` with gradients flowing cleanly through `router_logits`.\n"
                "- Verify with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_23_pub,
            verify_fn=verify_23_pub,
            ml_check=True,
        ),
    ]
