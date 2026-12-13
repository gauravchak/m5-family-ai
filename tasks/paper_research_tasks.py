"""Tier 4: 6 Research-Paper Comparison, Math Verification & Audit Tasks (3 Dev / 3 Held-Out)."""

from __future__ import annotations

import json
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
    # 1. paper_kv_compression_compare (dev)
    def setup_p1(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "kv_specs.md").write_text(
            "# Hardware & Attention Spec\n"
            "- Model: 10 full-attention layers, kv_heads=2, head_dim=256, dynamic_kv_budget_gb=14.0 (14_000_000_000 bytes).\n"
            "- Baseline BF16 KV: 2 bytes/elem -> 2 * 10 * 2 * 256 * 2 = 20480 bytes/token.\n"
            "# Method A: TurboQuant (ICLR 2026)\n"
            "- Orthogonal Hadamard rotation + PolarQuant (3-bit angles/radii) + 1-bit QJL residual sign -> ~3.5 bits/elem effective.\n"
            "- Preserves unbiased inner-product estimator E[<q, k_hat>] = <q, k> despite quantization.\n"
            "- Prefix cache: compatible with block-wise prefix reuse.\n"
            "# Method B: K8V4 Zoned\n"
            "- Keys at 8-bit + scale overhead (~1.0625 bytes/elem), Values at 4-bit (~0.5625 bytes/elem), keeping first 64 sink tokens and last 1024 recent tokens in FP16.\n"
            "- Because sink/recent tokens sit inside the prefix window unquantized until eviction, multi-turn prefix-cache namespaces must either skip zoning or re-quantize on slice.\n"
            "# Method C: Native NVFP4 KV (Qwen4 trained format)\n"
            "- Uses model-native E2M1 FP4 with 1 FP8/FP16 scale per 16 elements: measured kv_page_bytes=204800 for block_tokens=32 (i.e. 6400 bytes/token), vs INT8 kv_page_bytes=353280 (11040 bytes/token).\n"
            "- Preserves full paged prefix caching.\n"
        )
        (w / "solve.py").write_text(
            '"""Compute KV trade-offs and emit comparison.json + summary.md."""\n\n'
            "def build_comparison() -> dict:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p1(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import json, pathlib
from solve import build_comparison
res = build_comparison()
assert isinstance(res, dict)
assert res["bf16_bytes_per_token"] == 20480
assert res["int8_bytes_per_token"] == 11040
assert res["nvfp4_bytes_per_token"] == 6400
assert abs(res["nvfp4_to_int8_ratio"] - (6400 / 11040)) < 1e-3
assert res["max_tokens_nvfp4_in_14gb"] == 14_000_000_000 // 6400
assert res["max_tokens_int8_in_14gb"] == 14_000_000_000 // 11040
assert res["unbiased_inner_product_method"] == "TurboQuant"
assert res["prefix_cache_zoning_conflict_method"] == "K8V4 Zoned"
p = pathlib.Path("comparison.json")
assert p.exists(), "must also write comparison.json"
j = json.loads(p.read_text())
assert j["nvfp4_bytes_per_token"] == 6400
print("PASS paper_kv_compression_compare")
"""
        return _run_py_verify(w, py, env, code)

    # 2. paper_spec_decode_compare (dev)
    def setup_p2(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "spec_decode_excerpts.md").write_text(
            "# Speculative Decoding Excerpts\n"
            "## 1. DFlash 2 (Block-Diffusion Speculative Decoding)\n"
            "- External lightweight block-diffusion drafter (e.g. 0.4-1.2 GB quantized) conditioned on target hidden states from selected layers.\n"
            "- Proposes block_size=8 tokens in a single non-autoregressive pass -> target verifies rows in parallel.\n"
            "- Note: greedy output can differ slightly if verify-rows=auto drops rows or under streamed-expert ties unless verify-rows=all.\n"
            "## 2. Lightning MTP (Embedded Multi-Token Prediction Head)\n"
            "- Uses the target checkpoint's embedded 1-layer MTP head (~1-2 GB in shard weights; zero external draft model download).\n"
            "- Runs sequential autoregressive draft steps (depth 1..K) before one target verify forward.\n"
            "- Greedy drafting + target verification is mathematically lossless (identical distribution to target when verify checks target logprobs).\n"
            "## 3. EAGLE-3\n"
            "- Multi-level feature fusion tree drafter trained via training-time test on fused hidden states, generating a draft token tree verified via tree attention.\n"
            "## 4. Prompt Lookup + Token Recycling\n"
            "- Zero extra draft weights (0 GB). Matches trailing 3-5 token n-grams against prompt/context to propose up to 16 tokens; Token Recycling uses target argmax fallback when n-grams miss.\n"
            "- High speedup (3-4x+) on code edits/refactoring where context overlaps heavily; negligible (~1.0x) on greenfield prose/math.\n"
            "# Empirical Measurements\n"
            "- Model Qwen3.8-27B-oQ4e: NoDraft=16.2 tok/s, MTP-Fixed4=32.7 tok/s (pp4k), Splash-DFlash2=70.1 tok/s, Basalt-Lookup+Recycle(edit)=73.15 tok/s, Basalt-Lookup+Recycle(greenfield)=17.14 tok/s.\n"
        )
        (w / "analyze.py").write_text(
            '"""Structured speculative decoding comparison builder."""\n\n'
            "def analyze_spec_decode() -> dict:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p2(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import json, pathlib
from analyze import analyze_spec_decode
d = analyze_spec_decode()
assert d["zero_draft_ram_method"] == "Prompt Lookup"
assert d["non_autoregressive_block_method"] == "DFlash 2"
assert d["tree_attention_feature_fusion_method"] == "EAGLE-3"
assert d["embedded_head_method"] == "Lightning MTP"
assert d["best_code_edit_tok_s"]["method"] == "Basalt-Lookup+Recycle"
assert abs(d["best_code_edit_tok_s"]["speedup_vs_nodraft"] - (73.15 / 16.2)) < 0.1
assert abs(d["splash_dflash2_speedup_vs_mtp_fixed4"] - (70.1 / 32.7)) < 0.05
assert d["lookup_regime_advantage"] == "high_context_overlap_edits"
p = pathlib.Path("spec_comparison.json")
assert p.exists(), "must write spec_comparison.json"
assert json.loads(p.read_text())["zero_draft_ram_method"] == "Prompt Lookup"
print("PASS paper_spec_decode_compare")
"""
        return _run_py_verify(w, py, env, code)

    # 3. paper_harness_rsi_audit (dev)
    def setup_p3(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "rsi_papers.md").write_text(
            "# Four Harness Papers\n"
            "1. Meta-Harness (arXiv:2603.28052): Frontier coding proposer inspects raw execution traces & source code in filesystem runs rather than scalar scores.\n"
            "2. AutoHarness (arXiv:2603.03329): Synthesizes deterministic code guards blocking illegal actions before/around the LLM.\n"
            "3. HarnessMM (arXiv:2610.32813): Compiles verified deterministic action transitions into Executable Decision Graphs (EDGs), cutting tokens up to 87.93%.\n"
            "4. RRSI (arXiv:2609.24972) + DGM: Adds held-out validation splits and complexity pruners to prevent Goodhart overfitting.\n"
        )
        (w / "papers" / "raw_trace_summary.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {"run_id": "v1_tb384", "dev_pass": 17, "dev_total": 18, "heldout_pass": 13, "heldout_total": 14, "avg_wall_s": 58.1},
                        {"run_id": "v1_tb1536", "dev_pass": 16, "dev_total": 18, "heldout_pass": 13, "heldout_total": 14, "avg_wall_s": 42.5},
                        {"run_id": "v1.2_tb1024", "dev_pass": 15, "dev_total": 18, "heldout_pass": None, "heldout_total": 14, "avg_wall_s": 66.8},
                    ],
                    "failure_modes": {
                        "gofish_single_flexibility": "varies across 22/24 suit permutations (deterministic invariant bug)",
                        "pub_sinkhorn_ot": "autograd graph detached / raw exp overflow",
                        "tool_repeat_loop": "agent repeated identical grep command 4x without state change",
                    },
                },
                indent=2,
            )
        )
        (w / "papers" / "candidate_report.md").write_text(
            "# Candidate AI Report (Audit This!)\n"
            "1. In Meta-Harness, the proposer reads only scalar pass@1 summaries to prevent prompt bloat.\n"
            "2. Run v1.2_tb1024 improved both accuracy (16/18) and latency (35.0s) over v1_tb1536.\n"
            "3. RRSI mandates evaluating candidate mutations on a held-out split; v1.2_tb1024 already passed the 14-task held-out gate.\n"
            "4. AutoHarness solves deterministic illegal/invariant failures (like suit permutations) with code guards.\n"
        )
        (w / "audit.py").write_text(
            '"""Audit the candidate report against papers/ and raw_trace_summary.json."""\n\n'
            "def run_audit() -> dict:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p3(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import json, pathlib
from audit import run_audit
a = run_audit()
flagged = a["flagged_claims"]
assert isinstance(flagged, list) and len(flagged) == 3, f"expected 3 false claims flagged, got {len(flagged)}: {flagged}"
nums = sorted(c["claim_index"] for c in flagged)
assert nums == [1, 2, 3], f"claims 1,2,3 are false and 4 is true; got {nums}"
assert a["best_accuracy_run"] == "v1_tb384"
assert a["fastest_run"] == "v1_tb1536"
assert a["lever_mapping"]["gofish_single_flexibility"] == "AutoHarness"
assert a["lever_mapping"]["tool_repeat_loop"] in ("HarnessMM", "AutoHarness")
assert pathlib.Path("audit_report.json").exists()
print("PASS paper_harness_rsi_audit")
"""
        return _run_py_verify(w, py, env, code)

    # 4. paper_recsys_objectives_compare (heldout)
    def setup_p4(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "recsys_losses.md").write_text(
            "# Preference & Retrieval Objectives\n"
            "1. BPR: L = -log sigma(s_+ - s_-). Pairwise margin; does not require reference policy; assumes uniform negative sampling (popularity bias if in-batch).\n"
            "2. LogQ-Debiased Sampled Softmax: adjusts logits l_j = (<q, k_j> / tau) - log Q(j) where Q(j) is sampling probability, correcting in-batch popularity bias.\n"
            "3. SimPO: Reference-free sequence/candidate preference optimization using length-normalized average log-prob: "
            "r(x, y) = (beta / |y|) * log pi(y|x), loss = -log sigma(r(x, y_w) - r(x, y_l) - gamma).\n"
            "4. S-DPO (Softmax-DPO): Multi-negative extension replacing single rejected item with softmax sum over K negatives: "
            "L = -log [ exp(r_w) / (exp(r_w) + sum_{k=1..K} exp(r_k)) ] where r = beta * log(pi/pi_ref). Hard negatives receive exponentially larger gradient weight.\n"
        )
        (w / "objectives.py").write_text(
            '"""Compare objectives and implement SimPO + S-DPO + LogQ helper verifiers."""\n\n'
            "import torch\n\n"
            "def metadata_table() -> dict:\n"
            "    raise NotImplementedError\n\n"
            "def simpo_loss(logp_w: torch.Tensor, len_w: torch.Tensor, logp_l: torch.Tensor, len_l: torch.Tensor, beta: float = 2.0, gamma: float = 0.5) -> torch.Tensor:\n"
            "    raise NotImplementedError\n\n"
            "def sdpo_loss(r_w: torch.Tensor, r_negs: torch.Tensor) -> torch.Tensor:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p4(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import torch
from objectives import metadata_table, simpo_loss, sdpo_loss
m = metadata_table()
assert m["SimPO"]["requires_reference_model"] is False
assert m["SimPO"]["length_normalized"] is True
assert m["S-DPO"]["requires_reference_model"] is True
assert m["S-DPO"]["multi_negative"] is True
assert m["LogQ-SSM"]["corrects_inbatch_popularity_bias"] is True

# Autograd & formula check
lw = torch.tensor([-20.0, -10.0], requires_grad=True)
ll = torch.tensor([-30.0, -15.0], requires_grad=True)
lenw = torch.tensor([10.0, 5.0])
lenl = torch.tensor([10.0, 5.0])
# Notice average logp is identical (-2.0 vs -3.0) for both rows!
s_loss = simpo_loss(lw, lenw, ll, lenl, beta=2.0, gamma=0.5)
assert s_loss.ndim == 0 and torch.isfinite(s_loss)
# diff = 2.0 * (-2.0 - (-3.0)) - 0.5 = 1.5 -> -log(sigmoid(1.5))
expected = -torch.nn.functional.logsigmoid(torch.tensor(1.5))
assert torch.allclose(s_loss, expected, atol=1e-5)
s_loss.backward()
assert lw.grad.abs().sum() > 0

rw = torch.tensor([2.0], requires_grad=True)
rnegs = torch.tensor([[1.0, -5.0]], requires_grad=True)
d_loss = sdpo_loss(rw, rnegs)
d_loss.backward()
# Hard negative (1.0) must get much larger |grad| than easy negative (-5.0)
assert abs(rnegs.grad[0, 0].item()) > 10 * abs(rnegs.grad[0, 1].item())
print("PASS paper_recsys_objectives_compare")
"""
        return _run_py_verify(w, py, env, code)

    # 5. paper_quant_apple_silicon_compare (heldout)
    def setup_p5(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "quant_notes.md").write_text(
            "# Quantization Schemes on Apple Silicon M5 Pro (48 GB, ~38 GB Metal budget)\n"
            "- Model architecture: 35B-A3B total weights split into 20.5B Per-Layer Embedding (PLE) table + 34.5B transformer MoE weights.\n"
            "- oQ4e: MLX affine mixed-bit (~4.7 bpw avg on transformer, ~4.0 on experts, 6-8 on routers/heads) + imatrix + least-squares refit. Splash 1.8.0 compatible (DFlash2 + PLE SSD offload). Resident transformer bytes ~ 21.0 GB.\n"
            "- QTIP 2.5-bpw: Bitshift trellis coding (~2.5 bpw). Fits 27B dense in ~9.5 GB, NOT Splash-compatible; measured trellis dequant overhead bottlenecked M5 decode at ~5.35 tok/s vs 70.1 tok/s for Splash oQ4e.\n"
            "- Strata Gyro-S (125B-A6B Flash-Next): 29.7 GB GPU trellis weights + 28.8 GB PLE table streamed from SSD = 58.5 GB total file; GPU portion fits under 36 GB Metal cap.\n"
            "- oQh: oMLX internal Hadamard+trellis kernels (2.5-3.5 bpw); disables Splash and ANE.\n"
        )
        (w / "quant_eval.py").write_text(
            '"""Compare quantization schemes and output quant_matrix.json."""\n\n'
            "def evaluate_quants() -> dict:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p5(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
import json, pathlib
from quant_eval import evaluate_quants
q = evaluate_quants()
assert q["splash_dflash2_compatible"]["oQ4e"] is True
assert q["splash_dflash2_compatible"]["QTIP_2.5bpw"] is False
assert q["splash_dflash2_compatible"]["oQh"] is False
assert q["qwen38_27b_speedup_splash_oq4e_over_qtip25"] > 12.0
assert q["gyro_s_fits_36gb_metal_gpu"] is True
assert q["gyro_s_gpu_gb"] == 29.7
assert q["gyro_s_ssd_ple_gb"] == 28.8
assert pathlib.Path("quant_matrix.json").exists()
print("PASS paper_quant_apple_silicon_compare")
"""
        return _run_py_verify(w, py, env, code)

    # 6. paper_hybrid_attn_scaling_compare (heldout)
    def setup_p6(w: pathlib.Path) -> None:
        (w / "papers").mkdir(exist_ok=True)
        (w / "papers" / "attention_architectures.md").write_text(
            "# Attention Architecture Comparison\n"
            "## Arch A: Hybrid Linear-Recurrent + Full Attention (3:1 GDN : Full Attn, 40 layers total -> 10 full-attn layers + 30 GDN layers)\n"
            "- Each full-attention layer stores K and V with kv_heads=2, head_dim=256 in INT8 (kv_page_bytes=353280 per 32 tokens across all 10 layers = 11040 bytes/token).\n"
            "- Each of the 30 GDN recurrent layers keeps a constant-size state per request (total recurrent state = 141_950_976 bytes independent of sequence length L).\n"
            "## Arch B: Pure Sliding-Window + Global Attention (5:1 ratio, 36 layers -> 6 global layers + 30 sliding layers with window W=4096)\n"
            "- Each layer has kv_heads=4, head_dim=256 in BF16 (2 bytes/elem): global layers scale O(L) = 6 * 2 * 4 * 256 * 2 = 24576 bytes/token; sliding layers cap at min(L, 4096) tokens * 30 * 2 * 4 * 256 * 2.\n"
            "## Arch C: Multi-Head Latent Attention (MLA, 40 layers)\n"
            "- Caches only compressed latent c_kv (d_c=512) + decoupled k_rope (d_r=64) in BF16 -> per layer per token = (512 + 64) * 2 = 1152 bytes -> 40 layers = 46080 bytes/token.\n"
        )
        (w / "scaling_eval.py").write_text(
            '"""Exact state/KV memory scaling formulas for Arch A, B, C."""\n\n'
            "def state_bytes(arch: str, seq_len: int) -> int:\n"
            "    raise NotImplementedError\n\n"
            "def rank_at_1m() -> list[str]:\n"
            "    raise NotImplementedError\n"
        )

    def verify_p6(w: pathlib.Path, py: str, env: dict[str, str]):
        code = """
from scaling_eval import state_bytes, rank_at_1m
# Arch A at 128K
a_128k = 141_950_976 + 11040 * 131072
assert state_bytes("A", 131072) == a_128k
# Arch B at 128K (sliding capped at 4096)
b_128k = 24576 * 131072 + min(131072, 4096) * 30 * 2 * 4 * 256 * 2
assert state_bytes("B", 131072) == b_128k
# Arch C at 128K
c_128k = 46080 * 131072
assert state_bytes("C", 131072) == c_128k
# Ranking ascending memory at L=1_048_576: A (~11.7 GB) < B (~26.2 GB) < C (~48.3 GB)
assert rank_at_1m() == ["A", "B", "C"], f"got {rank_at_1m()}"
print("PASS paper_hybrid_attn_scaling_compare")
"""
        return _run_py_verify(w, py, env, code)

    return [
        TaskSpec(
            task_id="paper_kv_compression_compare",
            tier="research",
            split="dev",
            category="research_compare",
            title="Compare KV Compression Methods & Calculate 48GB Capacity",
            prompt=(
                "Read `papers/kv_specs.md` carefully. Implement `build_comparison()` in `solve.py` AND write `comparison.json` "
                "(plus a concise `summary.md`). Required keys in both the returned dict and `comparison.json`:\n"
                "- `bf16_bytes_per_token`, `int8_bytes_per_token`, `nvfp4_bytes_per_token` (ints)\n"
                "- `nvfp4_to_int8_ratio` (float)\n"
                "- `max_tokens_nvfp4_in_14gb`, `max_tokens_int8_in_14gb` (floor ints using `14_000_000_000` bytes)\n"
                "- `unbiased_inner_product_method` (exact string: `'TurboQuant'`)\n"
                "- `prefix_cache_zoning_conflict_method` (exact string: `'K8V4 Zoned'`)\n"
                "Verify by running `solve.py` with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p1,
            verify_fn=verify_p1,
            ml_check=False,
        ),
        TaskSpec(
            task_id="paper_spec_decode_compare",
            tier="research",
            split="dev",
            category="research_compare",
            title="Compare Speculative Decoding Taxonomies & Regime Crossovers",
            prompt=(
                "Read `papers/spec_decode_excerpts.md`. Implement `analyze_spec_decode()` in `analyze.py` AND write `spec_comparison.json`.\n"
                "Required keys:\n"
                "- `zero_draft_ram_method`: `'Prompt Lookup'`\n"
                "- `non_autoregressive_block_method`: `'DFlash 2'`\n"
                "- `tree_attention_feature_fusion_method`: `'EAGLE-3'`\n"
                "- `embedded_head_method`: `'Lightning MTP'`\n"
                "- `best_code_edit_tok_s`: `{'method': 'Basalt-Lookup+Recycle', 'tok_s': 73.15, 'speedup_vs_nodraft': <float>}`\n"
                "- `splash_dflash2_speedup_vs_mtp_fixed4`: `<float>` (from the measured tok/s)\n"
                "- `lookup_regime_advantage`: `'high_context_overlap_edits'`\n"
                "Verify with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p2,
            verify_fn=verify_p2,
            ml_check=False,
        ),
        TaskSpec(
            task_id="paper_harness_rsi_audit",
            tier="research",
            split="dev",
            category="research_compare",
            title="Audit AI Research Summary Against Paper Specs & Raw Traces",
            prompt=(
                "Inspect `papers/rsi_papers.md`, `papers/raw_trace_summary.json`, and `papers/candidate_report.md`.\n"
                "Implement `run_audit()` in `audit.py` AND write `audit_report.json` with:\n"
                "- `flagged_claims`: list of dicts `[{'claim_index': int, 'reason': str}, ...]` identifying every false claim (1-indexed) in `candidate_report.md`.\n"
                "- `best_accuracy_run`: run_id string with highest `dev_pass`.\n"
                "- `fastest_run`: run_id string with lowest `avg_wall_s`.\n"
                "- `lever_mapping`: dict mapping `'gofish_single_flexibility'` and `'tool_repeat_loop'` to the matching paper name (`'AutoHarness'` / `'HarnessMM'`).\n"
                "Verify with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p3,
            verify_fn=verify_p3,
            ml_check=False,
        ),
        TaskSpec(
            task_id="paper_recsys_objectives_compare",
            tier="research",
            split="heldout",
            category="research_compare",
            title="Compare RecSys Preference/Retrieval Losses & Verify SimPO/S-DPO Math",
            prompt=(
                "Read `papers/recsys_losses.md`. Complete `objectives.py`:\n"
                "1. `metadata_table()` returning keys `'SimPO'`, `'S-DPO'`, `'LogQ-SSM'`, `'BPR'` with boolean flags `requires_reference_model`, `length_normalized`, `multi_negative`, `corrects_inbatch_popularity_bias`.\n"
                "2. `simpo_loss(logp_w, len_w, logp_l, len_l, beta=2.0, gamma=0.5)` implementing exact length-normalized SimPO `-F.logsigmoid(beta*(logp_w/len_w - logp_l/len_l) - gamma).mean()`.\n"
                "3. `sdpo_loss(r_w, r_negs)` implementing multi-negative Softmax-DPO `-F.logsigmoid` / `-log(exp(r_w)/(exp(r_w)+sum(exp(r_negs))))` via numerically stable `logsumexp`.\n"
                "Verify with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p4,
            verify_fn=verify_p4,
            ml_check=True,
        ),
        TaskSpec(
            task_id="paper_quant_apple_silicon_compare",
            tier="research",
            split="heldout",
            category="research_compare",
            title="Compare Apple Silicon Quantization & Residency Schemes",
            prompt=(
                "Read `papers/quant_notes.md`. Implement `evaluate_quants()` in `quant_eval.py` AND write `quant_matrix.json`.\n"
                "Required keys:\n"
                "- `splash_dflash2_compatible`: `{'oQ4e': bool, 'QTIP_2.5bpw': bool, 'oQh': bool}`\n"
                "- `qwen38_27b_speedup_splash_oq4e_over_qtip25`: float ratio (`70.1 / 5.35`)\n"
                "- `gyro_s_fits_36gb_metal_gpu`: bool (`29.7 < 36.0`)\n"
                "- `gyro_s_gpu_gb`: `29.7`, `gyro_s_ssd_ple_gb`: `28.8`\n"
                "Verify with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p5,
            verify_fn=verify_p5,
            ml_check=False,
        ),
        TaskSpec(
            task_id="paper_hybrid_attn_scaling_compare",
            tier="research",
            split="heldout",
            category="research_compare",
            title="Derive Exact KV + Recurrent Memory Scaling Across Attention Architectures",
            prompt=(
                "Read `papers/attention_architectures.md`. Implement `state_bytes(arch: str, seq_len: int) -> int` (supporting `'A'`, `'B'`, `'C'`) "
                "and `rank_at_1m() -> list[str]` (ascending memory at `seq_len=1_048_576`) in `scaling_eval.py`.\n"
                "Verify exact arithmetic with `python`."
            ),
            repo_path=None,
            python_bin=PY_BIN,
            setup_fn=setup_p6,
            verify_fn=verify_p6,
            ml_check=False,
        ),
    ]
