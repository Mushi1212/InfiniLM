
---

### 一、硬件环境变量控制（`mx-smi` 前后对照）

| 采样点 | 整卡 GPU-Util | 温度 / 功耗 | 整卡显存 | 我方 sGPU 配额 |
| :--- | :---: | :---: | :---: | :---: |
| 扫描前 | `30%` | `48C` / `120W` | `29451 / 65536 MiB` | `50% Compute`, `32000 MiB` |
| 扫描后 | `30%` | `48C` / `117W` | `29451 / 65536 MiB` | `50% Compute`, `32000 MiB` |

---

### 二、单步 Decode 算子调用频次分布（总计 **`1,457` 次算子/步**，`INFINI_OPS_TRACE_CALLS=1`）

| 算子名称 | 设备 / 实现槽 | 单步调用次数 | 占比 |
| :--- | :---: | ---: | ---: |
| `Gemm` | `metax` / `0` | **428** | 29.4% |
| `RmsNorm` | `metax` / `0` | **302** | 20.7% |
| `Copy` | `metax` / `0` | **270** | 18.5% |
| `Mul` | `metax` / `0` | **132** | 9.1% |
| `Add` | `metax` / `0` | **127** | 8.7% |
| `Gelu` | `metax` / `0` | **84** | 5.8% |
| `RotaryEmbedding` | `metax` / `0` | **66** | 4.5% |
| `Softmax` | `metax` / `0` | **42** | 2.9% |
| `Embedding` | `metax` / `0` | **2** | 0.1% |
| `Cast` | `metax` / `default` | **2** | 0.1% |
| `Tanh` | `metax` / `0` | **1** | 0.1% |
| `Argmax` | `metax` / `default` | **1** | 0.1% |

---

### 三、控制变量扫描：`past_len = 256 / 1024 / 2048` 单步总耗时对照（同进程连续采集）

> 每个 `past_len` 下先 5 步 warmup，再测 **20 步无同步真异步**（`GEMMA4_PROF=0`）与 **5 步逐段 `syncStream()` 拆解**（`GEMMA4_PROF=1`）。

| 指标（单位：`ms/step`） | `past_len = 256` | `past_len = 1024` | `past_len = 2048` |
| :--- | ---: | ---: | ---: |
| **真异步中位数 `async_median_ms`**（20 步） | **59.344** | **61.212** | **58.773** |
| 真异步 `min / max` | `47.061 / 62.265` | `45.194 / 71.142` | `48.564 / 60.359` |
| 逐段同步总耗时 `synced_total_median_ms`（含 ~390 次 `syncStream` 气泡） | 95.419 | 95.683 | 93.954 |

---

### 四、单步 Decode 15 个功能子阶段耗时拆解（单位：`ms/step`，5 步中位数）

| 子阶段 | 调用次数/步 | `past_len=256` | `past_len=1024` | `past_len=2048` | `2048` 占比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `mlp_block`（`pre_ff_norm` + `gate`/`gelu`/`up`/`mul`/`down` + `post_ff_norm` + `add`） | 42 | 21.003 | 22.561 | **22.602** | **24.1%** |
| `ple_layer_block`（`ple_gate` + `gelu` + `mul` + `ple_proj` + `post_ple_norm` + `add` + `layer_scalar`） | 42 | 14.470 | 16.175 | **14.663** | **15.6%** |
| `attn_q_proj_norm_rope`（`q_proj` + `q_norm` + `RotaryEmbedding` + `permute/contiguous`） | 42 | 10.114 | 9.956 | **8.512** | **9.1%** |
| `attn_core_sliding`（35 层 Sliding：`Q@K^T` + `Softmax` + `P@V` + `permute/contiguous`） | 35 | 12.455 | 11.636 | **7.967** | **8.5%** |
| `attn_kv_proj_norm_rope`（24 非共享层：`k/v_proj` + `k/v_norm` + `RotaryEmbedding` + `permute/contiguous`） | 24 | 6.237 | 6.809 | **6.245** | **6.6%** |
| `attn_post_norm_add`（`post_attention_layernorm` + residual `Add`） | 42 | 6.394 | 5.379 | **5.746** | **6.1%** |
| `attn_input_norm`（`input_layernorm`） | 42 | 4.068 | 4.002 | **4.794** | **5.1%** |
| `attn_core_full`（7 层 Full：`Q@K^T` + `Softmax` + `P@V` + `permute/contiguous`） | 7 | 2.997 | 3.142 | **4.260** | **4.5%** |
| `attn_o_proj`（`o_proj`） | 42 | 3.706 | 3.434 | **3.844** | **4.1%** |
| `attn_kv_gather_sliding`（20 层 Sliding 非共享层：`k/v_cache->narrow()->contiguous()`） | 20 | 2.635 | 2.609 | **2.714** | **2.9%** |
| `attn_kv_cache_write`（24 非共享层：`Copy` 写入静态 KV Cache） | 24 | 2.566 | 2.432 | **2.527** | **2.7%** |
| `attn_kv_gather_full`（4 层 Full 非共享层：`k/v_cache->narrow()->contiguous()`） | 4 | 0.559 | 0.908 | **1.603** | **1.7%** |
| `lm_head_gemm`（`262144×2560`） | 1 | 1.125 | 1.119 | **0.917** | **1.0%** |
| `embed_and_ple_init`（`embed_tokens` + `compute_per_layer_inputs`） | 1 | 0.406 | 0.354 | **0.417** | **0.4%** |
| `final_softcap`（`Cast → Mul → Tanh → Mul → Cast`） | 1 | 0.320 | 0.210 | **0.219** | **0.2%** |
| `unaccounted_and_sampling`（`final norm` + `Argmax` + 帧间调度/同步） | — | 6.364 | 4.957 | **6.924** | **7.4%** |
| **合计 (`synced_total_median_ms`)** | — | **95.419** | **95.683** | **93.954** | **100%** |

---

