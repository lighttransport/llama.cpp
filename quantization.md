# GGML quantization formats — AArch64 v8.2 / SVE 1.0 encode-decode notes

Research notes mapping every GGML block-quantization format to an efficient
NEON (AArch64 v8.2-A) and SVE 1.0 dequant / quant instruction sequence.

Sources:
- Block layouts: `ggml/src/ggml-common.h` (lines 177–450).
- Reference scalar (de)quant kernels: `ggml/src/ggml-quants.c`.
- Existing ARM kernels (baseline): `ggml/src/ggml-cpu/arch/arm/quants.c`.

Repository commit at the time of writing: `9db77a020`.

---

## 1. ISA baseline

**AArch64 v8.2-A + ASIMD (NEON), 128-bit fixed:**
- FEAT_FP16 (FP16 arithmetic) — assumed (used for `ggml_half d`).
- FEAT_DotProd (`SDOT`/`UDOT`) — *optional* in v8.2, mandatory from v8.4. We
  give both DotProd and non-DotProd paths.
- No FEAT_I8MM (`SMMLA`), no FEAT_BF16, no SVE2, no SME, no FEAT_FP16FML.

**SVE 1.0:**
- VLA (vector-length-agnostic). All sequences below use `svcntb()` / predicates
  rather than baking in a length.
- Available: `SDOT/UDOT` (z.s ← z.b·z.b), `TBL` (single source), `LSL/LSR`
  (predicated), `FMLA`, gather loads (`LD1H`, `LD1B` indexed).
- *Not* available: `BDEP/BEXT` (SVE2), `MATCH/NMATCH`, `TBL` two-source form
  (SVE2), `SMMLA`.

For brevity, "v.16b" is a 128-bit NEON register, "z.b" is an SVE byte vector.
Predicates (`p0`, etc.) and load addressing modes are elided where obvious.

---

## 2. Block formats reference table

| Format     | QK   | Bytes/blk | bpw      | Per-block scale data                         | Quant payload         | Source struct (header line) |
|------------|------|-----------|----------|----------------------------------------------|-----------------------|-----------------------------|
| Q4_0       | 32   | 18        | 4.50     | 1× fp16 `d`                                  | 16 B nibbles          | `block_q4_0` (185)          |
| Q4_1       | 32   | 20        | 5.00     | 2× fp16 `d`,`m`                              | 16 B nibbles          | `block_q4_1` (192)          |
| Q5_0       | 32   | 22        | 5.50     | 1× fp16 `d`                                  | 4 B `qh` + 16 B `qs`  | `block_q5_0` (220)          |
| Q5_1       | 32   | 24        | 6.00     | 2× fp16 `d`,`m`                              | 4 B `qh` + 16 B `qs`  | `block_q5_1` (228)          |
| Q8_0       | 32   | 34        | 8.50     | 1× fp16 `d`                                  | 32 B int8             | `block_q8_0` (242)          |
| Q8_1       | 32   | 36        | 9.00     | 2× fp16 `d`,`s` (s = d·Σq)                   | 32 B int8             | `block_q8_1` (249)          |
| Q2_K       | 256  | 84        | 2.625    | 2× fp16 `d`,`dmin` + 16 B 4-bit sc/min       | 64 B (2-bit)          | `block_q2_K` (288)          |
| Q3_K       | 256  | 110       | 3.4375   | 1× fp16 `d` + 12 B 6-bit sc                  | 32 B `hmask` + 64 B   | `block_q3_K` (305)          |
| Q4_K       | 256  | 144       | 4.50     | 2× fp16 `d`,`dmin` + 12 B 6-bit sc/min       | 128 B nibbles         | `block_q4_K` (317)          |
| Q5_K       | 256  | 176       | 5.50     | 2× fp16 + 12 B 6-bit sc/min                  | 32 B `qh` + 128 B     | `block_q5_K` (334)          |
| Q6_K       | 256  | 210       | 6.5625   | 1× fp16 `d` + 16 B int8 sc                   | 128 B `ql` + 64 B `qh`| `block_q6_K` (352)          |
| Q8_K       | 256  | 292       | (interm.)| 1× fp32 `d`                                  | 256 B int8 + 16×i16 sums | `block_q8_K` (361)       |
| TQ1_0      | 256  | 54        | 1.6875   | 1× fp16 `d`                                  | 5-trits-per-byte      | `block_tq1_0` (266)         |
| TQ2_0      | 256  | 66        | 2.0625   | 1× fp16 `d`                                  | 64 B (2-bit)          | `block_tq2_0` (274)         |
| IQ2_XXS    | 256  | 66        | 2.0625   | 1× fp16 `d`                                  | 32× u16 grid idx      | `block_iq2_xxs` (371)       |
| IQ2_XS     | 256  | 74        | 2.3125   | 1× fp16 `d` + 8 B sc                         | 32× u16 grid idx      | `block_iq2_xs`  (378)       |
| IQ2_S      | 256  | 82        | 2.5625   | 1× fp16 `d` + 8 B sc                         | 64 B + 8 B `qh`       | `block_iq2_s`   (386)       |
| IQ3_XXS    | 256  | 98        | 3.0625   | 1× fp16 `d`                                  | 96 B grid + signs     | `block_iq3_xxs` (397)       |
| IQ3_S      | 256  | 110       | 3.4375   | 1× fp16 `d` + 4 B sc                         | 64 + 8 + 32 B         | `block_iq3_s`   (405)       |
| IQ1_S      | 256  | 50        | 1.5625   | 1× fp16 `d`                                  | 32 B + 16 B `qh`      | `block_iq1_s`   (415)       |
| IQ1_M      | 256  | 56        | 1.75     | scale embedded in `qh`                       | 32 B + 16 B + 8 B sc  | `block_iq1_m`   (423)       |
| IQ4_NL     | 32   | 18        | 4.50     | 1× fp16 `d` + non-linear LUT (16 entries)    | 16 B nibbles          | `block_iq4_nl`  (438)       |
| IQ4_XS     | 256  | 136       | 4.25     | 1× fp16 `d` + 2 B `scales_h` + 4 B `scales_l`| 128 B nibbles + LUT   | `block_iq4_xs`  (444)       |
| MXFP4      | 32   | 17        | 4.25     | 1 B E8M0 `e`                                 | 16 B FP4 (E2M1)       | `block_mxfp4`   (205)       |
| NVFP4      | 64   | 36        | 4.50     | 4× UE4M3 sub-scales                          | 32 B FP4              | `block_nvfp4`   (213)       |

Bit-per-weight values are *effective* and include scale/min overhead.

---

## 3. Decode pipelines

For each non-trivial format below: layout, scalar formula (with `ggml-quants.c`
line ref), then NEON v8.2 and SVE 1.0 sequences.

### 3.1 Q8_0 — `y = d * qs[j]`

Trivial. Reference: `dequantize_row_q8_0` (`ggml-quants.c:491`).

NEON, one block (32 elements → two passes of 16):
```
LDR     h0,  [blk]              ; d (fp16)
FCVTL   v0.4s, v0.4h            ; broadcast prep
DUP     v0.4s, v0.s[0]          ; splat d as fp32
LD1     {v1.16b}, [blk, #2]     ; first 16 int8 quants
SXTL    v2.8h, v1.8b            ; → int16 (low 8)
SXTL2   v3.8h, v1.16b           ; → int16 (high 8)
SXTL    v4.4s, v2.4h
SXTL2   v5.4s, v2.8h
SXTL    v6.4s, v3.4h
SXTL2   v7.4s, v3.8h
SCVTF   v4.4s, v4.4s
SCVTF   v5.4s, v5.4s
SCVTF   v6.4s, v6.4s
SCVTF   v7.4s, v7.4s
FMUL    v4.4s, v4.4s, v0.4s     ; ×d
FMUL    v5.4s, v5.4s, v0.4s
FMUL    v6.4s, v6.4s, v0.4s
FMUL    v7.4s, v7.4s, v0.4s
ST1     {v4.4s-v7.4s}, [dst]    ; 16 floats
; repeat for second 16
```
Tip: if FP16 storage is acceptable, skip the `SCVTF`+`FMUL` and use
`FMUL h, h, h` lanes after `SCVTF.h` (saves widening), but llama.cpp uses
fp32 outputs in dequant.

SVE 1.0 (VLA, processes `svcntb()` int8 elements per loop):
```
ld1rh   {z0.h}, p0/z, [blk]      ; load d (fp16) and replicate
fcvt    z0.s, p0/m, z0.h         ; widen scale
ld1sb   z1.s, p0/z, [blk_qs, x_idx] ; sign-extending byte load → int32
scvtf   z1.s, p0/m, z1.s
fmul    z1.s, p0/m, z1.s, z0.s
st1w    z1.s, p0,  [dst, x_idx, lsl #2]
```
A single `LD1SB → SCVTF → FMUL → ST1W` chain dequants `svcnt_w()` lanes per
iteration; the loop tail is handled by the active predicate.

### 3.2 Q4_0 — `y = d * ((qs[j] & 0xF) - 8)` / `(qs[j] >> 4) - 8`

Reference: `dequantize_row_q4_0` (`ggml-quants.c:397`). Layout: `[d:fp16][qs:16B]`.

NEON, one block:
```
LDR     h0, [blk]               ; d
DUP     v0.4s, v0.s[0]          ; (after FCVTL) splat
LD1     {v1.16b}, [blk, #2]     ; 16 packed nibble bytes

MOVI    v15.16b, #0x0F
AND     v2.16b, v1.16b, v15.16b ; low nibbles  (elements 0..15)
USHR    v3.16b, v1.16b, #4      ; high nibbles (elements 16..31)
MOVI    v14.16b, #8
SUB     v2.16b, v2.16b, v14.16b ; signed centering (now int8 in -8..+7)
SUB     v3.16b, v3.16b, v14.16b
; widen+convert+scale (same SXTL/SCVTF/FMUL chain as Q8_0) into 32 fp32
```
Existing kernel: `ggml-cpu/arch/arm/quants.c` Q4_0 dot product
(`vandq_u8`/`vshrq_n_u8` + `vsubq_s8` followed by `vdotq_s32` when DotProd is
on, else `vmull_s8 + vpadalq_s16`).

SVE 1.0:
```
ld1rh    {z0.h}, p0/z, [blk]            ; d
fcvt     z0.s, p0/m, z0.h
ld1b     z1.b, p0/z, [blk_qs, x_idx]    ; one nibble byte per lane
and      z2.b, p0/m, z1.b, #0x0F
lsr      z3.b, p0/m, z1.b, #4
sub      z2.b, p0/m, z2.b, #8
sub      z3.b, p0/m, z3.b, #8
sunpklo  z4.h, z2.b ;  sunpkhi z5.h, z2.b
sunpklo  z6.s, z4.h ;  sunpkhi z7.s, z4.h ; ... etc
scvtf    z6.s, p0/m, z6.s
fmul     z6.s, p0/m, z6.s, z0.s
st1w     z6.s, p0, [dst, ...]
```
Two output halves are interleaved in the original block (low / high nibbles
correspond to elements `[0..15]` / `[16..31]`); generate the right output
indices accordingly.

### 3.3 Q4_1 — `y = d * q + m`

Same as Q4_0 but no `−8` offset; a second fp16 (`m`) is broadcast and combined
via **`FMLA`** instead of `FMUL`:
```
FMLA  v_out.4s, v_q.4s, v_d.4s   ; v_out preloaded with m
```
Saves one instruction vs separate add/mul.

### 3.4 Q5_0 / Q5_1 — 5th bit in 4-byte `qh`

Layout: `[d][qh:4B][qs:16B]`. Element `j` (0..31): `low = qs[j%16]>>(4*(j/16))`,
`hi = (qh >> j) & 1`, `q5 = (low&0xF) | (hi<<4)`, then `(q5 - 16) * d`.

NEON: the qh expansion is the awkward part. Use `LD1R {v.4s}` to broadcast
the 32-bit qh, then a precomputed bit-position vector + `USHL` + `AND #1`:
```
LD1R    {v8.4s}, [blk_qh]                   ; broadcast 32-bit qh
MOVI    v9.16b, #1
LDR     q10, =bit_idx_low                   ; { 0,1,...,15 } as int8
LDR     q11, =bit_idx_hi                    ; {16,17,...,31}
USHL    v12.16b, v8.16b, v_neg10.16b        ; per-lane variable right shift
AND     v12.16b, v12.16b, v9.16b            ; high-bit mask for low half
USHL    v13.16b, v8.16b, v_neg11.16b
AND     v13.16b, v13.16b, v9.16b
SHL     v12.16b, v12.16b, #4                ; into bit-4 position
SHL     v13.16b, v13.16b, #4
ORR     v_q_lo.16b, v_q_lo.16b, v12.16b     ; combine with the q4_0-style nibble
ORR     v_q_hi.16b, v_q_hi.16b, v13.16b
SUB     v_q_lo.16b, v_q_lo.16b, v_const16.16b
SUB     v_q_hi.16b, v_q_hi.16b, v_const16.16b
```
NEON has no per-lane shift-by-immediate-vector for byte vectors except `USHL`
(uses signed amounts in another register), which fits here.

SVE 1.0: similarly use `LSR z, z, p/m, z` (per-lane variable shift, available
in SVE 1.0) where the shift amounts are `index z, #0, #1` (0..VL-1) modulo 8,
gathering the qh bytes with `LD1B` indexed by `lane >> 3`.

Q5_1 differs only by the `m` add (use `FMLA`).

### 3.5 Q4_K — super-block, 8 sub-blocks of 32

Layout (`ggml-common.h:317`): `[d:fp16][dmin:fp16][scales:12B][qs:128B]`.
Per sub-block `j`: `y[..] = d·sc_j·(q&0xF) − dmin·m_j`.

The 6-bit `sc_j`/`m_j` packing (`get_scale_min_k4`, `ggml-quants.c:818–825`):
```
if (j < 4) sc = scales[j]   & 0x3F
           m  = scales[j+4] & 0x3F
else       sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
           m  = (scales[j+4] >> 4)   | ((scales[j-0] >> 6) << 4)
```

NEON unpack of all 8 (`sc_j`,`m_j`) into one v16b each:
```
LDR      d0, [scales]           ; 8 bytes scales[0..7]
LDR      s1, [scales+8]         ; 4 bytes scales[8..11]
INS      v0.s[2], v1.s[0]       ; v0 now holds 12 bytes
LDR      q_perm_sc, =perm_sc_table  ; 16-entry TBL index
LDR      q_perm_m,  =perm_m_table
TBL      v_sc.16b, {v0.16b}, q_perm_sc
TBL      v_m.16b,  {v0.16b}, q_perm_m
MOVI     v_msk6.16b, #0x3F
MOVI     v_msk4.16b, #0x0F
; lower 4 entries of v_sc are scales[0..3] (need &0x3F)
; upper 4 entries are (scales[8..11] & 0x0F) | ((scales[0..3] >> 6) << 4)
;  → emit precomputed extra TBL gathering scales[0..3] >> 6 contributions
AND      v_sc_lo.8b, v_sc.8b, v_msk6.8b
USHR     v_sc_hi_extra.8b, v_extra.8b, #6
SHL      v_sc_hi_extra.8b, v_sc_hi_extra.8b, #4
ORR      v_sc.8b{hi}, v_sc.8b{hi}, v_sc_hi_extra.8b
... (same for m)
```
The crux is that two `TBL` permutations cover the deterministic byte rearrange,
and one `AND`/`USHR/SHL/ORR` block fixes up the four split entries.

After `sc_j` / `m_j` are bytes in registers, multiply by `d` / `dmin`:
```
UXTL    v_sc_h.8h, v_sc.8b
UCVTF   v_sc_f0.4s, ...   ; UXTL → SCVTF chain
FMUL    v_dsc.4s, v_sc_f.4s, v_d.4s    ; d * sc[j]
FMUL    v_dm.4s,  v_m_f.4s,  v_dmin.4s ; dmin * m[j]
```
Per-sub-block 32-element decode is then identical to Q4_0 except the offset
`-8` is replaced by the per-sub-block `dmin·m_j` term and the scale by
`d·sc_j` (use `FMLS` for the subtraction):
```
FMUL    v_out.4s, v_qf.4s, v_dsc_splat.4s
FMLS    v_out.4s, v_dm_splat.4s, v_one.4s   ; out = out - dm
```

SVE 1.0: the same algorithm. The 12-byte permute is the only awkward piece —
load scales as `svld1rq_u8` (broadcast 16-byte quad), then use `TBL`
(SVE 1.0 single-source tbl is available) with a constant index vector.

### 3.6 Q5_K — Q4_K + 32-byte high-bit plane

Same scale unpack as Q4_K. The 5th bit comes from `qh[QK_K/8] = 32 B` — one
bit per quant. NEON: load 16 bytes of qh, fan out via `USHL` + `AND #1` using
two passes (low elements / high elements per qh byte) similar to Q5_0 but
larger.

### 3.7 Q6_K — `y = d · sc[j] · q6`

Layout: `[ql:128B][qh:64B][scales:16 B int8][d:fp16]`. Each 6-bit quant is
`(ql_low4) | (qh_2bits << 4)` then signed by subtracting 32.

NEON per 16-element half-sub-block:
```
LD1     {v0.16b}, [ql]          ; 16 ql bytes hold 32 4-bit halves
LD1     {v1.8b},  [qh]          ; 8 qh bytes → 32 2-bit pairs
MOVI    v_m4.16b, #0x0F
MOVI    v_m3.16b, #0x03
AND     v_lo.16b, v0.16b, v_m4.16b
USHR    v_hi.16b, v0.16b, #4
; spread qh: each byte holds 4 × 2 bits (4 elements) → expand using
; two AND/SHIFT pairs and a ZIP1/ZIP2 to interleave
ZIP1    v_qh_dup.16b, v1.16b, v1.16b
AND     v_qh0.16b, v_qh_dup.16b, v_m3.16b              ; bits[1:0]
USHR    v_qh1.16b, v_qh_dup.16b, #2
AND     v_qh1.16b, v_qh1.16b, v_m3.16b                 ; bits[3:2]
SHL     v_qh0.16b, v_qh0.16b, #4
SHL     v_qh1.16b, v_qh1.16b, #4
ORR     v_q0.16b,  v_lo.16b, v_qh0.16b                 ; combined 6-bit
ORR     v_q1.16b,  v_hi.16b, v_qh1.16b
MOVI    v_32.16b, #32
SUB     v_q0.16b, v_q0.16b, v_32.16b                   ; signed −32..+31
SUB     v_q1.16b, v_q1.16b, v_32.16b
```
Then load int8 scales, widen, `FMUL` by `d`, and run the standard
SXTL/SCVTF/FMLA combine chain.

### 3.8 Q3_K — 2 low bits + 1 high bit, 6-bit packed scales

`ql` (32 B) holds 2 low bits per quant; `hmask` (32 B) holds the high bit
inverted (`q3` value uses `((hmask>>j)&1) ? 0 : 4` added to low2). Reference:
`ggml-quants.c` Q3_K dequant. NEON sequence is a hybrid of the Q5_0 high-bit
expansion and the Q4_K scale unpack:
```
LD1     {v_l.16b}, [ql]
LD1     {v_h.16b}, [hmask]
MOVI    v_m3.16b, #0x03
AND     v_q.16b, v_l.16b, v_m3.16b
; per 2-bit nibble pair, three more ANDs+USHRs to pull the four lanes/byte
; high bit:
USHL    v_hb.16b, v_h.16b, v_negidx.16b       ; per-lane variable shift
AND     v_hb.16b, v_hb.16b, v_one.16b
EOR     v_hb.16b, v_hb.16b, v_one.16b         ; invert
SHL     v_hb.16b, v_hb.16b, #2
ADD     v_q.16b, v_q.16b, v_hb.16b            ; in [0..7]
SUB     v_q.16b, v_q.16b, v_const4.16b        ; signed −4..+3
```
Q3_K's scales (12 B, 6-bit) follow the same `get_scale_min_k4`-style
rearrangement; reuse the Q4_K scale-unpack TBL pattern.

### 3.9 Q2_K — 16 sub-blocks of 16 with 4-bit scale/min

Layout: `[scales:16B (4-bit sc + 4-bit min packed)][qs:64B][d,dmin]`. Each
quant is 2 bits.

NEON: 16-byte `LD1` of scales; mask low 4 / high 4 nibbles; broadcast through
`UXTL → SCVTF → FMUL` against `d` / `dmin`. Quants: same 2-bit fan-out as Q3_K
(four ANDs at shifts 0,2,4,6 of `qs` byte planes).

### 3.10 IQ4_NL / IQ4_XS — non-linear 4-bit via 16-entry LUT

The LUT (`kvalues_iq4nl[16]`, defined in `ggml-quants.c`) is a single 16-byte
table — *exactly* one NEON `TBL`/SVE `TBL` source register. This is the
single most efficient ARM dequant after Q8_0:
```
LDR     q_lut, [&kvalues_iq4nl]    ; 16 int8 entries
LD1     {v_q.16b}, [blk_qs]
MOVI    v_m4.16b, #0x0F
AND     v_lo.16b, v_q.16b, v_m4.16b
USHR    v_hi.16b, v_q.16b, #4
TBL     v_lo.16b, {v_lut.16b}, v_lo.16b   ; lookup → int8 values
TBL     v_hi.16b, {v_lut.16b}, v_hi.16b
; SXTL/SCVTF/FMUL by d
```
SVE 1.0: `TBL z, {z_lut}, z_idx` — single-source TBL is in SVE 1.0.
IQ4_XS adds 6-bit per-32 scales packed into `scales_h:u16 + scales_l:4B` —
unpack via `AND` / `USHR` / `ORR` in 4 instructions.

### 3.11 IQ2_XXS / IQ2_XS / IQ2_S / IQ3_* — grid-indexed

These store *indices* into a fixed 256-entry codebook of 8-element vectors
(`iq2xxs_grid` / `iq3xxs_grid`, ~2 KiB). Each `qs` u16 selects an 8-byte
codebook row. Dequant ≈ table-lookup-of-8-bytes-per-index.

NEON:
- The codebook is too large for `TBL`. Use **scalar gathers** into a small
  8-byte buffer per index (`LDR x, [grid, idx, lsl #3]`) followed by
  `LD1 {v.8b}` into the SIMD lane and apply the per-byte sign mask.
- Sign mask (8 bits per group) is XOR'd via `EOR v.8b, v.8b, v_signs.8b`
  after expanding bits to bytes (`USHL` + `AND #1` + `SHL #7` to recreate
  ±1 in 0/0xFF, then EOR into the value bytes).
- Multiply by per-block `d` and per-group scale (4-bit sub-block scale).

SVE 1.0:
- `LD1B z, p/z, [base, z_idx]` (gather load by index) folds the grid lookup
  into one instruction. This is materially faster than NEON for these
  formats. With VL=512, 64 indices are gathered in one `LD1B`.

### 3.12 IQ1_S / IQ1_M — ternary grid + base

Same approach as IQ2_*: u16 grid index → 8-byte codebook row. IQ1_M packs the
fp16 scale into `qh` bits (`iq1m_scale_t`); extract via three `EXTR` /
`UBFX` scalar ops before broadcasting.

### 3.13 TQ1_0 / TQ2_0 — ternary {-1,0,+1}·d

`TQ2_0` is trivial: 2 bits per element, each pair encodes 0/1/2 mapped to
{-1,0,+1}. Decode = `(q & 0x3) − 1` then `FMUL` by `d`. Two ANDs cover the
4-element-per-byte fan-out.

`TQ1_0` packs **5 trits per byte** (3⁵=243). Decode requires divmod by 3 — on
ARM the cheapest path is a 243-entry LUT lookup *into 5 separate output
bytes per input byte*. Implement as five sequential `TBL` operations using
five 256-entry tables (each emitting one of the five trits as a signed byte
value). Total cost per 256 elements: 5 × `TBL`. Pre-build the tables at
init time.

### 3.14 MXFP4 / NVFP4 — FP4 micro-block formats

MXFP4: `[e:1B (E8M0)][qs:16B (E2M1)]`. E8M0 scale = `2^(e − 127)`. E2M1 has
8 distinct positive magnitudes × 2 signs.

NEON decode strategy:
- Build a 16-entry signed-fp32 LUT mapping the 16 possible E2M1 codes to
  their float values at scale 1.0 → store as four `q` registers (16 fp32).
  For each input nibble, two `TBL` lookups (low/high nibbles) into a *byte*
  index scaled by 4 give the right offsets, then `LD1` four-fp32 fan-out.
- The E8M0 scale becomes a single `FMUL` after constructing
  `2^(e−127)` via `INT-bit-trickery` on the fp32 exponent (build
  `((uint32_t)e << 23)` then reinterpret as float — one `LSL`/`MOV`/`INS`).

NVFP4 differs by having 4 sub-block UE4M3 scales — splat each over 16 lanes
with `LD1R` then `FMUL`.

### 3.15 IQ2_BN / IQ3_S sign expansion (common helper)

Sign bytes appear in many IQ formats: 1 bit per quant, packed as bytes.
NEON sign-byte expansion to ±1 in 8 lanes:
```
LD1R    {v_sgn.2d}, [signs]                 ; 8 sign bits broadcast
LDR     q_bitmask, =bit_pos_table           ; { 1,2,4,8,16,32,64,128 } 8-byte
AND     v_sel.8b, v_sgn.8b, v_bitmask.8b
CMEQ    v_sel.8b, v_sel.8b, v_bitmask.8b    ; 0xFF where bit set, 0 else
ORR     v_sel.8b, v_sel.8b, v_one.8b        ; → 0xFF (−1) or 0x01 (+1)
; multiply / EOR-into-mantissa
```

---

## 4. Dot-product kernels (matrix-vector path, the hot loop)

In llama.cpp the dominant ARM hotspot is `vec_dot_qX_q8_K` (and Q4_0 × Q8_0,
Q4_K × Q8_K, etc.). The core integer dot takes int8 × int8 → int32.

### 4.1 NEON v8.2 with FEAT_DotProd
```
SDOT    v_acc.4s, v_a.16b, v_b.16b      ; 16 i8·i8 multiplies, 4 i32 sums
```
Process 32 elements with two `SDOT`. After all sub-blocks accumulated,
`FCVTN` the i32 partials to fp32 and `FMLA` by `d_a · d_b`.

### 4.2 NEON v8.2 base (no DotProd)
```
SMULL   v_t.8h,  v_a.8b,  v_b.8b
SMULL2  v_t2.8h, v_a.16b, v_b.16b
SADALP  v_acc.4s, v_t.8h          ; pairwise add+accumulate i16→i32
SADALP  v_acc.4s, v_t2.8h
```
Each 16-element chunk costs 4 instructions vs 1 SDOT — about 4× lower
throughput. Keep this only as a portability fallback.

### 4.3 SVE 1.0
```
sdot    z_acc.s, z_a.b, z_b.b     ; predicated, VLA
```
With VL=512: 64 i8·i8 per instruction, 16 i32 lanes accumulated. Outer loop
over QK in steps of `svcntb()`.

### 4.4 K-quant dot-product structure

For Q4_K × Q8_K (the most commonly tuned path):
```
for each super-block i:
    unpack 8 (sc_j, m_j) into two int16x8 vectors  (one TBL+masking)
    compute s = Σ_j (m_j * bsums_j)  ; int32; needs SMULL.h + horizontal add
    for j = 0..7:
        load 32 nibbles, expand to 32 int8 (q0..q31)
        sdot accumulate against q8 sub-block
        scale partial by (d_x * sc_j)
    out += d_x * d_y * acc - dmin_x * d_y * s
```
The `bsums_j` field of `block_q8_K` (`ggml-common.h:364`) is exactly designed
to make the `m_j` correction one int16 dot product instead of a per-element
loop. Use `SMLAL`/`SADALP` to reduce int16 sums.

---

## 5. Encode (quantize) recipes

### 5.1 Q8_0
Per-block: find absmax, set `d = absmax/127`, quantize.
```
; load 32 fp32 → v_in[0..7] (eight q regs)
FABS    v_a.4s, v_in.4s            ; ×8
FMAX    v_m.4s, v_a0.4s, v_a1.4s   ; pairwise reduce
FMAX    v_m.4s, v_m.4s,   v_a2.4s
... (tree)
FMAXV   s_max, v_m.4s              ; horizontal max in v8.2
FMOV    w_max, s_max
; scale = max / 127 ; istor = 127 / max
DUP     v_inv.4s, v_inv.s[0]
FMUL    v_q.4s, v_in.4s, v_inv.4s  ; → ±127 range
FCVTNS  v_qi.4s, v_q.4s            ; round-to-nearest int32
SQXTN   v_q16.4h, v_qi.4s
SQXTN2  v_q16.8h, v_qi2.4s
SQXTN   v_q8.8b,  v_q16.8h
ST1     {v_q8.8b}, [dst]
```
SVE 1.0: identical with `FMAXV s_max, p0, z`; `FCVTZS` + saturating narrow
via `SQXTNB/SQXTNT` (note: SVE 1.0 lacks `SQXTN`; use `SCLAMP` (SVE2 only,
unavailable here) — fallback is `FCVTZS` then min/max clamp via
`SMIN/SMAX z, p/m, z, #-128/#127` then truncating store with `ST1B`).

### 5.2 Q4_0
Same absmax search; scale derivation needs *symmetric* range so divide by 8:
```
d = absmax / -8                         ; signed, RTNE later
inv = -8 / absmax
qf  = clamp(round(in * inv) + 8, 0, 15) ; nibble in 0..15
```
NEON: after computing 32 nibbles in `int8`, pack 16 lo + 16 hi into 16 bytes
via `SLI` (shift-left-insert):
```
SHL    v_hi.16b, v_hi.16b, #4
ORR    v_pack.16b, v_lo.16b, v_hi.16b
ST1    {v_pack.16b}, [dst]
```
or equivalently `SLI v_lo, v_hi, #4` (single instruction).

### 5.3 Q4_1 / Q5_*
Q4_1 uses asymmetric min/max:
```
m = min ; d = (max-min)/15
inv = 15 / (max-min)
q   = clamp(round((in - min) * inv), 0, 15)
```
NEON: `FMINV`/`FMAXV` for the reductions, then standard FMA chain.
Q5_*: extract bit-4 of each quant, `SLI` into a 32-bit `qh` accumulator. SVE
makes this trivial via `LSL`+`ORV` (predicated reduction OR).

### 5.4 K-quant encoders
The reference encoders (`quantize_row_qX_K_ref` in `ggml-quants.c`) perform
joint optimisation of per-sub-block scales (`make_qkx2_quants`,
`make_q3_quants`, etc.) with iterative reweighting. These are **not** SIMD
hot in current llama.cpp — they run at model conversion time. A reasonable
SIMD speed-up:
- Vectorise the per-sub-block absmax / weighted absmax search
  (`FMAXV` / `FMLA` chains).
- Vectorise the candidate-scale evaluation loop over a small set of `iscale`
  values (e.g. 17 values in `make_q3_quants`): each candidate becomes a
  single FMA pass with `FCVTNS` and an integer accumulator.
- The 6-bit scale repacking is a `BFI`/`UBFX` chain — easier in scalar.

If you actually need to ship a SIMD K-quant encoder, start with Q6_K (the
simplest: single-sided per-sub-block scaling, no min) and use the existing
NEON/SVE Q8_K quantize as a template.

---

## 6. Bit-packing primitives cheat sheet (NEON / SVE 1.0)

| Operation                                | NEON                              | SVE 1.0                          |
|------------------------------------------|-----------------------------------|----------------------------------|
| Mask low 4 bits                          | `AND v.16b, v.16b, #0x0F`         | `AND z.b, p/m, z.b, #0x0F`       |
| Right-shift bytes by 4                   | `USHR v.16b, v.16b, #4`           | `LSR z.b, p/m, z.b, #4`          |
| Pack two nibble vectors into one byte    | `SLI v_lo, v_hi, #4`              | `LSL z_hi, p/m, z_hi, #4 ; ORR`  |
| Per-lane variable right shift (byte)     | `USHL v, v, v_neg_idx` (SHL by neg) | `LSR z, p/m, z, z_idx`         |
| Sign-bit fan-out (1 bit → byte 0/0xFF)   | `CMEQ` against bit-pos table      | `CMPNE` against bit-pos          |
| 16-entry LUT lookup (e.g. iq4_nl)        | `TBL v, {v_lut.16b}, v_idx`       | `TBL z, {z_lut}, z_idx`          |
| Codebook gather (>16 entries)            | scalar `LDR x, [tbl, idx, lsl #3]`| `LD1B z, p/z, [base, z_idx]`     |
| Broadcast fp16 scalar as fp32 vector     | `LDR h ; FCVT s ; DUP v.4s`       | `LD1RH ; FCVT z.s, p/m, z.h`     |
| Horizontal float max                     | `FMAXV s, v.4s` (v8.2)            | `FMAXV s, p, z.s`                |

---

## 7. Where the NEON/SVE code already lives

- `ggml/src/ggml-cpu/arch/arm/quants.c` — Q4_0, Q4_1, Q5_*, Q8_0/1 quantize +
  per-format `vec_dot_*_q8_*` kernels. Both `__ARM_FEATURE_DOTPROD` and
  `__ARM_FEATURE_SVE` paths are present. Use these as ground truth when
  validating the sequences above.
- `ggml/src/ggml-cpu/arch/arm/repack.cpp` — block-interleaved layouts
  (Q4_0_4x4, Q4_0_4x8, etc.) for `mat_vec` paths; not covered above.
- No K-quant *quantizer* uses NEON today; reference `ggml-quants.c`
  `quantize_row_qX_K_ref` for the scalar algorithm.

---

## 8. Notes on instruction-set portability

Every mnemonic above is from one of:
- AArch64 base (v8.0): `LD1`, `ST1`, `AND`, `ORR`, `EOR`, `SHL`, `USHR`,
  `USHL`, `SLI`, `MOVI`, `DUP`, `INS`, `EXT`, `TBL`, `SXTL/SXTL2`,
  `UXTL/UXTL2`, `SCVTF`, `UCVTF`, `FCVTL`, `FCVTNS`, `FMUL`, `FMLA`, `FMLS`,
  `SQXTN/SQXTN2`, `SMULL/SMULL2`, `SADALP`, `ADDP`, `ZIP1/ZIP2`, `CMEQ`.
- v8.2 additions used: `FMAXV`/`FMINV` over `4s`, FP16 arithmetic
  (`FADD/FMUL h`).
- v8.2 *optional* (FEAT_DotProd): `SDOT`, `UDOT`. Guarded path only.
- SVE 1.0: `LD1B/H/W`, `LD1RB/H/W`, `LD1SB`, `ST1B/W`, `AND`, `LSR`, `LSL`,
  `SUB`, `EOR`, `SUNPKLO/HI`, `UUNPKLO/HI`, `FCVT`, `SCVTF`, `FMUL`, `FMLA`,
  `FMAXV`, `SDOT`, `TBL`, `INDEX`, `CPY`, `WHILELO`, `PTRUE`.

Avoided: SVE2 (`BDEP/BEXT/MATCH/HISTSEG/two-source TBL`), SME, FEAT_I8MM
(`SMMLA`/`USMMLA`/`UMMLA`), FEAT_BF16 (`BFDOT`/`BFMMLA`).

---

## 9. Verification checklist

When implementing any sequence above:
1. Cross-check the output against the scalar `dequantize_row_qX` /
   `quantize_row_qX_ref` for a randomized buffer of at least one full
   super-block (256 elements).
2. Validate edge cases: all-zero block, max-magnitude block, single nonzero
   element, NaN propagation (Q8_0 quantize must reject; current code uses
   `d = 0` when `amax == 0`).
3. Benchmark against the existing kernel in
   `ggml/src/ggml-cpu/arch/arm/quants.c` — a new sequence is only worth
   keeping if it wins on both Cortex-X (wide OoO) and Neoverse-N1 (narrow OoO).
