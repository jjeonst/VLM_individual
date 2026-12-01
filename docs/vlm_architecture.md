# The vision-language model this research uses, and how representations are read out of it

This document describes three things about the vision-language model (VLM) used in our experiments: how it is built, where in it the numbers passed to the policy are taken from, and why those positions were chosen. The comparison with the original paper is in [pr2l_paper_reference.md](pr2l_paper_reference.md).

> **Note (2026-12).** This document was written for the "phase 3" experiment of August 2026, which used the **384 px** checkpoint `prism-dinosiglip+7b`, pooled the text to 4 tokens and had its own `encode.py`. That code is no longer in the repository; it is kept in the tag `archive/pre-cleanup-2026-12`.
>
> The current reproduction in `pr2l/` follows the paper instead:
>
> - the **224 px** checkpoint `prism-dinosiglip-224px+7b` (256 visual tokens, pooled 4×4 to 16);
> - every question and answer position kept;
> - see `IMPLEMENTATION.md` for the current specification.
>
> Sections 1–3 (model structure, causal masking, which layers) still hold for the current model apart from the patch counts.

Every number here was checked directly against the installed model and code. Section 6 says how.

---

## 1. How the model is built

The model is Prismatic's `prism-dinosiglip+7b` checkpoint. It has three parts.

```
                     image 384 × 384
                           │
        ┌──────────────────┴──────────────────┐
        ▼                                     ▼
  DINOv2 ViT-L/14                    SigLIP SO400M/14
  729 tokens × 1024 dims             729 tokens × 1152 dims
        └──────────────────┬──────────────────┘
                           ▼  concatenated along channels
                   729 tokens × 2176 dims
                           ▼  projector (fused-GELU MLP)
                   729 tokens × 4096 dims
                           ▼
   [BOS] [image 729] [question] [generated answer]  →  Llama-2-7B (32 layers, hidden 4096)
```

**The model's distinguishing feature is its two vision backbones.**

- DINOv2 is trained self-supervised on images alone, so it is strong on spatial layout and geometry.
- SigLIP is trained on paired images and sentences, so it is strong on meaning.
- Both run on the same patch grid, and their features are concatenated along the channel axis to keep both strengths. This works because the two backbones share the same 27×27 patch grid.

The **projector** is a small multilayer network. It maps the 2176-dimensional visual features to the language model's 4096-dimensional input. After it, image patches have **exactly the same form as language tokens**, so they can simply be placed in front of the sentence.

The **language backbone** is Llama-2-7B, a decoder-only model. One important property follows from that.

---

## 2. Causal masking — information mixes in one direction only

A decoder-only language model uses **causal masking**: each position can attend only to itself and earlier positions, never to later ones. The input is laid out in this order:

```
position  0        1 ─────────── 729      730 ──── 743     744 ────────
         [BOS]  [729 image patches]      [question]       [generated answer]
                └── cannot see ahead ──┘
                                     └─ sees the whole image before it ─┘
```

**The image positions come before the question, so they cannot attend to it.** This is a structural constraint, not a tendency.

We confirmed this by measurement. We encoded the same image while changing only the goal object (chair, toilet, bed, plant) and compared the representations:

| Read-out position | Max absolute difference | Cosine similarity | Verdict |
|---|---|---|---|
| image tokens | **0.0** | **1.0** | identical regardless of goal |
| last token | 9.7 – 14.8 | 0.39 – 0.51 | differs strongly with goal |

The image tokens are not merely similar; they are **bit-for-bit identical**. The model's answers for the same frame show why the last token changes:

```
chair  → "No, because it is a kitchen."
toilet → "No, a toilet is not found in the kitchen."
plant  → "Yes, a plant could be found in the corner of the room for decoration."
```

The image is the same kitchen, yet the judgement flips with the goal. That judgement exists only at positions after the question.

The raw data were in `phase2_representation_redesign/results/goal_conditioning_check.json` (now in the archive tag).

### Why different positions hold different information

| Read-out position | Holds | Does not hold |
|---|---|---|
| image tokens | spatial layout of the view (left/right, near/far) | what the goal is |
| text tokens | goal-conditioned judgement (would it be here, and why) | fine spatial layout |

Image tokens also differ from each other, for two reasons.

- **Each position is anchored to its patch.** Each image position is where one cell of the patch grid was projected in. A transformer uses residual connections, so attention adds to the existing vector instead of replacing it. The patch's own contribution therefore survives after information from other positions mixes in.
- **Causal masking also applies among image positions.** In raster order, later patches see earlier ones but not the reverse.

To be precise, the vision backbones themselves are bidirectional. Each patch embedding already carries global image context **before** it enters the language model. "Position *i* holds only region *i*" is therefore an approximation. The accurate statement is "anchored to region *i*, but also carrying global context".

---

## 3. Which tokens are read out

The language model's hidden states are taken from every layer (input embedding + 32 layers = 33), and only the **last two layers** are used. One layer's output has shape `[number of positions, 4096]`, split into three spans:

| Span | Positions | Treatment |
|---|---|---|
| `[BOS]` | 0 | dropped |
| image | 1 – 729 | compressed to 16 |
| question + generated answer | 730 – end | compressed to 4 |

Using the last two layers follows the original paper. There are reports that visual-token representations become more interpretable in vocabulary space as layers deepen (see Section 6). From that angle too, the last layers are the ones that carry the task-relevant judgement.

---

## 4. How the tokens are compressed

### 4.1 Image: the 27×27 grid down to 4×4

The 729 image positions are the image's patch grid flattened in raster order, so they can be folded back into a square grid.

```
[729, 4096] → [27, 27, 4096] → adaptive average pooling → [4, 4, 4096] → [16, 4096]
```

Each token covers one region of the image, so **the left/right and near/far structure survives**. The policy needs that to decide which opening to go through.

27 does not divide by 4, so the region sizes vary between 6 and 7 patches. This differs from the paper and is discussed in Section 5.

### 4.2 Text: variable length down to 4

The question and answer change length every time (answers are 32 to 48 tokens). The policy needs a fixed-size input, so the sequence is split evenly into four parts along its length and each part is averaged.

```
[variable, 4096] → adaptive average pooling → [4, 4096]
```

### 4.3 Combining two layers, and PCA

So far this is the treatment of one layer. Applied to each of the last two layers, it gives two vectors per token.

```
[20, 2, 4096] → PCA → [20, 2, 1024] → concatenate layers → [20, 2048]
```

**Principal component analysis (PCA)** keeps only the directions along which the data actually spread and drops the rest, which shortens the vectors. It is needed here because the number of demonstrations and the input width are badly mismatched. With only 160 demonstrations per rule, a policy given an 8192-wide input can memorise every demonstration with room to spare.

The directions are fitted once and applied the same way to every frame.

- They are fitted from 640 frames (25,600 token samples) drawn evenly from all demonstrations, and stored in `pca.npz`.
- Evaluation encodes the view on the spot, so it **must load the same directions**.
- Otherwise the policy sees a different coordinate system from the one it was trained on. That quietly lowers performance and is hard to trace.

| Rule | Fraction of variance kept |
|---|---|
| random | 0.978 |
| matched | 0.980 |
| junction | 0.979 |

Cutting the dimension to a quarter still keeps 98 % of the original variance.

### 4.4 The whole flow

```
image 384²
  → 729 × 2176   two vision backbones combined
  → 729 × 4096   projector
  → through the language model, last two layers read out
  → image 729 → 16   (27×27 grid averaged to 4×4)
     text variable → 4   (length split in four and averaged)
  → 20 × 2 × 4096
  → 20 × 2 × 1024      PCA
  → 20 × 2048          policy input
```

---

## 5. Differences from the original paper

The paper (PR2L) uses a Prismatic model of the same family, but at a different resolution.

| Item | Paper | Phase 3 |
|---|---|---|
| Vision backbone resolution | 224 px | **384 px** |
| Visual tokens | 256 (16×16) | **729 (27×27)** |
| Pooling | 4×4 kernel, stride 4 → exactly 4×4 | adaptive pooling 27 → 4 |
| Resulting tokens | 16 | 16 (same) |
| Patches covered per token | 16 (uniform) | 46–49 (uneven) |

The number of resulting tokens is the same, 16, but the input resolution and the area each token covers differ.

- There is no reason to think 384 px is a handicap, since it carries more visual information.
- Still, it should be stated that the setting differs even though the checkpoint name is the same.

**The goal information rides on only 4 text tokens.**

- As Section 2 showed, the image tokens are entirely independent of the goal. Goal conditioning therefore reaches the policy only through the text tokens: 4 of the 20 carry all of it.
- The paper passes **every position** of the question and generated answer to the policy.
- The paper's numbers suggest that this part carries a large share of the effect:

| Paper condition | Success |
|---|---|
| visual features only (no goal information) | 11.6 % |
| question and generated-answer representations too | 41.9 % |

So **raising the text tokens from 4 to 8 or 16** was the high-priority change for the next round. It needed only a change to the `TEXT_TOKENS` constant in `encode.py` and a fresh encoding, with the visual tokens left as they were.

---

## 6. How the numbers were checked, and references

### How the numbers in this document were checked

| Fact | Where it was checked |
|---|---|
| the backbone is the 384 px version | `vision_backbone_id = dinosiglip-vit-so-384px` in `/data/topovlm/vlm_weights/prismatic/prism-dinosiglip+7b/config.json` |
| 729 patches on a 27×27 grid, 1024 and 1152 dims | `patch_embed.num_patches` and `embed_dim` of `timm.create_model(..., img_size=384)` |
| the two backbones combined, patch counts equal | `embed_dim`, `num_patches` in `prismatic/models/backbones/vision/dinosiglip_vit.py` |
| language model hidden size 4096 | `vlm.llm_backbone.llm.config.hidden_size` |
| image tokens independent of the goal | `phase2_representation_redesign/results/goal_conditioning_check.json` |
| fraction of variance kept | `pca.explained_variance_ratio` in `/data/topovlm/phase3_fixed_route/encoded_*/manifest.json` |

### References

- **Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models** — Karamcheti et al., ICML 2024, [arXiv:2402.07865](https://arxiv.org/abs/2402.07865). The paper that built the model we use. Copy at `docs/papers/Prismatic_VLM_arxiv_2402.07865.pdf`.
- **Towards Interpreting Visual Information Processing in Vision-Language Models** — [arXiv:2410.07149](https://arxiv.org/abs/2410.07149), ICLR 2025. Basis for Sections 2 and 3. It reports three things:
  - information in visual tokens is localised to where the object sat in the original image;
  - visual tokens become interpretable in vocabulary space as layers deepen;
  - the model draws information out at the last token position.

  Copy at `docs/papers/VLM_visual_token_interpretability_arxiv_2410.07149.pdf`.
- **Vision-Language Models Provide Promptable Representations for Reinforcement Learning** — Chen et al., [arXiv:2402.02651](https://arxiv.org/abs/2402.02651). The method this research follows. Copy at `docs/papers/PR2L_arxiv_2402.02651.pdf`.
- **Visual Instruction Tuning (LLaVA)** — [arXiv:2304.08485](https://arxiv.org/abs/2304.08485). The prototype of the design that inserts image patches directly into the language sequence.
- **A Mathematical Framework for Transformer Circuits** — Elhage et al., Anthropic 2021, [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html). The residual-stream concept; the theoretical basis for position anchoring in Section 2.

### Where it was implemented

The phase 3 read-out lived in `phase3_fixed_route/encode.py` (archive tag):

- `MultiTokenEncoder.encode_layers` implemented Section 3;
- `_pool_image` and `_pool_text` implemented Sections 4.1 and 4.2;
- `Projection` implemented Section 4.3.

The current read-out is in `pr2l/vlm_features.py`.
