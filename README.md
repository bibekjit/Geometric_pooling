# Geometric Pooling: A Parameter-Free Weighted Pooling Approach

A parameter-free sequence pooling layer for Transformer encoders that computes token importance weights directly from vector geometry in $N$-dimensional space—offering a middle ground between uniform Mean Pooling and learnable Attention Pooling.

---

## Method

Given a sequence of contextualized token representations $X = \{x_1, x_2, \dots, x_T\}$ where $x_i \in \mathbb{R}^d$ and a binary padding mask $m_i \in \{0, 1\}$, Geometric Pooling computes the sequence representation $y$ in five steps:

1. **Sequence Centroid (Mean Vector):**
   $$\overline{x} = \frac{\sum_{i=1}^{T} m_i x_i}{\sum_{i=1}^{T} m_i}$$

2. **$L_2$-Normalized Global Direction:**
   $$\hat{x} = \frac{\overline{x}}{\|\overline{x}\|_2}$$

3. **Geometric Similarity Score:**
   $$s_i = x_i^\top \hat{x} = \|x_i\|_2 \cdot \cos\theta_i$$

4. **Masked Softmax Weights:**
   $$\alpha_i = \frac{m_i \exp(s_i)}{\sum_{j=1}^{T} m_j \exp(s_j)}$$

5. **Weighted Sequence Representation:**
   $$y = \sum_{i=1}^{T} \alpha_i x_i$$

Tokens with a stronger vector norm ($\|x_i\|_2$) and closer angular alignment ($\cos\theta_i$) to the sequence centroid receive higher pooling weights—with zero learnable parameters.

---

## Models & Experimental Setup

Geometric Pooling is benchmarked against **Mean Pooling** and **Linear Attention Pooling** across 4 text classification datasets (**IMDB**, **Disaster Tweets**, **TREC-50**, and a 760-sample **Custom Tweet** dataset), totaling 24 training runs across two encoder regimes:

| Setting | Model A (From Scratch) | Model B (Pretrained) |
| :--- | :--- | :--- |
| **Architecture** | ALBERT-like (cross-layer parameter sharing) | Pretrained ELECTRA-Small |
| **Parameters** | 3.5M | 13.5M |
| **Dimensions** | $d_{\text{emb}}=128 \rightarrow d_{\text{model}}=256$, $d_{\text{ff}}=768$ | $d_{\text{emb}}=128 \rightarrow d_{\text{model}}=256$, $d_{\text{ff}}=1024$ |
| **Depth / Heads** | 4 layers, 8 attention heads | 12 layers, 4 attention heads |
| **Tokenizer** | Custom BPE (20,041 vocab, trained on 870MB text) | ELECTRA-Small default tokenizer |
| **LR Schedule** | 5% linear warmup $\rightarrow$ cosine decay ($1\times 10^{-4} \rightarrow 1\times 10^{-6}$) | 5% linear warmup $\rightarrow$ cosine decay ($5\times 10^{-5} \rightarrow 1\times 10^{-8}$) |

All runs use **AdamW** (weight decay $0.01$) with a maximum sequence length of $256$ tokens.

---

## Results

### 1. Main Classification Benchmark (Accuracy % / F1 %)

| Dataset | Model | Mean Pooling | Attention Pooling | Geometric Pooling |
| :--- | :--- | :---: | :---: | :---: |
| **IMDB** (25k train, 2 cls) | Model A | 81.10 / 81.15 | 81.42 / 81.40 | **81.74 / 81.84** |
| | Model B | **91.18 / 91.16** | 91.08 / 91.04 | 91.11 / 91.09 |
| **Disaster Tweet** (6.1k train, 2 cls) | Model A | 77.02 / 68.92 | 77.02 / **70.54** | **77.08** / 69.20 |
| | Model B | 82.86 / 78.05 | 82.93 / 77.78 | **83.19 / 78.23** |
| **Custom Tweet** (760 train, 3 cls) | Model A | 58.95 / 58.17 | 58.42 / 57.73 | **62.11 / 61.41** |
| | Model B | 74.21 / 74.01 | **75.79 / 75.58** | 74.74 / 74.63 |
| **TREC-50** (5.5k train, 47 cls) | Model A | 73.80 / 70.70 | **74.20 / 71.07** | 74.00 / 70.37 |
| | Model B | **91.40** / 91.30 | 90.20 / 90.19 | **91.40 / 91.38** |


### 2. Component Ablation Study (Cosine Similarity vs. $L_2$ Norm)

Isolating the two geometric components on **Disaster Tweet** and **TREC-50** shows that directional alignment (cosine similarity) drives most of the performance, even outperforming the combined variant in a few settings:

| Dataset | Model | Variation | Accuracy (%) | F1 (%) | ARI |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Disaster Tweet** | Model A | Similarity + Norm | 75.51 | 64.17 | 0.2354 |
| | | Norm only | 75.97 | 69.24 | 0.2660 |
| | | Similarity only | **76.10** | **69.36** | **0.2711** |
| | Model B | Similarity + Norm | **83.10** | **79.79** | 0.4295 |
| | | Norm only | 82.27 | 78.45 | **0.4415** |
| | | Similarity only | 82.01 | 78.65 | 0.4263 |
| **TREC-50** | Model A | Similarity + Norm | 74.80 | 71.73 | **0.2941** |
| | | Norm only | **75.40** | **71.74** | 0.2809 |
| | | Similarity only | 75.20 | 71.50 | 0.2850 |
| | Model B | Similarity + Norm | 90.60 | 90.35 | 0.5788 |
| | | Norm only | 90.80 | 90.64 | 0.6413 |
| | | Similarity only | **91.40** | **91.00** | **0.6585** |

### 3. Pooling Weight Correlation (Geometric vs. Attention Pooling)

Comparing pooling weight distributions (Attention vs Geometric)

| Dataset | Model | Spearman ($\rho$) | Pearson ($r$) |
| :--- | :--- | :---: | :---: |
| **TREC-50** | Model A | 0.6706 | 0.0564 |
| | Model B | 0.3764 | **0.9282** |
| **Disaster Tweet** | Model A | 0.4050 | 0.2203 |
| | Model B | 0.4134 | 0.3835 |

## Author

**Bibekjit Singh** — M.Sc. Natural Language Processing, Universität Trier
