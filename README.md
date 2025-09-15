## Project Overview

This assignment focuses on **deconstructing the Transformer architecture** by implementing a Tiny Transformer model from scratch and performing detailed architectural analyses. The goal is to understand the working of multi-head attention, positional encoding, feed-forward networks, and residual connections, as well as explore advanced attention modulation techniques.

The project is divided into three parts:

1. **Building a Tiny Transformer and performing attention analysis**
2. **Architectural ablation studies**
3. **Exploring attention modulation with token distance bias**

---

## Part 1: Building Tiny Transformer

- **Objective:** Implement a Tiny Transformer from scratch with configurable attention heads and positional encoding.  
- **Specifications:**
  - Embedding dimension: 128
  - Transformer layers: 2
  - Attention heads: 1 (single-head) and 4 (multi-head)
  - Feed-Forward dimension: 512
  - Maximum token sequence length: 128  
- **Tasks:**
  - Implement sinusoidal positional encoding.
  - Build modules: Scaled Dot-Product Attention, Multi-Head Attention, Feed-Forward Layer, Encoder, and Decoder Layers.
  - Train the Tiny Transformer on a small language translation dataset for ~100-200 epochs.
  - Compare single-head vs. multi-head attention performance.
  - Visualize encoder self-attention, decoder self-attention, and decoder cross-attention for test sentences.

---

## Part 2: Architectural Ablation Studies

- **Objective:** Understand the impact of Transformer architectural components by modifying the baseline 4-head model.  
- **Tasks:**
  1. **Residual Connections:**
     - Remove residual connections and analyze model training effectiveness.
     - Implement learnable skip weights `(w * x) + Sublayer(x)` and track weight evolution during training.
     - Introduce long-range skip connections to study the effect of extended residual paths.
  2. **Feed-Forward Layers:**
     - Remove the FFN sub-layer from Encoder and Decoder layers.
     - Calculate parameter reduction and analyze performance differences.
     - Discuss the role of FFNs in introducing non-linearity and learning capacity.

---

## Part 3: Exploring Attention Modulation

- **Objective:** Implement a **distance-aware attention mechanism** that modulates attention scores based on token distances.  
- **Tasks:**
  - Propose a mathematical modification to the standard scaled dot-product attention to include relative token distances.
  - Implement the new attention mechanism in the baseline 4-head model.
  - Evaluate and compare performance against the original model.
  - Visualize new attention patterns and analyze differences.

---

## Setup Instructions

1. **Platform:** Google Colab (free GPU tier recommended)  
2. **Required Libraries:**
   ```bash
   !pip install transformers torch matplotlib seaborn pandas numpy
   !pip install bertviz
