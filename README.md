# ResNet34-FFT ASA

> **Official repository for the paper:** *"Frequency-domain ResNet-34 with stochastic augmentation enhances detection of AI-generated images"*
> 📄 [Read the Paper](https://doi.org/10.1038/s41598-026-75848-8) | [PT LAB](https://ptlab.fai.utb.cz/) | [A.I.Lab](https://ailab.fai.utb.cz/)

---

## 📝 Abstract

Nowadays, diffusion-based generators such as Stable Diffusion, Midjourney, or DALL-E have made AI-generated visual content indistinguishable from authentic media, while online platforms often spread such material with inconsistent flagging of synthetic media, contributing to misinformation risks. To address this gap, a lightweight frequency-domain detector combining ResNet-34 with Advanced Stochastic Augmentation (ASA) was proposed, operating exclusively on the Fourier magnitude spectrum. Input images are converted to luminance, transformed via the fast Fourier Transform (FFT), log-scaled, and classified by a ResNet-34 trained on 53,988 class-balanced images from diffusion and GAN sources. ASA combines mobile ISP simulation, variable JPEG compression, blur, scaling, and Gaussian noise injection during training. Evaluation is performed on the SPAI cross-dataset benchmark covering 13 generators, with robustness assessed under compression, resizing, blur, and noise; an ablation study additionally confirms the contribution of ASA. Across 30 independent training runs, ResNet-34-FFT ASA achieves a mean SPAI benchmark AUC of 92.4% (95% CI [92.1%, 92.8%]), compared with 91.0% (SPAI), 85.5% (RINE), and 83.5% (DMID); the best observed run (seed 626) reaches 95.7%. On the internal test set, the best model attains 95.6% accuracy with sustained robustness under common image degradations (AUC ≥ 91% at JPEG Q = 50).

---

## 📊 Dataset

This repository provides comprehensive details regarding dataset sources and acquisition procedures are documented in [data/data.md](data/data.md). 

The experimental framework utilizes a partitioned dataset structure, with training, validation, and testing manifests provided as CSV files within the `primary_dataset` directory.

- **Used seeds:** [env/used_seeds.csv](env/used_seeds.csv)
- **Used env:** [env/requirements.txt](env/requirements.txt)

---

## 📦 Pre-trained Models

Official pre-trained weights for the ResNet-34-FFT ASA model are available in the [Releases](https://github.com/PTLAB-TBU/ResNet-34-FFT-ASA/releases/tag/v1.0) section. The best-performing model (Seed 626) achieves **95.7% AUC** on the SPAI benchmark and **95.6% accuracy** on the internal test set.

---

## 🛠️ Scripts

The `scripts` directory contains utility scripts for data validation and model evaluation:

- [`check_duplicates.py`](scripts/check_duplicates.py): A script to detect near-duplicate images and data leakage across dataset splits and benchmarks using perceptual hashing (pHash) and filename matching.

---

## 👥 Authors and Contact

This research was conducted by the following authors. Should you have any inquiries regarding the paper, the methodology, or the codebase, please do not hesitate to reach out to us.

- **Ladislav Dorotík**: l_dorotik[at]utb[dot]cz
- **Adam Kopřiva**: a_kopriva[at]utb[dot]cz
- **Zuzana Komínková Oplatková**: oplatkova[at]utb[dot]cz
---

## 📌 Citation

If you find this work useful, please cite our paper published in *Scientific Reports* ([doi:10.1038/s41598-026-75848-8](https://doi.org/10.1038/s41598-026-75848-8)):

```bibtex
@article{Dorotik2026,
  author  = {Dorot{\'\i}k, Ladislav and Kop{\v{r}}iva, Adam and Oplatkov{\'a}, Zuzana Kom{\'\i}nkov{\'a}},
  title   = {Frequency-domain {ResNet-34} with stochastic augmentation enhances detection of {AI}-generated images},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-75848-8},
  url     = {https://doi.org/10.1038/s41598-026-75848-8}
}
```

---

## 🙏 Acknowledgements
 
This research was supported by the Internal Grant Agency of Tomas Bata University in Zlín under project **IGA/CebiaTech/2026/004**, and by the resources of [PT Lab](https://ptlab.fai.utb.cz/) and [A.I.Lab](https://ailab.fai.utb.cz/) at the Faculty of Applied Informatics.
