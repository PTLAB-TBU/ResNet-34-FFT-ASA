# ResNet34-FFT ASA

> **Official repository for the paper:** *"Frequency-domain ResNet-34 with stochastic augmentation enhances detection of AI-generated images"*
> 📄 [Read the Paper ](https://link-to-your-paper.com) | [ PT LAB](https://ptlab.fai.utb.cz/) | [ A.I.Lab](https://ailab.fai.utb.cz/) 

---

## 📝 Abstract

To be published after paper acceptance.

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
TBA

---

## 🙏 Acknowledgements
 
This research was supported by the Internal Grant Agency of Tomas Bata University in Zlín under project **IGA/CebiaTech/2026/004**, and by the resources of [PT Lab](https://ptlab.fai.utb.cz/) and [A.I.Lab](https://ailab.fai.utb.cz/) at the Faculty of Applied Informatics.
