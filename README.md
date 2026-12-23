# Explainable Extra Trees for Prostate Cancer Detection from Urinary VOC Signatures Using an Electronic Nose.

```A reproducible, seeded comparison of Extra Trees and Random Forest classifiers for distinguishing prostate cancer (CaP, 1) from benign prostatic hyperplasia (BPH, 0) using MOOSY-32 electronic nose features extracted from urine samples.

**Research code only. This repository is not intended for clinical diagnosis or medical decision-making.**

## Quick Start

Tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
python reproduce.py
```

Run `reproduce.py` from the repository root. The script generates:

- `results/metrics.csv`
- `results/test_predictions.csv`

## Methodology

| Component | Configuration |
|---|---|
| Dataset | MOOSY-32 |
| Features | 29 engineered features |
| Excluded features | Sensor, Prop, Air |
| Data cleaning | Non-numeric values, infinities and magnitudes above 1e20 treated as missing |
| Imputation | Median imputation fitted on training data only |
| Extra Trees | 1,000 trees, unlimited depth, sqrt features, no bootstrap |
| Random Forest | 500 trees, maximum depth 20, sqrt features, bootstrap |


## Dataset and Source

The MOOSY-32 dataset is available through Zenodo under the CC BY 4.0 license.

Dataset DOI: https://doi.org/10.5281/zenodo.21699350

The download script retrieves the authors' dataset copy from:
https://github.com/juatafe/e-Nose

## Original Dataset Reference

Talens, J. B., Pelegri-Sebastia, J., Sogorb, T., & Ruiz, J. L. (2023). Prostate cancer detection using e-nose and AI for high probability assessment. *BMC Medical Informatics and Decision Making, 23*, 205.

https://doi.org/10.1186/s12911-023-02312-2

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## License

The source code in this repository is released under the MIT License. See [LICENSE](LICENSE) for details.

The dataset retains its original CC BY 4.0 license and attribution requirements.

## Related Publication

**Ruppikha Sree Shankar**, Rhithu Sri Shankar, and Rani Oomman Panicker.

"Explainable Extra Trees for Prostate Cancer Detection from Urinary VOC Signatures Using an Electronic Nose."

### Authors
- Ruppikha Sree Shankar
- Rhithu Sri Shankar
- Rani Oomman Panicker

This repository contains the research code associated with the above work.

## Citation

If you use this repository in your research, please cite:

```bibtex
@article{sree_shankar_moosy32,
  title={Explainable Extra Trees for Prostate Cancer Detection from Urinary VOC Signatures Using an Electronic Nose},
  author={Sree Shankar, Ruppikha and Shankar, Rhithu Sri and Panicker, Rani Oomman},
  year={2026}
}
```
