<h1 align="center">
Preference-Guided Multi-Policy Optimization for 
  
Flexible Job Shop Scheduling
</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=pytorch&logoColor=white"></a>
</p>

## Note (BI course project)

This is a copy of the official PGMPO code from the paper authors: https://github.com/Ingukchoi/PGMPO. We did not write the original code.

What we changed in the original code:
- Removed functions that are never called during training or testing (old heuristic rules, the PPO critic, some debug and data file helpers).
- Removed the `torch_geometric` import. Only an unused function needed it, and the code crashed without it installed.
- Fixed two regex strings that gave warnings in newer Python.

What we added to reproduce the paper's experiments (only what the authors themselves ran):

| File | Purpose |
|---|---|
| `pgmpo_loss.py` | The PGMPO loss, factored out of `train_model.py` (numerically identical to the original), plus the paper's variants: exponential preference model (Fig. 4c), all-pairs training (w/o BR, Fig. 5), total-tardiness objective (Fig. 4a) |
| `params.py` | New flags: `--objective`, `--pref_model`, `--pairs`, `--bit_inject`, `--resume`, `--test_backbone`, `--diversity`; checks that `num_envs == 2**bit_dim` |
| `model/main_model.py` | `--bit_inject actor` (bits fed to the decision MLP only, w/o BcB) and `--bit_inject none` (single policy, BOPO-style). The default `embed` is unchanged and loads the original checkpoints |
| `train_model.py` | Uses the new loss/flags; writes the training log at every save (not only at the end); saves a resume checkpoint (`--resume True`) |
| `test_trained_model.py` | Device-independent loading; tardiness evaluation; `--diversity True` records trajectory entropy and unique-solution ratio (Fig. 4b); `--test_backbone dan` runs the original DAN checkpoint |
| `evaluate.py` | Builds Tables 2-4 and Figs. 4a-4c from the saved results, incl. gaps and the Wilcoxon signed-rank test |
| `run_experiments.sh` | All training and test jobs |
| `dan_baseline/` | The original DAN model code and SD1 10x5 checkpoint, copied unchanged from https://github.com/wrqccc/fjsp-drl (only used for Fig. 4b) |
| `baselines/` | Published results reused as in the paper: OR-Tools solutions and DAN per-instance results, both from the DAN repository |

Reused rather than re-run (as in the paper): OR-Tools results, DAN results, best-known benchmark solutions (`data/BenchData/BenchDataSolution.csv`).

Not reproduced (would require new implementations of other papers' methods): Poppy, MP-ASIL, POCO, the HGNN backbone (Appendix A), and the DAN+PPO baselines of Fig. 1 and Fig. 4a. The BOPO comparison uses our single-policy approximation (`--bit_inject none`): the PGMPO loss with no policy conditioning.

### How to run

```bash
unzip data.zip
pip install -r requirements.txt
# training (reduced budget; EPOCHS=4000 reproduces the paper's budget)
EPOCHS=1000 ACCUM=2 bash run_experiments.sh ref wobr wobcb exp bopo tard c16 c32 c64   # 40/80 GB GPU
EPOCHS=1000 ACCUM=8 bash run_experiments.sh ref ...                                     # 12 GB GPU
# testing and tables
bash run_experiments.sh test_main test_diversity test_ablation test_csweep test_tard report
```
Jobs can be run in separate terminals/notebooks in parallel. Results are written to `results/`.
Always give new models a `--model_suffix` when training by hand; the default name `10x5` overwrites the main model.

---

>This repository is the official implementation of our paper **Preference-Guided Multi-Policy Optimization for Flexible Job Shop Scheduling**, accepted at 35th International Joint Conference on Artificial Intelligence (IJCAI 2026). The code builds upon [DAN](https://github.com/wrqccc/fjsp-drl) repository.
>
>The paper reports experiments on SD1 and four benchmark datasets. This repository also supports training and evaluation on well-studied SD2 dataset. In our experiments, PGMPO consistently outperformed the original DAN trained on 10×5 instances, both in-distribution (10×5) and out-of-distribution (30×10 and 40×10).

<p align="center">
  <img src="./framework.png" width="700">
</p>

# **Quick Start**

### **Requirements**
- `python=3.10.14`
- `torch==2.2.2`
- `numpy==1.24.3`
- `argparse==1.1`
- `tqdm==4.66.4`
---
### **File Introduction**
- `data`: Stores test instances (BenchData, SD1, and SD2). Please unzip the file before use.

- `model`: Provides the implementation of the proposed framework.

- `test_results`: Stores test results.

- `train_log`: Stores training log (mean makespan).

- `trained_network`: Stores the trained model checkpoints

- `common_utils.py`: Provides utility functions.

- `data_utils.py`: Handles data generation, data loading, and format conversion.

- `fjsp_env_same_op_nums/fjsp_env_various_op_nums.py`: Implements the FJSP environment for instances with the same/varying numbers of operations.

- `params.py`: Parameter settings.

- `test_trained_model.py`: Evaluates trained models.

- `train_model.py`: Trains the DAN using PGMPO.
---
### **Train**
Run `train_model.py` to start training. The current training configuration is set for the **10×5 SD1 dataset**, while all other parameters follow the settings used in the paper. Training configurations can be easily modified in `params.py`.
- Example:
  - `--n_j ` and `--n_m `: Number of jobs and machines for training.
  - `--data_source`: Dataset source for training (SD1 or SD2).

---
### **Test**
Run `test_trained_model.py` to evaluate the trained model. The current test configuration is set for the **10×5 SD1 test instances**, while all other parameters follow the settings used in the paper. Test configurations can be easily modified in `params.py`.
- Example:
  - `--data_source`: Source of testing instances (SD1 or SD2)
  - `--model_source `: Source of instances that the model trained on (SD1 or SD2)
  - `--test_data `: Instance names for testing.
  - `--test_model  `: Model names for testing.

---
If you find our code valuable for your research, please cite:
```bibtex
@inproceedings{choi2026PGMPO,
  title     = {Preference-Guided Multi-Policy Optimization for Flexible Job Shop Scheduling},
  author    = {Choi, Inguk and Shin, Woo-Jin and Cho, Sang-Hyun and Kim, Hyun-Jung},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on
               Artificial Intelligence, {IJCAI-26}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  pages     = {6156--6165},
  year      = {2026},
  note      = {Main Track},
  doi       = {10.24963/ijcai.2026/685},
  url       = {https://doi.org/10.24963/ijcai.2026/685},
}
```
