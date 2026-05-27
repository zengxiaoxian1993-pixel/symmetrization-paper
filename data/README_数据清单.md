# 观测数据清单

## 目录结构

```
03_观测数据/
├── README_数据清单.md          ← 本文件
├── pantheon_plus.dat            ← Pantheon+ 星表 (1701 SNe, SALT2)
├── Pantheon+SH0ES_STAT+SYS.cov ← Pantheon+ 全协方差矩阵 (1701×1701)
├── DES-Dovekie_Metadata.csv     ← DES-SN5YR 原始星表 (x1,c,mB,host, 1820 SNe)
├── DES-Dovekie_HD.csv           ← DES-SN5YR Hubble Diagram
├── des_sn5yr_hd.csv             ← DES-SN5YR 距离模数 (MU, MUERR)
├── des_sn5yr_inv_cov.npy        ← DES-SN5YR 逆协方差矩阵
├── STAT+SYS.npz                 ← DES-SN5YR STAT+SYS 协方差
├── desi_y1_mean.txt             ← DESI Y1 BAO 均值 (12点)
├── BAO-.txt                     ← DESI Y1 BAO 协方差矩阵 (12×12)
├── desi_dr2_bao_mean.txt        ← DESI DR2 BAO 均值 (13点)
├── desi_dr2_bao_cov.txt         ← DESI DR2 BAO 协方差矩阵 (13×13)
├── union3_release-main/         ← Union3 数据 (SALT3, 2087 SNe)
│   ├── inputs_*.pickle          ← Union3 原始光变参数 (x1,c,mB,mass)
│   ├── mu_mat_*fits             ← Union3 距离模数矩阵
│   └── paramfile_Union3.txt     ← Union3 参数文件
└── 拟合结果/
    └── BAO_comparison.txt       ← DE=alpha vs DE=1-D0 BAO 拟合对比
```

## 数据来源

| 数据集 | 来源 | 版本 |
|--------|------|------|
| Pantheon+ | Scolnic et al. (2022), github.com/PantheonPlusSH0ES | final |
| DES-SN5YR | DES Collaboration (2024), Dovekie release | v1.0 |
| Union3 | Rubin et al. (2023), github.com/rubinlab/union3 | cosmo=2 |
| DESI Y1 BAO | DESI Collaboration (2024) | Y1 |
| DESI DR2 BAO | DESI Collaboration (2025) | DR2 |

## 使用说明

### Pantheon+
- `pantheon_plus.dat`: 列 `zHD`(红移), `mB`(视星等), `x1`(拉伸), `c`(颜色), `HOST_LOGMASS`(宿主质量), `MU_SH0ES_ERR_DIAG`(对角误差)
- SALT2 标准化: `mu_tripp = mB + 0.146*x1 - 3.12*c`

### DES-SN5YR
- `DES-Dovekie_Metadata.csv`: 含 x1, c, mB, HOST_LOGMASS 列，用于三分量模型 (AT+B+C)
- 路径: `C:/Users/Administrator/Desktop/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv`
- SALT2 标准化: 同上 (alpha=0.146, beta=3.12)

### Union3
- SALT3 标准化 (非 SALT2): `mu_tripp = mB + alpha_SALT3*x1 - beta_SALT3*c`
- alpha_SALT3, beta_SALT3 需拟合 (非固定值)
- K_C 符号在 SALT3 下反转 (归因于 x1/c 重映射)

### BAO
- DESI Y1: 12 个数据点 (DM/rs, DH/rs, DV/rs)，含全协方差
- DESI DR2: 13 个数据点，含全协方差
- 声视界 rs 通过 `quad` 积分计算 (z_drag=1060, z_max=1e6)

## CMB

Planck plik_lite_v22_TT clik 文件位于:
`03_观测数据/planck_clik/plik_lite_v22_TT.clik/`

## 复现步骤

1. `cd 02_核心脚本`
2. `python full_comparison_de_alpha.py` — SN+BAO 全对比
3. `python cmb_pipeline.py` — CMB 四步管线 (需要 clik 和 CAMB)
4. 结果写入 `03_观测数据/拟合结果/`

## 已知限制

- Union3 三分量模型 Δχ² 复现尚不完整 (论文报告 287.0, 当前脚本 ~9)
- Planck clik 数据需要从 D: 盘拷贝或挂载
- DES 逆协方差 (.npy) 和 STAT+SYS (.npz) 格式依赖 numpy
