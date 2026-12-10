import os
from os.path import join
from itertools import combinations

import eval_sgt_cross
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from utils import CHECKPOINT_PATH, VAL_CUTOFF, count_params
from models import MHCNN


# ======== CONFIG ========

OUT_DIR = "paper1"
BENCH = ["lda", "mlp", "lstm_hcf", "cnn_hcf", "lstm", "cnn", "cross_mhcnn_raw_base"]
WITHIN = [("within_cnnhcf_raw_base", 5), ("within_mlp_raw_base", 5), ("within_lstmhcf_raw_base", 5),
          ("within_mhcnn_raw_base", 5), ("within_mhcnn_raw_base-ft", 1), ("within_mhcnn_raw_base-ft", 5)]

os.makedirs(OUT_DIR, exist_ok=True)
report = open(join(OUT_DIR, "paper1_offline_report.txt"), "w")


def w(s):
    print(s)
    report.write(s + "\n")
    report.flush()


# ======== CROSS-USER BENCHMARK ========
w("mhcnn_params,%d" % count_params(MHCNN()))
b = {m: np.load(join(CHECKPOINT_PATH, m, "results_raw.npy"))[2] for m in BENCH}
w("cross_user_bal_acc")
for m in BENCH:
    w("%s,%.4g" % (m, b[m].mean()))
chi2, p = stats.friedmanchisquare(*b.values())
w("friedman_chi2,%.4g,p,%.4g" % (chi2, p))
pairs = list(combinations(BENCH, 2))
holm = multipletests([stats.wilcoxon(b[x], b[y]).pvalue for x, y in pairs], method="holm")[1]
w("vs_mhcnn,p_holm")
for (x, y), q in zip(pairs, holm):
    if y == BENCH[-1]:
        w("%s,%.4g" % (x, q))

# ======== WITHIN-USER, TEST USERS ========
w("within_user_bal_acc,reps")
for m, r in WITHIN:
    res = np.load(join(CHECKPOINT_PATH, m, "results-%d.npy" % r), allow_pickle=True)[VAL_CUTOFF:]
    w("%s,%d,%.4g" % (m, r, np.mean([x["bal_acc_mean"] for x in res])))

# ======== PARTICIPANT SGT, CLASS ORDER ========
eval_sgt_cross.SHUFFLE = False
eval_sgt_cross.OUT_CSV = join(OUT_DIR, "per_subject_model_sgt.csv")
eval_sgt_cross.main()
