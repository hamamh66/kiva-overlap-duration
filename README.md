# Campaign duration and overlap-based competition on Kiva

H. Hamam · v2.0.0 · MIT

This partial replication reconstructs the competition measure in Li et al. (2026), https://doi.org/10.1016/j.ijinfomgt.2026.103106. It does not reproduce the original image regressions. Version 2 adds six paired counting windows at timestamp resolution and 6,000 simulated samples with null and positive controls. The original v1.0.0 is preserved at https://doi.org/10.5281/zenodo.25404634.

## Reproduction
Download kiva_loans.csv from https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding and retain the original bytes. The file is not redistributed. Use Python 3.11 or 3.12. Install with python -m pip install -r requirements.txt. Run python reproduce.py and python extension.py from this folder, or run Kiva_Replication.ipynb instead. The earlier Hamam_Kiva_Overlap_v3.ipynb covers only the baseline. The repository root contains reference outputs for comparison with the generated subdirectories. KIVA_PATH may point to the CSV. Both scripts check SHA-256. Read baseline.log and extension.log for reference outputs.
 
kiva_results contains the day-based replication (Tables 1 to 4). extension/profiles.csv gives Figure 2 and subgroup results. Columns fixed and stop refer to inclusive horizons in days. full uses actual closing times and excludes tied launches. extension/draws.csv contains the six designs, with draw indices starting at zero. FA and FK denote the feature group slope minus the reference slope for inventory and overlap, respectively. ZA and ZK use the design group. means.csv gives Table 5 with joint sign frequencies as proportions. The simulations are independent focal histories. Original image regressions cannot be reproduced from this data.
