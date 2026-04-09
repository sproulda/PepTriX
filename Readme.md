<p align="center"><b>PepTriX Framework</b></p>
  <img width="3741" height="1513" alt="InterpretablePeptideFramework-1" src="https://github.com/user-attachments/assets/26d21052-7517-46d2-87ef-e9a4e2f4aeb2" />
  
1. The framework works in two-fold process. The first step involved generating structures from the `.fasta` files.
2. Create a conda enviornment `conda create -n peptrix python=3.10`
3. Activate the conda environment `conda activate peptrix`
4. Install the required dependencies using `pip install -r requirements.txt`
5. Initiate the creation of the `.pdb` structures using `.fasta` files. The script used for this task is `distributed_parallel_conversion.py`. Make sure to edit the `PARENT_DIR` and `STRUCTURES_DIR` variables. This script can distribute the conversion process on multiple CUDA enabled GPUs. Run the script from the `cmd` using `python distributed_parallel_conversion.py`
6. The next step involved running the script `peptrix.py`. Make sure to update the `PARENT_DATA_DIR`, `PDB_SOURCE_DIR`, `OUTPUT_DIR` variables. The `PDB_SOURCE_DIR` is the same directory where the structures from the previous script were saved. Run the script from the `cmd` using `python peptrix.py`
