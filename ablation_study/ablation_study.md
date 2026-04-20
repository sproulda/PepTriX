The file "peptrix_for_ablation_and_pLDDT.py" contains the PepTriX framework and the adjustments to filter for the pLDDT scores for the from the "plddt_scores_sorted.csv" file.
The file "peptrix_sequence_only.py" contaisn the code to finetune the specified version of ESM-2 on the selected downstream task.
The file "peptrix_structure_only.py" contains the graph attention network used in PepTriX.

All of them have a weights and bias implementation to log the results.

The datasets used for the ablation study are contained in the Subset section and the structure were created with ESmFold using the "distributed_parallel_conversion.py" script.
