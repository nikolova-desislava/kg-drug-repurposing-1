# Logic-Based Filtering

Run from the repository root:

```bash
python 4-logic/01_apply_logic.py
```

The script uses TransE, the best current model, to rank 20 novel drugs for
each disease in the test split. It excludes known indications before ranking,
removes contraindications, flags off-label uses, and records up to three
support paths of this form:

```text
drug --target/enzyme/transporter/carrier--> gene/protein
gene/protein --associated with--> disease
```

The paths are supporting graph context, not evidence that a treatment works.

Outputs:

```text
data/outputs/final_filtered_rankings.csv
data/outputs/removed_by_logic_filter.csv
data/outputs/rule_explanations.csv
data/outputs/evolved_candidate_edges.csv
data/outputs/logic_runtime.csv
```
