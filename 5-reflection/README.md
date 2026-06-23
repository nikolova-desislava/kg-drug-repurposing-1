# Disease Ranking Service

Rank candidates for a disease:

```bash
python 5-reflection/01_ranking_service.py \
  --disease "asthma" \
  --top-k 10
```

The service uses TransE, removes known indications and contraindications,
flags off-label uses, and includes up to three direct protein support paths.
The default output is:

```text
data/outputs/final_rankings_for_disease.csv
```

Use `--output report.json` for JSON. If a disease name is ambiguous, the
service lists its PrimeKG IDs; select one with `--disease-id`.

Outputs are research candidates and are not clinical recommendations.

## Portfolio Evidence

The LO1-LO12 evidence table is stored in:

```text
data/outputs/lo_evidence_table.csv
```

Short discussion notes and three example results are stored in:

```text
reports/portfolio_evidence.md
```
