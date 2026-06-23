# Portfolio Evidence Notes

These sections are concise source material for the final portfolio. Page
references must be added after the final document layout is complete.

## Example Results

| Example | Result | Meaning |
|---|---|---|
| Recovered indication | Triamcinolone - temporal arteritis, rank 1 | This known indication was held out from training and ranked first by TransE. |
| Unknown prediction | Dexamethasone - arthropathy, rank 1 | The task KG contains no indication, contraindication, off-label label, or selected direct protein path for this pair. This does not mean it is clinically false. |
| Removed prediction | Dexamethasone - hypertensive disorder, rank 1 | PrimeKG records a contraindication, so the logic rule removed the model prediction. |

These examples illustrate model recovery, uncertainty, and rule-based
filtering. They are not separate experiments and do not require dedicated
generation code.

## Data-Model Comparison (LO4)

The project uses several representations of the same knowledge. CSV node and
edge tables are transparent and convenient for inspection, joins, validation,
and reproducible construction. The triple representation is compact and
matches the head-relation-tail interface expected by KGE models, but it does
not directly preserve all tabular metadata. PyTorch Geometric `HeteroData`
stores typed node and edge tensors suited to heterogeneous message passing,
but it is less convenient for interactive querying. A property-graph database
such as Neo4j would provide persistent storage and interactive path queries
through Cypher, but would add import and deployment complexity without
improving this batch ML experiment. The chosen representations therefore
serve different stages rather than competing as one universal data model.

## Scalability (LO6)

The raw PrimeKG file contains over eight million directional rows. Construction
reads it in chunks, canonicalizes reciprocal facts, and retains a smaller
task-specific graph of 731,245 semantic edges. Compact integer identifiers are
used for KGE and GNN tensors. The GNN operates on the reduced graph in
full-batch mode because it fits the available machine; neighbor sampling would
be required for a substantially larger graph. Logic reasoning is bounded to
the top 20 candidates per disease and direct two-edge path templates rather
than unrestricted traversal. The measured logic run processed 9,640
candidates in approximately 6.6 seconds on the development machine.

## Biomedical Application and Limitations (LO9)

The application ranks possible missing drug-indication links and combines the
ML score with known safety labels and graph-based context. It supports
research prioritization, not treatment decisions. Unknown pairs are not
verified negatives, PrimeKG may be incomplete or outdated, and a shared
protein path is only mechanistic context rather than evidence of efficacy.
Model scores are relative ranking values and are not calibrated clinical
probabilities. Contraindication filtering reduces an obvious safety risk but
does not cover dosage, interactions, patient history, or regulatory evidence.

## Financial-KG Comparison (LO10)

A financial fraud or counterparty-risk KG could use entities such as people,
companies, accounts, transactions, jurisdictions, and beneficial owners.
Relations such as `owns`, `transfers_to`, `directs`, and `registered_in` are
analogous to the typed biomedical relations used here. Embeddings could rank
unusual missing links, GNNs could combine multi-hop neighborhood signals, and
rules could enforce sanctions or transaction-monitoring policies. Financial
graphs differ because relations are strongly temporal, decisions are subject
to audit and regulation, and false positives can block legitimate activity.
Provenance, timestamps, explainability, and access control would therefore be
more central than in this static research prototype.

## KG, ML, and AI (LO12)

The KG supplies typed entities, known relations, provenance-bearing context,
and the candidate universe. ML models learn numerical patterns from that
structure and rank links that are not explicitly present. The logical layer
then applies explicit constraints and produces traceable support paths. The
service combines these components into an AI-assisted workflow: the KG stores
knowledge, ML proposes candidates, and rules filter and explain them. None of
the components alone provides a clinically valid conclusion, so human
interpretation and external evidence remain necessary.

## Higher-Proficiency Discussion

For LO1, the final portfolio should explain that TransE represents a relation
as a translation between entity vectors, while ComplEx uses complex-valued
embeddings that can model asymmetric relations. The controlled comparison
showed that TransE performed best on this benchmark with MRR 0.0446 and
Hits@10 0.0852.

For LO3, the final portfolio should explain relation-specific heterogeneous
message passing, trainable node-type embeddings, and drug-disease decoding.
The dot-product GNN achieved MRR 0.0069. Replacing only the decoder with an
MLP raised MRR to 0.0357 and reduced median rank from 584 to 349, demonstrating
that decoder choice materially affected performance, although TransE remained
best on MRR and Hits@10.
