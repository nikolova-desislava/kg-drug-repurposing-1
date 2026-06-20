# PrimeKG Data Description

## Dataset overview
This project uses PrimeKG, a biomedical knowledge graph that integrates information about drugs, diseases, genes/proteins, biological processes, pathways, anatomy, etc. from existing biomedical databases and knowledge sources. PrimeKG was developed by researchers at Harvard Medical School/Zitnik Lab as a precision medicine-oriented knowledge graph, integrating multiple biomedical resources into one heterogeneous graph. This makes it suitable for this project because drug repurposing requires connecting drugs and diseases both directly and through related biomedical context such as genes, proteins, pathways, and phenotypes. PrimeKG is represented as a CSV edge list in data/raw/kg.csv, where each row corresponds to one graph edge between two biomedical entities. The file contains 8,100,498 rows and 12 columns, including the relation type, source node information (x_* columns), and target node information (y_* columns). Although stored as a table, the data conceptually represents a heterogeneous knowledge graph with typed nodes and typed edges. 

## Column interpretation

The raw PrimeKG file contains 12 columns. Each row represents one edge in the knowledge graph, connecting one biomedical entity on the x side to another biomedical entity on the y side.

- **relation**: Technical relation label used internally in the dataset. It describes the type of edge between the two entities.
- **display_relation**: Human-readable relation label. Examples include indication, contraindication, off-label use, target, side effect, associated with, and ppi.
- **x_index**: Internal numeric identifier of the first entity in the edge. This is useful for representing nodes computationally.
- **x_id**: Original identifier of the first entity from the source database or vocabulary.
- **x_type**: Type of the first entity, such as drug, disease, gene/protein, anatomy, pathway, or effect/phenotype.
- **x_name**: Human-readable name of the first entity.
- **x_source**: Source database or vocabulary from which the first entity originates.
- **y_index**: Internal numeric identifier of the second entity in the edge.
- **y_id**: Original identifier of the second entity from the source database or vocabulary.
- **y_type**: Type of the second entity, using the same type categories as x_type.
- **y_name**: Human-readable name of the second entity.
- **y_source**: Source database or vocabulary from which the second entity originates.

Together, these columns store both the graph structure and the biomedical meaning of each edge. The x_* and y_* columns identify the connected nodes, while relation and display_relation define the edge type between them.

## Node types

The graph contains several biomedical node types, including drugs, diseases, gene/proteins, anatomy, biological processes, molecular functions, cellular components, pathways, exposures, and effects/phenotypes.

## Relation types

The graph contains relation types such as indication, contraindication, off-label use, target, side effect, associated with, phenotype present, expression present, and protein-protein interaction.

## Drug-disease relations

For this project, the most important relations are the drug-disease relations. The raw graph contains 85,262 drug-disease edges. These consist of:

- contraindication: 61,350 edges
- indication: 18,776 edges
- off-label use: 5,136 edges

Because PrimeKG stores many relations in both directions, the number of unique canonical drug-disease indication pairs is expected to be approximately half of the raw indication edge count.

The `indication` relation is used as the main positive relation for drug-disease link prediction. The goal is to hide some known indication links during training and evaluate whether the model can rank them highly as plausible drug repurposing candidates.

The `contraindication` relation is not used as a positive treatment relation. Instead, it is useful for the later rule-based safety filter, because a candidate drug-disease prediction should be removed or penalized if the same pair is known as contraindicated.

The `off-label use` relation is kept as optional additional evidence. It may be discussed separately because it represents medically relevant drug-disease usage, but it is not the main target relation in the first version of the project.