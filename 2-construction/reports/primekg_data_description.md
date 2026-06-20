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

## Relation Types and Project Relevance

PrimeKG contains 18 different relation types in the `display_relation` column. These relations describe different biomedical connections between entities. Some relations describe biological context, such as `ppi` between gene/protein nodes, `associated with` between genes/proteins and diseases, `interacts with` between genes/proteins and biological processes, and `expression present` or `expression absent` between genes/proteins and anatomy nodes. Other relations are more directly related to drugs, such as `target`, `enzyme`, `transporter`, `carrier`, `side effect`, `synergistic interaction`, `indication`, `contraindication`, and `off-label use`.

For this project, the most important relations are the drug-disease relations: `indication`, `contraindication`, and `off-label use`. The `indication` relation is used as the main target relation for link prediction because it represents known drug-disease treatment links. The aim of the project is to predict and rank missing or plausible new drug-disease indication links, which directly matches the drug repurposing task. The `contraindication` relation is not treated as a positive treatment link, because it represents cases where a drug should not be used for a disease or condition. Instead, it will be useful later as part of a rule-based safety filter: if a predicted drug-disease candidate is already known as contraindicated, it should be removed or penalized. The `off-label use` relation is also relevant because it describes drug use outside the main indication setting, but in this project it is kept as optional additional evidence rather than the main prediction target.

The remaining relation types are not predicted directly in the first version of the project. However, they are still useful because they provide biomedical context around drugs and diseases. For example, drug-target, gene-disease, protein-protein interaction, phenotype, pathway, and anatomy relations can help embedding models or graph neural networks learn richer representations of drugs and diseases. Therefore, the project uses `indication` as the target relation to predict, while the other relations provide context for learning better graph-based representations.
