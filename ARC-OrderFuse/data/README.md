# Public Causal Discovery Datasets

This folder contains datasets prepared for LLM-guided causal discovery experiments.

Main layout:
- bnlearn/: public Bayesian network repository graphs. Raw graph/CPT files are
  downloaded, and categorical observational CSV files are sampled from the public
  BIF conditional probability tables.
- llm_causal_order_graphs/: graph definitions used by the causal-order LLM
  experiments. These graph sources generally do not publish CPTs or original
  observations, so their CSV files are explicitly synthetic continuous SEM
  samples generated from the graph.
- _sources/: downloaded source pages, repositories, or scripts used to construct
  the prepared datasets.
- dataset_index.csv: one-line inventory for all prepared datasets.

Recommended first experiments:
1. bnlearn/cancer, bnlearn/earthquake, bnlearn/survey, bnlearn/asia
2. bnlearn/child, bnlearn/insurance
3. bnlearn/alarm, bnlearn/mildew
4. llm_causal_order_graphs/neuropathic_paper_repo and
   llm_causal_order_graphs/neuropathic_observable_c6c7

All generated CSV files use a fixed seed for reproducibility.
