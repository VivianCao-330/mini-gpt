Isolated RoPE research workspace

The user-maintained root model.py and activation/FFN are not imported by current study code and must not be edited.
model.py is an archived research snapshot; document_model.py derives from that snapshot and adds document masking. study_model.py defines controlled frequency variants.

Frozen training implementation: study_model.py, document_model.py, corpus_sampler.py, train_study.py. run_protocol.py checks their hashes against the approved prospective protocol before each trial. Do not alter these during an execution without an explicit protocol revision and audited restart.

Data preparation: prepare_holdout.py, tokenize_holdout.py, prepare_training_corpus.py; outputs in corpus_v1. test data are frozen and cannot be scored until confirmation model selection completes.
Evaluation: sealed_evaluation.py, generation_evaluation.py, confirmation_length.py, retrieval_probe.py. These enforce confirmation gates.
Reports: summarize_protocol.py only reads actual logs, does not train or access test data.

Local generated corpora/cache/experiments are excluded from version control by this directory-specific gitignore. No historical data or model checkpoints are deleted.
