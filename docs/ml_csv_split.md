# Splitting a labelled CSV for ml_train

Use a CSV with at least eight labelled samples. Omit split to keep the default deterministic membership, or use exactly one of the following representations.

- Give explicit lists of sample IDs in train, valid and test. The lists must be nonempty, disjoint and together cover the entire CSV. Keep rows without labels in the training pool.
- Give train_fraction, valid_fraction and test_fraction, plus an optional integer seed that defaults to 42. Each fraction must be strictly positive and the three must sum to one. The adapter allocates labelled rows by largest remainder, resolving ties in train, valid, test order. It shuffles IDs in CSV order with the supplied seed, reserves test and valid rows first, and adds unlabelled rows to the training pool. At least four training labels and one held-out label per validation and test set are required.

Example for 30 labelled records, yielding 18 training, six validation and six test rows.

~~~json
{
  "data_csv": "training.csv",
  "target": "PLD_A",
  "target_unit": "angstrom",
  "model_type": "RF",
  "split": {
    "seed": 42,
    "train_fraction": 0.6,
    "valid_fraction": 0.2,
    "test_fraction": 0.2
  }
}
~~~

Keep the source and split unchanged when comparing model families. The dataset stores the fixed IDs and records fraction requests under source_declaration.split_request. Use explicit group-aware ID lists when related materials must stay in the same partition. For dataset manifests, supply fixed IDs in schema.split. A top-level split applies only to data_csv.
