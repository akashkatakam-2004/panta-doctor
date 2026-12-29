NEVER TRAIN ON THIS FOLDER.
Real phone photos from farmers. Keep separate from data/raw and data/processed.
Disease names can be display names (Blast) or keys (blast); evaluate_real.py normalizes them.
Use class names the model knows: blast, brown_spot, healthy, leaf_smut, sheath_blight, tungro.
Collect at least 5 photos per class across the 6 classes = 30 minimum.
BLB/Hispa photos can be collected now, but evaluate_real.py will skip labels not yet in the model.

For the active scanner run python training/evaluate_scanner.py with the local server running. Use ISO dates (YYYY-MM-DD) and a real reviewer for each image. Use only original, consented field photos. Never use downloaded examples. The legacy evaluate_real.py measures an older checkpoint.
