"""Library behind sdpo_dna_colab_execution.ipynb and sdpo_dna_colab_improvements.ipynb.

Every definition cell of the notebooks lives here; the notebooks import these modules and keep only the live
cells. Module map (BL numbers are the notebook's backlog items):

    config          BL-001 configuration authority
    verification    the shared check harness (VERIFICATION_TABLE, RUN_MANIFEST, run_check)
    env_check       BL-002 runtime verification
    data_assets     BL-006 data and checkpoint assets
    acquisition     BL-007 package acquisition
    ram             BL-008 RAM while loading the dataset
    smoke           BL-009 smoke test
    tracking        BL-011 / BL-012 MLflow tracking
    deps            third-party requirements of the dependency cell
    improvements/   BL-013 to BL-018 improvement proposals
    checks/         the offline checks of every section, one runner per section
"""
