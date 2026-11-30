"""Library behind sdpo_code_colab_execution.ipynb.

Every definition cell of the notebook lives here; the notebook imports these modules and keeps only the live cells.

    config        C-001 configuration authority
    verification  the check harness (VERIFICATION_TABLE, STAGE_RESULTS, STAGE_ERRORS, run_check)
    grading       C-003 fixed and legacy graders, MBPP rewards, statistics
    data          C-004 HumanEval and MBPP
    model         C-005 model loading, attention patch, p2 sampler port
    probes        live wiring probes of stage S
    train         C-006 SDPO objective and training loop
    tracking      C-007 MLflow tracking
    stages        C-008 stage functions and the live cells' stage bookkeeping (StageLog)
    env_check     the GPU / VRAM / disk gate
    deps          pinned third-party requirements
    checks/       the offline checks, one runner per section
"""
