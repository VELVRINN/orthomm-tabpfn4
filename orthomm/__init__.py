"""OrthoMM-TabPFN: Leak-free orthogonal multimodal compression and adaptive budget gating for TabPFN-4."""

from orthomm.budget_gate import (
    classify_text_column_regime,
    compute_adaptive_budget,
    detect_placeholder_cluster,
    evaluate_nadeau_bengio_gate,
    nadeau_bengio_corrected_se,
)
from orthomm.forensics import extract_image_quality_stats, rank_cross_modal_mismatches
from orthomm.neighborhood import compute_cross_modal_and_surface, fit_transform_loo_knn_and_density
from orthomm.pipeline import OrthoMMCompressor
from orthomm.rofe import _r2_remove_mean_bias, fit_transform_rofe_pca
from orthomm.supervised import (
    _fit_lighttar_rpls,
    _train_cov_kappa,
    fit_transform_nested_supervised_block,
)

__all__ = [
    "OrthoMMCompressor",
    "_fit_lighttar_rpls",
    "_r2_remove_mean_bias",
    "_train_cov_kappa",
    "classify_text_column_regime",
    "compute_adaptive_budget",
    "compute_cross_modal_and_surface",
    "detect_placeholder_cluster",
    "evaluate_nadeau_bengio_gate",
    "extract_image_quality_stats",
    "fit_transform_loo_knn_and_density",
    "fit_transform_nested_supervised_block",
    "fit_transform_rofe_pca",
    "nadeau_bengio_corrected_se",
    "rank_cross_modal_mismatches",
]
