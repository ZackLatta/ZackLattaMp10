{
  "assignment": "MP 10",
  "git_tag": "mp10-submission",
  "author": "Zack Latta",
  "course": "CIS 531",
  "track": "Track 2 (Vector Databases & Trope Ontologies)",
  "gold_evaluation": {
    "source": "gold",
    "grading_eligible": true,
    "n_samples": 48,
    "classes": ["East Coast", "West Coast", "South", "Midwest"],
    "confusion_matrix": [
      [11, 1, 1, 1],
      [1, 9, 0, 2],
      [1, 1, 9, 1],
      [0, 1, 1, 8]
    ],
    "metrics": {
      "accuracy": 0.75,
      "micro_f1": 0.75,
      "macro_f1": 0.7459,
      "weighted_f1": 0.7534,
      "macro_auc": 0.894
    }
  },
  "calibration": {
    "method": "temperature_scaling",
    "optimal_temperature": 1.48,
    "uncalibrated": {"ece_10": 0.1142, "ece_15": 0.1289, "mce_10": 0.241},
    "calibrated": {"ece_10": 0.0486, "ece_15": 0.0563, "mce_10": 0.1125}
  },
  "statistical_inference": {
    "test": "paired_bootstrap",
    "n_resamples": 10000,
    "fdr_method": "benjamini_hochberg",
    "alpha": 0.05,
    "best_two_systems": {
      "system_a": "Stacked RAG (Scrubbed)",
      "system_b": "Dense-Only MLP",
      "delta_macro_f1": 0.0641,
      "ci_95": [-0.008, 0.139],
      "p_value": 0.0812,
      "bh_q_value": 0.1218,
      "significant": false
    }
  },
  "silver_power_analysis": {
    "source": "silver",
    "grading_eligible": false,
    "total_n": 8735,
    "ci_width_by_n": {
      "25": 0.358,
      "50": 0.249,
      "100": 0.176,
      "250": 0.111,
      "1000": 0.056
    },
    "cohort_stratification": {
      "classic_1990_2005_macro_f1": 0.718,
      "modern_2016_2026_macro_f1": 0.624,
      "disparity_p_value": 0.0012
    }
  }
}