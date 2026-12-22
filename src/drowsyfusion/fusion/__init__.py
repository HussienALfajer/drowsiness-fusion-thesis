"""Fusion approaches: feature vector in, drowsiness index in [0, 100] out."""
from drowsyfusion.fusion.base import (LEVELS, FeatureBatch, FeatureVector, Fuser, FusionOutput, FusionSeries, Gates,
                                      LevelMap, Smoothing, batch_from_cache, literature_anchors, literature_weights)
from drowsyfusion.fusion.registry import (CATALOGUE, SUPERVISED, UNSUPERVISED, Reference, build_fuser,
                                          default_configs, fit_fuser, needs_fit, to_config)

__all__ = ["CATALOGUE", "LEVELS", "SUPERVISED", "UNSUPERVISED", "FeatureBatch", "FeatureVector", "Fuser", "FusionOutput",
           "FusionSeries", "Gates", "LevelMap", "Reference", "Smoothing", "batch_from_cache", "build_fuser",
           "default_configs", "fit_fuser", "literature_anchors", "literature_weights", "needs_fit", "to_config"]
