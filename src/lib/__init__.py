# pyright: reportUnusedImport=false
"""
src.lib - Common utilities library for training and inference scripts.

Provides reusable components for:
- Logging configuration
- System and GPU utilities
- Configuration dataclasses
- Checkpoint management
- Model conversion and export utilities
- Quantization utilities
- ONNX analysis and validation
"""

# Try to import each module, but don't fail if some are missing (for selective use)
try:
    from .checkpoint import CheckpointManager, setup_checkpoint_arguments
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .config import (
        CNNConfig,
        HierCodeConfig,
        OptimizationConfig,
        QATConfig,
        RadicalRNNConfig,
        RNNConfig,
        ViTConfig,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .conversion import (
        calculate_compression_ratio,
        calculate_model_size,
        dequantize_state_dict,
        format_export_filename,
        get_model_date,
        infer_num_classes_from_state_dict,
        load_model_checkpoint,
        load_num_classes_from_config,
        log_conversion_summary,
        quantize_model,
        quantize_model_int8,
        quantize_state_dict_int8,
        quantize_tensor_to_f16,
        quantize_tensor_to_q4,
        quantize_tensor_to_q8,
        save_model_with_metadata,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .logging_utils import setup_logger, suppress_warnings
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .onnx import (
        export_to_onnx,
        get_onnx_model_info,
        test_onnx_inference,
        validate_onnx_model,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .optimization import (
        get_optimizer,
        get_scheduler,
        load_config_from_json,
        save_config,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .system import (
        check_gpu_availability,
        check_virtual_environment,
        get_system_info,
        verify_and_setup_gpu,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .training import (
        collect_training_metrics,
        create_results_directory,
        load_best_model_for_testing,
        save_best_model,
        save_training_history,
        save_training_results,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .lightning_module import KanjiRecognitionLightningModule
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .lightning_trainer import LightningTrainer, create_trainer
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .datasets import KanjiDatasetLoader, ResearchDatasetLoader, create_dataset_loader
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .dataset_router import DatasetRouter, create_dataset_loaders
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .cli import create_app, main_app
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .hub import HubModelManager, create_hub_manager
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .optimization_advanced import ModelOptimizer, create_optimizer
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .training_advanced import (
        DistributedTrainer,
        ExperimentTracker,
        ModelRegistry,
        create_distributed_trainer,
        create_experiment_tracker,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .documentation import (
        DocumentationGenerator,
        ModelCardGenerator,
        create_documentation_generator,
        create_model_card_generator,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

# New modules added in consolidation
try:
    from .character_mapping import (
        CharacterMappingGenerator,
        JISConverter,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .metadata_generator import (
        ChunkMetadataGenerator,
        DatasetMetadataManager,
        RootMetadataGenerator,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .model_export import ModelExporter
except ImportError:  # pragma: no cover - optional integration
    pass

try:
    from .onnx_analysis import (
        ONNXModelAnalyzer,
        PoolingComparisonAnalyzer,
    )
except ImportError:  # pragma: no cover - optional integration
    pass

__all__ = [
    # Logging
    "setup_logger",
    "suppress_warnings",
    # System
    "verify_and_setup_gpu",
    "check_gpu_availability",
    "check_virtual_environment",
    "get_system_info",
    # Conversion
    "get_model_date",
    "dequantize_state_dict",
    "infer_num_classes_from_state_dict",
    "load_num_classes_from_config",
    "load_model_checkpoint",
    "calculate_model_size",
    "calculate_compression_ratio",
    "quantize_model",
    "quantize_model_int8",
    "quantize_state_dict_int8",
    "quantize_tensor_to_q4",
    "quantize_tensor_to_q8",
    "quantize_tensor_to_f16",
    "format_export_filename",
    "log_conversion_summary",
    "save_model_with_metadata",
    # Configuration
    "CNNConfig",
    "RNNConfig",
    "ViTConfig",
    "QATConfig",
    "RadicalRNNConfig",
    "HierCodeConfig",
    "OptimizationConfig",
    # Checkpoint
    "CheckpointManager",
    "setup_checkpoint_arguments",
    # Optimization
    "get_optimizer",
    "get_scheduler",
    "load_config_from_json",
    "save_config",
    # Training
    "collect_training_metrics",
    "create_results_directory",
    "save_training_history",
    "save_training_results",
    "save_best_model",
    "load_best_model_for_testing",
    # Lightning (NEW)
    "KanjiRecognitionLightningModule",
    "LightningTrainer",
    "create_trainer",
    # Datasets (NEW)
    "KanjiDatasetLoader",
    "create_dataset_loader",
    "ResearchDatasetLoader",
    "DatasetRouter",
    "create_dataset_loaders",
    # CLI (NEW)
    "create_app",
    "main_app",
    # Hub (NEW)
    "HubModelManager",
    "create_hub_manager",
    # Optimization (NEW - Phase 6)
    "ModelOptimizer",
    "create_optimizer",
    # Training Advanced (NEW - Phase 7)
    "DistributedTrainer",
    "ExperimentTracker",
    "ModelRegistry",
    "create_distributed_trainer",
    "create_experiment_tracker",
    # Documentation (NEW - Phase 8)
    "DocumentationGenerator",
    "ModelCardGenerator",
    "create_documentation_generator",
    "create_model_card_generator",
    # ONNX
    "export_to_onnx",
    "get_onnx_model_info",
    "test_onnx_inference",
    "validate_onnx_model",
    # Character mapping
    "JISConverter",
    "CharacterMappingGenerator",
    # Metadata generation
    "ChunkMetadataGenerator",
    "RootMetadataGenerator",
    "DatasetMetadataManager",
    # Model export
    "ModelExporter",
    # ONNX analysis
    "ONNXModelAnalyzer",
    "PoolingComparisonAnalyzer",
]


__all__ = [
    # Logging
    "setup_logger",
    "suppress_warnings",
    # System
    "verify_and_setup_gpu",
    "check_gpu_availability",
    "check_virtual_environment",
    "get_system_info",
    # Conversion
    "get_model_date",
    "dequantize_state_dict",
    "infer_num_classes_from_state_dict",
    "load_num_classes_from_config",
    "load_model_checkpoint",
    "calculate_model_size",
    "calculate_compression_ratio",
    "quantize_model_int8",
    "quantize_state_dict_int8",
    "quantize_tensor_to_q4",
    "quantize_tensor_to_q8",
    "quantize_tensor_to_f16",
    "save_model_with_metadata",
    "format_export_filename",
    "log_conversion_summary",
    # Configs
    "OptimizationConfig",
    "CNNConfig",
    "RNNConfig",
    "QATConfig",
    "RadicalRNNConfig",
    "HierCodeConfig",
    "ViTConfig",
    # Optimization
    "get_optimizer",
    "get_scheduler",
    "save_config",
    "load_config_from_json",
    # Training
    "save_best_model",
    "save_training_results",
    "save_training_history",
    "load_best_model_for_testing",
    "create_results_directory",
    "collect_training_metrics",
    # Checkpoint
    "CheckpointManager",
    "setup_checkpoint_arguments",
    # ONNX
    "export_to_onnx",
    "validate_onnx_model",
    "get_onnx_model_info",
    "test_onnx_inference",
]
