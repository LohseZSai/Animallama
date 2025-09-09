# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This repository contains the source code for **Animal-LLaVA** and **CamTrap-Bench**, the first real-world multimodal benchmark specifically designed for camera trap wildlife imagery analysis. The project addresses the significant gap where existing multimodal large language models (MLLMs) focus primarily on human-centric tasks while neglecting the unique challenges in ecological domains.

## Project Scope

### CamTrap-Bench Benchmark
- **Coverage**: 813 animal species across 15 countries and regions
- **Task Types**: 4 core tasks with 5,491 question-answer pairs
  1. Basic Species Classification
  2. Fine-Grained Species Classification  
  3. Species Counting
  4. Behavior Recognition
- **Data Sources**: Integration of 5 public camera trap datasets with rigorous standardization

### Animal-LLaVA Model
- **Performance**: 66.75% comprehensive accuracy on CamTrap-Bench (7.9% improvement over best existing models)
- **Architecture**: Prior-aware instruction-tuning with hierarchical semantic understanding
- **Specialization**: Optimized for wildlife camera trap analysis with ecological domain knowledge

## Development Setup

### Environment Setup
```bash
# Create conda environment and install dependencies
./environment_setup.sh vila
conda activate vila
```

### Installation Components
The setup script installs:
- PyTorch 2.3.0 with CUDA support for GPU acceleration
- Transformers 4.46.0 with specialized tokenizer configurations
- FlashAttention2 for efficient attention computation on wildlife imagery
- DeepSpeed for distributed training on large ecological datasets
- Camera trap specific evaluation dependencies

## Training Pipeline

Animal-LLaVA follows a specialized multi-stage training approach for wildlife domain adaptation:

### Stage 1: Alignment
```bash
bash scripts/NVILA-Lite/align.sh <base_model> <data_path>
```
- Aligns visual and textual modalities using wildlife-specific datasets
- Incorporates ecological knowledge base integration

### Stage 1.5: Intermediate Training  
```bash
bash scripts/NVILA-Lite/stage15.sh <stage1_model> <data_path>
```
- Bridges general vision-language understanding with wildlife-specific features

### Stage 2: Pretraining
```bash
bash scripts/NVILA-Lite/pretrain.sh <stage15_model> <data_path>
```
- Trains on interleaved camera trap imagery and ecological descriptions
- Incorporates Wikipedia and domain-specific ecological resources

### Stage 3: Supervised Fine-tuning
```bash
bash scripts/NVILA-Lite/sft.sh <stage2_model> <data_path>
```
- Fine-tunes on CamTrap-Bench tasks using prior-aware instruction-tuning data:
  - **Overall instruction-tuning**: Global ecological features and habitat information
  - **Detailed instruction-tuning**: Fine-grained morphological features (fur patterns, horn shapes)
  - **Sequential instruction-tuning**: Dynamic behavioral patterns across multi-frame sequences

## Core Architecture

### Animal-LLaVA Technical Innovations

#### Multi-Scale Visual Encoding
- **9-patch segmentation** for single-frame analysis to capture detailed morphological features
- **Temporal continuity preservation** for multi-frame sequence analysis
- **Hierarchical semantic descriptions** from macro-ecological to micro-morphological details

#### Prior-Aware Instruction Components
1. **Ecological Knowledge Integration**: Species-specific habitat and behavioral information
2. **Morphological Feature Encoding**: Fine-grained physical characteristics crucial for species identification
3. **Behavioral Pattern Recognition**: Temporal dynamics analysis for behavior classification

### Model Components
- **Vision Encoder**: Specialized for camera trap imagery with diverse lighting and environmental conditions
- **Language Model**: Enhanced with ecological domain vocabulary and species taxonomy
- **Multimodal Projector**: Optimized for wildlife visual-textual feature alignment
- **Conversation System**: Supports ecological query formats and scientific nomenclature

### Key Modules
- `llava/model/`: Core Animal-LLaVA model implementations with wildlife-specific adaptations
- `llava/train/`: Training infrastructure optimized for camera trap datasets
- `llava/eval/`: CamTrap-Bench evaluation suite and wildlife-specific metrics
- `llava/cli/`: Command-line tools for camera trap analysis workflows

## Command-Line Tools

### Wildlife Image Analysis
```bash
# Single camera trap image analysis
vila-infer --model-path <animal_llava_model> --conv-mode auto --text "identify species and behavior" --media camera_trap_image.jpg

# Multi-frame sequence analysis
vila-infer --model-path <animal_llava_model> --conv-mode auto --text "analyze temporal behavior" --media sequence_frames/
```

### CamTrap-Bench Evaluation
```bash
# Run comprehensive benchmark evaluation
vila-eval --model-name <animal_llava_model> --model-path <path> --conv-mode auto --tags-include camtrap-bench

# Task-specific evaluation
vila-eval -m <model> -c auto -t <task>  # tasks: species_classification, counting, behavior_recognition
```

## CamTrap-Bench Evaluation Framework

### Core Task Definitions

#### 1. Basic Species Classification
- Broad taxonomic category identification
- Evaluation across diverse habitat types and lighting conditions

#### 2. Fine-Grained Species Classification  
- Detailed species-level identification requiring morphological analysis
- Focus on subtle distinguishing features (ear shapes, coat patterns, body proportions)

#### 3. Species Counting
- Quantitative analysis of individual animals in single or multiple frames
- Handles occlusion and varying group sizes

#### 4. Behavior Recognition
- Temporal pattern analysis for wildlife behavior classification
- Multi-frame sequence understanding for dynamic activities

### Benchmark Characteristics
- **Geographic Diversity**: 15 countries/regions representing varied ecosystems
- **Species Coverage**: 813 animal species with comprehensive taxonomic representation
- **Temporal Analysis**: Both single-frame and multi-frame sequence support
- **Real-world Conditions**: Authentic camera trap data with natural lighting and environmental variations

## Development Patterns

### Camera Trap Data Processing
- **Multi-frame sequence handling** for temporal behavior analysis
- **Environmental metadata integration** (time, location, weather conditions)
- **Species taxonomy validation** with scientific nomenclature

### Ecological Knowledge Integration
```python
# Example pattern for incorporating prior ecological knowledge
ecological_context = {
    'habitat': habitat_info,
    'behavioral_patterns': behavior_descriptions,
    'morphological_features': detailed_anatomical_features
}
```

### Model Evaluation
- **Species-specific accuracy metrics** accounting for taxonomic hierarchy
- **Behavioral analysis validation** against ethological ground truth
- **Cross-habitat generalization** testing across diverse ecosystems

## Performance Optimization

### Wildlife Domain Adaptations
- **Specialized visual encoders** for camera trap image characteristics
- **Ecological vocabulary enhancement** for species-specific terminology
- **Multi-granularity attention mechanisms** for morphological detail capture

### Deployment Considerations
- **Field deployment compatibility** for remote camera trap locations
- **Batch processing capabilities** for large-scale wildlife monitoring
- **Scientific accuracy validation** meeting ecological research standards

## Research Applications

### Conservation Biology
- Automated species monitoring for biodiversity assessment
- Behavioral analysis for wildlife research
- Population dynamics tracking

### Ecological Research
- Cross-species comparative analysis
- Habitat utilization studies  
- Temporal activity pattern analysis

### Wildlife Management
- Real-time species identification alerts
- Population census automation
- Invasive species detection