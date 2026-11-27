"""Mock research dataset containing three research papers on fraud detection."""

from __future__ import annotations

from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput


def build_fraud_detection_dataset() -> tuple[str, list[Document], list[Member2ExtractionOutput]]:
    """Return (document_set_id, documents, extractions) for three fraud detection papers."""
    doc_set_id = "set_fraud_detection_2026"

    documents = [
        Document(
            document_id="fraud_gnn_2024",
            document_set_id=doc_set_id,
            file_name="chen_2024_gnn_fraud.pdf",
            title="Heterogeneous Graph Neural Networks for Credit Card Fraud Detection",
            authors=["Li Chen", "Maya Patel"],
            year=2024,
            total_pages=14,
            chunks=[
                DocumentChunk(
                    document_id="fraud_gnn_2024",
                    document_set_id=doc_set_id,
                    chunk_id="fg_c1",
                    text=(
                        "Credit card fraud rings frequently share device fingerprints, IP addresses, "
                        "and merchant terminals that isolated tabular models fail to connect."
                    ),
                    page_number=2,
                    file_name="chen_2024_gnn_fraud.pdf",
                    section="1. Introduction",
                ),
                DocumentChunk(
                    document_id="fraud_gnn_2024",
                    document_set_id=doc_set_id,
                    chunk_id="fg_c2",
                    text=(
                        "Our Heterogeneous Graph Neural Network (HGNN) aggregates cardholder, "
                        "device, and merchant neighborhoods, improving F1-score by 11.4% over XGBoost."
                    ),
                    page_number=6,
                    file_name="chen_2024_gnn_fraud.pdf",
                    section="4. Experimental Results",
                ),
            ],
        ),
        Document(
            document_id="fraud_transformer_2025",
            document_set_id=doc_set_id,
            file_name="kumar_2025_realtime_transformer.pdf",
            title="Low-Latency Temporal Transformers for Real-Time Payment Fraud Detection",
            authors=["Rohan Kumar", "Sofia Alvarez"],
            year=2025,
            total_pages=11,
            chunks=[
                DocumentChunk(
                    document_id="fraud_transformer_2025",
                    document_set_id=doc_set_id,
                    chunk_id="ft_c1",
                    text=(
                        "Real-time payment networks require fraud scoring under 25 milliseconds "
                        "per transaction while capturing long-range spending sequence anomalies."
                    ),
                    page_number=1,
                    file_name="kumar_2025_realtime_transformer.pdf",
                    section="1. Problem Statement",
                ),
                DocumentChunk(
                    document_id="fraud_transformer_2025",
                    document_set_id=doc_set_id,
                    chunk_id="ft_c2",
                    text=(
                        "Quantized Temporal Attention achieves 14ms p99 inference latency and "
                        "detects account-takeover bursts before settlement."
                    ),
                    page_number=7,
                    file_name="kumar_2025_realtime_transformer.pdf",
                    section="5. Latency Evaluation",
                ),
            ],
        ),
        Document(
            document_id="fraud_xai_2025",
            document_set_id=doc_set_id,
            file_name="okafor_2025_xai_imbalanced_fraud.pdf",
            title="Explainable AI and Cost-Sensitive Learning for Imbalanced Financial Fraud",
            authors=["Chidi Okafor", "Hannah Weber"],
            year=2025,
            total_pages=16,
            chunks=[
                DocumentChunk(
                    document_id="fraud_xai_2025",
                    document_set_id=doc_set_id,
                    chunk_id="fx_c1",
                    text=(
                        "Severe class imbalance (under 0.2% fraudulent transactions) and opaque "
                        "black-box alerts increase analyst false-positive investigation costs."
                    ),
                    page_number=3,
                    file_name="okafor_2025_xai_imbalanced_fraud.pdf",
                    section="2. Challenges",
                ),
                DocumentChunk(
                    document_id="fraud_xai_2025",
                    document_set_id=doc_set_id,
                    chunk_id="fx_c2",
                    text=(
                        "Combining focal loss with SHAP feature attributions reduces false-positive "
                        "review time by 34%, though concept drift under adversarial attacks remains an open gap."
                    ),
                    page_number=12,
                    file_name="okafor_2025_xai_imbalanced_fraud.pdf",
                    section="6. Conclusion and Future Work",
                ),
            ],
        ),
    ]

    extractions = [
        Member2ExtractionOutput(
            document_id="fraud_gnn_2024",
            concepts=[
                {
                    "name": "Heterogeneous Graph Neural Network",
                    "description": "GNN aggregating cardholder, device, and merchant edges.",
                    "evidence_references": ["fg_c2"],
                }
            ],
            research_problems=[
                {
                    "name": "Organized Fraud Rings",
                    "description": "Shared devices and merchants missed by isolated tabular models.",
                    "evidence_references": ["fg_c1"],
                }
            ],
            findings=[
                {
                    "name": "HGNN F1 Gain",
                    "description": "Improves F1-score by 11.4% over XGBoost on transaction graphs.",
                    "evidence_references": ["fg_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Heterogeneous Graph Neural Network",
                    "target": "Organized Fraud Rings",
                    "relationship_type": "DETECTS",
                    "evidence_references": ["fg_c1", "fg_c2"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="fraud_transformer_2025",
            objectives=[
                {
                    "name": "Sub-25ms Fraud Scoring",
                    "description": "Score payment sequences in real time under 25ms.",
                    "evidence_references": ["ft_c1"],
                }
            ],
            methodologies=[
                {
                    "name": "Quantized Temporal Attention",
                    "description": "Low-latency transformer architecture for transaction sequences.",
                    "evidence_references": ["ft_c2"],
                }
            ],
            findings=[
                {
                    "name": "14ms p99 Latency",
                    "description": "Detects account-takeover bursts before settlement at 14ms p99.",
                    "evidence_references": ["ft_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Quantized Temporal Attention",
                    "target": "Sub-25ms Fraud Scoring",
                    "relationship_type": "ACHIEVES",
                    "evidence_references": ["ft_c1", "ft_c2"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="fraud_xai_2025",
            limitations=[
                {
                    "name": "Severe Class Imbalance",
                    "description": "Fewer than 0.2% fraudulent transactions cause high false positives.",
                    "evidence_references": ["fx_c1"],
                }
            ],
            methodologies=[
                {
                    "name": "Focal Loss with SHAP",
                    "description": "Cost-sensitive training paired with explainable attributions.",
                    "evidence_references": ["fx_c2"],
                }
            ],
            findings=[
                {
                    "name": "34% Faster Analyst Review",
                    "description": "SHAP explanations reduce false-positive investigation time by 34%.",
                    "evidence_references": ["fx_c2"],
                }
            ],
            research_gaps=[
                {
                    "name": "Adversarial Concept Drift",
                    "description": "Adapting fraud detectors to evolving adversarial tactics.",
                    "evidence_references": ["fx_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Focal Loss with SHAP",
                    "target": "Severe Class Imbalance",
                    "relationship_type": "MITIGATES",
                    "evidence_references": ["fx_c1", "fx_c2"],
                }
            ],
        ),
    ]

    return doc_set_id, documents, extractions

