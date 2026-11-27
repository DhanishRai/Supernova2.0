export const mockDocuments = [
  {
    document_id: 'doc-attention-2017',
    title: 'Attention Is All You Need: Scalable Architectures for Sequence Learning',
    authors: ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar', 'Jakob Uszkoreit'],
    publication_year: 2017,
    abstract:
      'The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output.',
    summary:
      'Introduces the Transformer model based solely on self-attention mechanisms, eliminating recurrence and convolution while achieving state-of-the-art results on machine translation.',
    pages: 15,
    key_findings: [
      'Self-attention reduces sequential computation complexity significantly.',
      'Multi-head attention allows the model to jointly attend to information from different representation subspaces.',
      'Training speed is dramatically increased via parallelization.',
    ],
    tags: ['Transformers', 'Self-Attention', 'NLP', 'Deep Learning'],
  },
  {
    document_id: 'doc-rag-2020',
    title: 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks',
    authors: ['Patrick Lewis', 'Ethan Perez', 'Aleksandra Piktus', 'Fabio Petroni'],
    publication_year: 2020,
    abstract:
      'Large pre-trained language models store factual knowledge in their parameters, but their ability to access and manipulate that knowledge is limited. We explore general-purpose fine-tuning recipes for retrieval-augmented generation (RAG) that combine pre-trained parametric memory with non-parametric retrieval memory.',
    summary:
      'Demonstrates combining dense vector retrieval with seq2seq generation to produce more factual and grounded answers for knowledge-intensive question answering.',
    pages: 19,
    key_findings: [
      'Parametric and non-parametric memory hybridization reduces hallucinations.',
      'End-to-end differentiable retrieval yields better knowledge acquisition.',
      'Achieves state-of-the-art open-domain question answering performance.',
    ],
    tags: ['RAG', 'Dense Retrieval', 'Knowledge Graphs', 'Hallucination Mitigation'],
  },
  {
    document_id: 'doc-cot-2022',
    title: 'Chain-of-Thought Prompting Elicits Reasoning in Large Language Models',
    authors: ['Jason Wei', 'Xuezhi Wang', 'Dale Schuurmans', 'Maarten Bosma'],
    publication_year: 2022,
    abstract:
      'We explore how generating a chain of thought—a series of intermediate reasoning steps—significantly improves the ability of large language models to perform complex multi-step reasoning. We demonstrate chain-of-thought prompting on arithmetic, commonsense, and symbolic reasoning tasks.',
    summary:
      'Presents chain-of-thought prompting as an emergent capability of large models that unlocks multi-step arithmetic, symbolic, and logical reasoning without model fine-tuning.',
    pages: 23,
    key_findings: [
      'Chain-of-thought prompting enables models to decompose complex reasoning into solvable intermediate sub-problems.',
      'The ability is emergent in models with sufficient scale (~100B+ parameters).',
      'Significantly outperforms standard few-shot prompting on GSM8K and SVAMP benchmarks.',
    ],
    tags: ['Reasoning', 'Prompt Engineering', 'Emergent Abilities', 'LLMs'],
  },
]

export default mockDocuments

