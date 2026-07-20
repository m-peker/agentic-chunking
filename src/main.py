"""
Main Entry Point — Agentic Chunking Pipeline

Usage:
    # Generate synthetic data and run the full pipeline
    python src/main.py --generate

    # Run on existing data
    python src/main.py --input-dir data/input --output-dir data/output

    # Run with LLM-powered agent (requires OPENAI_API_KEY)
    python src/main.py --generate --use-llm

    # Evaluate results
    python src/main.py --generate --evaluate
"""

import sys
import os
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="🦾 Agentic Chunking — AI-powered document chunking for RAG pipelines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py --generate
  python src/main.py --generate --use-llm --evaluate
  python src/main.py --input-dir data/input --output-dir data/output
        """,
    )

    parser.add_argument("--generate", action="store_true",
                        help="Generate synthetic test documents before processing")
    parser.add_argument("--input-dir", default="data/input",
                        help="Directory containing input documents")
    parser.add_argument("--output-dir", default="data/output",
                        help="Directory for output chunks and evaluation")
    parser.add_argument("--use-llm", action="store_true",
                        help="Use LLM (GPT-4o) for strategy selection (requires OPENAI_API_KEY)")
    parser.add_argument("--evaluate", action="store_true",
                        help="Run chunk quality evaluation after chunking")
    parser.add_argument("--model", default="gpt-4o",
                        help="OpenAI model for agent decisions")
    parser.add_argument("--chunk-size", type=int, default=512,
                        help="Default chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=50,
                        help="Default chunk overlap in tokens")

    args = parser.parse_args()

    # Step 1: Generate synthetic data (if requested)
    if args.generate:
        print("\n" + "=" * 60)
        print("📝 Generating synthetic test documents...")
        print("=" * 60)

        from src.synthetic_data.generator import SyntheticDataGenerator
        gen = SyntheticDataGenerator(output_dir=args.input_dir)
        gen.generate_all()

    # Step 2: Verify input directory
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"\n❌ Input directory not found: {args.input_dir}")
        print("   Run with --generate first or point to an existing directory.")
        sys.exit(1)

    # Count input files
    input_files = list(input_path.rglob("*"))
    input_files = [f for f in input_files if f.is_file() and f.suffix.lower() in
                   {".md", ".html", ".py", ".js", ".ts", ".txt", ".pdf", ".docx"}]
    print(f"\n📁 Found {len(input_files)} documents in {args.input_dir}/")

    if not input_files:
        print("   No supported documents found. Run with --generate first.")
        sys.exit(1)

    # Step 3: Initialize the Agent
    print("\n" + "=" * 60)
    print("🤖 Initializing Agentic Chunking Agent...")
    print("=" * 60)

    from src.agent.chunking_agent import ChunkingAgent

    if args.use_llm:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("\n⚠ OPENAI_API_KEY not set. Falling back to heuristic mode.")
            print("  Set it in .env or: set OPENAI_API_KEY=sk-...")
            use_llm = False
        else:
            print(f"  Using LLM: {args.model}")
            use_llm = True
    else:
        print("  Using heuristic strategy selection (fast, no API cost)")
        use_llm = False

    agent = ChunkingAgent(
        use_llm=use_llm,
        agent_model=args.model,
        default_chunk_size=args.chunk_size,
        default_overlap=args.overlap,
    )

    # Step 4: Chunk all documents
    print("\n" + "=" * 60)
    print("🔄 Processing documents...")
    print("=" * 60)

    results = agent.chunk_directory(args.input_dir, recursive=True)

    # Print results table
    agent.print_results_table(results)

    # Step 5: Export results
    agent.export_results(results, output_dir=args.output_dir)

    # Step 6: Evaluate (if requested)
    if args.evaluate:
        print("\n" + "=" * 60)
        print("📊 Evaluating chunk quality...")
        print("=" * 60)

        from src.evaluators.chunk_evaluator import ChunkEvaluator
        evaluator = ChunkEvaluator()
        reports = evaluator.evaluate_all(results)

        for report in reports:
            evaluator.print_report(report)

        # Strategy comparison
        comparison = evaluator.compare_strategies(reports)
        print("\n📊 Strategy Performance Comparison:")
        for strategy, stats in comparison.items():
            print(f"  {strategy}: avg={stats['avg_overall']:.1f}, "
                  f"min={stats['min_overall']:.1f}, max={stats['max_overall']:.1f}, "
                  f"n={stats['num_documents']}")

        # Export evaluation
        import json
        eval_file = Path(args.output_dir) / "_evaluation.json"
        with open(eval_file, "w", encoding="utf-8") as f:
            json.dump({
                "reports": [r.to_dict() for r in reports],
                "strategy_comparison": comparison,
            }, f, ensure_ascii=False, indent=2)
        print(f"\n✓ Evaluation exported to {eval_file}")

    # Done
    print("\n" + "=" * 60)
    print("✅ Agentic Chunking pipeline complete!")
    print(f"   {len(results)} documents → {sum(r.total_chunks for r in results)} chunks")
    if args.evaluate:
        avg_score = sum(r.overall_score for r in reports) / len(reports) if reports else 0
        print(f"   Average quality score: {avg_score:.1f}/100")
    print(f"   Results saved to: {args.output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
