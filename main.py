#!/usr/bin/env python3
"""
Main entry point for the AmbedkarGPTRAGPipeline CLI application.
This script loads the text, processes it, creates embeddings, and runs the QA chain.
"""

from src.pipeline import AmbedkarGPTRAGPipeline


def main():
    """Main function to run the CLI application."""
    pipeline = AmbedkarGPTRAGPipeline()
    try:
        pipeline.initialize()
        pipeline.interactive_cli()
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())