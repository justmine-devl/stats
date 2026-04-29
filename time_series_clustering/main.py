import typer
from typing import List, Optional
from src.pipeline import run_experiment
from src.config import DEFAULT_N_CLUSTERS, DEFAULT_REPEATS

app = typer.Typer()

@app.command()
def main(
    input: str = typer.Option(..., help="Path to the input dataset (.tsv or .ts)"),
    output: Optional[str] = typer.Option(None, help="Output directory"),
    methods: List[str] = typer.Option(["kmeans", "agglomerative", "dtw_kmeans"], help="Clustering methods to compare"),
    clusters: int = typer.Option(DEFAULT_N_CLUSTERS, help="Number of clusters"),
    repeats: int = typer.Option(DEFAULT_REPEATS, help="Number of repeated trials for statistics"),
    target_length: Optional[int] = typer.Option(None, help="Target length for resampling/padding"),
):
    config = {
        "methods": methods,
        "clusters": clusters,
        "repeats": repeats,
        "target_length": target_length
    }
    try:
        results = run_experiment(input, config)
        print("\nExperiment completed. Results saved to outputs/ directory.")
        print(results.groupby("method").mean(numeric_only=True))
    except Exception as e:
        print(f"Error during experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    app()
