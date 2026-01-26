import sys
from time import perf_counter
from pathlib import Path

from helper import get_pipeline
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import KFold, ShuffleSplit

# Configuration
PREPROCESSING_OPTIONS = [1, 2, 3, 4]
MODELS = ["Ridge", "XGBoost", "LightGBM", "ElasticNet"]

# Get file path from command line or use default
script_dir = Path(__file__).parent
if len(sys.argv) > 1:
    file_path = sys.argv[1]
    # If relative path, make it relative to script directory
    if not Path(file_path).is_absolute():
        file_path = str(script_dir / file_path)
else:
    size = input("Enter the size of the dataset (press Enter for default): ")
    if len(size) > 0:
        size = "_" + size
    else:
        size = ""
    file_path = str(script_dir / f"../input/price_paid_records{size}.csv")

print("=" * 80)
print(f"Sequential Runner for 4x4 Parameter Grid")
print(f"File: {file_path}")
print(f"Preprocessing options: {PREPROCESSING_OPTIONS}")
print(f"Models: {MODELS}")
print("=" * 80)
print()

# CV configuration
cv = 3
cv = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42) if cv == 1 else KFold(n_splits=cv, shuffle=True, random_state=42)
scorer = make_scorer(r2_score)

# Store results
results = []
total_start = perf_counter()

# Run all combinations sequentially
for preprocess_idx, preprocess in enumerate(PREPROCESSING_OPTIONS, 1):
    for model_idx, model_name in enumerate(MODELS, 1):
        combination_num = (preprocess_idx - 1) * len(MODELS) + model_idx
        
        print(f"[{combination_num}/16] Running: Preprocess={preprocess}, Model={model_name}")
        
        # Measure time for this combination
        start_time = perf_counter()
        
        try:
            # Get pipeline
            pipeline = get_pipeline(file=file_path, pre_process=preprocess, model=model_name)
            
            # Run grid search
            search = pipeline.skb.make_grid_search(cv=cv, n_jobs=1, fitted=True, scoring=scorer, refit=False)
            
            elapsed_time = perf_counter() - start_time
            
            # Get best score
            best_score = search.results_.best_score_ if hasattr(search.results_, 'best_score_') else None
            
            results.append({
                'combination': combination_num,
                'preprocess': preprocess,
                'model': model_name,
                'time_seconds': elapsed_time,
                'best_score': best_score,
                'status': 'success'
            })
            
            print(f"  ✓ Completed in {elapsed_time:.2f} seconds")
            if best_score is not None:
                print(f"  Best score: {best_score:.4f}")
            print()
            
        except Exception as e:
            elapsed_time = perf_counter() - start_time
            results.append({
                'combination': combination_num,
                'preprocess': preprocess,
                'model': model_name,
                'time_seconds': elapsed_time,
                'best_score': None,
                'status': f'error: {str(e)}'
            })
            print(f"  ✗ Failed after {elapsed_time:.2f} seconds: {e}")
            print()

total_time = perf_counter() - total_start

# Print summary
print("=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
print()
print("Individual run times:")
print("-" * 80)
for result in results:
    status_icon = "✓" if result['status'] == 'success' else "✗"
    print(f"{status_icon} [{result['combination']:2d}] Preprocess={result['preprocess']}, Model={result['model']:10s} "
          f"→ {result['time_seconds']:7.2f}s", end="")
    if result['best_score'] is not None:
        print(f" (score: {result['best_score']:.4f})")
    else:
        print(f" ({result['status']})")

print()
print("=" * 80)
