"""Generate a cross-runtime forest fixture with aiwaf_rust's real Python binding.

Run from the monorepo root with aiwaf_rust installed, or set AIWAF_RUST_LIBRARY
to a locally built libaiwaf_rust.so. Output goes to stdout.
"""

import importlib.util
import json
import os


def rust_module():
    library = os.environ.get("AIWAF_RUST_LIBRARY")
    if library:
        spec = importlib.util.spec_from_file_location("aiwaf_rust", library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    import aiwaf_rust
    return aiwaf_rust


def main():
    rust = rust_module()
    training = [[i % 17, (i * 7) % 13, (i % 9) / 10, i % 4,
                 (i * 3) % 11, i % 6] for i in range(96)]
    rows = [[i % 23, (i * 11) % 19, (i % 13) / 10, i % 7,
             (i * 5) % 17, i % 10] for i in range(200)]
    model = rust.IsolationForest(n_estimators=32, max_samples=32,
                                 contamination=0.1, max_features=1.0,
                                 random_state=42)
    model.fit(training)
    print(json.dumps({
        "source": "aiwaf_rust.IsolationForest, seed 42",
        "model": {"model_type": "aiwaf_rust.IsolationForest",
                  "model_state": model.to_json()},
        "rows": rows,
        "scores": model.score_samples(rows),
        "decisions": model.predict(rows),
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
