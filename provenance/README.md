# Evaluation-time source

`evaluated_source/` preserves the four Python files hashed in the pre-test selection gate. The working versions have been reformatted and commented for readability. The original gate is unchanged. `verify_results.py` checks these exact archived hashes and verifies that the current Python syntax trees match; it rejects changes to source logic, data or model weights.

These files are a historical snapshot, not separate entry points. Run the scripts from the repository root.
