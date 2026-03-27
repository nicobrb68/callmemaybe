*This project has been created as part of the 42 curriculum by nbarbosa.*

# Call Me Maybe - Function Calling via Constrained Decoding

## Description
This project implements a "Function Calling" tool that translates natural language prompts into structured, machine-executable function calls. Instead of relying on heuristic parsing or hoping a small language model (Qwen3-0.6B) spontaneously outputs correct JSON, this project strictly enforces a 100% valid JSON structure and schema compliance using **Constrained Decoding**. It ensures that the model only generates tokens that logically and syntactically fit the expected function signatures.

## Instructions
The project uses `uv` for dependency management and isolation.

**1. Installation**
You can install the dependencies and setup the virtual environment using the provided Makefile:
```bash
make install
# Or manually: uv sync

2. Execution
To run the main generation pipeline:
Bash

make run
# Or manually:
uv run python -m src \
    --functions_definition data/input/function_definitions.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```
3. Development & Linting
The project is strictly typed and follows Flake8 standards.
```bash

make lint         # Runs flake8 and mypy checks
make lint-strict  # Runs strict mypy checks
make clean        # Removes cache files
```
### Algorithm Explanation

The core of this project relies on intercepting the LLM's generation process token-by-token using a Finite State Machine (FSM):

    State Tracking: The FSM tracks the current structural position within the JSON (e.g., START, NAME_GENERATION, PARAM_VALUE).

    Logit Masking: At each generation step, the algorithm queries the allowed tokens for the current state based on the vocabulary file and the expected JSON schema.

    Token Selection: Logits for invalid tokens are effectively discarded (by selecting only from the allowed_tokens array or applying a mask over the raw logits). This guarantees the model cannot hallucinate invalid keys or break the JSON syntax.

### Design Decisions

    State Machine Architecture: A while-loop FSM was chosen over recursive descent parsing for its predictability and ease of tracking token strings in real-time.

    Pydantic Validation: Used to strictly validate the input JSON schemas (function_definitions.json and function_calling_tests.json) before generation begins, preventing runtime crashes.

    Custom Tokenizer (Bonus): Implemented a homemade my_encode function utilizing a Greedy Longest-Match algorithm directly on vocab.json, replacing ia.encode(). This allowed deeper control over how characters are grouped into token IDs.

### Performance Analysis

    Accuracy & Reliability: By masking logits, the structural reliability of the generated JSON is exactly 100%. The model never produces trailing commas or unclosed braces. Function selection accuracy is heavily improved as the model is forced to pick from a restricted list of valid function names.

    Speed: The FSM overhead is minimal. Processing constraints via numpy masking allows the pipeline to process tests well under the 5-minute requirement on standard hardware.

### Challenges Faced

    Byte-level BPE and Spacing: The biggest hurdle was dealing with Qwen's tokenizer treating spaces as specific byte-level tokens (often merged with the following word). When implementing the custom Greedy tokenizer, it occasionally compressed spaces because the exact byte-representation of a space wasn't natively matched. This was mitigated by prioritizing schema tokens directly.

    Finding Exact Token IDs: LLMs often group characters unpredictably (e.g., " and prompt might be one token or two). I had to write a debug script to map exact token IDs for JSON syntax characters ({, ", :) directly from the model's vocabulary.

### Testing Strategy

Validation was conducted through iterative testing:

    Edge Cases: Tested prompts with missing arguments, extra spacing, and ambiguous wording.

    FSM Visualization: Built a real-time colored terminal output (using ANSI codes) during development to visually verify state transitions and ensure the FSM was transitioning correctly during parameter extraction.

### Example Usage

Input Prompt:
JSON

{ "prompt": "What is the sum of 40 and 2?" }

Command:
```bash

uv run python -m src --input data/input/single_test.json
```
Output (data/output/function_calling_results.json):
JSON

[
    {
        "prompt": "What is the sum of 40 and 2?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 40.0,
            "b": 2.0
        }
    }
]

### Resources

    LLM SDK: Built using the provided Small_LLM_Model wrapper.
    HuggingFace Tokenizer Docs: Used to understand Byte-Pair Encoding logic.

#### AI Usage: 
    Artificial Intelligence was used purely as an educational assistant during this project. It was utilized to brainstorm the architecture of the Finite State Machine, explain the differences between Greedy tokenization and BPE, and help debug MyPy typing errors. No core generation code was blindly copy-pasted; all algorithms were written, understood, and tested manually.