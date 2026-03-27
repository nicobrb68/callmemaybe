import sys
import json
import numpy as np
from typing import List, Dict, Any, Type, Optional, Tuple
from pydantic import BaseModel
from llm_sdk.llm_sdk import Small_LLM_Model


COLOR_MAP = {
    "START": "\033[95m",            # Violet
    "NAME_GENERATION": "\033[92m",  # Vert
    "WRITE_PARAM": "\033[93m",      # Jaune
    "PARAM_VALUE": "\033[97m",      # Blanc
    "FINISH_JSON": "\033[94m",      # Bleu
    "RESET": "\033[0m"              # Reset
}

USE_HOMEMADE_TOKENIZER = False  # Change to False for SDK


def encode_text(text: str, ia: Small_LLM_Model, vocab: Dict[str, int],
                use_homemade: bool = True) -> List[int]:
    """Switch between SDK encoding and homemade greedy encoding."""
    if use_homemade:
        return my_encode(text, vocab)
    else:
        tks = ia.encode(text)
        return tks.tolist()[0] if hasattr(tks, "tolist") else list(tks)


def my_encode(text: str, vocab: Dict[str, int]) -> List[int]:
    """
    Transform a string into a list of token IDs using longest-match logic.
    """
    tokens = []
    start = 0

    while start < len(text):
        match_found = False
        for end in range(len(text), start, -1):
            sub = text[start:end]
            if sub in vocab:
                tokens.append(vocab[sub])
                start = end
                match_found = True
                break
        if not match_found:
            start += 1
    return tokens


def decode_text(token_id: int, ia: Small_LLM_Model,
                inverse_vocab: Dict[int, str],
                use_homemade: bool = True) -> str:
    """Switch between SDK decoding and homemade dictionary lookup."""
    if use_homemade:
        raw_text = inverse_vocab.get(token_id, "")
        return raw_text.replace('Ġ', ' ').replace(' ', ' ')
    else:
        return str(ia.decode([token_id]))


class FunctionDefinition(BaseModel):
    """Schema for function definitions from JSON."""
    name: str
    description: str
    parameters: Dict[str, Any]
    returns: Any
    name_tokens: List[int] = []
    param_tokens: Dict[str, List[int]] = {}


class TestPrompt(BaseModel):
    """Schema for test prompts from JSON."""
    prompt: str
    encoded_tokens: List[int] = []


def parse_arguments() -> Dict[str, str]:
    """Parse command line arguments and return file paths."""
    paths: Dict[str, str] = {
        "--functions_definition": "data/input/function_definitions.json",
        "--input": "data/input/function_calling_tests.json",
        "--output": "data/output/function_calling_results.json"
    }
    for i in range(1, len(sys.argv) - 1):
        if sys.argv[i] in paths:
            paths[sys.argv[i]] = sys.argv[i+1]
    return paths


def load_json_data(file_path: str, model_type: Type[BaseModel]) -> List[Any]:
    """Load JSON data from a file and validate it with a Pydantic model."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            return [model_type(**item) for item in data]
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error while looking for {file_path}: {e}")
        return []


def apply_constrained_mask(logits: np.ndarray,
                           allowed_tokens: List[int]) -> int:
    """Select the best token ID from the allowed tokens based on logits."""
    best_id = allowed_tokens[0]
    best_val = logits[best_id]
    for token_id in allowed_tokens[1:]:
        if logits[token_id] > best_val:
            best_val = logits[token_id]
            best_id = token_id
    return best_id


def load_vocabulary(vocab_path: str) -> Dict[str, int]:
    """Load the vocabulary JSON file and return essential syntax token IDs."""
    with open(vocab_path, 'r') as f:
        vocab: Dict[str, int] = json.load(f)
    return vocab


def prepare_tokens(functions: List[FunctionDefinition],
                   prompts: List[TestPrompt],
                   ia: Small_LLM_Model,
                   vocab: Dict[str, int]) -> None:
    """Pre-compute store token IDs for function names, parameters, prompts."""
    for fn in functions:
        fn.name_tokens = encode_text(fn.name, ia,
                                     vocab, USE_HOMEMADE_TOKENIZER)

        for p_name in fn.parameters.keys():
            fn.param_tokens[p_name] = encode_text(p_name, ia, vocab,
                                                  USE_HOMEMADE_TOKENIZER)

    for p in prompts:
        safe_prompt = json.dumps(p.prompt)[1:-1]
        p.encoded_tokens = encode_text(safe_prompt, ia, vocab,
                                       USE_HOMEMADE_TOKENIZER)


def build_system_prompt(functions: List[FunctionDefinition],
                        ia: Small_LLM_Model,
                        vocab: Dict[str, int]) -> List[int]:
    """Build the system description prompt and return its tokenized list."""
    tools_description: str = (
        "You are a function-calling assistant.\n"
        "Given a user request, identify the correct function and extract ONLY "
        "the argument values from the request.\n"
        "Do NOT copy the full sentence as a value."
        "Extract only the relevant part.\n"
        "Available functions:\n"
    )
    for fn in functions:
        args_keys = list(fn.parameters.keys())
        args_str = ", ".join(args_keys)
        tools_description += (f"- {fn.name}: {fn.description}"
                              f"(Required args: {args_str})\n")

    return encode_text(tools_description, ia, vocab, USE_HOMEMADE_TOKENIZER)


def get_next_token(ia: Small_LLM_Model,
                   current_tokens: List[int],
                   allowed_tokens: List[int]) -> int:
    """Determine the next token ID based on allowed model logits."""
    if len(allowed_tokens) == 1:
        return allowed_tokens[0]

    raw_logits = ia.get_logits_from_input_ids(current_tokens)
    logits: np.ndarray = np.array(raw_logits)
    if logits.ndim > 1:
        logits = logits[-1]

    if len(allowed_tokens) == 0:
        return int(np.argmax(logits))
    return apply_constrained_mask(logits, allowed_tokens)


def analyze_param_value_token(token_text: str,
                              in_string: bool,
                              nesting_depth: int,
                              escape_next: bool,
                              param_idx: int,
                              target_params:
                              List[str]) -> Tuple[str, bool, int, bool, int]:
    """Analyze the generated token text to track JSON, state transitions."""
    state = "PARAM_VALUE"
    for char in token_text:
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
        elif char == '"':
            in_string = not in_string
        elif not in_string:
            if char in '{[':
                nesting_depth += 1
            elif char in '}]':
                nesting_depth -= 1
                if nesting_depth < 0:
                    state = "FINISH_JSON"
                    break
            elif char == ',' and nesting_depth == 0:
                param_idx += 1
                if param_idx < len(target_params):
                    state = "PARAM_NAME"
                else:
                    state = "FINISH_JSON"
                break
    return state, in_string, nesting_depth, escape_next, param_idx


def generate_constrained_json(p: TestPrompt,
                              tools_token_list: List[int],
                              functions: List[FunctionDefinition],
                              vocab: Dict[str, int],
                              inverse_vocab: Dict[int, str],
                              ia: Small_LLM_Model) -> str:
    """Execute the finite state machine to generate constrained JSON output."""
    lbrace_id: int = vocab.get("{", 0)
    rbrace_id: int = vocab.get("}", 0)
    quote_id: int = vocab.get('"', 0)
    colon_id: int = vocab.get(":", 0)
    comma_id: int = vocab.get(",", 0)

    question_part: str = (
        f"\nUser request: {p.prompt}"
        f"\nExtract only the argument values, not the full sentence."
        f"\nResult: "
    )

    q_token_list = encode_text(question_part, ia, vocab,
                               USE_HOMEMADE_TOKENIZER)

    current_tokens: List[int] = tools_token_list + q_token_list
    generated_text: str = ""

    state: str = "START"
    prompt_idx: int = 0
    target_params: List[str] = []
    current_fn: Optional[FunctionDefinition] = None
    param_idx: int = 0
    char_idx: int = 0
    in_string: bool = False
    nesting_depth: int = 0
    escape_next: bool = False

    while len(generated_text) < 500:
        allowed_tokens: List[int] = []

        if state == "START":
            allowed_tokens = [lbrace_id]
            state = "PROMPT_KEY_START"
        elif state == "PROMPT_KEY_START":
            allowed_tokens = [330]
            state = "PROMPT_KEY_WORD"
        elif state == "PROMPT_KEY_WORD":
            allowed_tokens = [40581]
            state = "PROMPT_KEY_END"
        elif state == "PROMPT_KEY_END":
            allowed_tokens = [quote_id]
            state = "COLON"
        elif state == "COLON":
            allowed_tokens = [colon_id]
            state = "PROMPT_VALUE_START"
        elif state == "PROMPT_VALUE_START":
            allowed_tokens = [330]
            state = "PROMPT_VALUE_CONTENT"
            prompt_idx = 0
        elif state == "PROMPT_VALUE_CONTENT":
            if prompt_idx < len(p.encoded_tokens):
                allowed_tokens = [p.encoded_tokens[prompt_idx]]
                prompt_idx += 1
            else:
                allowed_tokens = [quote_id]
                state = "COMMA"
        elif state == "COMMA":
            allowed_tokens = [comma_id]
            state = "NAME_KEY_START"
        elif state == "NAME_KEY_START":
            allowed_tokens = [330]
            state = "NAME_KEY_WORD"
        elif state == "NAME_KEY_WORD":
            allowed_tokens = [606]
            state = "NAME_KEY_END"
        elif state == "NAME_KEY_END":
            allowed_tokens = [quote_id]
            state = "NAME_COLON"
        elif state == "NAME_COLON":
            allowed_tokens = [colon_id]
            state = "NAME_VALUE_SPACE"
        elif state == "NAME_VALUE_SPACE":
            allowed_tokens = [330]
            state = "NAME_GENERATION"
            name_start_idx = len(current_tokens) + 1
        elif state == "NAME_GENERATION":
            name_tokens = current_tokens[name_start_idx:]
            valid_next_tokens: List[int] = []
            is_name_finished: bool = False

            for fn in functions:
                f_tks = fn.name_tokens
                if f_tks[:len(name_tokens)] == name_tokens:
                    if len(f_tks) > len(name_tokens):
                        valid_next_tokens.append(f_tks[len(name_tokens)])
                    elif len(f_tks) == len(name_tokens):
                        is_name_finished = True

            if not is_name_finished and len(valid_next_tokens) > 0:
                allowed_tokens = list(set(valid_next_tokens))
            else:
                allowed_tokens = [quote_id]
                state = "ARG_COMMA"
                for fn in functions:
                    if fn.name_tokens == name_tokens:
                        target_params = list(fn.parameters.keys())
                        current_fn = fn
                        break
        elif state == "ARG_COMMA":
            allowed_tokens = [comma_id]
            state = "SPACE"
        elif state == "SPACE":
            allowed_tokens = [330]
            state = "PARAM"
        elif state == "PARAM":
            allowed_tokens = [13786]
            state = "PARAM_END"
        elif state == "PARAM_END":
            allowed_tokens = [quote_id]
            state = "PARAM_COLON"
        elif state == "PARAM_COLON":
            allowed_tokens = [colon_id]
            state = "PARA_SPACE"
        elif state == "PARA_SPACE":
            allowed_tokens = [220]
            state = "BRACE"
        elif state == "BRACE":
            allowed_tokens = [lbrace_id]
            if not target_params:
                state = "FINISH_JSON"
            else:
                state = "PARAM_NAME"
                param_idx = 0
        elif state == "PARAM_NAME":
            allowed_tokens = [330]
            state = "WRITE_PARAM"
            char_idx = 0
        elif state == "WRITE_PARAM":
            if current_fn and param_idx < len(target_params):
                p_name = target_params[param_idx]
                p_tokens = current_fn.param_tokens[p_name]
                if char_idx < len(p_tokens):
                    allowed_tokens = [p_tokens[char_idx]]
                    char_idx += 1
                else:
                    allowed_tokens = [quote_id]
                    state = "PARAM_COLON_SEP"
            else:
                state = "FINISH_JSON"
        elif state == "PARAM_COLON_SEP":
            allowed_tokens = [colon_id]
            state = "PARAM_VALUE"
            in_string = False
            nesting_depth = 0
            escape_next = False
        elif state == "PARAM_VALUE":
            allowed_tokens = []
        elif state == "FINISH_JSON":
            allowed_tokens = [rbrace_id]
            state = "DONE"
        elif state == "FREE":
            allowed_tokens = []

        next_token_id = get_next_token(ia, current_tokens, allowed_tokens)
        current_tokens.append(next_token_id)

        token_text: str = decode_text(next_token_id, ia, inverse_vocab,
                                      USE_HOMEMADE_TOKENIZER)

        generated_text += token_text

        color = COLOR_MAP.get(state, COLOR_MAP["RESET"])
        print(f"{color}{token_text}\033[0m", end="", flush=True)

        if state == "PARAM_VALUE":
            (new_state, in_string, nesting_depth,
             escape_next, param_idx) = analyze_param_value_token(
                token_text, in_string, nesting_depth, escape_next,
                param_idx, target_params
            )
            state = new_state

        if state == "DONE":
            break

    return generated_text


def coerce_json_types(raw_json: Dict[str, Any],
                      functions: List[FunctionDefinition]) -> Dict[str, Any]:
    """Force correct Python types based on the function definition."""
    fn_name = raw_json.get("name")
    params = raw_json.get("parameters", {})
    selected_fn = next((f for f in functions if f.name == fn_name), None)

    if selected_fn:
        for p_name, p_schema in selected_fn.parameters.items():
            if p_name in params:
                expected_type = p_schema.get("type")
                if expected_type == "number":
                    try:
                        params[p_name] = float(params[p_name])
                    except (ValueError, TypeError):
                        pass
                elif expected_type == "integer":
                    try:
                        params[p_name] = int(params[p_name])
                    except (ValueError, TypeError):
                        pass
    return raw_json


def save_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """Save the final results array to a JSON file."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)


def main() -> None:
    """Main execution flow for constrained decoding."""
    paths = parse_arguments()
    functions: List[FunctionDefinition] = (
        load_json_data(paths["--functions_definition"], FunctionDefinition))
    prompts: List[TestPrompt] = load_json_data(paths["--input"], TestPrompt)

    if not functions or not prompts:
        print("Fatal Error: Could not load required input data. "
              "Check if JSON files exist and are valid.")
        sys.exit(1)

    print(f"Number of function loaded: {len(functions)}")
    print(f"Number of questions loaded: {len(prompts)}")

    ia = Small_LLM_Model()

    vocab = load_vocabulary(ia.get_path_to_vocab_file())
    inverse_vocab = {v: k for k, v in vocab.items()}

    prepare_tokens(functions, prompts, ia, vocab)
    tools_token_list = build_system_prompt(functions, ia, vocab)
    results: List[Dict[str, Any]] = []

    for p in prompts:
        print(f"\n\n--- Processing: {p.prompt} ---")
        generated_text = generate_constrained_json(p, tools_token_list,
                                                   functions, vocab,
                                                   inverse_vocab, ia)

        try:
            raw_json = json.loads(generated_text)
            coerced_json = coerce_json_types(raw_json, functions)
            results.append(coerced_json)
        except json.JSONDecodeError as e:
            print(f"\nJSON parse error: {e} — raw: {generated_text}")

    save_results(results, paths["--output"])


if __name__ == "__main__":
    main()
